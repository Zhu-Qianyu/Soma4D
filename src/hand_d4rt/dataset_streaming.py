"""Two-Tier Long-Horizon Streaming Dataset: `[6 Past Anchor Tubelets | 10 Causal Live Tubelets]`.

Samples across full uncut multi-minute videos (`HOT3D` up to 4,682 frames, `OakInk` up to 9,816 frames,
`ARCTIC` up to 1,117 frames, `H2O` up to 1,025 frames):
- Slots `0..5` (`frames 0..11`, 6 tubelets): Historical anchor keyframe pairs sampled up to 3,000 frames
  earlier in the same sequence (mixing origin `t=0`, revisit viewpoints, and non-overlapping viewpoints so
  D4RT learns both cross-minute loop-closure registration AND co-visibility rejection!).
- Slots `6..15` (`frames 12..31`, 10 tubelets): Consecutive live causal video stream `[t0 .. t0 + 19]`.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from .dataset import _load_rgb
from .dataset_ucpe import HandD4RTUCPEClipDataset, _warp_pinhole_to_universal_lens
from .hand_d4rt_ucpe import project_universal_camera


def _load_rgb_from_packed(
    blob: np.ndarray,
    offsets: np.ndarray,
    fi: int,
    size_hw: tuple[int, int] = (256, 256),
) -> np.ndarray:
    s, e = int(offsets[fi]), int(offsets[fi + 1])
    with Image.open(io.BytesIO(memoryview(blob[s:e]))) as im:
        im = im.convert("RGB")
        if im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def _warp_uv_pinhole_to_universal(
    uv_src_norm: np.ndarray,
    K_src: np.ndarray,
    cam_params_tgt: np.ndarray,
    image_hw: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Exact analytical forward map of normalized 2D coordinates `[..., 2]` under `_warp_pinhole_to_universal_lens`."""
    H, W = image_hw
    fx_s, fy_s = max(float(K_src[0, 0]), 1.0), max(float(K_src[1, 1]), 1.0)
    cx_s, cy_s = float(K_src[0, 2]), float(K_src[1, 2])
    u_px = uv_src_norm[..., 0].astype(np.float32) * float(W - 1)
    v_px = uv_src_norm[..., 1].astype(np.float32) * float(H - 1)
    rays = np.stack([(u_px - cx_s) / fx_s, (v_px - cy_s) / fy_s, np.ones_like(u_px)], axis=-1)
    rays_t = torch.from_numpy(rays).unsqueeze(0)
    cp_t = torch.from_numpy(cam_params_tgt.astype(np.float32)).unsqueeze(0)
    uv_tgt = project_universal_camera(rays_t, cp_t, image_hw)[0].numpy()
    return uv_tgt.astype(np.float32)


def _apply_clip_color_aug(video_t: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Clip-consistent mild photometric jitter (`[T, 3, H, W]` in `[0, 1]`)."""
    do_bc = rng.random() < 0.50
    bright = float(rng.uniform(0.84, 1.16)) if do_bc else 1.0
    contrast = float(rng.uniform(0.84, 1.16)) if do_bc else 1.0
    gamma = float(rng.uniform(0.88, 1.14)) if do_bc else 1.0
    do_sat = rng.random() < 0.35
    sat = float(rng.uniform(0.75, 1.25)) if do_sat else 1.0

    v = video_t
    if do_bc:
        mean = v.mean(dim=(2, 3), keepdim=True)
        v = ((v - mean) * contrast + mean) * bright
        v = v.clamp(0.0, 1.0).pow(gamma)
    if do_sat:
        gray = 0.299 * v[:, 0:1] + 0.587 * v[:, 1:2] + 0.114 * v[:, 2:3]
        v = (gray + sat * (v - gray)).clamp(0.0, 1.0)
    return v


DATA_MIX_V1_CORE: dict[str, float] = {
    "hot3d": 0.25,
    "hoi4d": 0.16,
    "h2o": 0.16,
    "arctic": 0.16,
    "oakink": 0.11,
    "taco": 0.08,
    "pointodyssey": 0.08,
}

# Audited 14-dataset clean expansion (12.73M train frames, STRICTLY ZERO pseudo/dirty hand labels!):
# - Core ego gold hand+cam (56%): hot3d, arctic, h2o, hoi4d, oakink, taco
# - Gold lab RGB-D hand+depth (18%): hocap, dexycb, ho3d, h2o3d (same-frame metric depth + clean 3D/2D hands)
# - Massive wild/ego depth & cam (26%): stera (8.85M stereo depth ONLY), behavior1k (cam+depth),
#   pointodyssey (cam+depth), egoexo_auto (Aria SLAM cam ONLY)
DATA_MIX_V2_CLEAN: dict[str, float] = {
    "hot3d": 0.18,
    "arctic": 0.11,
    "h2o": 0.10,
    "hoi4d": 0.08,
    "oakink": 0.05,
    "taco": 0.04,
    "hocap": 0.07,
    "dexycb": 0.06,
    "ho3d": 0.025,
    "h2o3d": 0.025,
    "stera": 0.12,
    "behavior1k": 0.05,
    "pointodyssey": 0.05,
    "egoexo_auto": 0.04,
}

# V3 Clean 100h+ Pure-Ego Stratified 4-Pillar Mix (ZERO 3rd-person static lab datasets, ZERO ARKit pseudo-3D!):
# - Pillar 1: Gold Pure-Ego Optical/RGB-D 3D Mocap (42%, capped H2O/ARCTIC to prevent >10-epoch memorization)
# - Pillar 2: Pure-Ego Wild Dual-Teacher Consensus 2D (28%, `hand_3d_valid=False`; Ego-Exo4D also gives Aria SLAM cam_T!)
# - Pillar 3: Stera-10M Pure-Ego Stereo Metric Depth (15%, `cam_valid=False`, `hand_valid=False`)
# - Pillar 4: 4D Metric Geometry & Camera Pose (15%, real indoor ARKitScenes + PointOdyssey + Behavior1K + SceneNet + VKITTI2)
DATA_MIX_V3_PURE_EGO_100H: dict[str, float] = {
    "hot3d": 0.10,
    "oakink": 0.09,
    "hoi4d": 0.08,
    "taco": 0.06,
    "arctic": 0.05,
    "h2o": 0.04,
    "egoexo_wild2d": 0.16,
    "ego4d_wild2d": 0.12,
    "stera": 0.15,
    "arkitscenes": 0.06,
    "pointodyssey": 0.03,
    "behavior1k": 0.03,
    "scenenet": 0.02,
    "vkitti2": 0.01,
}

# Hard safety barrier: NEVER allow pseudo-labeled or empty-scene hand arrays into any hand/MANO loss!
MASK_ALL_HANDS_DATASETS: frozenset[str] = frozenset({
    "stera", "egoexo_auto", "egoexo", "nymeria", "arkitscenes", "vkitti2", "scenenet", "pointodyssey", "behavior1k",
})


class HandD4RTStreamingAnchorDataset(HandD4RTUCPEClipDataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        num_anchor_tubelets: int = 6,
        num_scene_queries: int = 1024,
        virtual_size: int = 20000,
        datasets_weights: dict[str, float] | None = None,
        data_mix: str = "v2_clean",
        image_hw: tuple[int, int] = (256, 256),
        optical_aug: bool = True,
        color_aug: bool = False,
        seed: int = 42,
    ) -> None:
        if datasets_weights is None and split == "train":
            if data_mix == "v1_core":
                datasets_weights = dict(DATA_MIX_V1_CORE)
            elif data_mix == "v2_clean":
                datasets_weights = dict(DATA_MIX_V2_CLEAN)
            elif data_mix == "v3_pure_ego_100h":
                datasets_weights = dict(DATA_MIX_V3_PURE_EGO_100H)
            else:
                raise ValueError(f"Unknown data_mix={data_mix!r}; expected 'v1_core', 'v2_clean', or 'v3_pure_ego_100h'")
        self.data_mix = data_mix
        self.color_aug = bool(color_aug and split == "train")
        super().__init__(
            data_root=data_root,
            split=split,
            clip_frames=32,
            num_scene_queries=num_scene_queries,
            virtual_size=virtual_size,
            datasets_weights=datasets_weights,
            image_hw=image_hw,
            optical_aug=optical_aug,
            eval_fisheye=False,
            seed=seed,
        )
        self.K_a = num_anchor_tubelets
        self.K_l = 16 - num_anchor_tubelets  # 10 live tubelets = 20 frames

    def _sample_two_tier_indices(
        self,
        n_f: int,
        cam_T_all: np.ndarray,
        cam_valid_all: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return `32` frame indices `[12 anchor frames (6 pairs) | 20 live frames (10 pairs)]`."""
        stride = 2 if (self.split == "train" and n_f >= 80 and rng.random() < 0.25) else 1
        live_len = 2 * self.K_l  # 20 frames
        live_span = (live_len - 1) * stride + 1

        # 45% contiguous 32-frame clips (short-window excellence), 55% two-tier long-horizon anchor clips
        if n_f < 64 or rng.random() < 0.45:
            span32 = 31 * stride + 1
            s0 = int(rng.integers(0, max(1, n_f - span32 + 1)))
            return s0 + np.arange(32, dtype=np.int64) * stride

        # Pick live causal window in the latter portion of the uncut video so rich past history exists!
        min_live_start = min(max(24, n_f // 5), n_f - live_span)
        live_s0 = int(rng.integers(min_live_start, max(min_live_start + 1, n_f - live_span + 1)))
        live_idx = live_s0 + np.arange(live_len, dtype=np.int64) * stride

        # Candidate past pair starts `[0 .. live_s0 - 2*stride]`
        max_past_start = max(1, live_s0 - 2 * stride)
        cand_starts = np.arange(0, max_past_start, 2, dtype=np.int64)
        if len(cand_starts) <= self.K_a:
            chosen_starts = np.linspace(0, max(0, max_past_start - 1), self.K_a, dtype=np.int64)
        else:
            # Always pin Slot 0 near the sequence origin (world gauge reference)
            s_origin = int(cand_starts[int(rng.integers(0, min(6, len(cand_starts))))])
            rem_cands = cand_starts[cand_starts > s_origin]
            if len(rem_cands) < self.K_a - 1:
                extra_s = np.linspace(s_origin, max_past_start - 1, self.K_a - 1, dtype=np.int64)
            else:
                # Mix revisit-biased past keyframes (overlapping viewing frustum with live window) + diverse past keyframes!
                ref_live_f = int(live_idx[len(live_idx) // 2])
                if cam_valid_all[ref_live_f] and rng.random() < 0.60:
                    pos_live = cam_T_all[ref_live_f, :3, 3]
                    fwd_live = cam_T_all[ref_live_f, :3, 2]
                    pos_c = cam_T_all[rem_cands, :3, 3]
                    fwd_c = cam_T_all[rem_cands, :3, 2]
                    dist = np.linalg.norm(pos_c - pos_live[None, :], axis=-1)
                    cos_ang = np.sum(fwd_c * fwd_live[None, :], axis=-1)
                    valid_c = cam_valid_all[rem_cands].astype(np.float64)
                    # Score favors revisit viewpoints (<35 cm, similar gaze) while keeping 2 uniform slots for negative rejection
                    w_rev = valid_c * np.exp(-dist / 0.35) * np.clip(cos_ang, 0.05, 1.0) + 0.05
                    w_rev = w_rev / w_rev.sum()
                    n_rev = min(3, self.K_a - 1)
                    rev_picks = rng.choice(rem_cands, size=n_rev, replace=False, p=w_rev)
                    leftover = np.setdiff1d(rem_cands, rev_picks)
                    uni_picks = rng.choice(leftover, size=(self.K_a - 1 - n_rev), replace=(len(leftover) < self.K_a - 1 - n_rev))
                    extra_s = np.sort(np.concatenate([rev_picks, uni_picks]))
                else:
                    extra_s = np.sort(rng.choice(rem_cands, size=(self.K_a - 1), replace=False))
            chosen_starts = np.concatenate([[s_origin], np.sort(extra_s)])

        anc_pairs = [np.array([int(st), min(n_f - 1, int(st + stride))], dtype=np.int64) for st in chosen_starts[: self.K_a]]
        anc_idx = np.concatenate(anc_pairs, axis=0)  # [12]
        return np.concatenate([anc_idx, live_idx], axis=0)  # [32]

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.split == "train":
            rng = np.random.default_rng(self.seed * 1_000_003 + index + int.from_bytes(os.urandom(4), "little"))
        else:
            rng = np.random.default_rng(self.seed * 10_007 + index)

        ds = str(rng.choice(self.ds_names, p=self.ds_probs))
        u_list = self.ds_units[ds]
        uid, _ = u_list[int(rng.integers(0, len(u_list)))]

        npz_p = self.data_root / ds / "units" / f"{uid}.npz"
        f_dir = self.data_root / ds / "frames" / uid
        T = 32

        with np.load(npz_p, allow_pickle=False) as z:
            n_f = int(z["n"])
            if "cam_T" in z and "cam_valid" in z:
                cam_T_full = np.asarray(z["cam_T"], dtype=np.float32)
                cam_valid_full = np.asarray(z["cam_valid"], dtype=bool)
            else:
                cam_T_full = np.broadcast_to(np.eye(4, dtype=np.float32), (n_f, 4, 4)).copy()
                cam_valid_full = np.zeros((n_f,), dtype=bool)
            f_idx = self._sample_two_tier_indices(n_f, cam_T_full, cam_valid_full, rng)

            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0
            has_cam_params_gt = bool(z["has_cam_params_gt"]) if "has_cam_params_gt" in z else True
            cam_T = np.asarray(cam_T_full[f_idx], dtype=np.float32)
            cam_valid = np.asarray(cam_valid_full[f_idx], dtype=bool)
            hand_valid = np.asarray(z["hand_valid"][f_idx], dtype=bool)
            J_cam = np.asarray(z["J_cam"][f_idx], dtype=np.float32)
            betas = np.asarray(z["betas"], dtype=np.float32)
            exist_known = np.asarray(z["exist_known"][f_idx], dtype=bool) if "exist_known" in z else np.ones_like(hand_valid)
            exists = np.asarray(z["exists"][f_idx], dtype=np.float32) if "exists" in z else hand_valid.astype(np.float32)

            has_direct_2d = ("uv_2d_gt" in z) and ("hand_2d_valid" in z)
            if has_direct_2d:
                uv_2d_gt = np.asarray(z["uv_2d_gt"][f_idx], dtype=np.float32)          # [32, 2, 21, 2]
                hand_2d_valid = np.asarray(z["hand_2d_valid"][f_idx], dtype=bool)      # [32, 2, 21]
                has_direct_2d = bool(hand_2d_valid.any())
            else:
                uv_2d_gt = np.zeros((T, 2, 21, 2), dtype=np.float32)
                if "hand_jmask" in z:
                    hand_2d_valid = hand_valid[:, :, None] & np.asarray(z["hand_jmask"][f_idx], dtype=bool)
                else:
                    hand_2d_valid = np.broadcast_to(hand_valid[:, :, None], (T, 2, 21)).copy()

            d_pts = np.asarray(z["depth_pts"][f_idx], dtype=np.float32) if "depth_pts" in z else None
            d_val = np.asarray(z["depth_pts_valid"][f_idx], dtype=bool) if "depth_pts_valid" in z else None

            if "rgb_jpeg_bytes" in z and "rgb_jpeg_offsets" in z:
                blob = z["rgb_jpeg_bytes"]
                offs = z["rgb_jpeg_offsets"]
                frames = np.stack([_load_rgb_from_packed(blob, offs, int(fi), self.image_hw) for fi in f_idx], axis=0)
            else:
                frames = np.stack([_load_rgb(f_dir / f"{int(fi):05d}.jpg", self.image_hw) for fi in f_idx], axis=0)

        # Strict zero-dirty-hand barrier (e.g., Stera uses stereo depth ONLY; EgoExo-auto uses Aria SLAM cam ONLY)
        if ds in MASK_ALL_HANDS_DATASETS:
            hand_valid[:] = False
            hand_2d_valid[:] = False
            has_direct_2d = False
            exist_known[:] = False
            exists[:] = 0.0
            J_cam[:] = 0.0
            uv_2d_gt[:] = 0.0
            betas[:] = 0.0

        bad_cam = ~np.all(np.isfinite(cam_T.reshape(T, -1)), axis=-1) | (
            np.abs(np.linalg.det(cam_T[:, :3, :3]) - 1.0) > 0.05
        )
        if bad_cam.any():
            cam_T[bad_cam] = np.eye(4, dtype=np.float32)
            cam_valid[bad_cam] = False

        bad_hand = ~np.all(np.isfinite(J_cam.reshape(T, 2, -1)), axis=-1)
        if bad_hand.any():
            J_cam[bad_hand] = 0.0
            hand_valid[bad_hand] = False

        if has_direct_2d:
            bad_2d = ~np.all(np.isfinite(uv_2d_gt), axis=-1)
            if bad_2d.any():
                uv_2d_gt[bad_2d] = 0.0
                hand_2d_valid[bad_2d] = False

        video_t = torch.from_numpy(frames)
        if self.color_aug:
            video_t = _apply_clip_color_aug(video_t, rng)
        cam_params = np.array([K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2], 1.0, 0.0], dtype=np.float32)

        if self.optical_aug and rng.random() < 0.30:
            alpha_tgt = float(rng.uniform(0.0, 0.95))
            dc_x = float(rng.uniform(-14.0, 14.0))
            dc_y = float(rng.uniform(-14.0, 14.0))
            fx_sc = float(rng.uniform(1.05, 1.32))
            video_t, cam_params = _warp_pinhole_to_universal_lens(
                video_t, K256,
                cx_tgt=float(np.clip(K256[0, 2] + dc_x, 85.0, 170.0)),
                cy_tgt=float(np.clip(K256[1, 2] + dc_y, 85.0, 170.0)),
                fx_scale=fx_sc,
                alpha_tgt=alpha_tgt,
                beta_tgt=0.0,
            )
            if has_direct_2d:
                uv_2d_gt = _warp_uv_pinhole_to_universal(uv_2d_gt, K256, cam_params, self.image_hw)
                in_b = (
                    (uv_2d_gt[..., 0] >= -0.02) & (uv_2d_gt[..., 0] <= 1.02)
                    & (uv_2d_gt[..., 1] >= -0.02) & (uv_2d_gt[..., 1] <= 1.02)
                )
                hand_2d_valid &= in_b

        K_eff = K256.copy()
        K_eff[0, 0], K_eff[1, 1], K_eff[0, 2], K_eff[1, 2] = cam_params[0], cam_params[1], cam_params[2], cam_params[3]
        scene_q = self._build_causal_covis_scene_queries(cam_params, cam_T, cam_valid, d_pts, d_val, rng)

        return {
            "dataset": ds,
            "unit_id": uid,
            "frame_indices": torch.from_numpy(f_idx),
            "video": video_t,
            "aspect_ratio": torch.tensor([aspect], dtype=torch.float32),
            "K_gt": torch.from_numpy(K_eff),
            "cam_params_gt": torch.from_numpy(cam_params),
            "has_cam_params_gt": torch.tensor(bool(has_cam_params_gt)),
            "cam_T_raw": torch.from_numpy(cam_T),
            "cam_valid": torch.from_numpy(cam_valid),
            "J_cam_gt": torch.from_numpy(J_cam),
            "hand_valid": torch.from_numpy(hand_valid),
            "hand_2d_valid": torch.from_numpy(hand_2d_valid),
            "uv_2d_gt": torch.from_numpy(uv_2d_gt),
            "has_uv_2d_gt": torch.tensor(bool(has_direct_2d)),
            "betas_gt": torch.from_numpy(betas),
            "has_beta_gt": torch.tensor(bool(np.abs(betas).sum() > 1e-4)),
            "exist_known": torch.from_numpy(exist_known),
            "exists_gt": torch.from_numpy(exists),
            "scene_queries": {k: torch.from_numpy(v) for k, v in scene_q.items()},
        }

    def _build_causal_covis_scene_queries(
        self,
        cam_params: np.ndarray,
        cam_T: np.ndarray,
        cam_valid: np.ndarray,
        depth_pts: np.ndarray | None,
        depth_val: np.ndarray | None,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        """Causal + frustum-covisible 3D scene point queries (never asks impossible cross-wall non-overlapping pairs)."""
        from .hand_d4rt_ucpe import project_universal_camera

        Nq = self.num_scene_queries
        u_q = np.full((Nq,), 0.5, dtype=np.float32)
        v_q = np.full((Nq,), 0.5, dtype=np.float32)
        idx_src = np.zeros((Nq,), dtype=np.int64)
        idx_tgt = np.zeros((Nq,), dtype=np.int64)
        idx_cam = np.zeros((Nq,), dtype=np.int64)
        xyz_gt = np.zeros((Nq, 3), dtype=np.float32)
        uv_tgt_gt = np.full((Nq, 2), 0.5, dtype=np.float32)
        q_val = np.zeros((Nq,), dtype=np.float32)

        if depth_pts is None or depth_val is None:
            return {
                "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
                "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
            }

        # Allow same-frame metric depth queries (`cf == sf`, zero cam_T needed!) on ALL depth datasets
        # (including Stera, HOCap, DexYCB, HO3D, H2O3D), while strictly gating cross-frame queries (`cf < sf`)
        # to frames where BOTH `sf` and `cf` have valid camera poses!
        ok_f_depth = depth_val.sum(axis=-1) > 16
        valid_mask_fp = depth_val & ok_f_depth[:, None]
        v_f, v_p = np.where(valid_mask_fp)
        if len(v_f) == 0:
            return {
                "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
                "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
            }

        ok_cam_frames = np.where(ok_f_depth & cam_valid)[0]
        M = max(Nq * 3, 512)
        picks = rng.integers(0, len(v_f), size=M)
        sf_all = v_f[picks]
        pid_all = v_p[picks]
        if len(ok_cam_frames) > 0:
            n_le = np.searchsorted(ok_cam_frames, sf_all, side="right")
            can_cross = cam_valid[sf_all] & (n_le > 0) & (rng.random(M) >= 0.45)
            pos_cf = (rng.random(M) * np.maximum(n_le, 1)).astype(np.int64)
            pos_cf = np.minimum(pos_cf, len(ok_cam_frames) - 1)
            cf_all = np.where(can_cross, ok_cam_frames[pos_cf], sf_all)
        else:
            cf_all = sf_all.copy()

        p_s = depth_pts[sf_all, pid_all]
        ok_s = np.all(np.isfinite(p_s), axis=-1) & (p_s[:, 2] >= 0.10) & (p_s[:, 2] <= 30.0)
        if not np.any(ok_s):
            return {
                "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
                "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
            }
        sf_all, cf_all, p_s = sf_all[ok_s], cf_all[ok_s], p_s[ok_s]

        same = (cf_all == sf_all)
        p_c = p_s.copy()
        if not np.all(same):
            idx_x = np.where(~same)[0]
            R_s, t_s = cam_T[sf_all[idx_x], :3, :3], cam_T[sf_all[idx_x], :3, 3]
            p_w = np.einsum("nij,nj->ni", R_s, p_s[idx_x]) + t_s
            R_c, t_c = cam_T[cf_all[idx_x], :3, :3], cam_T[cf_all[idx_x], :3, 3]
            p_c[idx_x] = np.einsum("nji,nj->ni", R_c, p_w - t_c)

        ok_c = np.all(np.isfinite(p_c), axis=-1) & (p_c[:, 2] >= 0.08) & (p_c[:, 2] <= 25.0)
        if not np.any(ok_c):
            return {
                "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
                "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
            }
        sf_all, cf_all, p_s, p_c = sf_all[ok_c], cf_all[ok_c], p_s[ok_c], p_c[ok_c]

        cam_p_t = torch.from_numpy(cam_params).unsqueeze(0)
        uv_s = project_universal_camera(torch.from_numpy(p_s).unsqueeze(0), cam_p_t, self.image_hw)[0].numpy()
        uv_c = project_universal_camera(torch.from_numpy(p_c).unsqueeze(0), cam_p_t, self.image_hw)[0].numpy()

        keep = (
            (uv_s[:, 0] >= 0.0) & (uv_s[:, 0] <= 1.0)
            & (uv_s[:, 1] >= 0.0) & (uv_s[:, 1] <= 1.0)
            & (
                (cf_all == sf_all)
                | (
                    (uv_c[:, 0] >= -0.15) & (uv_c[:, 0] <= 1.15)
                    & (uv_c[:, 1] >= -0.15) & (uv_c[:, 1] <= 1.15)
                )
            )
        )
        idx_keep = np.where(keep)[0][:Nq]
        n_fill = len(idx_keep)
        if n_fill > 0:
            u_q[:n_fill] = uv_s[idx_keep, 0]
            v_q[:n_fill] = uv_s[idx_keep, 1]
            idx_src[:n_fill] = sf_all[idx_keep]
            idx_tgt[:n_fill] = sf_all[idx_keep]
            idx_cam[:n_fill] = cf_all[idx_keep]
            xyz_gt[:n_fill] = p_c[idx_keep]
            uv_tgt_gt[:n_fill] = uv_s[idx_keep]
            q_val[:n_fill] = 1.0

        return {
            "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
            "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
        }
