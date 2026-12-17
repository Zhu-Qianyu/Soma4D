"""Unified Multi-Dataset Clip and Two-Tier Long-Horizon Streaming Dataset for Soma4D.

Supports both standard 32-frame contiguous clips (`Soma4DClipDataset`) and Soma4D's
two-tier long-horizon streaming sampling (`Soma4DStreamingDataset`: 6 historical anchor
tubelets + 10 consecutive live tubelets) across 14 egocentric & 4D metric datasets.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..camera import project_universal_camera
from .optics_aug import apply_clip_color_aug, warp_pinhole_to_universal_lens, warp_uv_pinhole_to_universal

# Canonical 14-dataset pure-egocentric stratified 4-pillar training mix
DATA_MIX_PURE_EGO_100H: dict[str, float] = {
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

# Safety barrier: never supervise hand/MANO losses on depth-only or pose-only scene datasets
MASK_ALL_HANDS_DATASETS: frozenset[str] = frozenset(
    {"stera", "egoexo_auto", "egoexo", "nymeria", "arkitscenes", "vkitti2", "scenenet", "pointodyssey", "behavior1k"}
)


def load_rgb_image(path: Path, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def load_rgb_from_packed(blob: np.ndarray, offsets: np.ndarray, fi: int, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    s, e = int(offsets[fi]), int(offsets[fi + 1])
    with Image.open(io.BytesIO(memoryview(blob[s:e]))) as im:
        im = im.convert("RGB")
        if im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


class Soma4DStreamingDataset(Dataset):
    """Two-tier (`[6 anchor tubelets | 10 live tubelets]`) 32-frame dataset for Soma4D training."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        num_anchor_tubelets: int = 6,
        num_scene_queries: int = 1024,
        virtual_size: int = 20000,
        datasets_weights: dict[str, float] | None = None,
        image_hw: tuple[int, int] = (256, 256),
        optical_aug: bool = True,
        color_aug: bool = True,
        eval_fisheye: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.clip_frames = 32
        self.K_a = num_anchor_tubelets
        self.K_l = 16 - num_anchor_tubelets
        self.num_scene_queries = num_scene_queries
        self.virtual_size = virtual_size
        self.image_hw = image_hw
        self.optical_aug = bool(optical_aug and split == "train")
        self.color_aug = bool(color_aug and split == "train")
        self.eval_fisheye = bool(eval_fisheye)
        self.seed = seed

        if datasets_weights is None:
            datasets_weights = dict(DATA_MIX_PURE_EGO_100H) if split == "train" else {"h2o": 0.34, "hot3d": 0.33, "arctic": 0.33}

        self.ds_units: dict[str, list[tuple[str, int]]] = {}
        valid_w: dict[str, float] = {}
        for ds, w in datasets_weights.items():
            idx_p = self.data_root / ds / "index.json"
            units_dir = self.data_root / ds / "units"
            frames_dir = self.data_root / ds / "frames"
            if not idx_p.exists() or not units_dir.exists():
                continue

            raw_meta = json.loads(idx_p.read_text())
            units_dict = raw_meta.get("units", raw_meta)
            target_sp = split
            if split != "train" and not any(isinstance(v, dict) and v.get("split") == split for v in units_dict.values()):
                target_sp = "val"

            existing_npz = set(os.listdir(units_dir))
            existing_frm = set(os.listdir(frames_dir)) if frames_dir.exists() else set()
            allow_packed = not frames_dir.exists()

            u_list = [
                (uid, int(uinfo.get("n", 0)))
                for uid, uinfo in sorted(units_dict.items())
                if isinstance(uinfo, dict)
                and uinfo.get("split") == target_sp
                and int(uinfo.get("n", 0)) >= self.clip_frames
                and f"{uid}.npz" in existing_npz
                and ((uid in existing_frm) or allow_packed or bool(uinfo.get("packed_rgb", False)))
            ]
            if u_list:
                self.ds_units[ds] = u_list
                valid_w[ds] = float(w)

        if not self.ds_units:
            raise RuntimeError(f"No valid `{split}` units found under {self.data_root}")

        self.ds_names = list(valid_w.keys())
        probs = np.array([valid_w[k] for k in self.ds_names], dtype=np.float64)
        self.ds_probs = probs / probs.sum()

    def __len__(self) -> int:
        return self.virtual_size

    def _sample_two_tier_indices(
        self,
        n_f: int,
        cam_T_all: np.ndarray,
        cam_valid_all: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        stride = 2 if (self.split == "train" and n_f >= 80 and rng.random() < 0.25) else 1
        live_len = 2 * self.K_l
        live_span = (live_len - 1) * stride + 1

        if self.split != "train" or n_f < 64 or rng.random() < 0.45:
            span32 = 31 * stride + 1
            s0 = int(rng.integers(0, max(1, n_f - span32 + 1)))
            return s0 + np.arange(32, dtype=np.int64) * stride

        min_live_start = min(max(24, n_f // 5), n_f - live_span)
        live_s0 = int(rng.integers(min_live_start, max(min_live_start + 1, n_f - live_span + 1)))
        live_idx = live_s0 + np.arange(live_len, dtype=np.int64) * stride

        max_past_start = max(1, live_s0 - 2 * stride)
        cand_starts = np.arange(0, max_past_start, 2, dtype=np.int64)
        if len(cand_starts) <= self.K_a:
            chosen_starts = np.linspace(0, max(0, max_past_start - 1), self.K_a, dtype=np.int64)
        else:
            s_origin = int(cand_starts[int(rng.integers(0, min(6, len(cand_starts))))])
            rem_cands = cand_starts[cand_starts > s_origin]
            if len(rem_cands) < self.K_a - 1:
                extra_s = np.linspace(s_origin, max_past_start - 1, self.K_a - 1, dtype=np.int64)
            else:
                ref_f = int(live_idx[len(live_idx) // 2])
                if cam_valid_all[ref_f] and rng.random() < 0.60:
                    dist = np.linalg.norm(cam_T_all[rem_cands, :3, 3] - cam_T_all[ref_f, :3, 3][None, :], axis=-1)
                    cos_ang = np.sum(cam_T_all[rem_cands, :3, 2] * cam_T_all[ref_f, :3, 2][None, :], axis=-1)
                    w_rev = cam_valid_all[rem_cands].astype(np.float64) * np.exp(-dist / 0.35) * np.clip(cos_ang, 0.05, 1.0) + 0.05
                    w_rev /= w_rev.sum()
                    n_rev = min(3, self.K_a - 1)
                    rev_picks = rng.choice(rem_cands, size=n_rev, replace=False, p=w_rev)
                    leftover = np.setdiff1d(rem_cands, rev_picks)
                    uni_picks = rng.choice(leftover, size=(self.K_a - 1 - n_rev), replace=(len(leftover) < self.K_a - 1 - n_rev))
                    extra_s = np.sort(np.concatenate([rev_picks, uni_picks]))
                else:
                    extra_s = np.sort(rng.choice(rem_cands, size=(self.K_a - 1), replace=False))
            chosen_starts = np.concatenate([[s_origin], np.sort(extra_s)])

        anc_idx = np.concatenate(
            [np.array([int(st), min(n_f - 1, int(st + stride))], dtype=np.int64) for st in chosen_starts[: self.K_a]],
            axis=0,
        )
        return np.concatenate([anc_idx, live_idx], axis=0)

    def _build_causal_scene_queries(
        self,
        cam_params: np.ndarray,
        cam_T: np.ndarray,
        cam_valid: np.ndarray,
        depth_pts: np.ndarray | None,
        depth_val: np.ndarray | None,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        Nq = self.num_scene_queries
        out = {
            "u": np.full((Nq,), 0.5, dtype=np.float32),
            "v": np.full((Nq,), 0.5, dtype=np.float32),
            "idx_src": np.zeros((Nq,), dtype=np.int64),
            "idx_tgt": np.zeros((Nq,), dtype=np.int64),
            "idx_cam": np.zeros((Nq,), dtype=np.int64),
            "xyz_gt": np.zeros((Nq, 3), dtype=np.float32),
            "uv_tgt_gt": np.full((Nq, 2), 0.5, dtype=np.float32),
            "valid": np.zeros((Nq,), dtype=np.float32),
        }
        if depth_pts is None or depth_val is None:
            return out

        ok_f_depth = depth_val.sum(axis=-1) > 16
        v_f, v_p = np.where(depth_val & ok_f_depth[:, None])
        if len(v_f) == 0:
            return out

        ok_cam_frames = np.where(ok_f_depth & cam_valid)[0]
        M = max(Nq * 3, 512)
        picks = rng.integers(0, len(v_f), size=M)
        sf_all, pid_all = v_f[picks], v_p[picks]
        if len(ok_cam_frames) > 0:
            n_le = np.searchsorted(ok_cam_frames, sf_all, side="right")
            can_cross = cam_valid[sf_all] & (n_le > 0) & (rng.random(M) >= 0.45)
            pos_cf = np.minimum((rng.random(M) * np.maximum(n_le, 1)).astype(np.int64), len(ok_cam_frames) - 1)
            cf_all = np.where(can_cross, ok_cam_frames[pos_cf], sf_all)
        else:
            cf_all = sf_all.copy()

        p_s = depth_pts[sf_all, pid_all]
        ok_s = np.all(np.isfinite(p_s), axis=-1) & (p_s[:, 2] >= 0.10) & (p_s[:, 2] <= 30.0)
        if not np.any(ok_s):
            return out
        sf_all, cf_all, p_s = sf_all[ok_s], cf_all[ok_s], p_s[ok_s]

        p_c = p_s.copy()
        idx_x = np.where(cf_all != sf_all)[0]
        if len(idx_x) > 0:
            p_w = np.einsum("nij,nj->ni", cam_T[sf_all[idx_x], :3, :3], p_s[idx_x]) + cam_T[sf_all[idx_x], :3, 3]
            p_c[idx_x] = np.einsum("nji,nj->ni", cam_T[cf_all[idx_x], :3, :3], p_w - cam_T[cf_all[idx_x], :3, 3])

        ok_c = np.all(np.isfinite(p_c), axis=-1) & (p_c[:, 2] >= 0.08) & (p_c[:, 2] <= 25.0)
        if not np.any(ok_c):
            return out
        sf_all, cf_all, p_s, p_c = sf_all[ok_c], cf_all[ok_c], p_s[ok_c], p_c[ok_c]

        cam_p_t = torch.from_numpy(cam_params).unsqueeze(0)
        uv_s = project_universal_camera(torch.from_numpy(p_s).unsqueeze(0), cam_p_t, self.image_hw)[0].numpy()
        uv_c = project_universal_camera(torch.from_numpy(p_c).unsqueeze(0), cam_p_t, self.image_hw)[0].numpy()

        keep = (
            (uv_s[:, 0] >= 0.0) & (uv_s[:, 0] <= 1.0) & (uv_s[:, 1] >= 0.0) & (uv_s[:, 1] <= 1.0)
            & ((cf_all == sf_all) | ((uv_c[:, 0] >= -0.15) & (uv_c[:, 0] <= 1.15) & (uv_c[:, 1] >= -0.15) & (uv_c[:, 1] <= 1.15)))
        )
        idx_keep = np.where(keep)[0][:Nq]
        n_fill = len(idx_keep)
        if n_fill > 0:
            out["u"][:n_fill] = uv_s[idx_keep, 0]
            out["v"][:n_fill] = uv_s[idx_keep, 1]
            out["idx_src"][:n_fill] = sf_all[idx_keep]
            out["idx_tgt"][:n_fill] = sf_all[idx_keep]
            out["idx_cam"][:n_fill] = cf_all[idx_keep]
            out["xyz_gt"][:n_fill] = p_c[idx_keep]
            out["uv_tgt_gt"][:n_fill] = uv_s[idx_keep]
            out["valid"][:n_fill] = 1.0
        return out

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = (
            np.random.default_rng(self.seed * 1_000_003 + index + int.from_bytes(os.urandom(4), "little"))
            if self.split == "train"
            else np.random.default_rng(self.seed * 10_007 + index)
        )
        ds = str(rng.choice(self.ds_names, p=self.ds_probs))
        uid, _ = self.ds_units[ds][int(rng.integers(0, len(self.ds_units[ds])))]
        npz_p = self.data_root / ds / "units" / f"{uid}.npz"
        f_dir = self.data_root / ds / "frames" / uid
        T = self.clip_frames

        with np.load(npz_p, allow_pickle=False) as z:
            n_f = int(z["n"])
            if "cam_T" in z and "cam_valid" in z:
                cam_T_full, cam_valid_full = np.asarray(z["cam_T"], dtype=np.float32), np.asarray(z["cam_valid"], dtype=bool)
            else:
                cam_T_full = np.broadcast_to(np.eye(4, dtype=np.float32), (n_f, 4, 4)).copy()
                cam_valid_full = np.zeros((n_f,), dtype=bool)
            f_idx = self._sample_two_tier_indices(n_f, cam_T_full, cam_valid_full, rng)

            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0
            has_cam_params_gt = bool(z["has_cam_params_gt"]) if "has_cam_params_gt" in z else True
            cam_T, cam_valid = np.asarray(cam_T_full[f_idx], dtype=np.float32), np.asarray(cam_valid_full[f_idx], dtype=bool)
            hand_valid = np.asarray(z["hand_valid"][f_idx], dtype=bool)
            J_cam = np.asarray(z["J_cam"][f_idx], dtype=np.float32)
            betas = np.asarray(z["betas"], dtype=np.float32)
            exist_known = np.asarray(z["exist_known"][f_idx], dtype=bool) if "exist_known" in z else np.ones_like(hand_valid)
            exists = np.asarray(z["exists"][f_idx], dtype=np.float32) if "exists" in z else hand_valid.astype(np.float32)

            has_direct_2d = ("uv_2d_gt" in z) and ("hand_2d_valid" in z)
            if has_direct_2d:
                uv_2d_gt = np.asarray(z["uv_2d_gt"][f_idx], dtype=np.float32)
                hand_2d_valid = np.asarray(z["hand_2d_valid"][f_idx], dtype=bool)
                has_direct_2d = bool(hand_2d_valid.any())
            else:
                uv_2d_gt = np.zeros((T, 2, 21, 2), dtype=np.float32)
                hand_2d_valid = np.broadcast_to(hand_valid[:, :, None], (T, 2, 21)).copy()

            d_pts = np.asarray(z["depth_pts"][f_idx], dtype=np.float32) if "depth_pts" in z else None
            d_val = np.asarray(z["depth_pts_valid"][f_idx], dtype=bool) if "depth_pts_valid" in z else None

            if "rgb_jpeg_bytes" in z and "rgb_jpeg_offsets" in z:
                blob, offs = z["rgb_jpeg_bytes"], z["rgb_jpeg_offsets"]
                frames = np.stack([load_rgb_from_packed(blob, offs, int(fi), self.image_hw) for fi in f_idx], axis=0)
            else:
                frames = np.stack([load_rgb_image(f_dir / f"{int(fi):05d}.jpg", self.image_hw) for fi in f_idx], axis=0)

        if ds in MASK_ALL_HANDS_DATASETS:
            hand_valid[:] = False
            hand_2d_valid[:] = False
            has_direct_2d = False
            exist_known[:] = False
            exists[:] = 0.0
            J_cam[:] = 0.0
            uv_2d_gt[:] = 0.0
            betas[:] = 0.0

        bad_cam = ~np.all(np.isfinite(cam_T.reshape(T, -1)), axis=-1) | (np.abs(np.linalg.det(cam_T[:, :3, :3]) - 1.0) > 0.05)
        if bad_cam.any():
            cam_T[bad_cam] = np.eye(4, dtype=np.float32)
            cam_valid[bad_cam] = False

        bad_hand = ~np.all(np.isfinite(J_cam.reshape(T, 2, -1)), axis=-1)
        if bad_hand.any():
            J_cam[bad_hand] = 0.0
            hand_valid[bad_hand] = False

        video_t = torch.from_numpy(frames)
        if self.color_aug:
            video_t = apply_clip_color_aug(video_t, rng)
        cam_params = np.array([K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2], 1.0, 0.0], dtype=np.float32)

        if self.eval_fisheye:
            video_t, cam_params = warp_pinhole_to_universal_lens(
                video_t, K256, cx_tgt=float(K256[0, 2]) + 8.0, cy_tgt=float(K256[1, 2]) - 6.0, fx_scale=1.18, alpha_tgt=0.0
            )
        elif self.optical_aug and rng.random() < 0.30:
            video_t, cam_params = warp_pinhole_to_universal_lens(
                video_t,
                K256,
                cx_tgt=float(np.clip(K256[0, 2] + rng.uniform(-14.0, 14.0), 85.0, 170.0)),
                cy_tgt=float(np.clip(K256[1, 2] + rng.uniform(-14.0, 14.0), 85.0, 170.0)),
                fx_scale=float(rng.uniform(1.05, 1.32)),
                alpha_tgt=float(rng.uniform(0.0, 0.95)),
            )
            if has_direct_2d:
                uv_2d_gt = warp_uv_pinhole_to_universal(uv_2d_gt, K256, cam_params, self.image_hw)
                hand_2d_valid &= (uv_2d_gt[..., 0] >= -0.02) & (uv_2d_gt[..., 0] <= 1.02) & (uv_2d_gt[..., 1] >= -0.02) & (uv_2d_gt[..., 1] <= 1.02)

        K_eff = K256.copy()
        K_eff[0, 0], K_eff[1, 1], K_eff[0, 2], K_eff[1, 2] = cam_params[0], cam_params[1], cam_params[2], cam_params[3]
        scene_q = self._build_causal_scene_queries(cam_params, cam_T, cam_valid, d_pts, d_val, rng)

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
