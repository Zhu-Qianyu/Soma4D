"""4-Chunk Gap-Jump Episode Dataset & Long-Sequence Streaming Evaluator Loader for `fe2_data`.

Directly reads preprocessed `/global/scratch/users/ghr/zqy/fe2_data/<ds>` units:
- Mixes three temporal regimes inside a compact 32-frame (4 x 8-frame chunk) budget:
  1. Contiguous (40%): consecutive 32 frames -> learns high-freq hand motion & zero chunk-boundary jump.
  2. Multi-Stride (30%): stride in {2, 3} -> covers 64-96 frames medium-horizon head shake.
  3. Leave-and-Revisit Gap-Jump (30%): chunks 0..1 at t0, jump 80..900 frames, chunks 2..3 at t_revisit,
     preserving true `frame_timestamps` -> trains cross-minute SE(3) relocalization in 32-frame memory!
- Automatically builds cross-time 4D metric point queries from static scene `depth_pts` (when available)
  and visible 3D hand joints so D4RT point/depth decoder stays locked to physical meters.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def _load_rgb_frame(path: Path, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))  # [3, H, W]


class GapJumpEpisodeDataset(Dataset):
    """Fast-iteration multi-dataset 4-Chunk Episode sampler over `fe2_data`."""

    def __init__(
        self,
        data_root: str | Path,
        datasets_weights: dict[str, float] | None = None,
        split: str = "train",
        chunk_frames: int = 8,
        num_chunks: int = 4,
        num_point_queries: int = 128,
        virtual_epoch_size: int = 4000,
        image_hw: tuple[int, int] = (256, 256),
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.chunk_frames = chunk_frames
        self.num_chunks = num_chunks
        self.episode_frames = chunk_frames * num_chunks
        self.num_point_queries = num_point_queries
        self.virtual_epoch_size = virtual_epoch_size
        self.image_hw = image_hw
        self.seed = seed

        if datasets_weights is None:
            # High-SNR egocentric metric core + dense 3D point supervision for fast architecture verification
            datasets_weights = {
                "hot3d": 0.32,
                "h2o": 0.24,
                "arctic": 0.22,
                "hoi4d": 0.12,
                "pointodyssey": 0.10,
            }

        self.ds_units: dict[str, list[tuple[str, int]]] = {}
        valid_weights: dict[str, float] = {}
        for ds, w in datasets_weights.items():
            idx_p = self.data_root / ds / "index.json"
            if not idx_p.exists():
                continue
            meta = json.loads(idx_p.read_text())
            units_dict = meta.get("units", meta)
            u_list: list[tuple[str, int]] = []
            for uid, uinfo in units_dict.items():
                if not isinstance(uinfo, dict):
                    continue
                if uinfo.get("split") != split:
                    continue
                n_f = int(uinfo.get("n", 0))
                if n_f >= self.episode_frames:
                    npz_p = self.data_root / ds / "units" / f"{uid}.npz"
                    f_dir = self.data_root / ds / "frames" / uid
                    if npz_p.exists() and f_dir.exists():
                        u_list.append((uid, n_f))
            if u_list:
                self.ds_units[ds] = u_list
                valid_weights[ds] = float(w)

        if not self.ds_units:
            raise RuntimeError(f"No valid `{split}` units found under {self.data_root}")

        self.ds_names = list(valid_weights.keys())
        w_arr = np.array([valid_weights[k] for k in self.ds_names], dtype=np.float64)
        self.ds_probs = w_arr / w_arr.sum()

    def __len__(self) -> int:
        return self.virtual_epoch_size

    def _sample_frame_indices(self, n_total: int, rng: np.random.Generator) -> np.ndarray:
        Cf = self.chunk_frames
        Nc = self.num_chunks
        T = self.episode_frames

        mode_r = rng.random()
        # Mode 1: Leave-and-Revisit Gap-Jump (30%) when sequence has >= 120 frames
        if mode_r < 0.30 and n_total >= T + 80:
            half_f = (Nc // 2) * Cf  # 16 frames
            max_gap = min(900, n_total - T)
            gap = int(rng.integers(64, max_gap + 1))
            s0 = int(rng.integers(0, n_total - T - gap + 1))
            idx_a = np.arange(s0, s0 + half_f)
            idx_b = np.arange(s0 + half_f + gap, s0 + T + gap)
            return np.concatenate([idx_a, idx_b], axis=0)

        # Mode 2: Multi-stride medium horizon (30%)
        if mode_r < 0.60 and n_total >= T * 2:
            stride = 3 if (n_total >= T * 3 and rng.random() < 0.4) else 2
            span = (T - 1) * stride + 1
            s0 = int(rng.integers(0, n_total - span + 1))
            return s0 + np.arange(T) * stride

        # Mode 3: Contiguous 32 frames (40%)
        s0 = int(rng.integers(0, max(1, n_total - T + 1)))
        return np.arange(s0, s0 + T)

    def _build_point_queries(
        self,
        K_px: np.ndarray,
        T_wc: np.ndarray,
        cam_valid: np.ndarray,
        hand_valid: np.ndarray,
        J_cam: np.ndarray,
        depth_pts: np.ndarray | None,
        depth_pts_valid: np.ndarray | None,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        """Construct Nq metric 4D point queries (both cross-time static ReLoc-3D & dynamic hand points)."""
        T = T_wc.shape[0]
        Nq = self.num_point_queries
        H, W = self.image_hw

        u_out = np.full((Nq,), 0.5, dtype=np.float32)
        v_out = np.full((Nq,), 0.5, dtype=np.float32)
        idx_src = np.zeros((Nq,), dtype=np.int64)
        idx_tgt = np.zeros((Nq,), dtype=np.int64)
        idx_cam = np.zeros((Nq,), dtype=np.int64)
        xyz_gt = np.zeros((Nq, 3), dtype=np.float32)
        q_valid = np.zeros((Nq,), dtype=np.float32)
        is_dyn_gt = np.zeros((Nq,), dtype=np.float32)

        fx, fy = max(float(K_px[0, 0]), 20.0), max(float(K_px[1, 1]), 20.0)
        cx, cy = float(K_px[0, 2]), float(K_px[1, 2])

        filled = 0
        # A. Static scene 3D points lifted across frames (including across Gap-Jump!) -> direct ReLoc-3D supervision!
        if depth_pts is not None and depth_pts_valid is not None:
            valid_cam_frames = np.where(cam_valid & (depth_pts_valid.sum(axis=-1) > 16))[0]
            if len(valid_cam_frames) >= 2:
                n_static_target = int(Nq * 0.7)
                src_choices = rng.choice(valid_cam_frames, size=n_static_target, replace=True)
                tgt_choices = rng.choice(valid_cam_frames, size=n_static_target, replace=True)
                # Ensure 40% are self-queries (depth) and 60% are cross-time relocalization queries
                self_mask = rng.random(n_static_target) < 0.4
                tgt_choices = np.where(self_mask, src_choices, tgt_choices)

                for s_f, t_f in zip(src_choices, tgt_choices):
                    pts_ok = np.where(depth_pts_valid[s_f])[0]
                    if len(pts_ok) == 0:
                        continue
                    p_id = int(rng.choice(pts_ok))
                    p_src = depth_pts[s_f, p_id]  # [3] in source camera frame (meters)
                    if p_src[2] < 0.10 or p_src[2] > 40.0 or not np.all(np.isfinite(p_src)):
                        continue
                    u_n = (fx * (p_src[0] / p_src[2]) + cx) / float(W - 1)
                    v_n = (fy * (p_src[1] / p_src[2]) + cy) / float(H - 1)
                    if not (0.0 <= u_n <= 1.0 and 0.0 <= v_n <= 1.0):
                        continue

                    # Static point world coord = T_wc[s_f] @ p_src -> transform into target cam T_wc[t_f]^{-1}
                    p_world = T_wc[s_f, :3, :3] @ p_src + T_wc[s_f, :3, 3]
                    R_wt = T_wc[t_f, :3, :3]
                    t_wt = T_wc[t_f, :3, 3]
                    p_tgt_cam = R_wt.T @ (p_world - t_wt)
                    if p_tgt_cam[2] < 0.05 or not np.all(np.isfinite(p_tgt_cam)):
                        continue

                    u_out[filled] = u_n
                    v_out[filled] = v_n
                    idx_src[filled] = s_f
                    idx_tgt[filled] = t_f
                    idx_cam[filled] = t_f
                    xyz_gt[filled] = p_tgt_cam
                    q_valid[filled] = 1.0
                    is_dyn_gt[filled] = 0.0
                    filled += 1
                    if filled >= n_static_target:
                        break

        # B. Dynamic 3D hand joint queries across frames -> anchors metric scale on ALL hand datasets!
        valid_h_pairs = np.argwhere(hand_valid)  # [M, 2] of (frame, side)
        if len(valid_h_pairs) > 0 and filled < Nq:
            n_rem = Nq - filled
            picks_s = rng.integers(0, len(valid_h_pairs), size=n_rem * 2)
            for p_idx in picks_s:
                if filled >= Nq:
                    break
                s_f, side = int(valid_h_pairs[p_idx, 0]), int(valid_h_pairs[p_idx, 1])
                j_id = int(rng.integers(0, 21))
                p_src = J_cam[s_f, side, j_id]
                if p_src[2] < 0.10 or not np.all(np.isfinite(p_src)):
                    continue
                u_n = (fx * (p_src[0] / p_src[2]) + cx) / float(W - 1)
                v_n = (fy * (p_src[1] / p_src[2]) + cy) / float(H - 1)
                if not (0.0 <= u_n <= 1.0 and 0.0 <= v_n <= 1.0):
                    continue

                # Pick a target frame where the same hand side is also valid (50% same frame, 50% cross-frame)
                same_side_frames = np.where(hand_valid[:, side])[0]
                t_f = s_f if (rng.random() < 0.5 or len(same_side_frames) == 0) else int(rng.choice(same_side_frames))
                p_tgt = J_cam[t_f, side, j_id]
                if p_tgt[2] < 0.08 or not np.all(np.isfinite(p_tgt)):
                    continue

                u_out[filled] = u_n
                v_out[filled] = v_n
                idx_src[filled] = s_f
                idx_tgt[filled] = t_f
                idx_cam[filled] = t_f
                xyz_gt[filled] = p_tgt
                q_valid[filled] = 1.0
                is_dyn_gt[filled] = 1.0
                filled += 1

        return {
            "u": u_out,
            "v": v_out,
            "idx_src": idx_src,
            "idx_tgt": idx_tgt,
            "idx_cam": idx_cam,
            "xyz_cam_gt": xyz_gt,
            "valid": q_valid,
            "is_dyn_gt": is_dyn_gt,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed * 1_000_003 + index + int.from_bytes(os.urandom(4), "little"))
        ds = str(rng.choice(self.ds_names, p=self.ds_probs))
        u_list = self.ds_units[ds]
        uid, n_tot = u_list[int(rng.integers(0, len(u_list)))]

        npz_p = self.data_root / ds / "units" / f"{uid}.npz"
        f_dir = self.data_root / ds / "frames" / uid

        with np.load(npz_p, allow_pickle=False) as z:
            f_idx = self._sample_frame_indices(int(z["n"]), rng)
            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0

            cam_T = np.asarray(z["cam_T"][f_idx], dtype=np.float32)          # [T, 4, 4] T_{w<-c}
            cam_valid = np.asarray(z["cam_valid"][f_idx], dtype=bool)         # [T]
            hand_valid = np.asarray(z["hand_valid"][f_idx], dtype=bool)       # [T, 2]
            J_cam = np.asarray(z["J_cam"][f_idx], dtype=np.float32)           # [T, 2, 21, 3]
            betas = np.asarray(z["betas"], dtype=np.float32)                  # [2, 10]
            exist_known = np.asarray(z["exist_known"][f_idx], dtype=bool) if "exist_known" in z else np.ones_like(hand_valid)
            exists = np.asarray(z["exists"][f_idx], dtype=np.float32) if "exists" in z else hand_valid.astype(np.float32)

            d_pts = np.asarray(z["depth_pts"][f_idx], dtype=np.float32) if "depth_pts" in z else None
            d_val = np.asarray(z["depth_pts_valid"][f_idx], dtype=bool) if "depth_pts_valid" in z else None

        # Normalize Ground-Truth World Frame strictly to Frame 0 Camera: T_{w0 <- c_t} = T_0^{-1} @ T_t
        if cam_valid[0] and np.all(np.isfinite(cam_T[0])) and abs(np.linalg.det(cam_T[0, :3, :3]) - 1.0) < 0.05:
            T0_inv = np.linalg.inv(cam_T[0]).astype(np.float32)
            T_wc_rel = np.matmul(T0_inv[None], cam_T)
        else:
            T_wc_rel = np.repeat(np.eye(4, dtype=np.float32)[None], len(f_idx), axis=0)
            cam_valid[:] = False

        # Replace any occasional NaN pose entries safely with identity while marking cam_valid=False
        bad_cam = ~np.all(np.isfinite(T_wc_rel.reshape(len(f_idx), -1)), axis=-1)
        if bad_cam.any():
            T_wc_rel[bad_cam] = np.eye(4, dtype=np.float32)
            cam_valid[bad_cam] = False

        bad_hand = ~np.all(np.isfinite(J_cam.reshape(len(f_idx), 2, -1)), axis=-1)
        if bad_hand.any():
            J_cam[bad_hand] = 0.0
            hand_valid[bad_hand] = False

        # Load 32 RGB frames [T, 3, 256, 256]
        frames = np.stack([_load_rgb_frame(f_dir / f"{int(fi):05d}.jpg", self.image_hw) for fi in f_idx], axis=0)

        queries = self._build_point_queries(
            K_px=K256,
            T_wc=T_wc_rel,
            cam_valid=cam_valid,
            hand_valid=hand_valid,
            J_cam=J_cam,
            depth_pts=d_pts,
            depth_pts_valid=d_val,
            rng=rng,
        )

        # Pack sparse depth points (padded to 256 points/frame) for direct fullres_depth metric supervision
        n_dp = 256
        dp_uv = np.zeros((len(f_idx), n_dp, 2), dtype=np.float32)
        dp_z = np.zeros((len(f_idx), n_dp), dtype=np.float32)
        dp_m = np.zeros((len(f_idx), n_dp), dtype=np.float32)
        if d_pts is not None and d_val is not None:
            H, W = self.image_hw
            fx, fy, cx, cy = float(K256[0, 0]), float(K256[1, 1]), float(K256[0, 2]), float(K256[1, 2])
            for t_i in range(len(f_idx)):
                ok = np.where(d_val[t_i] & (d_pts[t_i, :, 2] > 0.10) & (d_pts[t_i, :, 2] < 40.0))[0]
                if len(ok) > 0:
                    sel = ok[:n_dp] if len(ok) <= n_dp else rng.choice(ok, size=n_dp, replace=False)
                    pts_t = d_pts[t_i, sel]
                    un = (fx * (pts_t[:, 0] / pts_t[:, 2]) + cx) / float(W - 1)
                    vn = (fy * (pts_t[:, 1] / pts_t[:, 2]) + cy) / float(H - 1)
                    inb = (un >= 0.0) & (un <= 1.0) & (vn >= 0.0) & (vn <= 1.0)
                    pts_t, un, vn = pts_t[inb], un[inb], vn[inb]
                    k_n = len(pts_t)
                    if k_n > 0:
                        dp_uv[t_i, :k_n, 0] = un
                        dp_uv[t_i, :k_n, 1] = vn
                        dp_z[t_i, :k_n] = pts_t[:, 2]
                        dp_m[t_i, :k_n] = 1.0

        return {
            "dataset": ds,
            "unit_id": uid,
            "video": torch.from_numpy(frames),                                # [T, 3, 256, 256]
            "frame_timestamps": torch.from_numpy(f_idx.astype(np.float32)),   # [T] physical frame ids!
            "aspect_ratio": torch.tensor([aspect], dtype=torch.float32),      # [1]
            "K_gt": torch.from_numpy(K256),                                   # [3, 3]
            "T_wc_gt": torch.from_numpy(T_wc_rel),                            # [T, 4, 4]
            "cam_valid": torch.from_numpy(cam_valid),                         # [T]
            "J_cam_gt": torch.from_numpy(J_cam),                              # [T, 2, 21, 3]
            "hand_valid": torch.from_numpy(hand_valid),                       # [T, 2]
            "betas_gt": torch.from_numpy(betas),                              # [2, 10]
            "has_beta_gt": torch.tensor(bool(np.abs(betas).sum() > 1e-4)),
            "exist_known": torch.from_numpy(exist_known),                     # [T, 2]
            "exists_gt": torch.from_numpy(exists),                            # [T, 2]
            "dp_uv": torch.from_numpy(dp_uv),                                 # [T, 256, 2]
            "dp_z": torch.from_numpy(dp_z),                                   # [T, 256]
            "dp_mask": torch.from_numpy(dp_m),                                # [T, 256]
            "point_queries": {k: torch.from_numpy(v) for k, v in queries.items()},
        }


def load_long_eval_sequence(
    data_root: str | Path,
    dataset: str,
    unit_id: str,
    max_frames: int = 600,
    image_hw: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """Load a continuous long sequence (e.g. 300-900 frames) for true zero-sliding-window streaming eval."""
    root = Path(data_root)
    npz_p = root / dataset / "units" / f"{unit_id}.npz"
    f_dir = root / dataset / "frames" / unit_id

    with np.load(npz_p, allow_pickle=False) as z:
        n_tot = min(int(z["n"]), max_frames)
        K256 = np.asarray(z["K256"], dtype=np.float32)
        aspect = float(z["aspect"]) if "aspect" in z else 1.0
        cam_T = np.asarray(z["cam_T"][:n_tot], dtype=np.float32)
        cam_valid = np.asarray(z["cam_valid"][:n_tot], dtype=bool)
        hand_valid = np.asarray(z["hand_valid"][:n_tot], dtype=bool)
        J_cam = np.asarray(z["J_cam"][:n_tot], dtype=np.float32)

    valid_idx = np.where(cam_valid)[0]
    f0 = int(valid_idx[0]) if len(valid_idx) > 0 else 0
    T0_inv = np.linalg.inv(cam_T[f0]).astype(np.float32)
    T_wc_rel = np.matmul(T0_inv[None], cam_T)

    frames = np.stack([_load_rgb_frame(f_dir / f"{fi:05d}.jpg", image_hw) for fi in range(n_tot)], axis=0)
    return {
        "unit_id": unit_id,
        "video": torch.from_numpy(frames).unsqueeze(0),             # [1, T, 3, H, W]
        "aspect_ratio": torch.tensor([[aspect]], dtype=torch.float32),
        "K_gt": torch.from_numpy(K256),
        "T_wc_gt": torch.from_numpy(T_wc_rel),                      # [T, 4, 4]
        "cam_valid": torch.from_numpy(cam_valid),                   # [T]
        "J_cam_gt": torch.from_numpy(J_cam),                        # [T, 2, 21, 3]
        "hand_valid": torch.from_numpy(hand_valid),                 # [T, 2]
    }
