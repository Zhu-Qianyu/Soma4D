"""Minimal 32-Frame Clip Dataset for HandD4RT over `fe2_data` (Pure Version 1 Data Pipeline).

Samples 32-frame clips (stride 1 or 2) across egocentric hand-camera datasets
(`hot3d`, `h2o`, `arctic`, `hoi4d`, `taco`, `oakink`) + scene point dataset (`pointodyssey`)
with zero artificial zoom/padding distortions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def _load_rgb(path: Path, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


class HandD4RTClipDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        clip_frames: int = 32,
        num_scene_queries: int = 128,
        virtual_size: int = 20000,
        datasets_weights: dict[str, float] | None = None,
        image_hw: tuple[int, int] = (256, 256),
        fov_aug: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.clip_frames = clip_frames
        self.num_scene_queries = num_scene_queries
        self.virtual_size = virtual_size
        self.image_hw = image_hw
        self.seed = seed

        if datasets_weights is None:
            if split == "train":
                datasets_weights = {
                    "hot3d": 0.26,
                    "hoi4d": 0.20,
                    "h2o": 0.16,
                    "arctic": 0.14,
                    "taco": 0.10,
                    "oakink": 0.06,
                    "pointodyssey": 0.08,
                }
            else:
                datasets_weights = {"h2o": 0.34, "hot3d": 0.33, "arctic": 0.33}

        self.ds_units: dict[str, list[tuple[str, int]]] = {}
        valid_w: dict[str, float] = {}
        for ds, w in datasets_weights.items():
            idx_p = self.data_root / ds / "index.json"
            if not idx_p.exists():
                continue
            raw_meta = json.loads(idx_p.read_text())
            units_dict = raw_meta.get("units", raw_meta)
            target_sp = split
            if split != "train" and not any(
                isinstance(v, dict) and v.get("split") == split for v in units_dict.values()
            ):
                target_sp = "val"

            units_dir = self.data_root / ds / "units"
            frames_dir = self.data_root / ds / "frames"
            if not units_dir.exists():
                continue
            existing_npz = set(os.listdir(units_dir))
            existing_frm = set(os.listdir(frames_dir)) if frames_dir.exists() else set()
            allow_packed = not frames_dir.exists()

            u_list: list[tuple[str, int]] = []
            for uid, uinfo in sorted(units_dict.items()):
                if not isinstance(uinfo, dict) or uinfo.get("split") != target_sp:
                    continue
                nf = int(uinfo.get("n", 0))
                has_rgb = (uid in existing_frm) or allow_packed or bool(uinfo.get("packed_rgb", False))
                if nf >= clip_frames and f"{uid}.npz" in existing_npz and has_rgb:
                    u_list.append((uid, nf))
            if u_list:
                self.ds_units[ds] = u_list
                valid_w[ds] = float(w)

        if not self.ds_units:
            raise RuntimeError(f"No valid `{split}` units found in {self.data_root}")

        self.ds_names = list(valid_w.keys())
        probs = np.array([valid_w[k] for k in self.ds_names], dtype=np.float64)
        self.ds_probs = probs / probs.sum()

    def __len__(self) -> int:
        return self.virtual_size

    def _build_scene_queries(
        self,
        K256: np.ndarray,
        cam_T: np.ndarray,
        cam_valid: np.ndarray,
        depth_pts: np.ndarray | None,
        depth_val: np.ndarray | None,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        Nq = self.num_scene_queries
        H, W = self.image_hw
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

        ok_frames = np.where(cam_valid & (depth_val.sum(axis=-1) > 16))[0]
        if len(ok_frames) == 0:
            return {
                "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
                "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
            }

        fx, fy = max(float(K256[0, 0]), 20.0), max(float(K256[1, 1]), 20.0)
        cx, cy = float(K256[0, 2]), float(K256[1, 2])
        filled = 0

        for _ in range(Nq * 2):
            if filled >= Nq:
                break
            sf = int(rng.choice(ok_frames))
            cf = sf if rng.random() < 0.4 else int(rng.choice(ok_frames))
            pts_ok = np.where(depth_val[sf])[0]
            if len(pts_ok) == 0:
                continue
            pid = int(rng.choice(pts_ok))
            p_s = depth_pts[sf, pid]
            if p_s[2] < 0.10 or p_s[2] > 35.0 or not np.all(np.isfinite(p_s)):
                continue
            un = (fx * (p_s[0] / p_s[2]) + cx) / float(W - 1)
            vn = (fy * (p_s[1] / p_s[2]) + cy) / float(H - 1)
            if not (0.0 <= un <= 1.0 and 0.0 <= vn <= 1.0):
                continue

            p_w = cam_T[sf, :3, :3] @ p_s + cam_T[sf, :3, 3]
            R_wc, t_wc = cam_T[cf, :3, :3], cam_T[cf, :3, 3]
            p_c = R_wc.T @ (p_w - t_wc)
            if p_c[2] < 0.08 or not np.all(np.isfinite(p_c)):
                continue

            u_q[filled] = un
            v_q[filled] = vn
            idx_src[filled] = sf
            idx_tgt[filled] = sf
            idx_cam[filled] = cf
            xyz_gt[filled] = p_c
            uv_tgt_gt[filled] = [un, vn]
            q_val[filled] = 1.0
            filled += 1

        return {
            "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
            "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
        }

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
        T = self.clip_frames

        with np.load(npz_p, allow_pickle=False) as z:
            n_f = int(z["n"])
            stride = 2 if (self.split == "train" and n_f >= T * 2 and rng.random() < 0.30) else 1
            span = (T - 1) * stride + 1
            s0 = int(rng.integers(0, max(1, n_f - span + 1)))
            f_idx = s0 + np.arange(T) * stride

            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0
            cam_T = np.asarray(z["cam_T"][f_idx], dtype=np.float32)
            cam_valid = np.asarray(z["cam_valid"][f_idx], dtype=bool)
            hand_valid = np.asarray(z["hand_valid"][f_idx], dtype=bool)
            J_cam = np.asarray(z["J_cam"][f_idx], dtype=np.float32)
            betas = np.asarray(z["betas"], dtype=np.float32)
            exist_known = np.asarray(z["exist_known"][f_idx], dtype=bool) if "exist_known" in z else np.ones_like(hand_valid)
            exists = np.asarray(z["exists"][f_idx], dtype=np.float32) if "exists" in z else hand_valid.astype(np.float32)

            d_pts = np.asarray(z["depth_pts"][f_idx], dtype=np.float32) if "depth_pts" in z else None
            d_val = np.asarray(z["depth_pts_valid"][f_idx], dtype=bool) if "depth_pts_valid" in z else None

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

        frames = np.stack([_load_rgb(f_dir / f"{int(fi):05d}.jpg", self.image_hw) for fi in f_idx], axis=0)
        scene_q = self._build_scene_queries(K256, cam_T, cam_valid, d_pts, d_val, rng)

        return {
            "dataset": ds,
            "unit_id": uid,
            "video": torch.from_numpy(frames),                           # [32, 3, 256, 256]
            "aspect_ratio": torch.tensor([aspect], dtype=torch.float32), # [1]
            "K_gt": torch.from_numpy(K256),                              # [3, 3]
            "cam_T_raw": torch.from_numpy(cam_T),                        # [32, 4, 4] T_{world <- cam_t}
            "cam_valid": torch.from_numpy(cam_valid),                    # [32]
            "J_cam_gt": torch.from_numpy(J_cam),                         # [32, 2, 21, 3] meters
            "hand_valid": torch.from_numpy(hand_valid),                  # [32, 2]
            "betas_gt": torch.from_numpy(betas),                         # [2, 10]
            "has_beta_gt": torch.tensor(bool(np.abs(betas).sum() > 1e-4)),
            "exist_known": torch.from_numpy(exist_known),                # [32, 2]
            "exists_gt": torch.from_numpy(exists),                       # [32, 2]
            "scene_queries": {k: torch.from_numpy(v) for k, v in scene_q.items()},
        }
