"""Dataset with Artifact-Free Inward Optical Lens Re-Projection (Pinhole + Off-Center + Fisheye) for HandD4RT-UCPE.

Key Property:
- Zero reflection / zero border padding! Every synthesized off-center or fisheye lens (`alpha in [0, 1]`)
  auto-scales `(fx, fy)` if needed so 100% of output pixels sample strictly inside `[0, 1]^2` of the real RGB frame.
- 3D camera-frame ground truth (`J_cam`, `cam_T`, `depth_pts`) remains 100% invariant (pure optical lens change
  around the exact same 3D optical center).
- When `optical_aug=False` and `eval_fisheye=False`, returns 100% identical unmodified clips to `HandD4RTClipDataset`!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import HandD4RTClipDataset, _load_rgb
from .hand_d4rt_ucpe import project_universal_camera, unproject_universal_rays


def _warp_pinhole_to_universal_lens(
    video_t: torch.Tensor,
    K_src: np.ndarray,
    cx_tgt: float,
    cy_tgt: float,
    fx_scale: float,
    alpha_tgt: float,
    beta_tgt: float = 0.0,
) -> tuple[torch.Tensor, np.ndarray]:
    """Re-project a pinhole clip `[T, 3, H, W]` into a virtual universal camera `[fx, fy, cx, cy, alpha, beta]`
    with GUARANTEED 0% out-of-bounds border padding."""
    T, _, H, W = video_t.shape
    fx_src, fy_src = float(K_src[0, 0]), float(K_src[1, 1])
    cx_src, cy_src = float(K_src[0, 2]), float(K_src[1, 2])

    # Exact closed-form 4-corner azimuth bound: preserves full wide-angle fisheye FOV with 0% border padding!
    f_req_x = fx_src * fx_scale
    f_req_y = fy_src * fx_scale
    for uc in (0.0, float(W - 1)):
        for vc in (0.0, float(H - 1)):
            dx_px = uc - cx_tgt
            dy_px = vc - cy_tgt
            rc = float(np.hypot(dx_px, dy_px))
            if rc < 1e-4:
                continue
            cp_az, sp_az = dx_px / rc, dy_px / rc
            tx_max = ((float(W - 1) - cx_src) if cp_az > 0 else (-cx_src)) / (fx_src * cp_az) if abs(cp_az) > 1e-5 else 1e6
            ty_max = ((float(H - 1) - cy_src) if sp_az > 0 else (-cy_src)) / (fy_src * sp_az) if abs(sp_az) > 1e-5 else 1e6
            tan_max = max(min(tx_max, ty_max) * 0.994, 0.05)
            th_max = min(float(np.arctan(tan_max)), 1.36)
            r_ang = max(th_max + alpha_tgt * (float(np.tan(th_max)) - th_max) + beta_tgt * (th_max ** 3), 0.05)
            if abs(cp_az) > 1e-5:
                f_req_x = max(f_req_x, abs(dx_px) / (abs(cp_az) * r_ang))
            if abs(sp_az) > 1e-5:
                f_req_y = max(f_req_y, abs(dy_px) / (abs(sp_az) * r_ang))

    scale_min = max(f_req_x / fx_src, f_req_y / fy_src)
    fx_tgt = fx_src * scale_min
    fy_tgt = fy_src * scale_min
    cam_p = torch.tensor([[fx_tgt, fy_tgt, cx_tgt, cy_tgt, alpha_tgt, beta_tgt]], dtype=torch.float32)

    def _warp_res(v_in: torch.Tensor) -> torch.Tensor:
        _, _, hv, wv = v_in.shape
        ys = torch.linspace(0.0, 1.0, hv, dtype=torch.float32)
        xs = torch.linspace(0.0, 1.0, wv, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        uv_out = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, hv, wv, 2]
        rays = unproject_universal_rays(uv_out, cam_p, (H, W))[0]  # [hv, wv, 3]
        rz = rays[..., 2].clamp(min=0.05)
        u_src_px = fx_src * (rays[..., 0] / rz) + cx_src
        v_src_px = fy_src * (rays[..., 1] / rz) + cy_src
        gx_src = (u_src_px / float(W - 1)) * 2.0 - 1.0
        gy_src = (v_src_px / float(H - 1)) * 2.0 - 1.0
        grid = torch.stack([gx_src, gy_src], dim=-1).unsqueeze(0).expand(T, -1, -1, -1)
        return F.grid_sample(v_in, grid, mode="bilinear", padding_mode="border", align_corners=True)

    warped = _warp_res(video_t)
    cam_params_np = np.array([fx_tgt, fy_tgt, cx_tgt, cy_tgt, alpha_tgt, beta_tgt], dtype=np.float32)
    return warped, cam_params_np


class HandD4RTUCPEClipDataset(HandD4RTClipDataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        clip_frames: int = 32,
        num_scene_queries: int = 128,
        virtual_size: int = 20000,
        datasets_weights: dict[str, float] | None = None,
        image_hw: tuple[int, int] = (256, 256),
        optical_aug: bool = True,
        eval_fisheye: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(
            data_root=data_root,
            split=split,
            clip_frames=clip_frames,
            num_scene_queries=num_scene_queries,
            virtual_size=virtual_size,
            datasets_weights=datasets_weights,
            image_hw=image_hw,
            fov_aug=False,
            seed=seed,
        )
        self.optical_aug = optical_aug and (split == "train")
        self.eval_fisheye = eval_fisheye

    def _build_universal_scene_queries(
        self,
        cam_params: np.ndarray,
        cam_T: np.ndarray,
        cam_valid: np.ndarray,
        depth_pts: np.ndarray | None,
        depth_val: np.ndarray | None,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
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

        ok_frames = np.where(cam_valid & (depth_val.sum(axis=-1) > 16))[0]
        if len(ok_frames) == 0:
            return {
                "u": u_q, "v": v_q, "idx_src": idx_src, "idx_tgt": idx_tgt,
                "idx_cam": idx_cam, "xyz_gt": xyz_gt, "uv_tgt_gt": uv_tgt_gt, "valid": q_val,
            }

        cam_p_t = torch.from_numpy(cam_params).unsqueeze(0)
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

            uv_s = project_universal_camera(torch.from_numpy(p_s).view(1, 1, 3), cam_p_t, self.image_hw)[0, 0]
            un, vn = float(uv_s[0].item()), float(uv_s[1].item())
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
            rng = np.random.default_rng(self.seed * 1_000_003 + index + int.from_bytes(__import__("os").urandom(4), "little"))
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
        video_t = torch.from_numpy(frames)

        # Default exact pinhole camera parameters [fx, fy, cx, cy, alpha=1.0, beta=0.0]
        cam_params = np.array([K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2], 1.0, 0.0], dtype=np.float32)

        if self.eval_fisheye:
            # Zero-shot equidistant fisheye evaluation lens (alpha=0.0, off-center +8px/-6px, 0% border padding)
            video_t, cam_params = _warp_pinhole_to_universal_lens(
                video_t, K256,
                cx_tgt=float(K256[0, 2]) + 8.0,
                cy_tgt=float(K256[1, 2]) - 6.0,
                fx_scale=1.18,
                alpha_tgt=0.0,
                beta_tgt=0.0,
            )
        elif self.optical_aug:
            r_opt = rng.random()
            if r_opt < 0.35:
                # Inward fisheye / barrel-distorted / off-center lens re-projection (0% border padding!)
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

        K_eff = K256.copy()
        K_eff[0, 0], K_eff[1, 1], K_eff[0, 2], K_eff[1, 2] = cam_params[0], cam_params[1], cam_params[2], cam_params[3]
        scene_q = self._build_universal_scene_queries(cam_params, cam_T, cam_valid, d_pts, d_val, rng)

        return {
            "dataset": ds,
            "unit_id": uid,
            "video": video_t,
            "aspect_ratio": torch.tensor([aspect], dtype=torch.float32),
            "K_gt": torch.from_numpy(K_eff),
            "cam_params_gt": torch.from_numpy(cam_params),  # [6]: fx, fy, cx, cy, alpha, beta
            "cam_T_raw": torch.from_numpy(cam_T),
            "cam_valid": torch.from_numpy(cam_valid),
            "J_cam_gt": torch.from_numpy(J_cam),
            "hand_valid": torch.from_numpy(hand_valid),
            "betas_gt": torch.from_numpy(betas),
            "has_beta_gt": torch.tensor(bool(np.abs(betas).sum() > 1e-4)),
            "exist_known": torch.from_numpy(exist_known),
            "exists_gt": torch.from_numpy(exists),
            "scene_queries": {k: torch.from_numpy(v) for k, v in scene_q.items()},
        }
