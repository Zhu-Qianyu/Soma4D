"""Pure-PyTorch differentiable MANO hand layer (zero chumpy dependency).

Loads standard `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` files using a lightweight
unpickler stub so legacy scipy/chumpy objects unpack cleanly into PyTorch buffers,
and outputs OpenPose-21 metric 3D joints in meters.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# Standard MANO mesh vertex indices for the 5 fingertips (Thumb, Index, Middle, Ring, Pinky)
MANO_FINGERTIP_VERTS: tuple[int, ...] = (744, 320, 443, 554, 672)

# Reorder MANO (16 joints + 5 tips = 21) -> OpenPose-21 kinematic tree:
# MANO 16 order: 0:wrist, 1-3:index, 4-6:middle, 7-9:pinky, 10-12:ring, 13-15:thumb
# OpenPose-21:   0:wrist, 1-4:thumb, 5-8:index, 9-12:middle, 13-16:ring, 17-20:pinky
MANO21_TO_OPENPOSE21: tuple[int, ...] = (
    0,
    13, 14, 15, 16,  # Thumb  (16 = tip_0 = vert 744)
    1,  2,  3,  17,  # Index  (17 = tip_1 = vert 320)
    4,  5,  6,  18,  # Middle (18 = tip_2 = vert 443)
    10, 11, 12, 19,  # Ring   (19 = tip_3 = vert 554)
    7,  8,  9,  20,  # Pinky  (20 = tip_4 = vert 672)
)


class _DummyChumpyObj:
    """Minimal stub to unpickle legacy chumpy arrays without importing chumpy."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _ChumpySafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("chumpy"):
            return _DummyChumpyObj
        if module.startswith("scipy.sparse"):
            import scipy.sparse as sp
            return getattr(sp, name)
        return super().find_class(module, name)


def _to_numpy(obj: Any) -> np.ndarray:
    if isinstance(obj, _DummyChumpyObj):
        d = obj.__dict__
        # Handle chumpy.reordering.Select(a, idxs, preferred_shape)
        if "a" in d and "idxs" in d:
            sub = _to_numpy(d["a"]).ravel()[np.asarray(d["idxs"], dtype=np.int64)]
            if "preferred_shape" in d and d["preferred_shape"] is not None:
                sub = sub.reshape(d["preferred_shape"])
            return np.asarray(sub, dtype=np.float32)
        for key in ("r", "x"):
            if key in d:
                return _to_numpy(d[key])
    if hasattr(obj, "r") and not isinstance(obj, np.ndarray):
        return _to_numpy(obj.r)
    if hasattr(obj, "x") and not isinstance(obj, np.ndarray):
        return _to_numpy(obj.x)
    if hasattr(obj, "toarray"):
        return np.asarray(obj.toarray(), dtype=np.float32)
    arr = np.asarray(obj)
    if arr.dtype == object and arr.ndim == 0:
        return _to_numpy(arr.item())
    return np.asarray(arr, dtype=np.float32)


class SingleSideMANO(nn.Module):
    """Differentiable LBS MANO layer for one hand side outputting OpenPose-21 joints in meters."""

    def __init__(self, pkl_path: str | Path | None = None, is_right: bool = True) -> None:
        super().__init__()
        self.is_right = is_right
        self.loaded_from_pkl = False

        if pkl_path is not None and os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                data = _ChumpySafeUnpickler(f, encoding="latin1").load()

            v_template = torch.from_numpy(_to_numpy(data["v_template"]))           # [778, 3]
            shapedirs = torch.from_numpy(_to_numpy(data["shapedirs"])[:, :, :10])  # [778, 3, 10]
            j_reg = torch.from_numpy(_to_numpy(data["J_regressor"]))               # [16, 778]
            posedirs = torch.from_numpy(_to_numpy(data["posedirs"]))               # [778, 3, 135]
            weights = torch.from_numpy(_to_numpy(data["weights"]))                 # [778, 16]
            kintree = np.asarray(data["kintree_table"], dtype=np.int64)
            parents = kintree[0].copy()
            parents[0] = -1

            self.register_buffer("v_template", v_template)
            self.register_buffer("shapedirs", shapedirs)
            self.register_buffer("J_regressor", j_reg)
            self.register_buffer("posedirs", posedirs.reshape(778 * 3, 135))
            self.register_buffer("lbs_weights", weights)
            self.parents: list[int] = parents.tolist()
            self.loaded_from_pkl = True
        else:
            # Canonical anatomical fallback skeleton (in meters) for offline unit tests without MANO pkl
            canon = self._build_canonical_skeleton(is_right=is_right)
            self.register_buffer("canon_j16", canon)
            self.parents = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

    @staticmethod
    def _build_canonical_skeleton(is_right: bool) -> torch.Tensor:
        sign = 1.0 if is_right else -1.0
        # Approximate anatomical MANO-16 rest positions in meters
        pts = torch.tensor([
            [0.000, 0.000, 0.000],                                # 0 wrist
            [0.032 * sign, -0.088, 0.005], [0.035 * sign, -0.118, 0.005], [0.036 * sign, -0.138, 0.005],  # index
            [0.008 * sign, -0.094, 0.006], [0.008 * sign, -0.125, 0.006], [0.008 * sign, -0.147, 0.006],  # middle
            [-0.036 * sign, -0.081, 0.002], [-0.040 * sign, -0.101, 0.002], [-0.042 * sign, -0.118, 0.002], # pinky
            [-0.015 * sign, -0.088, 0.004], [-0.016 * sign, -0.116, 0.004], [-0.017 * sign, -0.137, 0.004], # ring
            [0.038 * sign, -0.032, 0.012], [0.058 * sign, -0.055, 0.018], [0.072 * sign, -0.075, 0.022],  # thumb
        ], dtype=torch.float32)
        return pts

    def forward(
        self,
        global_R: torch.Tensor,
        pose_R: torch.Tensor,
        betas: torch.Tensor,
    ) -> torch.Tensor:
        """Compute root-centered OpenPose-21 3D hand joints in physical meters.

        Args:
            global_R: [N, 3, 3] global wrist orientation SO(3).
            pose_R:   [N, 15, 3, 3] finger articulation SO(3) matrices.
            betas:    [N, 10] MANO shape parameters.

        Returns:
            j21_local: [N, 21, 3] root-relative OpenPose-21 3D joints in meters (wrist = 0).
        """
        orig_dtype = global_R.dtype
        gR = global_R.float()
        pR = pose_R.float()
        b = betas.float()
        N = gR.shape[0]
        full_R = torch.cat([gR.unsqueeze(1), pR], dim=1)  # [N, 16, 3, 3]

        if not self.loaded_from_pkl:
            scale = (1.0 + 0.03 * b[:, 0:1]).unsqueeze(-1)
            j16 = self.canon_j16.unsqueeze(0).expand(N, -1, -1) * scale
            # Simple kinematic chain fallback for unit testing without pkl
            G_list: list[torch.Tensor] = []
            for i in range(16):
                p = self.parents[i]
                if p < 0:
                    G_i = torch.eye(4, device=gR.device, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
                    G_i[:, :3, :3] = full_R[:, 0]
                    G_i[:, :3, 3] = j16[:, 0]
                else:
                    rel = (j16[:, i] - j16[:, p]).unsqueeze(-1)
                    T_rel = torch.eye(4, device=gR.device, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
                    T_rel[:, :3, :3] = full_R[:, i]
                    T_rel[:, :3, 3] = rel.squeeze(-1)
                    G_i = G_list[p] @ T_rel
                G_list.append(G_i)
            G = torch.stack(G_list, dim=1)
            j_posed = G[:, :, :3, 3]
            # Extrapolate 5 fingertips along distal bone vectors
            distal_pairs = [(15, 14), (3, 2), (6, 5), (12, 11), (9, 8)]
            tips = [j_posed[:, c] + 0.85 * (j_posed[:, c] - j_posed[:, p]) for c, p in distal_pairs]
            j21_mano = torch.cat([j_posed, torch.stack(tips, dim=1)], dim=1)
            j21 = j21_mano[:, list(MANO21_TO_OPENPOSE21), :]
            j21 = j21 - j21[:, 0:1, :]
            return j21.to(orig_dtype)

        # Exact MANO Blend Shapes + LBS
        v_shaped = self.v_template.unsqueeze(0) + torch.einsum("vcd,nd->nvc", self.shapedirs, b)  # [N, 778, 3]
        J_rest = torch.einsum("jv,nvc->njc", self.J_regressor, v_shaped)                          # [N, 16, 3]

        eye3 = torch.eye(3, device=gR.device, dtype=torch.float32).view(1, 1, 3, 3)
        pose_feat = (pR - eye3).reshape(N, 135)
        v_posed = v_shaped + (pose_feat @ self.posedirs.T).reshape(N, 778, 3)

        # Forward kinematics across 16 MANO joints
        G_world: list[torch.Tensor] = []
        for i in range(16):
            parent = self.parents[i]
            T_local = torch.zeros((N, 4, 4), device=gR.device, dtype=torch.float32)
            T_local[:, :3, :3] = full_R[:, i]
            T_local[:, 3, 3] = 1.0
            if parent < 0:
                T_local[:, :3, 3] = J_rest[:, 0]
                G_world.append(T_local)
            else:
                T_local[:, :3, 3] = J_rest[:, i] - J_rest[:, parent]
                G_world.append(G_world[parent] @ T_local)

        G = torch.stack(G_world, dim=1)  # [N, 16, 4, 4]
        j_posed16 = G[:, :, :3, 3]       # [N, 16, 3]

        # Subtract rest joint offsets for skinning fingertip vertices
        J_rest_h = torch.cat([J_rest, torch.zeros((N, 16, 1), device=gR.device, dtype=torch.float32)], dim=-1)
        G_rel = G.clone()
        G_rel[:, :, :, 3] = G[:, :, :, 3] - (G @ J_rest_h.unsqueeze(-1)).squeeze(-1)

        # Only skin the 5 fingertip vertices (saves >98% vertex compute!)
        tip_idx = list(MANO_FINGERTIP_VERTS)
        w_tips = self.lbs_weights[tip_idx]         # [5, 16]
        v_tips = v_posed[:, tip_idx, :]            # [N, 5, 3]
        T_tips = torch.einsum("vj,njab->nvab", w_tips, G_rel)  # [N, 5, 4, 4]
        v_tips_h = torch.cat([v_tips, torch.ones((N, 5, 1), device=gR.device, dtype=torch.float32)], dim=-1)
        posed_tips = (T_tips @ v_tips_h.unsqueeze(-1)).squeeze(-1)[:, :, :3]  # [N, 5, 3]

        j21_mano = torch.cat([j_posed16, posed_tips], dim=1)  # [N, 21, 3]
        j21_op = j21_mano[:, list(MANO21_TO_OPENPOSE21), :]
        j21_local = j21_op - j21_op[:, 0:1, :]
        return j21_local.to(orig_dtype)


class BimanualMANO(nn.Module):
    """Left (index 0) and Right (index 1) differentiable MANO wrapper."""

    def __init__(self, mano_dir: str | Path | None = None) -> None:
        super().__init__()
        left_p, right_p = None, None
        if mano_dir is not None:
            d = Path(mano_dir)
            if (d / "MANO_LEFT.pkl").exists():
                left_p = d / "MANO_LEFT.pkl"
            if (d / "MANO_RIGHT.pkl").exists():
                right_p = d / "MANO_RIGHT.pkl"
        self.left = SingleSideMANO(left_p, is_right=False)
        self.right = SingleSideMANO(right_p, is_right=True)

    def forward(
        self,
        global_R: torch.Tensor,
        pose_R: torch.Tensor,
        betas: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            global_R: [..., 2, 3, 3] (side 0 = Left, side 1 = Right)
            pose_R:   [..., 2, 15, 3, 3]
            betas:    [..., 2, 10]
        Returns:
            j21_local: [..., 2, 21, 3] root-relative OpenPose-21 joints in meters.
        """
        lead = global_R.shape[:-3]
        N = int(np.prod(lead))
        gR = global_R.reshape(N, 2, 3, 3)
        pR = pose_R.reshape(N, 2, 15, 3, 3)
        b = betas.reshape(N, 2, 10)

        j_l = self.left(gR[:, 0], pR[:, 0], b[:, 0])
        j_r = self.right(gR[:, 1], pR[:, 1], b[:, 1])
        j_both = torch.stack([j_l, j_r], dim=1)
        return j_both.reshape(*lead, 2, 21, 3)
