"""Chumpy-Free Differentiable MANO Hand Layers (Standard, 3-Depth Fast, and Mesh Skinning).

Loads official `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` files with zero `chumpy` dependency,
outputs OpenPose-21 metric 3D joints in meters, and also supports full 778-vertex mesh
skinning for 3D rendering and interactive HTML export.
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

# Reorder MANO (16 joints + 5 fingertips = 21) -> OpenPose-21 kinematic tree:
# MANO-16 order: 0:wrist, 1-3:index, 4-6:middle, 7-9:pinky, 10-12:ring, 13-15:thumb
# OpenPose-21:   0:wrist, 1-4:thumb, 5-8:index, 9-12:middle, 13-16:ring, 17-20:pinky
MANO21_TO_OPENPOSE21: tuple[int, ...] = (
    0,
    13, 14, 15, 16,  # Thumb
    1,  2,  3,  17,  # Index
    4,  5,  6,  18,  # Middle
    10, 11, 12, 19,  # Ring
    7,  8,  9,  20,  # Pinky
)


class _DummyChumpyObj:
    """Minimal stub to unpickle legacy chumpy arrays without importing `chumpy`."""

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
        if "a" in d and "idxs" in d:
            sub = _to_numpy(d["a"]).ravel()[np.asarray(d["idxs"], dtype=np.int64)]
            if d.get("preferred_shape") is not None:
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


def load_mano_pkl(pkl_path: str | Path) -> dict[str, Any]:
    """Load a raw MANO `.pkl` file into plain NumPy arrays without requiring `chumpy`."""
    with open(pkl_path, "rb") as f:
        data = _ChumpySafeUnpickler(f, encoding="latin1").load()
    return {
        "v_template": _to_numpy(data["v_template"]),
        "shapedirs": _to_numpy(data["shapedirs"])[:, :, :10],
        "J_regressor": _to_numpy(data["J_regressor"]),
        "posedirs": _to_numpy(data["posedirs"]),
        "weights": _to_numpy(data["weights"]),
        "faces": np.asarray(data["f"], dtype=np.int32),
        "kintree_table": np.asarray(data["kintree_table"], dtype=np.int64),
    }


class SingleSideMANO(nn.Module):
    """Differentiable LBS MANO layer for one hand outputting root-centered OpenPose-21 joints."""

    def __init__(self, pkl_path: str | Path | None = None, is_right: bool = True) -> None:
        super().__init__()
        self.is_right = is_right
        self.loaded_from_pkl = False

        if pkl_path is not None and os.path.exists(pkl_path):
            raw = load_mano_pkl(pkl_path)
            parents = raw["kintree_table"][0].copy()
            parents[0] = -1

            self.register_buffer("v_template", torch.from_numpy(raw["v_template"]))
            self.register_buffer("shapedirs", torch.from_numpy(raw["shapedirs"]))
            self.register_buffer("J_regressor", torch.from_numpy(raw["J_regressor"]))
            self.register_buffer("posedirs", torch.from_numpy(raw["posedirs"]).reshape(778 * 3, 135))
            self.register_buffer("lbs_weights", torch.from_numpy(raw["weights"]))
            self.register_buffer("faces", torch.from_numpy(raw["faces"]), persistent=False)
            self.parents: list[int] = parents.tolist()
            self.loaded_from_pkl = True
        else:
            self.register_buffer("canon_j16", self._build_canonical_skeleton(is_right=is_right))
            self.parents = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

    @staticmethod
    def _build_canonical_skeleton(is_right: bool) -> torch.Tensor:
        sign = 1.0 if is_right else -1.0
        return torch.tensor(
            [
                [0.000, 0.000, 0.000],
                [0.032 * sign, -0.088, 0.005], [0.035 * sign, -0.118, 0.005], [0.036 * sign, -0.138, 0.005],
                [0.008 * sign, -0.094, 0.006], [0.008 * sign, -0.125, 0.006], [0.008 * sign, -0.147, 0.006],
                [-0.036 * sign, -0.081, 0.002], [-0.040 * sign, -0.101, 0.002], [-0.042 * sign, -0.118, 0.002],
                [-0.015 * sign, -0.088, 0.004], [-0.016 * sign, -0.116, 0.004], [-0.017 * sign, -0.137, 0.004],
                [0.038 * sign, -0.032, 0.012], [0.058 * sign, -0.055, 0.018], [0.072 * sign, -0.075, 0.022],
            ],
            dtype=torch.float32,
        )

    def forward(
        self,
        global_R: torch.Tensor,
        pose_R: torch.Tensor,
        betas: torch.Tensor,
        return_vertices: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute root-centered OpenPose-21 3D joints in meters (and optionally 778 mesh vertices)."""
        orig_dtype = global_R.dtype
        g_r = global_R.float()
        p_r = pose_R.float()
        b = betas.float()
        n_batch = g_r.shape[0]
        full_r = torch.cat([g_r.unsqueeze(1), p_r], dim=1)

        if not self.loaded_from_pkl:
            scale = (1.0 + 0.03 * b[:, 0:1]).unsqueeze(-1)
            j16 = self.canon_j16.unsqueeze(0).expand(n_batch, -1, -1) * scale
            g_list: list[torch.Tensor] = []
            for i in range(16):
                parent = self.parents[i]
                t_rel = torch.eye(4, device=g_r.device, dtype=torch.float32).unsqueeze(0).repeat(n_batch, 1, 1)
                t_rel[:, :3, :3] = full_r[:, i]
                if parent < 0:
                    t_rel[:, :3, 3] = j16[:, 0]
                    g_list.append(t_rel)
                else:
                    t_rel[:, :3, 3] = j16[:, i] - j16[:, parent]
                    g_list.append(g_list[parent] @ t_rel)
            g_mat = torch.stack(g_list, dim=1)
            j_posed = g_mat[:, :, :3, 3]
            distal_pairs = [(15, 14), (3, 2), (6, 5), (12, 11), (9, 8)]
            tips = [j_posed[:, c] + 0.85 * (j_posed[:, c] - j_posed[:, p]) for c, p in distal_pairs]
            j21_op = torch.cat([j_posed, torch.stack(tips, dim=1)], dim=1)[:, list(MANO21_TO_OPENPOSE21), :]
            j21_local = (j21_op - j21_op[:, 0:1, :]).to(orig_dtype)
            return (j21_local, j21_local) if return_vertices else j21_local

        v_shaped = self.v_template.unsqueeze(0) + torch.einsum("vcd,nd->nvc", self.shapedirs, b)
        j_rest = torch.einsum("jv,nvc->njc", self.J_regressor, v_shaped)

        eye3 = torch.eye(3, device=g_r.device, dtype=torch.float32).view(1, 1, 3, 3)
        pose_feat = (p_r - eye3).reshape(n_batch, 135)
        v_posed = v_shaped + (pose_feat @ self.posedirs.T).reshape(n_batch, 778, 3)

        g_world: list[torch.Tensor] = []
        for i in range(16):
            parent = self.parents[i]
            t_local = torch.zeros((n_batch, 4, 4), device=g_r.device, dtype=torch.float32)
            t_local[:, :3, :3] = full_r[:, i]
            t_local[:, 3, 3] = 1.0
            if parent < 0:
                t_local[:, :3, 3] = j_rest[:, 0]
                g_world.append(t_local)
            else:
                t_local[:, :3, 3] = j_rest[:, i] - j_rest[:, parent]
                g_world.append(g_world[parent] @ t_local)

        g_mat = torch.stack(g_world, dim=1)
        j_posed16 = g_mat[:, :, :3, 3]

        j_rest_h = torch.cat([j_rest, torch.zeros((n_batch, 16, 1), device=g_r.device, dtype=torch.float32)], dim=-1)
        g_rel = g_mat.clone()
        g_rel[:, :, :, 3] = g_mat[:, :, :, 3] - (g_mat @ j_rest_h.unsqueeze(-1)).squeeze(-1)

        if return_vertices:
            t_verts = torch.einsum("vj,njab->nvab", self.lbs_weights, g_rel)
            v_h = torch.cat([v_posed, torch.ones((n_batch, 778, 1), device=g_r.device, dtype=torch.float32)], dim=-1)
            verts = (t_verts @ v_h.unsqueeze(-1)).squeeze(-1)[:, :, :3]
            posed_tips = verts[:, list(MANO_FINGERTIP_VERTS), :]
            j21_op = torch.cat([j_posed16, posed_tips], dim=1)[:, list(MANO21_TO_OPENPOSE21), :]
            root = j21_op[:, 0:1, :]
            return (j21_op - root).to(orig_dtype), (verts - root).to(orig_dtype)

        tip_idx = list(MANO_FINGERTIP_VERTS)
        t_tips = torch.einsum("vj,njab->nvab", self.lbs_weights[tip_idx], g_rel)
        v_tips_h = torch.cat(
            [v_posed[:, tip_idx, :], torch.ones((n_batch, 5, 1), device=g_r.device, dtype=torch.float32)],
            dim=-1,
        )
        posed_tips = (t_tips @ v_tips_h.unsqueeze(-1)).squeeze(-1)[:, :, :3]
        j21_op = torch.cat([j_posed16, posed_tips], dim=1)[:, list(MANO21_TO_OPENPOSE21), :]
        return (j21_op - j21_op[:, 0:1, :]).to(orig_dtype)


class BimanualMANO(nn.Module):
    """Left (side 0) and Right (side 1) differentiable MANO layer."""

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
        return_vertices: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        lead = global_R.shape[:-3]
        n_flat = int(np.prod(lead)) if lead else 1
        g_r = global_R.reshape(n_flat, 2, 3, 3)
        p_r = pose_R.reshape(n_flat, 2, 15, 3, 3)
        b = betas.reshape(n_flat, 2, 10)

        if return_vertices:
            j_l, v_l = self.left(g_r[:, 0], p_r[:, 0], b[:, 0], return_vertices=True)
            j_r, v_r = self.right(g_r[:, 1], p_r[:, 1], b[:, 1], return_vertices=True)
            j_both = torch.stack([j_l, j_r], dim=1).reshape(*lead, 2, 21, 3)
            v_both = torch.stack([v_l, v_r], dim=1).reshape(*lead, 2, -1, 3)
            return j_both, v_both

        j_l = self.left(g_r[:, 0], p_r[:, 0], b[:, 0])
        j_r = self.right(g_r[:, 1], p_r[:, 1], b[:, 1])
        return torch.stack([j_l, j_r], dim=1).reshape(*lead, 2, 21, 3)


class FastBimanualMANO:
    """Zero-copy 3-depth vectorized BimanualMANO for CUDA-Graphed streaming (`< 1e-6` vs standard)."""

    def __init__(self, mano: BimanualMANO, device: torch.device) -> None:
        self.device = device
        self._fallback = not (mano.left.loaded_from_pkl and mano.right.loaded_from_pkl)
        self._mano_ref = mano
        if self._fallback:
            return

        tip_idx = torch.tensor(list(MANO_FINGERTIP_VERTS), device=device, dtype=torch.long)
        self.op21_idx = torch.tensor(list(MANO21_TO_OPENPOSE21), device=device, dtype=torch.long)

        j_tl, j_sl, vt_tl, vt_sl, vt_pl, wt_l = self._precompute_side(mano.left, tip_idx)
        j_tr, j_sr, vt_tr, vt_sr, vt_pr, wt_r = self._precompute_side(mano.right, tip_idx)

        self.J_tmpl = torch.stack([j_tl, j_tr], dim=0).to(device)
        self.J_sdir = torch.stack([j_sl, j_sr], dim=0).to(device)
        self.vt_tmpl = torch.stack([vt_tl, vt_tr], dim=0).to(device)
        self.vt_sdir = torch.stack([vt_sl, vt_sr], dim=0).to(device)
        self.vt_pdir = torch.stack([vt_pl, vt_pr], dim=0).to(device)
        self.w_tips = torch.stack([wt_l, wt_r], dim=0).to(device)
        self.eye3 = torch.eye(3, device=device, dtype=torch.float32).view(1, 1, 1, 3, 3)

        parents = mano.left.parents
        depths: list[int] = []
        for i in range(16):
            depth, cur = 0, parents[i]
            while cur >= 0:
                depth += 1
                cur = parents[cur]
            depths.append(depth)
        self.levels: list[tuple[torch.Tensor, torch.Tensor]] = []
        for depth in range(1, max(depths) + 1):
            c_idx = [i for i in range(16) if depths[i] == depth]
            p_idx = [parents[i] for i in c_idx]
            self.levels.append(
                (
                    torch.tensor(c_idx, device=device, dtype=torch.long),
                    torch.tensor(p_idx, device=device, dtype=torch.long),
                )
            )

    @staticmethod
    def _precompute_side(side_m: SingleSideMANO, tip_idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        vt = side_m.v_template.float()
        sd = side_m.shapedirs.float()
        jr = side_m.J_regressor.float()
        pd = side_m.posedirs.float().view(778, 3, 135)
        lw = side_m.lbs_weights.float()
        t_cpu = tip_idx.to(vt.device)
        return (
            jr @ vt,
            torch.einsum("jv,vcd->jcd", jr, sd),
            vt.index_select(0, t_cpu),
            sd.index_select(0, t_cpu),
            pd.index_select(0, t_cpu),
            lw.index_select(0, t_cpu),
        )

    @torch.amp.autocast("cuda", enabled=False)
    def __call__(self, global_R: torch.Tensor, pose_R: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
        if self._fallback:
            return self._mano_ref(global_R, pose_R, betas).float()

        lead = global_R.shape[:-3]
        n_flat = 1
        for s in lead:
            n_flat *= s
        g_r = global_R.float().reshape(n_flat, 2, 3, 3)
        p_r = pose_R.float().reshape(n_flat, 2, 15, 3, 3)
        b = betas.float().reshape(n_flat, 2, 10)
        full_r = torch.cat([g_r.unsqueeze(2), p_r], dim=2)

        j_rest = self.J_tmpl.unsqueeze(0) + torch.einsum("sjcd,nsd->nsjc", self.J_sdir, b)
        pose_feat = (p_r - self.eye3).reshape(n_flat, 2, 135)
        v_tips = (
            self.vt_tmpl.unsqueeze(0)
            + torch.einsum("svcd,nsd->nsvc", self.vt_sdir, b)
            + torch.einsum("svcd,nsd->nsvc", self.vt_pdir, pose_feat)
        )

        g_rot = full_r.clone()
        g_t = j_rest.clone()
        for c_idx, p_idx in self.levels:
            r_par = g_rot.index_select(2, p_idx)
            t_par = g_t.index_select(2, p_idx)
            r_loc = full_r.index_select(2, c_idx)
            rel = j_rest.index_select(2, c_idx) - j_rest.index_select(2, p_idx)
            g_rot.index_copy_(2, c_idx, torch.matmul(r_par, r_loc))
            g_t.index_copy_(2, c_idx, t_par + torch.matmul(r_par, rel.unsqueeze(-1)).squeeze(-1))

        t_rel = g_t - torch.matmul(g_rot, j_rest.unsqueeze(-1)).squeeze(-1)
        r_tips = torch.einsum("svj,nsjab->nsvab", self.w_tips, g_rot)
        t_tips = torch.einsum("svj,nsjc->nsvc", self.w_tips, t_rel)
        posed_tips = torch.matmul(r_tips, v_tips.unsqueeze(-1)).squeeze(-1) + t_tips

        j21_op = torch.cat([g_t, posed_tips], dim=2).index_select(2, self.op21_idx)
        return (j21_op - j21_op[:, :, 0:1, :]).reshape(*lead, 2, 21, 3)
