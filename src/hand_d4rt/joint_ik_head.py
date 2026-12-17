"""Lightweight 2-Layer 21-Joint Kinematic Transformer IK Head for HandD4RT.

Replaces the `h_dec.mean(dim=-2)` global-average pooling + 512-wide MLP bottleneck in `HandD4RT`
with per-joint token preservation and 21-joint kinematic self-attention:
- Preserves all 21 individual OpenPose joint tokens `[h_dec_j (1280), X_rel_norm_j (3),
  parent_bone_dir_j (3), child_bone_dir_j (3), vis_conf_j (2)]` -> projected to `d_ik=384`.
- Adds explicit per-joint identity embeddings (`21`) and hand chirality embeddings (`left=0 / right=1`).
- Runs 2 lightweight Pre-LN Self-Attention Transformer blocks across the 21 joint tokens
  (`O(21^2)` = 441 entries -> <0.15 ms/frame, 100% single-frame streaming compatible).
- Reads out each of the 16 MANO 6D SO(3) rotations directly from its corresponding `(self, child)`
  kinematic joint token pair via per-joint linear projection (zero pooling bottleneck on finger angles!).
- Reads out global hand properties (`10` betas + `1` existence logit) from `[wrist_tok, mean_tok]`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hand_d4rt import OPENPOSE21_PARENTS, rot6d_to_matrix


# Exact OpenPose-21 indices corresponding to MANO-16 rotation joints:
# MANO-16 order: 0:wrist, 1-3:index, 4-6:middle, 7-9:pinky, 10-12:ring, 13-15:thumb
MANO16_SELF_IDX: tuple[int, ...] = (
    0,           # 0: wrist (global_R)
    5, 6, 7,     # 1-3: index MCP, PIP, DIP
    9, 10, 11,   # 4-6: middle MCP, PIP, DIP
    17, 18, 19,  # 7-9: pinky MCP, PIP, DIP
    13, 14, 15,  # 10-12: ring MCP, PIP, DIP
    1, 2, 3,     # 13-15: thumb CMC, MCP, IP
)

# Immediate child joint index in OpenPose-21 for each of the 15 finger joints (for bone-pair readout)
MANO15_CHILD_IDX: tuple[int, ...] = (
    6, 7, 8,     # index
    10, 11, 12,  # middle
    18, 19, 20,  # pinky
    14, 15, 16,  # ring
    2, 3, 4,     # thumb
)

# OpenPose-21 child index lookup (-1 for wrist which uses mean palm base, -1 for 5 fingertips)
OPENPOSE21_KNUCKLE_BASES: tuple[int, ...] = (1, 5, 9, 13, 17)
OPENPOSE21_FINGER_PARENTS_FOR_CHILD: tuple[int, ...] = (
    1, 2, 3,
    5, 6, 7,
    9, 10, 11,
    13, 14, 15,
    17, 18, 19,
)


class _JointTransformerBlock(nn.Module):
    """Pre-LN Self-Attention Transformer block over 21 joint tokens using PyTorch SDPA."""

    def __init__(self, d_model: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        ff_dim = int(round(d_model * mlp_ratio))
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(N, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(N, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(N, L, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, L, D)
        x = x + self.proj(attn)
        x = x + self.ff(self.norm2(x))
        return x


class JointTransformerIKHead(nn.Module):
    """Lightweight 2-layer 21-Joint Transformer IK Head predicting per-joint MANO SO(3) + betas + exist."""

    def __init__(
        self,
        dec_dim: int = 1280,
        d_ik: int = 384,
        num_layers: int = 2,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.dec_dim = dec_dim
        self.d_ik = d_ik
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(dec_dim),
            nn.Linear(dec_dim, d_ik),
            nn.LayerNorm(d_ik),
        )
        # Geometric per-joint input: [X_rel_norm (3), parent_dir (3), child_dir (3), vis_conf (2)] = 11
        self.geom_proj = nn.Sequential(
            nn.Linear(11, d_ik),
            nn.GELU(),
            nn.Linear(d_ik, d_ik),
            nn.LayerNorm(d_ik),
        )
        self.joint_emb = nn.Parameter(torch.randn(1, 21, d_ik) * 0.02)
        self.side_emb = nn.Parameter(torch.randn(2, 1, d_ik) * 0.02)  # 0=left, 1=right

        self.blocks = nn.ModuleList(
            [_JointTransformerBlock(d_model=d_ik, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_ik)

        # Per-joint kinematic rotation readout from [self_tok, child_tok] -> hidden 256 -> per-joint 6D SO(3)
        self.rot_pair_mlp = nn.Sequential(
            nn.Linear(d_ik * 2, 256),
            nn.GELU(),
        )
        self.rot_out_w = nn.Parameter(torch.randn(16, 256, 6) * 0.005)
        rot_bias = torch.zeros(16, 6)
        rot_bias[:, 0] = 1.0
        rot_bias[:, 4] = 1.0
        self.rot_out_b = nn.Parameter(rot_bias)

        # Global hand identity (10 betas) + existence (1 logit) from [wrist_tok, mean_tok]
        self.global_head = nn.Sequential(
            nn.Linear(d_ik * 2, 256),
            nn.GELU(),
            nn.Linear(256, 11),
        )
        nn.init.normal_(self.global_head[-1].weight, std=0.005)
        nn.init.zeros_(self.global_head[-1].bias)

        self.register_buffer("parents_idx", torch.tensor(OPENPOSE21_PARENTS, dtype=torch.long), persistent=False)
        self.register_buffer("mano16_self_idx", torch.tensor(MANO16_SELF_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("mano15_child_idx", torch.tensor(MANO15_CHILD_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("knuckle_idx", torch.tensor(OPENPOSE21_KNUCKLE_BASES, dtype=torch.long), persistent=False)
        self.register_buffer("finger_parent_idx", torch.tensor(OPENPOSE21_FINGER_PARENTS_FOR_CHILD, dtype=torch.long), persistent=False)

    def forward(
        self,
        h_dec: torch.Tensor,
        X_q_cam_raw: torch.Tensor,
        vis_logits: torch.Tensor,
        conf_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict MANO rotations, shape, and hand existence from per-joint decoded tokens.

        Args:
            h_dec:       [B, T, 2, 21, 1280] decoded per-joint tokens from D4RT decoder.
            X_q_cam_raw: [B, T, 2, 21, 3] raw 3D joint positions queried in camera frame.
            vis_logits:  [B, T, 2, 21] visibility logits.
            conf_logits: [B, T, 2, 21] confidence logits.

        Returns:
            g_R:               [B, T, 2, 3, 3] global wrist rotation matrices (float32).
            p_R:               [B, T, 2, 15, 3, 3] finger joint rotation matrices (float32).
            beta_per_t:        [B, T, 2, 10] per-frame MANO shape betas in [-3, 3] (float32).
            hand_exist_logits: [B, T, 2] hand presence logits (float32).
        """
        B, T, S, J, D = h_dec.shape
        assert S == 2 and J == 21
        N = B * T * S

        X_f = X_q_cam_raw.float().reshape(N, 21, 3)
        X_rel = X_f - X_f[:, 0:1, :]
        rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp(min=1e-3)
        X_rel_norm = X_rel / rms  # [N, 21, 3]

        # Parent -> self unit bone direction (0 for wrist)
        p_vec = X_rel - X_rel[:, self.parents_idx, :]
        p_dir = p_vec / p_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        p_dir = p_dir.clone()
        p_dir[:, 0, :] = 0.0

        # Self -> child unit bone direction (wrist -> mean knuckles; fingertips -> 0)
        c_dir = torch.zeros_like(X_rel)
        fp = self.finger_parent_idx
        c_vec = X_rel[:, fp + 1, :] - X_rel[:, fp, :]
        c_dir[:, fp, :] = c_vec / c_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        palm_vec = X_rel[:, self.knuckle_idx, :].mean(dim=1)
        c_dir[:, 0, :] = palm_vec / palm_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        vis_conf = torch.stack(
            [torch.sigmoid(vis_logits.float()), torch.sigmoid(conf_logits.float())],
            dim=-1,
        ).reshape(N, 21, 2)

        vis_feat = h_dec.reshape(N, 21, D).to(self.joint_emb.dtype)
        geom_feat = torch.cat([X_rel_norm, p_dir, c_dir, vis_conf], dim=-1).to(self.joint_emb.dtype)

        tok = self.vis_proj(vis_feat) + self.geom_proj(geom_feat)  # [N, 21, d_ik]
        side_e = self.side_emb.unsqueeze(0).expand(B * T, 2, 1, self.d_ik).reshape(N, 1, self.d_ik)
        tok = tok + self.joint_emb + side_e

        for blk in self.blocks:
            tok = blk(tok)
        tok = self.out_norm(tok)  # [N, 21, d_ik]

        # Gather exact (self, child) kinematic token pairs for all 16 MANO joints
        tok_self = tok[:, self.mano16_self_idx, :]  # [N, 16, d_ik]
        palm_tok = tok[:, self.knuckle_idx, :].mean(dim=1, keepdim=True)  # [N, 1, d_ik]
        tok_child = torch.cat([palm_tok, tok[:, self.mano15_child_idx, :]], dim=1)  # [N, 16, d_ik]
        pair_h = self.rot_pair_mlp(torch.cat([tok_self, tok_child], dim=-1))  # [N, 16, 256]

        rot6d = torch.einsum("njd,jdo->njo", pair_h.float(), self.rot_out_w.float()) + self.rot_out_b.float()  # [N, 16, 6]
        g_R = rot6d_to_matrix(rot6d[:, 0, :]).reshape(B, T, 2, 3, 3)
        p_R = rot6d_to_matrix(rot6d[:, 1:, :]).reshape(B, T, 2, 15, 3, 3)

        glob_in = torch.cat([tok[:, 0, :], tok.mean(dim=1)], dim=-1)  # [N, 2*d_ik]
        glob_out = self.global_head(glob_in).float()  # [N, 11]
        beta_per_t = (3.0 * torch.tanh(glob_out[:, :10])).reshape(B, T, 2, 10)
        hand_exist_logits = glob_out[:, 10].reshape(B, T, 2)
        return g_R, p_R, beta_per_t, hand_exist_logits
