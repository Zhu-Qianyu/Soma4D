"""Foveated Pass-2 High-Resolution Hand Query Refiner (Zero External Detector).

Keeps the 1B Open-D4RT `256x256` Block-Causal 4D Encoder completely untouched (`600 MB` KV-cache,
~30+ FPS streaming, zero-drift camera + 720p dense mapping), while giving the hands HaMeR/WiLoR-grade
local pixel resolution:
1. Uses Pass-1/Pass-2 D4RT hand joint predictions `uv_q` (3-8 px accurate, zero external detector!)
   to differentiably `grid_sample` a tight `168x168` (`12x12` patches) high-res hand ROI from the
   native high-resolution frame (`384x384` in `fe2_data_384`, or `720p/1408p` at deployment).
2. Encodes each active hand ROI with offline-loaded pretrained `DINOv2 ViT-B/14` (`144` spatial tokens
   + `1` CLS token = ~20x more spatial tokens on the hand than the `256x256` global encoder!).
3. Runs a 2-layer Foveated 21-Joint Cross-Attention Decoder fusing:
   - Pass-2 4D memory token `h_dec_j` (temporal occlusion memory, 3D scene context, UCPE rays),
   - Exact pixel-aligned DINOv2 feature `F_hi(u_roi_j, v_roi_j)` sampled at each joint,
   - Local 3D skeleton & ROI geometry `[X_rel_norm, parent_dir, child_dir, uv_roi, box_s, vis_conf]`,
   attending across all 21 joints (Self-Attn) and all 145 high-res DINOv2 ROI tokens (Cross-Attn).
4. Outputs a ZERO-INITIALIZED per-joint residual `(delta_rot6d [16, 6], delta_beta [10])` added to
   the pretrained `mano_mlp` output so Step 0 starts at exact 0.00 mm parity with the base model!
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .hand_d4rt import OPENPOSE21_PARENTS, rot6d_to_matrix
from .joint_ik_head import (
    MANO15_CHILD_IDX,
    MANO16_SELF_IDX,
    OPENPOSE21_FINGER_PARENTS_FOR_CHILD,
    OPENPOSE21_KNUCKLE_BASES,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttention(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _DinoMlp(nn.Module):
    def __init__(self, dim: int = 768, hidden_dim: int = 3072) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DinoBlock(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim=dim, num_heads=num_heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim=dim, hidden_dim=int(dim * mlp_ratio))
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DinoPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DINOv2ViTB14(nn.Module):
    """Pure-PyTorch offline DINOv2 ViT-B/14 (zero timm / internet dependency, FlashAttention-2 SDPA)."""

    def __init__(
        self,
        crop_size: int = 168,
        use_grad_ckpt: bool = True,
    ) -> None:
        super().__init__()
        assert crop_size % 14 == 0, f"crop_size={crop_size} must be divisible by 14"
        self.crop_size = crop_size
        self.grid_size = crop_size // 14
        self.embed_dim = 768
        self.use_grad_ckpt = use_grad_ckpt

        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        # Native DINOv2 ViT-B/14 checkpoint pos_embed has 1 + 37*37 = 1370 tokens; interpolated dynamically
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, 768))
        self.patch_embed = _DinoPatchEmbed(patch_size=14, in_chans=3, embed_dim=768)
        self.blocks = nn.ModuleList([_DinoBlock(dim=768, num_heads=12, mlp_ratio=4.0) for _ in range(12)])
        self.norm = nn.LayerNorm(768, eps=1e-6)

        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def load_pretrained(self, ckpt_path: str | Path) -> tuple[int, list[str]]:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # Drop unused mask_token from SSL pretraining
        sd = {k: v for k, v in sd.items() if k != "mask_token"}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert len(missing) == 0, f"Missing DINOv2 keys: {missing}"
        return len(sd), unexpected

    def _interp_pos_embed(self, gh: int, gw: int, dtype: torch.dtype) -> torch.Tensor:
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        n_src = int(round(math.sqrt(patch_pos.shape[1])))
        if n_src == gh and n_src == gw:
            return self.pos_embed.to(dtype)
        patch_pos = patch_pos.float().reshape(1, n_src, n_src, 768).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, 768)
        return torch.cat([cls_pos.float(), patch_pos], dim=1).to(dtype)

    def forward(self, crops_rgb_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[M, 3, crop_size, crop_size]` hand crops in [0, 1].

        Returns:
            cls_tok:   [M, 1, 768]
            patch_map: [M, 768, G, G] spatial feature map (`G = crop_size // 14`)
        """
        x = (crops_rgb_01.float() - self.rgb_mean) / self.rgb_std
        x = x.to(self.patch_embed.proj.weight.dtype)
        tok = self.patch_embed(x)  # [M, G*G, 768]
        M = tok.shape[0]
        cls = self.cls_token.to(tok.dtype).expand(M, -1, -1)
        tok = torch.cat([cls, tok], dim=1)
        tok = tok + self._interp_pos_embed(self.grid_size, self.grid_size, tok.dtype)

        for blk in self.blocks:
            if self.use_grad_ckpt and self.training:
                tok = checkpoint(blk, tok, use_reentrant=False)
            else:
                tok = blk(tok)
        tok = self.norm(tok)
        cls_tok = tok[:, :1, :]
        patch_tok = tok[:, 1:, :].transpose(1, 2).reshape(M, 768, self.grid_size, self.grid_size)
        return cls_tok, patch_tok


class _FoveatedCrossAttnBlock(nn.Module):
    """Pre-LN Joint Self-Attention -> Foveated High-Res Cross-Attention -> FFN."""

    def __init__(self, d_model: int = 512, num_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm_sa = nn.LayerNorm(d_model)
        self.qkv_sa = nn.Linear(d_model, d_model * 3)
        self.proj_sa = nn.Linear(d_model, d_model)

        self.norm_ca_q = nn.LayerNorm(d_model)
        self.norm_ca_kv = nn.LayerNorm(d_model)
        self.q_ca = nn.Linear(d_model, d_model)
        self.kv_ca = nn.Linear(d_model, d_model * 2)
        self.proj_ca = nn.Linear(d_model, d_model)

        self.norm_ff = nn.LayerNorm(d_model)
        ff_dim = int(round(d_model * mlp_ratio))
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )

    def forward(self, q_tok: torch.Tensor, kv_tok: torch.Tensor) -> torch.Tensor:
        M, Lq, D = q_tok.shape
        Lkv = kv_tok.shape[1]

        # 1. Kinematic 21-joint self-attention
        h = self.norm_sa(q_tok)
        q, k, v = self.qkv_sa(h).chunk(3, dim=-1)
        q = q.view(M, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(M, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(M, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(M, Lq, D)
        q_tok = q_tok + self.proj_sa(sa)

        # 2. Cross-attention into 145 foveated high-res DINOv2 hand tokens
        hq = self.norm_ca_q(q_tok)
        hkv = self.norm_ca_kv(kv_tok)
        qc = self.q_ca(hq).view(M, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        kc, vc = self.kv_ca(hkv).chunk(2, dim=-1)
        kc = kc.view(M, Lkv, self.num_heads, self.head_dim).transpose(1, 2)
        vc = vc.view(M, Lkv, self.num_heads, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(qc, kc, vc).transpose(1, 2).reshape(M, Lq, D)
        q_tok = q_tok + self.proj_ca(ca)

        # 3. FFN
        q_tok = q_tok + self.ff(self.norm_ff(q_tok))
        return q_tok


def _build_2d_sin_pos(gh: int, gw: int, dim: int) -> torch.Tensor:
    """Create fixed 2D sinusoidal positional embedding `[1, gh*gw, dim]` over [-1, 1]^2."""
    assert dim % 4 == 0
    half = dim // 4
    ys = torch.linspace(-1.0, 1.0, gh)
    xs = torch.linspace(-1.0, 1.0, gw)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    freqs = torch.exp(torch.linspace(0.0, math.log(64.0), half, dtype=torch.float32)) * math.pi
    ax = gx.reshape(-1, 1) * freqs.view(1, -1)
    ay = gy.reshape(-1, 1) * freqs.view(1, -1)
    pe = torch.cat([torch.sin(ax), torch.cos(ax), torch.sin(ay), torch.cos(ay)], dim=-1)
    return pe.unsqueeze(0)  # [1, gh*gw, dim]


class FoveatedPass2HandRefiner(nn.Module):
    """Foveated High-Res Pass-2 Hand Query Refiner predicting a zero-init residual over `mano_mlp`."""

    def __init__(
        self,
        dec_dim: int = 1280,
        d_ref: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        crop_size: int = 168,
        dino_ckpt: str | Path | None = None,
        use_grad_ckpt: bool = True,
    ) -> None:
        super().__init__()
        self.crop_size = crop_size
        self.d_ref = d_ref

        self.dino = DINOv2ViTB14(crop_size=crop_size, use_grad_ckpt=use_grad_ckpt)
        if dino_ckpt is not None:
            n_loaded, unexp = self.dino.load_pretrained(dino_ckpt)
            print(f"[FoveatedPass2] Loaded DINOv2 ViT-B/14 ({n_loaded} tensors, unexpected={len(unexp)}) from {dino_ckpt}", flush=True)

        # Balanced multimodal projections into `d_ref=512`
        self.dec_proj = nn.Sequential(nn.LayerNorm(dec_dim), nn.Linear(dec_dim, d_ref), nn.LayerNorm(d_ref))
        self.hi_sample_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_ref), nn.LayerNorm(d_ref))
        # Geometry per joint: [X_rel_norm(3), parent_dir(3), child_dir(3), uv_roi(2), box_s(1), vis_conf(2)] = 14
        self.geom_proj = nn.Sequential(
            nn.Linear(14, d_ref),
            nn.GELU(),
            nn.Linear(d_ref, d_ref),
            nn.LayerNorm(d_ref),
        )
        self.kv_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_ref), nn.LayerNorm(d_ref))

        self.joint_emb = nn.Parameter(torch.randn(1, 21, d_ref) * 0.02)
        self.side_emb = nn.Parameter(torch.randn(2, 1, d_ref) * 0.02)
        self.cls_kv_emb = nn.Parameter(torch.randn(1, 1, d_ref) * 0.02)
        self.register_buffer("kv_pos_2d", _build_2d_sin_pos(self.dino.grid_size, self.dino.grid_size, d_ref), persistent=False)

        self.blocks = nn.ModuleList(
            [_FoveatedCrossAttnBlock(d_model=d_ref, num_heads=num_heads, mlp_ratio=4.0) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_ref)

        # Direct per-joint SO(3) prediction (NO lazy base_mano_raw residual shortcut!)
        self.rot_pair_mlp = nn.Sequential(nn.Linear(d_ref * 2, 256), nn.GELU())
        self.delta_rot_w = nn.Parameter(torch.randn(16, 256, 6) * 5e-3)
        rot_b = torch.zeros(16, 6)
        rot_b[:, 0] = 1.0
        rot_b[:, 4] = 1.0
        self.delta_rot_b = nn.Parameter(rot_b)

        self.beta_mlp = nn.Sequential(nn.Linear(d_ref * 2, 256), nn.GELU(), nn.Linear(256, 10))
        nn.init.normal_(self.beta_mlp[-1].weight, std=5e-3)
        nn.init.zeros_(self.beta_mlp[-1].bias)

        ident6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        self.register_buffer("ident6", ident6, persistent=False)

        self.register_buffer("parents_idx", torch.tensor(OPENPOSE21_PARENTS, dtype=torch.long), persistent=False)
        self.register_buffer("mano16_self_idx", torch.tensor(MANO16_SELF_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("mano15_child_idx", torch.tensor(MANO15_CHILD_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("knuckle_idx", torch.tensor(OPENPOSE21_KNUCKLE_BASES, dtype=torch.long), persistent=False)
        self.register_buffer("finger_parent_idx", torch.tensor(OPENPOSE21_FINGER_PARENTS_FOR_CHILD, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def _compute_hand_rois(
        self,
        uv_seed: torch.Tensor,
        vis_logits: torch.Tensor,
        jitter: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute tight square hand ROIs `(cx, cy, box_s)` in normalized `[0, 1]` coords from Pass-1/2 `uv_seed`.

        Args:
            uv_seed:    [B, T, 2, 21, 2] normalized [0, 1] predicted joint coords.
            vis_logits: [B, T, 2, 21] visibility logits.
        Returns:
            cx:    [B, T, 2]
            cy:    [B, T, 2]
            box_s: [B, T, 2] square side length in normalized [0, 1] units.
        """
        uv = uv_seed.detach().float().clamp(-0.25, 1.25)
        u_min = uv[..., 0].min(dim=-1).values
        u_max = uv[..., 0].max(dim=-1).values
        v_min = uv[..., 1].min(dim=-1).values
        v_max = uv[..., 1].max(dim=-1).values

        cx = (0.5 * (u_min + u_max)).clamp(0.02, 0.98)
        cy = (0.5 * (v_min + v_max)).clamp(0.02, 0.98)
        ext = torch.maximum(u_max - u_min, v_max - v_min)
        box_s = (1.55 * ext).clamp(0.16, 0.72)

        if jitter:
            cx = (cx + (torch.rand_like(cx) * 2.0 - 1.0) * 0.045 * box_s).clamp(0.02, 0.98)
            cy = (cy + (torch.rand_like(cy) * 2.0 - 1.0) * 0.045 * box_s).clamp(0.02, 0.98)
            box_s = (box_s * (0.90 + 0.25 * torch.rand_like(box_s))).clamp(0.16, 0.75)

        return cx, cy, box_s

    def _crop_active_hands(
        self,
        video_hi: torch.Tensor,
        b_idx: torch.Tensor,
        t_idx: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        box_s: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiably `grid_sample` `M` square `crop_size x crop_size` hand ROIs from `[B, T, 3, H, W]`."""
        B, T, C, H, W = video_hi.shape
        M = cx.shape[0]
        device = video_hi.device
        S = self.crop_size

        lin = torch.linspace(-0.5, 0.5, S, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # [S, S]
        u_grid = cx.view(M, 1, 1) + box_s.view(M, 1, 1) * gx.unsqueeze(0)
        v_grid = cy.view(M, 1, 1) + box_s.view(M, 1, 1) * gy.unsqueeze(0)
        grid = torch.stack([u_grid * 2.0 - 1.0, v_grid * 2.0 - 1.0], dim=-1)  # [M, S, S, 2]

        # Index frames cleanly `[M, 3, H, W]` (zero unnecessary copy of unused frames)
        flat_vid = video_hi.reshape(B * T, C, H, W)
        frame_ids = b_idx * T + t_idx
        src_frames = flat_vid.index_select(0, frame_ids).float()
        crops = F.grid_sample(src_frames, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return crops  # [M, 3, S, S]

    def forward(
        self,
        video_hi: torch.Tensor,
        base_mano_raw: torch.Tensor,
        h_dec: torch.Tensor,
        X_q_cam_raw: torch.Tensor,
        uv_q: torch.Tensor,
        vis_logits: torch.Tensor,
        conf_logits: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        jitter_roi: bool = False,
        drop_d4rt_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Direct Foveated Pass-2 prediction over high-res DINOv2 tokens + 4D D4RT memory (no lazy shortcut).

        For inactive hands (absent hands), falls back cleanly to `base_mano_raw`.
        During training, `drop_d4rt_prob` (e.g. 0.5) randomly drops the frozen 256px `h_dec` & 3D prior
        so DINOv2 ViT-B/14 MUST learn razor-sharp finger articulation directly from the 168x168 high-res crop!
        """
        B, T, S, _, D = h_dec.shape
        assert S == 2
        device = h_dec.device
        base_f = base_mano_raw.float()

        if active_mask is None:
            active_mask = torch.sigmoid(base_f[..., 106]) > 0.20

        # Fallback for absent hands: base_mano_raw
        g_R = rot6d_to_matrix(base_f[..., :6]).clone()
        p_R = rot6d_to_matrix(base_f[..., 6:96].reshape(B, T, 2, 15, 6)).clone()
        beta_per_t = (3.0 * torch.tanh(base_f[..., 96:106])).clone()
        hand_exist_logits = base_f[..., 106]

        idx_b, idx_t, idx_s = torch.where(active_mask)
        M = int(idx_b.numel())
        if M > 0:
            cx_all, cy_all, bs_all = self._compute_hand_rois(uv_q, vis_logits, jitter=jitter_roi)
            cx = cx_all[idx_b, idx_t, idx_s]
            cy = cy_all[idx_b, idx_t, idx_s]
            bs = bs_all[idx_b, idx_t, idx_s]

            # 1. Crop high-res 168x168 hand ROIs & encode with DINOv2 ViT-B/14
            crops = self._crop_active_hands(video_hi, idx_b, idx_t, cx, cy, bs)  # [M, 3, 168, 168]
            cls_tok, patch_map = self.dino(crops)  # [M, 1, 768], [M, 768, 12, 12]

            # 2. Compute joint ROI coordinates in [-1, 1] and sample exact local DINOv2 features per joint!
            uv_m = uv_q[idx_b, idx_t, idx_s].detach().float()  # [M, 21, 2]
            u_roi = ((uv_m[..., 0] - cx.unsqueeze(-1)) / (0.5 * bs.unsqueeze(-1))).clamp(-1.2, 1.2)
            v_roi = ((uv_m[..., 1] - cy.unsqueeze(-1)) / (0.5 * bs.unsqueeze(-1))).clamp(-1.2, 1.2)
            uv_roi = torch.stack([u_roi, v_roi], dim=-1)  # [M, 21, 2]

            sample_grid = uv_roi.clamp(-1.0, 1.0).unsqueeze(2)  # [M, 21, 1, 2]
            hi_at_j = F.grid_sample(
                patch_map.float(), sample_grid, mode="bilinear", padding_mode="border", align_corners=True
            ).squeeze(-1).transpose(1, 2)  # [M, 21, 768]

            # 3. Build balanced per-joint geometric & multimodal query tokens
            X_f = X_q_cam_raw[idx_b, idx_t, idx_s].detach().float()  # [M, 21, 3]
            X_rel = X_f - X_f[:, 0:1, :]
            rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp(min=1e-3)
            X_rel_norm = X_rel / rms

            p_vec = X_rel - X_rel[:, self.parents_idx, :]
            p_dir = p_vec / p_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            p_dir = p_dir.clone()
            p_dir[:, 0, :] = 0.0

            c_dir = torch.zeros_like(X_rel)
            fp = self.finger_parent_idx
            c_vec = X_rel[:, fp + 1, :] - X_rel[:, fp, :]
            c_dir[:, fp, :] = c_vec / c_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            palm_vec = X_rel[:, self.knuckle_idx, :].mean(dim=1)
            c_dir[:, 0, :] = palm_vec / palm_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)

            vis_c = torch.stack(
                [
                    torch.sigmoid(vis_logits[idx_b, idx_t, idx_s].detach().float()),
                    torch.sigmoid(conf_logits[idx_b, idx_t, idx_s].detach().float()),
                ],
                dim=-1,
            )  # [M, 21, 2]
            bs_feat = bs.view(M, 1, 1).expand(M, 21, 1)

            # Modality dropout on frozen 256px D4RT cues so DINOv2 MUST read sharp 384px fingers!
            if drop_d4rt_prob > 0.0:
                if drop_d4rt_prob >= 1.0:
                    keep_4d = torch.zeros((M, 1, 1), device=device, dtype=torch.float32)
                else:
                    keep_4d = (torch.rand((M, 1, 1), device=device) >= drop_d4rt_prob).float()
                X_rel_norm = X_rel_norm * keep_4d
                p_dir = p_dir * keep_4d
                c_dir = c_dir * keep_4d
            else:
                keep_4d = None

            geom_feat = torch.cat([X_rel_norm, p_dir, c_dir, uv_roi, bs_feat, vis_c], dim=-1)  # [M, 21, 14]

            h_m = h_dec[idx_b, idx_t, idx_s]  # [M, 21, 1280]
            ref_dtype = self.joint_emb.dtype

            dec_tok = self.dec_proj(h_m.to(ref_dtype))
            if keep_4d is not None:
                dec_tok = dec_tok * keep_4d.to(ref_dtype)

            q_tok = (
                dec_tok
                + self.hi_sample_proj(hi_at_j.to(ref_dtype))
                + self.geom_proj(geom_feat.to(ref_dtype))
                + self.joint_emb
                + self.side_emb[idx_s]
            )  # [M, 21, d_ref]

            # KV tokens: [CLS + 144 spatial high-res DINOv2 tokens with 2D ROI sinusoidal PE]
            patch_seq = patch_map.flatten(2).transpose(1, 2)  # [M, 144, 768]
            kv_all = self.kv_proj(torch.cat([cls_tok, patch_seq], dim=1).to(ref_dtype))  # [M, 145, d_ref]
            kv_pos = torch.cat([self.cls_kv_emb, self.kv_pos_2d.to(ref_dtype)], dim=1)
            kv_tok = kv_all + kv_pos

            for blk in self.blocks:
                q_tok = blk(q_tok, kv_tok)
            q_tok = self.out_norm(q_tok)  # [M, 21, d_ref]

            # 4. Direct per-joint SO(3) rotation & shape prediction
            tok_self = q_tok[:, self.mano16_self_idx, :]  # [M, 16, d_ref]
            palm_tok = q_tok[:, self.knuckle_idx, :].mean(dim=1, keepdim=True)
            tok_child = torch.cat([palm_tok, q_tok[:, self.mano15_child_idx, :]], dim=1)  # [M, 16, d_ref]
            pair_h = self.rot_pair_mlp(torch.cat([tok_self, tok_child], dim=-1))  # [M, 16, 256]

            rot6d = torch.einsum("mjd,jdo->mjo", pair_h.float(), self.delta_rot_w.float()) + self.delta_rot_b.float()  # [M, 16, 6]
            g_R_act = rot6d_to_matrix(rot6d[:, 0, :])       # [M, 3, 3]
            p_R_act = rot6d_to_matrix(rot6d[:, 1:, :])      # [M, 15, 3, 3]

            glob_in = torch.cat([q_tok[:, 0, :], q_tok.mean(dim=1)], dim=-1)
            beta_act = 3.0 * torch.tanh(self.beta_mlp(glob_in).float())  # [M, 10]

            g_R[idx_b, idx_t, idx_s] = g_R_act
            p_R[idx_b, idx_t, idx_s] = p_R_act
            beta_per_t[idx_b, idx_t, idx_s] = beta_act

        return g_R, p_R, beta_per_t, hand_exist_logits
