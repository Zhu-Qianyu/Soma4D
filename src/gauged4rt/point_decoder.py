"""Module 4: Unified Arbitrary-Horizon D4RT Point & Metric Depth Decoder.

Preserves 100% parameter compatibility with Open-D4RT's 8-layer `IndependentQueryDecoder`,
`QueryEmbedder` (uv_proj + 9x9 local RGB patch_proj), and `D4RTHeads`, while upgrading:
1. Shift-invariant continuous log-relative temporal & 3D camera-ray query embedding
   (replaces the 0..31 fixed lookup tables so t_tgt - t_src can span 1,000+ frames).
2. World-Ray KV cross-attention over Tri-Tier Memory + Current Chunk Memory.
3. Dynamic foreground probability head (`dynamic_head`) that generates the `Dynamic Mask`
   to clean moving hands/objects out of Tier-3 Static Revisit Map.
4. Multi-scale Feature Pyramid Guided Metric Depth Upsampler (`fullres_depth`) producing
   sharp H x W metric depth strictly consistent with 3D hands & point queries.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import log_time_offset, transform_points


class FourierFeatures(nn.Module):
    """Exact Fourier feature mapping matching upstream Open-D4RT `uv_encoder`."""

    def __init__(self, input_dim: int = 2, num_bands: int = 8, include_input: bool = True) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_bands = num_bands
        self.include_input = include_input
        self.register_buffer(
            "frequencies",
            (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * torch.pi,
            persistent=False,
        )

    @property
    def output_dim(self) -> int:
        base = self.input_dim if self.include_input else 0
        return base + self.input_dim * self.num_bands * 2

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        x = x_in.float()
        ang = x.unsqueeze(-1) * self.frequencies.view(*([1] * x.ndim), -1)
        parts = [torch.sin(ang), torch.cos(ang)]
        if self.include_input:
            parts.insert(0, x.unsqueeze(-1))
        return torch.cat(parts, dim=-1).flatten(start_dim=x.ndim - 1)


class ArbitraryHorizonQueryEmbedder(nn.Module):
    """Continuous log-relative time & 3D ray query embedder (compatible with upstream uv_proj & patch_proj)."""

    def __init__(self, hidden_dim: int = 1280, local_patch_size: int = 9, uv_num_bands: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.local_patch_size = local_patch_size

        # Upstream-compatible names (`uv_encoder`, `uv_proj`, `patch_proj`, `out_norm`)
        self.uv_encoder = FourierFeatures(input_dim=2, num_bands=uv_num_bands, include_input=True)
        self.uv_proj = nn.Linear(self.uv_encoder.output_dim, hidden_dim)

        patch_dim = 3 * local_patch_size * local_patch_size
        self.patch_proj = nn.Sequential(
            nn.Linear(patch_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # New: continuous log-relative temporal & normalized 3D camera ray encoder
        # Input: [dt_tgt_src, dt_tgt_cam, dt_src_cam] (3 dims Fourier) + 3D unit ray in src cam (3 dims)
        self.time_fourier = FourierFeatures(input_dim=3, num_bands=6, include_input=True)
        self.rel_time_ray_proj = nn.Sequential(
            nn.Linear(self.time_fourier.output_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def extract_local_patches(
        self,
        src_images: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Sample 9x9 local RGB patches around normalized (u, v) from corresponding source frames.

        Args:
            src_images: [B, Nq, 3, H, W] or [B, 3, H, W] (if all queries share one source frame)
            u, v: [B, Nq] in [0, 1]
        """
        B, Nq = u.shape
        p = self.local_patch_size
        if src_images.ndim == 4:
            _, C, H, W = src_images.shape
            offsets = torch.linspace(-(p - 1) / 2.0, (p - 1) / 2.0, p, device=u.device, dtype=torch.float32)
            dx = offsets * (2.0 / max(1, W - 1))
            dy = offsets * (2.0 / max(1, H - 1))
            gy, gx = torch.meshgrid(dy, dx, indexing="ij")
            base = torch.stack([gx, gy], dim=-1).view(1, 1, p, p, 2)  # [1, 1, p, p, 2]
            centers = torch.stack([u.float() * 2.0 - 1.0, v.float() * 2.0 - 1.0], dim=-1).view(B, Nq, 1, 1, 2)
            grid = (base + centers).reshape(B, Nq * p, p, 2)
            sampled = F.grid_sample(src_images.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
            return sampled.reshape(B, C, Nq, p, p).permute(0, 2, 1, 3, 4).reshape(B, Nq, C * p * p)

        # General per-query distinct source image [B, Nq, 3, H, W]
        _, _, C, H, W = src_images.shape
        flat_imgs = src_images.reshape(B * Nq, C, H, W).float()
        offsets = torch.linspace(-(p - 1) / 2.0, (p - 1) / 2.0, p, device=u.device, dtype=torch.float32)
        dx = offsets * (2.0 / max(1, W - 1))
        dy = offsets * (2.0 / max(1, H - 1))
        gy, gx = torch.meshgrid(dy, dx, indexing="ij")
        base = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, p, p, 2]
        centers = torch.stack([u.float().reshape(-1) * 2.0 - 1.0, v.float().reshape(-1) * 2.0 - 1.0], dim=-1)
        grid = base + centers.view(-1, 1, 1, 2)
        sampled = F.grid_sample(flat_imgs, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled.reshape(B, Nq, C * p * p)

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t_src_phys: torch.Tensor,
        t_tgt_phys: torch.Tensor,
        t_cam_phys: torch.Tensor,
        K_px: torch.Tensor,
        src_images: torch.Tensor | None = None,
        precomputed_patches: torch.Tensor | None = None,
        image_hw: tuple[int, int] = (256, 256),
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build [B, Nq, 1280] shift-invariant query tokens for arbitrary frame spans."""
        H, W = image_hw
        uv = torch.stack([u, v], dim=-1)  # [B, Nq, 2]
        uv_feat = self.uv_encoder(uv).to(dtype)
        token = self.uv_proj(uv_feat)

        # Continuous log-relative time triplets (invariant to global frame offset!)
        dt_ts = log_time_offset(t_tgt_phys - t_src_phys, tau0=8.0)
        dt_tc = log_time_offset(t_tgt_phys - t_cam_phys, tau0=8.0)
        dt_sc = log_time_offset(t_src_phys - t_cam_phys, tau0=8.0)
        t_trip = torch.stack([dt_ts, dt_tc, dt_sc], dim=-1)  # [B, Nq, 3]
        t_f = self.time_fourier(t_trip)                      # [B, Nq, 39]

        # Physical camera ray direction for (u, v) under locked K_px
        fx = K_px[:, 0, 0].clamp(min=30.0).unsqueeze(1)
        fy = K_px[:, 1, 1].clamp(min=30.0).unsqueeze(1)
        cx = K_px[:, 0, 2].unsqueeze(1)
        cy = K_px[:, 1, 2].unsqueeze(1)
        rx = (u.float() * float(W - 1) - cx.float()) / fx.float()
        ry = (v.float() * float(H - 1) - cy.float()) / fy.float()
        d_ray = F.normalize(torch.stack([rx, ry, torch.ones_like(rx)], dim=-1), dim=-1)  # [B, Nq, 3]

        tr_in = torch.cat([t_f, d_ray], dim=-1).to(dtype)
        token = token + self.rel_time_ray_proj(tr_in)

        if precomputed_patches is not None:
            token = token + self.patch_proj(precomputed_patches.to(dtype))
        elif src_images is not None:
            patches = self.extract_local_patches(src_images, u, v).to(dtype)
            token = token + self.patch_proj(patches)

        return self.out_norm(token)


class D4RTCrossAttentionBlock(nn.Module):
    """Exact upstream CrossAttentionBlock layout (`norm_q`, `norm_kv`, `cross_attn`, `norm_ff`, `ff`)
    accelerated via PyTorch 2.x SDPA / FlashAttention-2."""

    def __init__(self, hidden_dim: int = 1280, num_heads: int = 16, mlp_ratio: float = 3.5) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        ff_dim = int(math.ceil(hidden_dim * mlp_ratio))

        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(ff_dim, hidden_dim),
            nn.Identity(),
        )

    def forward(self, query_tokens: torch.Tensor, memory_tokens: torch.Tensor) -> torch.Tensor:
        B, Nq, C = query_tokens.shape
        Nm = memory_tokens.shape[1]
        q_in = self.norm_q(query_tokens)
        kv_in = self.norm_kv(memory_tokens)

        w_q, w_k, w_v = self.cross_attn.in_proj_weight.chunk(3, dim=0)
        b_q, b_k, b_v = self.cross_attn.in_proj_bias.chunk(3, dim=0)
        q = F.linear(q_in, w_q, b_q).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(kv_in, w_k, b_k).view(B, Nm, self.num_heads, self.head_dim).transpose(1, 2)
        v = F.linear(kv_in, w_v, b_v).view(B, Nm, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, Nq, C)
        out = self.cross_attn.out_proj(out)

        x = query_tokens + out
        x = x + self.ff(self.norm_ff(x))
        return x


class D4RTIndependentDecoder(nn.Module):
    """8-layer point cross-attention stack matching upstream `decoder.*` keys."""

    def __init__(self, hidden_dim: int = 1280, num_layers: int = 8, num_heads: int = 16, mlp_ratio: float = 3.5) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [D4RTCrossAttentionBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, query_tokens: torch.Tensor, memory_tokens: torch.Tensor) -> torch.Tensor:
        x = query_tokens
        for blk in self.blocks:
            x = blk(x, memory_tokens)
        return self.out_norm(x)


class D4RTPointHeads(nn.Module):
    """Upstream-compatible `heads.*` + `dynamic_head` for foreground masking."""

    def __init__(self, hidden_dim: int = 1280) -> None:
        super().__init__()
        self.xyz_head = nn.Linear(hidden_dim, 3)
        self.uv_head = nn.Linear(hidden_dim, 2)
        self.visibility_head = nn.Linear(hidden_dim, 1)
        self.displacement_head = nn.Linear(hidden_dim, 3)
        self.normal_head = nn.Linear(hidden_dim, 3)
        self.confidence_head = nn.Linear(hidden_dim, 1)
        # Freeze auxiliary pretrained D4RT readout heads not supervised in 4-modality training
        for aux_h in (self.uv_head, self.visibility_head, self.displacement_head, self.normal_head, self.confidence_head):
            aux_h.requires_grad_(False)
        # New: dynamic foreground probability (hands / manipulated objects) to filter Tier-3 Static Map
        self.dynamic_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.dynamic_head.weight)
        nn.init.constant_(self.dynamic_head.bias, -2.0)  # Default static prior sigmoid(-2) ~ 0.12

    def forward(self, decoded: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "xyz_3d": self.xyz_head(decoded),
            "uv_2d": self.uv_head(decoded),
            "visibility": self.visibility_head(decoded).squeeze(-1),
            "displacement": self.displacement_head(decoded),
            "normal": self.normal_head(decoded),
            "confidence": self.confidence_head(decoded).squeeze(-1),
            "dynamic_logits": self.dynamic_head(decoded).squeeze(-1),
        }


class PyramidGuidedDepthUpsampler(nn.Module):
    """Fuses 4-layer ViT-g feature pyramid + D4RT self-query coarse metric depth + RGB edges
    into a sharp full-resolution (256x256) metric depth map sharing the exact hand gauge scale."""

    def __init__(self, enc_dim: int = 1408, dec_dim: int = 1280, feat_dim: int = 128) -> None:
        super().__init__()
        self.tap_projs = nn.ModuleList([nn.Conv2d(enc_dim, feat_dim // 4, kernel_size=1) for _ in range(4)])
        self.dec_proj = nn.Conv2d(dec_dim + 1, feat_dim, kernel_size=3, padding=1)

        # 16x16 -> 64x64 -> 256x256 edge-aware residual refinement
        self.up1 = nn.Sequential(
            nn.Conv2d(feat_dim * 2, feat_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_dim, feat_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.rgb_guide = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head_full = nn.Sequential(
            nn.Conv2d(feat_dim // 2 + 32 + 1, 48, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        nn.init.zeros_(self.head_full[-1].weight)
        nn.init.zeros_(self.head_full[-1].bias)

    def forward(
        self,
        rgb_frames: torch.Tensor,
        pyramid_taps: Sequence[torch.Tensor],
        coarse_dec_feat: torch.Tensor,
        coarse_metric_z: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            rgb_frames: [B, C_frames, 3, H, W]
            pyramid_taps: list of 4 tensors [B, Tp, Hp, Wp, 1408] (each tubelet covers 2 frames)
            coarse_dec_feat: [B, C_frames, Hp, Wp, 1280] decoded D4RT grid tokens
            coarse_metric_z: [B, C_frames, 1, Hp, Wp] positive metric depth in meters from D4RT xyz_head

        Returns:
            full_depth_m: [B, C_frames, H, W] sharp metric depth in meters
        """
        B, Cf, _, H, W = rgb_frames.shape
        _, Tp, Hp, Wp, _ = pyramid_taps[0].shape
        N = B * Cf
        dtype = coarse_dec_feat.dtype

        tap_2d_list: list[torch.Tensor] = []
        for proj, tap in zip(self.tap_projs, pyramid_taps):
            # Repeat each 2-frame tubelet feature to match per-frame resolution Cf = 2 * Tp
            tap_f = tap.repeat_interleave(Cf // Tp, dim=1).reshape(N, Hp, Wp, -1).permute(0, 3, 1, 2).contiguous()
            tap_2d_list.append(proj(tap_f.to(dtype)))
        pyr_feat = torch.cat(tap_2d_list, dim=1)  # [N, feat_dim, 16, 16]

        log_z_coarse = torch.log(coarse_metric_z.reshape(N, 1, Hp, Wp).clamp(min=0.08, max=50.0)).to(dtype)
        dec_2d = coarse_dec_feat.reshape(N, Hp, Wp, -1).permute(0, 3, 1, 2).contiguous()
        d_feat = self.dec_proj(torch.cat([dec_2d, log_z_coarse], dim=1))  # [N, feat_dim, 16, 16]

        f16 = torch.cat([pyr_feat, d_feat], dim=1)
        f64 = self.up1(F.interpolate(f16, scale_factor=4.0, mode="bilinear", align_corners=False))
        f_full = F.interpolate(f64, size=(H, W), mode="bilinear", align_corners=False)

        rgb_flat = rgb_frames.reshape(N, 3, H, W).to(dtype)
        rgb_f = self.rgb_guide(rgb_flat)
        base_log_z = F.interpolate(log_z_coarse, size=(H, W), mode="bilinear", align_corners=False)

        delta_log_z = 0.5 * torch.tanh(self.head_full(torch.cat([f_full, rgb_f, base_log_z], dim=1)))
        full_z = torch.exp((base_log_z + delta_log_z).float()).clamp(0.05, 80.0)
        return full_z.view(B, Cf, H, W)


class UnifiedD4RTPointDecoder(nn.Module):
    """Unified Arbitrary-Horizon Point Query & Full-Res Metric Depth Module."""

    def __init__(
        self,
        enc_dim: int = 1408,
        dec_dim: int = 1280,
        num_layers: int = 8,
        num_heads: int = 16,
        mlp_ratio: float = 3.5,
        image_hw: tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.dec_dim = dec_dim
        self.image_hw = image_hw

        self.query_embedder = ArbitraryHorizonQueryEmbedder(hidden_dim=dec_dim)
        self.decoder = D4RTIndependentDecoder(hidden_dim=dec_dim, num_layers=num_layers, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.heads = D4RTPointHeads(hidden_dim=dec_dim)
        self.depth_upsampler = PyramidGuidedDepthUpsampler(enc_dim=enc_dim, dec_dim=dec_dim)

    def query_points(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t_src_phys: torch.Tensor,
        t_tgt_phys: torch.Tensor,
        t_cam_phys: torch.Tensor,
        memory_kv: torch.Tensor,
        K_px: torch.Tensor,
        metric_scale_factor: torch.Tensor | None = None,
        T_wc_at_cam: torch.Tensor | None = None,
        src_images: torch.Tensor | None = None,
        precomputed_patches: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Query arbitrary 4D points across any frame horizon.

        Returns predictions in both reference camera frame (`xyz_cam`) and unified world SE(3) (`xyz_world`).
        """
        dtype = memory_kv.dtype
        q_tok = self.query_embedder(
            u=u,
            v=v,
            t_src_phys=t_src_phys,
            t_tgt_phys=t_tgt_phys,
            t_cam_phys=t_cam_phys,
            K_px=K_px,
            src_images=src_images,
            precomputed_patches=precomputed_patches,
            image_hw=self.image_hw,
            dtype=dtype,
        )
        decoded = self.decoder(q_tok, memory_kv)
        out = self.heads(decoded)

        xyz_cam = out["xyz_3d"].float()  # [B, Nq, 3]
        if metric_scale_factor is not None:
            xyz_cam = xyz_cam * metric_scale_factor.float()

        out["xyz_cam"] = xyz_cam
        out["decoded_feat"] = decoded
        out["dynamic_prob"] = torch.sigmoid(out["dynamic_logits"].float())
        if T_wc_at_cam is not None:
            # T_wc_at_cam: [B, Nq, 4, 4] or [B, 4, 4]
            if T_wc_at_cam.ndim == 3:
                out["xyz_world"] = transform_points(T_wc_at_cam.float(), xyz_cam)
            else:
                R = T_wc_at_cam[..., :3, :3].float()
                t = T_wc_at_cam[..., :3, 3].float()
                out["xyz_world"] = (R @ xyz_cam.unsqueeze(-1)).squeeze(-1) + t
        return out

    def decode_chunk_depth_and_dyn_mask(
        self,
        rgb_chunk: torch.Tensor,
        chunk_frame_times: torch.Tensor,
        pyramid_taps: Sequence[torch.Tensor],
        memory_kv: torch.Tensor,
        K_px: torch.Tensor,
        hand_uv_norm: torch.Tensor | None = None,
        hand_vis_prob: torch.Tensor | None = None,
        grid_hw: tuple[int, int] = (16, 16),
    ) -> dict[str, torch.Tensor]:
        """Self-query 16x16 grid per frame via D4RT Point Decoder -> Full-Res Metric Depth & Dynamic Mask."""
        B, Cf, _, H, W = rgb_chunk.shape
        Hp, Wp = grid_hw
        S = Hp * Wp
        device = rgb_chunk.device

        ys = (torch.arange(Hp, device=device, dtype=torch.float32) + 0.5) / float(Hp)
        xs = (torch.arange(Wp, device=device, dtype=torch.float32) + 0.5) / float(Wp)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        u_grid = gx.reshape(1, 1, S).expand(B, Cf, S).reshape(B, Cf * S)
        v_grid = gy.reshape(1, 1, S).expand(B, Cf, S).reshape(B, Cf * S)
        t_grid = chunk_frame_times.float().unsqueeze(-1).expand(B, Cf, S).reshape(B, Cf * S)

        # Build per-query source image lookup efficiently across Cf frames
        # Do frame-wise batching inside extract_local_patches by reshaping (B*Cf, S)
        q_list: list[torch.Tensor] = []
        dtype = memory_kv.dtype
        for f_i in range(Cf):
            uf = gx.reshape(1, S).expand(B, S)
            vf = gy.reshape(1, S).expand(B, S)
            tf = chunk_frame_times[:, f_i : f_i + 1].float().expand(B, S)
            qf = self.query_embedder(
                u=uf,
                v=vf,
                t_src_phys=tf,
                t_tgt_phys=tf,
                t_cam_phys=tf,
                K_px=K_px,
                src_images=rgb_chunk[:, f_i],
                image_hw=self.image_hw,
                dtype=dtype,
            )
            q_list.append(qf)
        q_all = torch.cat(q_list, dim=1)  # [B, Cf * S, 1280]

        dec_all = self.decoder(q_all, memory_kv)  # [B, Cf * S, 1280]
        heads_out = self.heads(dec_all)

        xyz_grid = heads_out["xyz_3d"].float().reshape(B, Cf, Hp, Wp, 3)
        # Positive metric depth z (in meters)
        coarse_z = F.softplus(xyz_grid[..., 2] + 0.5).clamp(0.08, 50.0).unsqueeze(2)  # [B, Cf, 1, Hp, Wp]

        full_depth = self.depth_upsampler(
            rgb_frames=rgb_chunk,
            pyramid_taps=pyramid_taps,
            coarse_dec_feat=dec_all.reshape(B, Cf, Hp, Wp, self.dec_dim),
            coarse_metric_z=coarse_z,
        )  # [B, Cf, H, W]

        # Dynamic foreground mask per 2-frame tubelet [B, Tp, S] for cleaning Tier-3 Static Map:
        # Combines learned dynamic_head prediction + geometric proximity to visible 2D hand joints!
        dyn_pred = torch.sigmoid(heads_out["dynamic_logits"].float()).reshape(B, Cf, S)
        if hand_uv_norm is not None and hand_vis_prob is not None:
            # Build soft Gaussian mask around predicted 2D hand joints so moving hands NEVER pollute Tier-3!
            grid_uv = torch.stack([gx.reshape(S), gy.reshape(S)], dim=-1).view(1, 1, 1, S, 2)  # [1,1,1,S,2]
            h_uv = hand_uv_norm.float().reshape(B, Cf, 42, 1, 2)
            dist2 = ((grid_uv - h_uv) ** 2).sum(dim=-1)  # [B, Cf, 42, S]
            # Per-side visibility [B, Cf, 2] -> [B, Cf, 42, 1]
            vis_42 = hand_vis_prob.float().repeat_interleave(21, dim=-1).unsqueeze(-1)
            hand_occ = (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * vis_42).max(dim=2).values  # [B, Cf, S]
            dyn_frame = torch.maximum(dyn_pred, hand_occ)
        else:
            dyn_frame = dyn_pred

        Tp = pyramid_taps[0].shape[1]
        dyn_tubelet = dyn_frame.reshape(B, Tp, Cf // Tp, S).max(dim=2).values  # [B, Tp, S]
        return {
            "full_depth": full_depth,          # [B, Cf, H, W] meters
            "coarse_xyz": xyz_grid,            # [B, Cf, Hp, Wp, 3] meters
            "dyn_tubelet_mask": dyn_tubelet,   # [B, Tp, S] in [0, 1]
        }
