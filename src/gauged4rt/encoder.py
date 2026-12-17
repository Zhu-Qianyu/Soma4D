"""Module 1: Chunk-Causal 4D Encoder built cleanly on Open-D4RT ViT-g.

Key properties:
- Parameter names match Open-D4RT ViT-g (`opend4rt32_model.pt`) 1-to-1 for zero-loss loading.
- Even blocks (`local`): per-tubelet spatial attention [B*Tp, Hp*Wp, C] (inherently causal).
- Odd blocks (`global`): FlashAttention (`F.scaled_dot_product_attention`) with:
    * Chunk-Causal temporal mask (bidirectional within C-frame chunk, causal across chunks)
    * Continuous log-time 1D-RoPE (replaces fixed 0..31 frame index dependence)
    * Optional stochastic historical token eviction during training
- Multi-scale feature pyramid taps at layers (9, 19, 29, 39) for sharp finger/depth decoding.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import apply_1d_temporal_rope, log_time_offset


def sinusoidal_2d_flat_embedding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    """Exact sinusoidal embedding matching upstream D4RT spatial token basis."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    div = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
    emb = torch.zeros((length, dim), device=device, dtype=torch.float32)
    emb[:, 0::2] = torch.sin(pos * div)
    emb[:, 1::2] = torch.cos(pos * div)
    return emb


class D4RTSelfAttentionBlock(nn.Module):
    """Pre-norm ViT block preserving exact upstream `nn.MultiheadAttention` parameter layout
    while executing fast SDPA / FlashAttention-2 with optional 1D-RoPE and causal masking."""

    def __init__(self, hidden_dim: int = 1408, num_heads: int = 16, mlp_ratio: float = 6144.0 / 1408.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        ff_dim = int(math.ceil(hidden_dim * mlp_ratio))

        self.norm_attn = nn.LayerNorm(hidden_dim)
        # Keep nn.MultiheadAttention submodule so state_dict keys (`attn.in_proj_weight`, etc.) match 100%
        self.attn = nn.MultiheadAttention(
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

    def forward(
        self,
        tokens: torch.Tensor,
        token_times: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        use_temporal_rope: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            tokens: [B, N, C]
            token_times: [B, N] continuous log-scaled frame timestamps (for odd global blocks)
            attn_mask: [B, 1, N, N] boolean mask (True = allowed to attend)
            use_temporal_rope: whether to apply continuous 1D temporal RoPE
        """
        B, N, C = tokens.shape
        x_norm = self.norm_attn(tokens)
        qkv = F.linear(x_norm, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, D]
        k = k.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        if use_temporal_rope and token_times is not None:
            q, k = apply_1d_temporal_rope(q, k, token_times, token_times, rope_fraction=0.25)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, C)
        attn_out = self.attn.out_proj(attn_out)

        x = tokens + attn_out
        x = x + self.ff(self.norm_ff(x))
        return x


class ChunkCausalD4RTEncoder(nn.Module):
    """Streaming-ready Chunk-Causal ViT-g 4D Encoder with Multi-Scale Feature Pyramid."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 1408,
        num_layers: int = 40,
        num_heads: int = 16,
        mlp_ratio: float = 6144.0 / 1408.0,
        patch_size_t_h_w: tuple[int, int, int] = (2, 16, 16),
        chunk_frames: int = 8,
        tap_layers: Sequence[int] = (9, 19, 29, 39),
        use_grad_ckpt: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.patch_size_t_h_w = patch_size_t_h_w
        self.chunk_frames = chunk_frames
        self.tap_layers = tuple(tap_layers)
        self.use_grad_ckpt = use_grad_ckpt

        self.patch_embed = nn.Conv3d(
            in_channels=in_channels,
            out_channels=hidden_dim,
            kernel_size=patch_size_t_h_w,
            stride=patch_size_t_h_w,
        )
        self.blocks = nn.ModuleList(
            [D4RTSelfAttentionBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Aspect ratio conditioning token (matches upstream Open-D4RT)
        self.aspect_ratio_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def build_chunk_causal_mask(
        tp: int,
        spatial_tokens: int,
        tubelets_per_chunk: int,
        batch_size: int,
        has_extra_token: bool,
        stochastic_evict_prob: float,
        training: bool,
        device: torch.device,
    ) -> torch.Tensor:
        """Build [B, 1, N_tot, N_tot] boolean attention mask (True = attend).

        - Intra-chunk tokens attend bidirectionally.
        - Inter-chunk tokens attend strictly causally (chunk_q >= chunk_k).
        - During training, past chunk visual tokens are randomly dropped with
          `stochastic_evict_prob` to simulate Tri-Tier KV memory eviction.
        """
        n_vid = tp * spatial_tokens
        t_idx = torch.arange(tp, device=device).repeat_interleave(spatial_tokens)
        chunk_id = t_idx // max(1, tubelets_per_chunk)  # [n_vid]

        causal = chunk_id.unsqueeze(1) >= chunk_id.unsqueeze(0)  # [n_vid, n_vid]
        mask = causal.unsqueeze(0).expand(batch_size, -1, -1).clone()

        if training and stochastic_evict_prob > 0.0 and tp > tubelets_per_chunk:
            past_diff_chunk = chunk_id.unsqueeze(1) > chunk_id.unsqueeze(0)  # [n_vid, n_vid]
            keep_key = torch.rand((batch_size, 1, n_vid), device=device) >= stochastic_evict_prob
            # Always keep at least chunk 0's first tubelet so attention rows are never empty
            keep_key[:, :, :spatial_tokens] = True
            mask = torch.where(past_diff_chunk.unsqueeze(0), mask & keep_key, mask)

        if has_extra_token:
            n_tot = n_vid + 1
            full = torch.ones((batch_size, n_tot, n_tot), dtype=torch.bool, device=device)
            full[:, :n_vid, :n_vid] = mask
            # Prevent extra aspect token from leaking future chunks backwards:
            # extra token only attends to chunk 0 (invariant metadata)
            full[:, n_vid, :n_vid] = (chunk_id == 0).unsqueeze(0)
            mask = full

        return mask.unsqueeze(1)  # [B, 1, N_tot, N_tot]

    def forward(
        self,
        video: torch.Tensor,
        frame_timestamps: torch.Tensor,
        aspect_ratio: torch.Tensor | None = None,
        causal_chunks: bool = True,
        stochastic_evict_prob: float = 0.4,
    ) -> dict[str, torch.Tensor]:
        """Encode video chunks into shift-invariant 4D features + multi-scale pyramid.

        Args:
            video: [B, T, 3, H, W] in [0, 1], T divisible by patch_t=2.
            frame_timestamps: [B, T] true physical frame indices (can span 0..10000!).
            aspect_ratio: [B, 1] or [B] original W/H ratio.
            causal_chunks: enable chunk-causal attention across chunks.
            stochastic_evict_prob: historical token drop probability during training.

        Returns:
            dict with:
                `tokens`: [B, Tp, Hp*Wp, C] final normalized encoder features
                `pyramid`: list of 4 tensors [B, Tp, Hp, Wp, C] from tap layers
                `tubelet_times`: [B, Tp] center physical frame index of each 2-frame tubelet
                `grid_hw`: (Hp, Wp) tuple
        """
        B, T, _, H, W = video.shape
        pt = self.patch_size_t_h_w[0]
        if T % pt != 0:
            raise ValueError(f"T={T} must be divisible by temporal tubelet size {pt}")

        x = self.patch_embed(video.permute(0, 2, 1, 3, 4))  # [B, C, Tp, Hp, Wp]
        _, C, Tp, Hp, Wp = x.shape
        S = Hp * Wp
        n_vid = Tp * S

        # Frame-shift-invariant spatial sinusoidal PE (identical across every tubelet!)
        spatial_pe = sinusoidal_2d_flat_embedding(S, C, video.device).to(x.dtype)
        vid_tokens = x.permute(0, 2, 3, 4, 1).reshape(B, Tp, S, C) + spatial_pe.view(1, 1, S, C)
        vid_tokens = vid_tokens.reshape(B, n_vid, C)

        # Tubelet physical timestamps (average of pairs of frames) -> log-time for 1D-RoPE
        t_pairs = frame_timestamps.float().reshape(B, Tp, pt).mean(dim=-1)  # [B, Tp]
        # Relative to episode/stream anchor t0 for continuous log-RoPE
        t_rel_log = log_time_offset(t_pairs - t_pairs[:, 0:1], tau0=float(self.chunk_frames))
        tok_times = t_rel_log.repeat_interleave(S, dim=1)  # [B, n_vid]

        if aspect_ratio is None:
            ar = torch.ones((B, 1), dtype=vid_tokens.dtype, device=video.device)
        else:
            ar = aspect_ratio.to(device=video.device, dtype=vid_tokens.dtype).view(B, 1)
        extra_tok = self.aspect_ratio_proj(ar).unsqueeze(1)  # [B, 1, C]
        tok_times_ext = torch.cat([tok_times, torch.zeros((B, 1), device=video.device)], dim=1)

        tubelets_per_chunk = max(1, self.chunk_frames // pt)
        attn_mask = None
        if causal_chunks and Tp > tubelets_per_chunk:
            attn_mask = self.build_chunk_causal_mask(
                tp=Tp,
                spatial_tokens=S,
                tubelets_per_chunk=tubelets_per_chunk,
                batch_size=B,
                has_extra_token=True,
                stochastic_evict_prob=stochastic_evict_prob,
                training=self.training,
                device=video.device,
            )

        pyramid: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            is_local = (idx % 2 == 0)
            if is_local:
                loc_in = vid_tokens.reshape(B * Tp, S, C)
                if self.use_grad_ckpt and self.training:
                    loc_out = checkpoint(block, loc_in, None, None, False, use_reentrant=False)
                else:
                    loc_out = block(loc_in, None, None, False)
                vid_tokens = loc_out.reshape(B, n_vid, C)
            else:
                merged = torch.cat([vid_tokens, extra_tok], dim=1)
                if self.use_grad_ckpt and self.training:
                    merged = checkpoint(block, merged, tok_times_ext, attn_mask, True, use_reentrant=False)
                else:
                    merged = block(merged, tok_times_ext, attn_mask, True)
                vid_tokens = merged[:, :n_vid].contiguous()
                extra_tok = merged[:, n_vid:].contiguous()

            if idx in self.tap_layers:
                tap_feat = vid_tokens if idx < self.num_layers - 1 else self.final_norm(vid_tokens)
                pyramid.append(tap_feat.reshape(B, Tp, Hp, Wp, C))

        out_tokens = self.final_norm(vid_tokens).reshape(B, Tp, S, C)
        return {
            "tokens": out_tokens,
            "pyramid": pyramid,
            "tubelet_times": t_pairs,
            "grid_hw": (Hp, Wp),
        }
