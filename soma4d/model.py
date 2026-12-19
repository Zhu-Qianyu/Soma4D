"""Soma4D-0 model, Block-Causal Encoding, Checkpoint Loader, and Training Loss.

Maintains 100% parameter-name parity (`strict=True`) with Soma4D-0 checkpoints
(`ckpt_step05000.pt`) while removing all legacy ablation clutter:
- Exact 17x17 block-causal spatiotemporal encoder (`[6 persistent anchors | 10 causal live slots]`)
  and matching block-causal query decoder (zero future-frame leakage).
- Zero-MLP differentiable closed-form Swing-IK directly from D4RT's queried 3D hand joints
  (plus a tiny 28K-param linear readout `exist_beta_head` for hand existence & shape betas).
- Closed-form universal camera calibration, Euler-homogeneous bone-length metric scale gauge,
  closed-form 3x3 unit-ray wrist unification, and static-point Kabsch SE(3) world poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .backbone import PretrainedOpenD4RT, sinusoidal_position_embedding
from .camera import (
    UCPEQueryAdapter,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from .ik import (
    OPENPOSE21_PARENTS,
    compute_mano_rest_op21,
    differentiable_swing_ik,
    differentiable_weighted_kabsch_se3,
    rot6d_to_matrix,
)
from .mano import BimanualMANO

LOG_S_MIN: float = math.log(0.22)
LOG_S_MAX: float = math.log(1.25)
LOG_S_PRIOR: float = math.log(0.40)


@dataclass
class Soma4DConfig:
    """Configuration for Soma4D training and inference."""

    clip_frames: int = 32
    image_hw: tuple[int, int] = (256, 256)
    static_grid_size: int = 8
    num_anchor_tubelets: int = 6
    refine_hand_with_rgb_patch: bool = True
    use_grad_ckpt: bool = True
    mano_dir: str | None = None
    use_ucpe_rays: bool = True
    pinhole_only_cam: bool = False
    hard_solve_ik: bool = True
    s_max: float = 1.25
    use_causal_decoder: bool = True
    temporal_uv_prop_prob: float = 0.35
    rollover_aug_prob: float = 0.50
    temporal_vel_weight: float = 1.0

    @classmethod
    def final(cls, mano_dir: str | None = None, use_grad_ckpt: bool = False) -> "Soma4DConfig":
        """Canonical Soma4D-0 preset (256x256, Zero-MLP Swing-IK, All-32f Block-Causal)."""
        return cls(mano_dir=mano_dir, use_grad_ckpt=use_grad_ckpt)


def build_anchor_causal_token_mask(
    num_tubelets: int = 16,
    tokens_per_tubelet: int = 256,
    num_anchor_tubelets: int = 6,
    device: torch.device = torch.device("cpu"),
    rollover_cut_slot: int | None = None,
    rollover_keep_slots: int = 1,
    drop_anchor_slots: tuple[int, ...] = (),
) -> torch.Tensor:
    """Build `[1 + N_vid, 1 + N_vid]` boolean SDPA mask for `[extra, slot_0 .. slot_15]`."""
    total = 1 + num_tubelets * tokens_per_tubelet
    blk_id = torch.zeros((total,), device=device, dtype=torch.long)
    for k in range(num_tubelets):
        s0 = 1 + k * tokens_per_tubelet
        blk_id[s0 : s0 + tokens_per_tubelet] = 1 + k
    mask = blk_id.unsqueeze(1) >= blk_id.unsqueeze(0)

    if rollover_cut_slot is not None:
        drop_s = int(num_anchor_tubelets)
        drop_e = max(drop_s, int(rollover_cut_slot) - max(1, int(rollover_keep_slots)))
        if drop_e > drop_s:
            q_after = blk_id >= (1 + int(rollover_cut_slot))
            k_flushed = (blk_id >= (1 + drop_s)) & (blk_id < (1 + drop_e))
            mask = mask & (~(q_after.unsqueeze(1) & k_flushed.unsqueeze(0)))

    for a_sl in drop_anchor_slots:
        a_blk = 1 + int(a_sl)
        mask = mask & (~((blk_id != a_blk).unsqueeze(1) & (blk_id == a_blk).unsqueeze(0)))
    return mask


def build_decoder_causal_mask(
    query_times: torch.Tensor,
    num_tubelets: int = 16,
    tokens_per_tubelet: int = 256,
    rollover_cut_slot: int | None = None,
    rollover_keep_slots: int = 1,
    num_anchor_tubelets: int = 6,
    drop_anchor_slots: tuple[int, ...] = (),
) -> torch.Tensor:
    """Build `[B, 1, Nq, num_tubelets * tokens_per_tubelet + 1]` block-causal decoder SDPA mask."""
    dev = query_times.device
    q_slot = (query_times // 2).clamp(0, num_tubelets - 1)
    vid_slots = torch.arange(num_tubelets, device=dev, dtype=torch.long).repeat_interleave(tokens_per_tubelet)
    mem_slots = torch.cat([vid_slots, torch.tensor([-1], device=dev, dtype=torch.long)], dim=0)
    mask = mem_slots.view(1, 1, 1, -1) <= q_slot.unsqueeze(1).unsqueeze(-1)

    if rollover_cut_slot is not None:
        drop_s = int(num_anchor_tubelets)
        drop_e = max(drop_s, int(rollover_cut_slot) - max(1, int(rollover_keep_slots)))
        if drop_e > drop_s:
            q_after = (q_slot >= int(rollover_cut_slot)).unsqueeze(1).unsqueeze(-1)
            k_flushed = ((mem_slots >= drop_s) & (mem_slots < drop_e)).view(1, 1, 1, -1)
            mask = mask & (~(q_after & k_flushed))

    for a_sl in drop_anchor_slots:
        a_i = int(a_sl)
        mask = mask & (~((q_slot != a_i).unsqueeze(1).unsqueeze(-1) & (mem_slots == a_i).view(1, 1, 1, -1)))
    return mask


def encode_video_anchor_causal(
    d4rt: PretrainedOpenD4RT,
    video: torch.Tensor,
    aspect_ratio: torch.Tensor | None = None,
    num_anchor_tubelets: int = 6,
    rollover_cut_slot: int | None = None,
    rollover_keep_slots: int = 1,
    drop_anchor_slots: tuple[int, ...] = (),
) -> torch.Tensor:
    """Parallel 32-frame block-causal video encoding matching incremental KV-cache streaming."""
    B = video.shape[0]
    device = video.device
    enc = d4rt.encoder

    ar = (
        torch.ones((B, 1), dtype=video.dtype, device=device)
        if aspect_ratio is None
        else aspect_ratio.to(device=device, dtype=video.dtype).reshape(B, 1)
    )
    extra = d4rt.aspect_ratio_proj(ar).unsqueeze(1)

    x = enc.patch_embed(video.permute(0, 2, 1, 3, 4))
    _, c, tp, hp, wp = x.shape
    s = hp * wp
    n_vid = tp * s
    video_tokens = x.flatten(2).transpose(1, 2)
    pos = sinusoidal_position_embedding(n_vid, enc.hidden_dim, device).to(video_tokens.dtype)
    video_tokens = video_tokens + pos.unsqueeze(0)

    attn_mask = build_anchor_causal_token_mask(
        num_tubelets=tp,
        tokens_per_tubelet=s,
        num_anchor_tubelets=num_anchor_tubelets,
        device=device,
        rollover_cut_slot=rollover_cut_slot,
        rollover_keep_slots=rollover_keep_slots,
        drop_anchor_slots=drop_anchor_slots,
    )

    def _odd_block_causal(blk: nn.Module, merged_tok: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, ch = merged_tok.shape
        x_norm = blk.norm_attn(merged_tok)
        qkv = F.linear(x_norm, blk.attn.in_proj_weight, blk.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(bsz, n_tok, blk.num_heads, blk.head_dim).transpose(1, 2)
        k = k.reshape(bsz, n_tok, blk.num_heads, blk.head_dim).transpose(1, 2)
        v = v.reshape(bsz, n_tok, blk.num_heads, blk.head_dim).transpose(1, 2)
        if bsz <= 4:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            attn_out = torch.cat(
                [F.scaled_dot_product_attention(q[i : i + 4], k[i : i + 4], v[i : i + 4], attn_mask=attn_mask) for i in range(0, bsz, 4)],
                dim=0,
            )
        out = attn_out.transpose(1, 2).reshape(bsz, n_tok, ch)
        h = merged_tok + blk.attn.out_proj(out)
        return h + blk.ff(blk.norm_ff(h))

    for idx, block in enumerate(enc.blocks):
        if idx % 2 == 0:
            loc = video_tokens.reshape(B * tp, s, c)
            loc = checkpoint(block, loc, use_reentrant=False) if (enc.use_grad_ckpt and enc.training) else block(loc)
            video_tokens = loc.reshape(B, n_vid, c)
        else:
            merged = torch.cat([extra, video_tokens], dim=1)
            merged = (
                checkpoint(_odd_block_causal, block, merged, use_reentrant=False)
                if (enc.use_grad_ckpt and enc.training)
                else _odd_block_causal(block, merged)
            )
            extra = merged[:, :1].contiguous()
            video_tokens = merged[:, 1:].contiguous()

    encoded = enc.final_norm(torch.cat([video_tokens, extra], dim=1))
    return d4rt.memory_proj(encoded)


class Soma4DModel(nn.Module):
    """Soma4D-0 model for 32-frame training and streaming reconstruction."""

    model_name = "Soma4D-0"

    def __init__(self, cfg: Soma4DConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Soma4DConfig.final()
        self.num_anchor_tubelets = self.cfg.num_anchor_tubelets
        hidden_dim = 1280

        # Exact module names preserved for strict=True checkpoint compatibility
        self.d4rt = PretrainedOpenD4RT(clip_frames=self.cfg.clip_frames, use_grad_ckpt=self.cfg.use_grad_ckpt)
        self.hand_joint_embed = nn.Parameter(torch.randn(2, 21, hidden_dim) * 0.02)
        self.ucpe = UCPEQueryAdapter(hidden_dim=hidden_dim)
        self.mano = BimanualMANO(mano_dir=self.cfg.mano_dir)

        if self.cfg.hard_solve_ik:
            self.mano_mlp: nn.Sequential | None = None
            self.register_buffer(
                "mano_rest_op21",
                compute_mano_rest_op21(self.mano, torch.device("cpu")),
                persistent=False,
            )
            self.exist_beta_head: nn.Linear | None = nn.Linear(hidden_dim * 2, 11)
            nn.init.normal_(self.exist_beta_head.weight, std=0.005)
            nn.init.zeros_(self.exist_beta_head.bias)
        else:
            self.exist_beta_head = None
            self.mano_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2 + 63, 512),
                nn.GELU(),
                nn.Linear(512, 16 * 6 + 10 + 1),
            )
            last = self.mano_mlp[-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, std=0.005)
            bias = torch.zeros_like(last.bias)
            for j in range(16):
                bias[j * 6 + 0] = 1.0
                bias[j * 6 + 4] = 1.0
            last.bias.data.copy_(bias)

    def load_opend4rt_pretrained(self, ckpt_path: str | Path) -> dict[str, int]:
        return self.d4rt.load_pretrained(ckpt_path)

    def build_hand_queries(
        self,
        video: torch.Tensor,
        t_tgt: torch.Tensor,
        t_cam: torch.Tensor,
        cam_params: torch.Tensor,
        discovered_uv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qe = self.d4rt.query_embedder
        dtype = qe.uv_proj.weight.dtype
        B, Tq = t_tgt.shape

        tt = t_tgt.clamp(0, qe.max_frames - 1)
        tc = t_cam.clamp(0, qe.max_frames - 1)
        t_emb = (qe.t_src_embed(tt) + qe.t_tgt_embed(tt) + qe.t_cam_embed(tc)).view(B, Tq, 1, 1, -1)
        h_id = self.hand_joint_embed.to(dtype).view(1, 1, 2, 21, -1)
        tok = h_id + t_emb
        if self.cfg.use_ucpe_rays:
            tok = tok + self.ucpe.encode_camera_fov(cam_params, self.cfg.image_hw, dtype).view(B, 1, 1, 1, -1)

        if discovered_uv is not None:
            uv_flat = discovered_uv.reshape(B, Tq * 42, 2)
            u_f = uv_flat[..., 0].clamp(0.0, 1.0)
            v_f = uv_flat[..., 1].clamp(0.0, 1.0)
            t_src_flat = tt.repeat_interleave(42, dim=1)
            uv_tok = qe.uv_proj(qe.uv_encoder(torch.stack([u_f, v_f], dim=-1)).to(dtype))
            patches = qe._extract_local_patches(video, u_f, v_f, t_src_flat).to(dtype)
            visual_tok = (uv_tok + qe.patch_proj(patches)).view(B, Tq, 2, 21, -1)
            tok = tok + visual_tok
            if self.cfg.use_ucpe_rays:
                joint_rays = unproject_universal_rays(discovered_uv, cam_params, self.cfg.image_hw)
                tok = tok + self.ucpe.encode_joint_rays(joint_rays, cam_params, self.cfg.image_hw, dtype)

        return qe.out_norm(tok.reshape(B, Tq * 42, -1))

    def _decode_queries(
        self,
        q_tok: torch.Tensor,
        memory: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cfg.use_grad_ckpt and self.training:
            x = q_tok
            for blk in self.d4rt.decoder.blocks:
                x = (
                    checkpoint(blk, x, memory, attn_mask, use_reentrant=False)
                    if attn_mask is not None
                    else checkpoint(blk, x, memory, use_reentrant=False)
                )
            return self.d4rt.decoder.out_norm(x)
        return self.d4rt.decoder(q_tok, memory, attn_mask=attn_mask)

    def query_hands(
        self,
        video: torch.Tensor,
        memory: torch.Tensor,
        t_tgt: torch.Tensor,
        t_cam: torch.Tensor,
        cam_params: torch.Tensor,
        discovered_uv: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, Tq = t_tgt.shape
        q_tok = self.build_hand_queries(video, t_tgt, t_cam, cam_params=cam_params, discovered_uv=discovered_uv)
        dec = self._decode_queries(q_tok, memory, attn_mask=attn_mask)
        raw = self.d4rt.heads(dec)
        return {
            "decoded": dec.view(B, Tq, 2, 21, -1),
            "xyz_3d": raw["xyz_3d"].float().view(B, Tq, 2, 21, 3),
            "uv_2d": raw["uv_2d"].float().view(B, Tq, 2, 21, 2),
            "vis_logits": raw["visibility"].float().view(B, Tq, 2, 21),
            "conf_logits": raw["confidence"].float().view(B, Tq, 2, 21),
        }

    def forward(
        self,
        video: torch.Tensor,
        aspect_ratio: torch.Tensor | None = None,
        ref_cam_idx: int = 0,
        known_cam_params: torch.Tensor | None = None,
        known_cam_mask: torch.Tensor | None = None,
        extra_scene_queries: dict[str, torch.Tensor] | None = None,
        frame_indices: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        B, T, _, H, W = video.shape
        device = video.device
        use_causal_dec = self.cfg.use_causal_decoder
        num_tubelets = T // 2
        tok_per_tub = (H // 16) * (W // 16)

        # Training-only simulated KV rollover + sparse anchor augmentation
        rollover_cut_slot: int | None = None
        rollover_keep_slots: int = 1
        drop_anchor_slots: tuple[int, ...] = ()
        if (
            self.training
            and use_causal_dec
            and self.cfg.rollover_aug_prob > 0.0
            and num_tubelets >= self.num_anchor_tubelets + 4
        ):
            if float(torch.rand((), device=device).item()) < self.cfg.rollover_aug_prob:
                lo_cut = self.num_anchor_tubelets + 2
                hi_cut = num_tubelets - 2
                rollover_cut_slot = int(torch.randint(lo_cut, max(lo_cut + 1, hi_cut), (1,), device=device).item())
                u_keep = float(torch.rand((), device=device).item())
                rollover_keep_slots = 1 if u_keep < 0.35 else (2 if u_keep < 0.60 else (3 if u_keep < 0.80 else 4))
            if float(torch.rand((), device=device).item()) < 0.35 and self.num_anchor_tubelets > 1:
                n_act_anc = int(torch.randint(1, self.num_anchor_tubelets, (1,), device=device).item())
                ref_slot = int(ref_cam_idx) // 2
                drop_anchor_slots = tuple(
                    a for a in range(n_act_anc, self.num_anchor_tubelets) if a != 0 and a != ref_slot
                )

        memory = encode_video_anchor_causal(
            self.d4rt,
            video,
            aspect_ratio=aspect_ratio,
            num_anchor_tubelets=self.num_anchor_tubelets,
            rollover_cut_slot=rollover_cut_slot,
            rollover_keep_slots=rollover_keep_slots,
            drop_anchor_slots=drop_anchor_slots,
        )

        t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        t_ref = torch.full((B, T), int(ref_cam_idx), device=device, dtype=torch.long)
        t_prev = (t_all - 2).clamp(min=0)

        # Static 8x8 scene grid queries in self, ref, and prev camera frames
        G = self.cfg.static_grid_size
        Ng = G * G
        lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        u_grid = gx.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
        v_grid = gy.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
        ts_grid = t_all.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)
        tref_grid = t_ref.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)
        tprev_grid = t_prev.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)

        q_stat_self = self.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, ts_grid)
        q_stat_ref = self.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, tref_grid)
        q_stat_prev = self.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, tprev_grid)

        if use_causal_dec:
            dec_mask_kw = dict(
                rollover_cut_slot=rollover_cut_slot,
                rollover_keep_slots=rollover_keep_slots,
                num_anchor_tubelets=self.num_anchor_tubelets,
                drop_anchor_slots=drop_anchor_slots,
            )
            m_stat_self = build_decoder_causal_mask(ts_grid[:1], num_tubelets, tok_per_tub, **dec_mask_kw)
            m_stat_ref = build_decoder_causal_mask(torch.maximum(ts_grid[:1], tref_grid[:1]), num_tubelets, tok_per_tub, **dec_mask_kw)
            m_stat_prev = build_decoder_causal_mask(torch.maximum(ts_grid[:1], tprev_grid[:1]), num_tubelets, tok_per_tub, **dec_mask_kw)
        else:
            dec_mask_kw = {}
            m_stat_self = m_stat_ref = m_stat_prev = None

        out_self = self.d4rt.heads(self._decode_queries(q_stat_self, memory, attn_mask=m_stat_self))
        out_ref = self.d4rt.heads(self._decode_queries(q_stat_ref, memory, attn_mask=m_stat_ref))
        out_prev = self.d4rt.heads(self._decode_queries(q_stat_prev, memory, attn_mask=m_stat_prev))

        p_self_raw = out_self["xyz_3d"].float().reshape(B, T, Ng, 3)
        p_ref_raw = out_ref["xyz_3d"].float().reshape(B, T, Ng, 3)
        p_prev_raw = out_prev["xyz_3d"].float().reshape(B, T, Ng, 3)
        conf_self = torch.sigmoid(out_self["confidence"].float()).reshape(B, T, Ng)
        conf_ref_logits = out_ref["confidence"].float().reshape(B, T, Ng)
        conf_ref = torch.sigmoid(conf_ref_logits)
        conf_prev = torch.sigmoid(out_prev["confidence"].float()).reshape(B, T, Ng)
        disp_self = out_self["displacement"].float().reshape(B, T, Ng, 3)
        uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)
        static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))

        if known_cam_params is not None and known_cam_mask is None:
            cam_params_boot = known_cam_params.to(device).float()
        else:
            cam_params_boot = estimate_universal_camera_from_queries(
                p_self_raw.reshape(B, -1, 3),
                uv_stat.reshape(B, -1, 2),
                (conf_self * static_motion_gate).reshape(B, -1),
                aspect_ratio,
                self.cfg.image_hw,
                pinhole_only=self.cfg.pinhole_only_cam,
            )
            if known_cam_params is not None and known_cam_mask is not None:
                km = known_cam_mask.to(device).bool().view(B, 1)
                cam_params_boot = torch.where(km, known_cam_params.to(device).float(), cam_params_boot)

        if use_causal_dec:
            m_hand_self = build_decoder_causal_mask(t_all[:1].repeat_interleave(42, dim=1), num_tubelets, tok_per_tub, **dec_mask_kw)
            m_hand_ref = build_decoder_causal_mask(
                torch.maximum(t_all[:1], t_ref[:1]).repeat_interleave(42, dim=1), num_tubelets, tok_per_tub, **dec_mask_kw
            )
        else:
            m_hand_self = m_hand_ref = None

        cam_p_det = cam_params_boot.detach()
        h_cam_p1 = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_det, attn_mask=m_hand_self)
        if self.cfg.refine_hand_with_rgb_patch:
            uv_seed = h_cam_p1["uv_2d"]
            if self.training and self.cfg.temporal_uv_prop_prob > 0.0 and T > 2:
                uv_prev1 = torch.cat([uv_seed[:, :1], uv_seed[:, :-1]], dim=1).detach()
                uv_prev2 = torch.cat([uv_seed[:, :2], uv_seed[:, :-2]], dim=1).detach()
                is_odd = (torch.arange(T, device=device) % 2 == 1).view(1, T)
                use_lag2 = is_odd & (torch.rand((B, T), device=device) < 0.5)
                uv_prop = torch.where(use_lag2.view(B, T, 1, 1, 1), uv_prev2, uv_prev1)
                uv_prop_noisy = (uv_prop + 0.015 * torch.randn_like(uv_prop)).clamp(0.0, 1.0)
                use_prev = torch.rand((B, T), device=device) < self.cfg.temporal_uv_prop_prob
                use_prev[:, 0] = False
                if frame_indices is not None:
                    fi = frame_indices.to(device)
                    c1 = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.bool), (fi[:, 1:] - fi[:, :-1]).abs() <= 4], dim=1)
                    c2 = torch.cat([torch.zeros((B, 2), device=device, dtype=torch.bool), (fi[:, 2:] - fi[:, :-2]).abs() <= 6], dim=1)
                    use_prev = use_prev & torch.where(use_lag2, c2, c1)
                else:
                    use_prev[:, : min(T, 2 * self.num_anchor_tubelets + 2)] = False
                uv_seed = torch.where(use_prev.view(B, T, 1, 1, 1), uv_prop_noisy, uv_seed)
            h_cam = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_det, discovered_uv=uv_seed, attn_mask=m_hand_self)
            h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_det, discovered_uv=uv_seed, attn_mask=m_hand_ref)
        else:
            h_cam = h_cam_p1
            h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_det, attn_mask=m_hand_ref)

        h_dec = h_cam["decoded"]
        x_q_cam_raw = h_cam["xyz_3d"]
        x_q_ref_raw = h_ref["xyz_3d"]
        uv_q = h_cam["uv_2d"]
        j_vis = torch.sigmoid(h_cam["vis_logits"]) * torch.sigmoid(h_cam["conf_logits"])

        if self.cfg.hard_solve_ik:
            assert self.exist_beta_head is not None
            eb_raw = self.exist_beta_head(torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :]], dim=-1)).float()
            beta_per_t = 3.0 * torch.tanh(eb_raw[..., :10])
            hand_exist_logits = eb_raw[..., 10]
            hand_prob = torch.sigmoid(hand_exist_logits)
            g_r, p_r = differentiable_swing_ik(x_q_cam_raw, self.mano_rest_op21, w_joints=j_vis, gn_iters=3)
        else:
            assert self.mano_mlp is not None
            x_rel = x_q_cam_raw - x_q_cam_raw[..., 0:1, :]
            rms = x_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
            mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], (x_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)], dim=-1)
            mano_raw = self.mano_mlp(mano_in).float()
            g_r = rot6d_to_matrix(mano_raw[..., :6])
            p_r = rot6d_to_matrix(mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))
            beta_per_t = 3.0 * torch.tanh(mano_raw[..., 96:106])
            hand_exist_logits = mano_raw[..., 106]
            hand_prob = torch.sigmoid(hand_exist_logits)

        w_beta = (hand_prob + 1e-3).unsqueeze(-1)
        betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
        j_mano_local = self.mano(g_r, p_r, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

        # Closed-form universal camera refinement using static + visible hand queries
        if known_cam_params is not None and known_cam_mask is None:
            cam_params = known_cam_params.to(device).float()
        else:
            in_img_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
            all_xyz_cam = torch.cat([p_self_raw.reshape(B, -1, 3), x_q_cam_raw.reshape(B, -1, 3)], dim=1)
            all_uv_cam = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
            all_w_cam = torch.cat([(conf_self * static_motion_gate).reshape(B, -1), (hand_prob.unsqueeze(-1) * j_vis * in_img_soft).reshape(B, -1)], dim=1)
            cam_params = estimate_universal_camera_from_queries(
                all_xyz_cam, all_uv_cam, all_w_cam, aspect_ratio, self.cfg.image_hw, pinhole_only=self.cfg.pinhole_only_cam
            )
            if known_cam_params is not None and known_cam_mask is not None:
                km = known_cam_mask.to(device).bool().view(B, 1)
                cam_params = torch.where(km, known_cam_params.to(device).float(), cam_params)

        k_hat = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)
        k_hat[:, 0, 0], k_hat[:, 1, 1], k_hat[:, 0, 2], k_hat[:, 1, 2], k_hat[:, 2, 2] = (
            cam_params[:, 0], cam_params[:, 1], cam_params[:, 2], cam_params[:, 3], 1.0
        )

        # Euler-homogeneous anatomical bone-length metric scale lock
        log_s_max = math.log(float(self.cfg.s_max))
        parents = list(OPENPOSE21_PARENTS)[1:]
        len_mano = (j_mano_local[..., 1:, :] - j_mano_local[..., parents, :]).norm(dim=-1).clamp(min=1e-3).detach()
        len_d4rt = (x_q_cam_raw[..., 1:, :] - x_q_cam_raw[..., parents, :]).norm(dim=-1).clamp(min=0.025)
        log_ratio = torch.log(len_mano / len_d4rt).clamp(LOG_S_MIN - 0.05, log_s_max + 0.05)
        w_bone = (hand_prob.detach().unsqueeze(-1) * j_vis.detach()[..., 1:]).clamp(min=0.0)
        log_s = ((w_bone * log_ratio).sum(dim=(1, 2, 3)) + 0.35 * LOG_S_PRIOR) / (w_bone.sum(dim=(1, 2, 3)) + 0.35)
        s_metric = torch.exp(log_s.clamp(LOG_S_MIN, log_s_max))

        s5, s4 = s_metric.view(B, 1, 1, 1, 1), s_metric.view(B, 1, 1, 1)
        x_q_cam_metric = x_q_cam_raw * s5
        x_q_ref_metric = x_q_ref_raw * s5
        p_self_metric = p_self_raw * s4
        p_ref_metric = p_ref_raw * s4
        p_prev_metric = p_prev_raw * s4

        # Closed-form 3x3 unit-ray wrist unification
        w_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
        unit_rays_q = unproject_universal_rays(uv_q, cam_params, self.cfg.image_hw)
        t_wrist_cam = unify_mano_wrist_unit_rays(j_mano_local, x_q_cam_metric, unit_rays_q, w_unify)
        j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)
        uv_mano = project_universal_camera(j_mano_cam, cam_params, self.cfg.image_hw)

        # Static-point Kabsch SE(3) poses (long-horizon anchor + short-horizon causal)
        dist2 = ((uv_stat.unsqueeze(3) - uv_q.reshape(B, T, 1, 42, 2)) ** 2).sum(dim=-1)
        h_vis_42 = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, T, 1, 42)
        no_hand_mask = (1.0 - (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * h_vis_42).max(dim=-1).values).clamp(0.02, 1.0)

        w_static = (no_hand_mask * conf_self * conf_ref * static_motion_gate * ((p_self_metric[..., 2] > 0.08) & (p_ref_metric[..., 2].abs() < 40.0)).float()) + 1e-4
        t_wc = differentiable_weighted_kabsch_se3(
            p_self_metric.reshape(B * T, Ng, 3), p_ref_metric.reshape(B * T, Ng, 3), w_static.reshape(B * T, Ng)
        ).view(B, T, 4, 4)
        t_wc[:, ref_cam_idx] = torch.eye(4, device=device, dtype=torch.float32).expand(B, 4, 4)

        w_static_prev = (no_hand_mask * conf_self * conf_prev * static_motion_gate * ((p_self_metric[..., 2] > 0.08) & (p_prev_metric[..., 2].abs() < 40.0)).float()) + 1e-4
        t_prev_c = differentiable_weighted_kabsch_se3(
            p_self_metric.reshape(B * T, Ng, 3), p_prev_metric.reshape(B * T, Ng, 3), w_static_prev.reshape(B * T, Ng)
        ).view(B, T, 4, 4)

        j_mano_world = (j_mano_cam @ t_wc[:, :, :3, :3].unsqueeze(2).transpose(-1, -2)) + t_wc[:, :, :3, 3].view(B, T, 1, 1, 3)

        out: dict[str, Any] = {
            "hard_solve_ik": self.cfg.hard_solve_ik,
            "rollover_cut_slot": rollover_cut_slot,
            "query_xyz_cam": x_q_cam_metric,
            "query_xyz_ref": x_q_ref_metric,
            "query_uv_p1": h_cam_p1["uv_2d"],
            "query_uv": uv_q,
            "query_vis_logits": h_cam["vis_logits"],
            "mano_xyz_local": j_mano_local,
            "mano_xyz_cam": j_mano_cam,
            "mano_xyz_world": j_mano_world,
            "mano_uv": uv_mano,
            "betas": betas_seq,
            "global_R": g_r,
            "pose_R": p_r,
            "hand_exist_logits": hand_exist_logits,
            "s_metric": s_metric,
            "K_px": k_hat,
            "cam_params": cam_params,
            "T_wc": t_wc,
            "T_prev_c": t_prev_c,
            "t_prev_idx": t_prev,
            "static_pts_self": p_self_metric,
            "static_pts_ref": p_ref_metric,
            "static_pts_prev": p_prev_metric,
            "static_weights": w_static,
            "static_weights_prev": w_static_prev,
            "static_conf_ref_logits": conf_ref_logits,
        }
        aux_zero = (
            0.0 * sum(v.mean() for v in out_self.values())
            + 0.0 * sum(v.mean() for v in out_ref.values())
            + 0.0 * sum(v.mean() for v in out_prev.values())
            + 0.0 * (h_cam["xyz_3d"].mean() + h_cam["uv_2d"].mean() + h_cam["vis_logits"].mean() + h_cam["conf_logits"].mean())
            + 0.0 * h_ref["xyz_3d"].mean()
            + 0.0 * sum(p.sum() for p in self.ucpe.parameters())
        )
        if self.mano_mlp is not None:
            aux_zero = aux_zero + 0.0 * sum(p.sum() for p in self.mano_mlp.parameters())
        if self.exist_beta_head is not None:
            aux_zero = aux_zero + 0.0 * sum(p.sum() for p in self.exist_beta_head.parameters())
        out["_aux_zero"] = aux_zero

        if extra_scene_queries is not None:
            sq_tok = self.d4rt.query_embedder(
                video=video,
                u=extra_scene_queries["u"],
                v=extra_scene_queries["v"],
                t_src=extra_scene_queries["idx_src"],
                t_tgt=extra_scene_queries["idx_tgt"],
                t_cam=extra_scene_queries["idx_cam"],
            )
            m_sq = (
                build_decoder_causal_mask(
                    torch.maximum(
                        torch.maximum(extra_scene_queries["idx_src"], extra_scene_queries["idx_tgt"]),
                        extra_scene_queries["idx_cam"],
                    ),
                    num_tubelets,
                    tok_per_tub,
                )
                if use_causal_dec
                else None
            )
            sq_raw = self.d4rt.heads(self._decode_queries(sq_tok, memory, attn_mask=m_sq))
            out["scene_query_xyz"] = sq_raw["xyz_3d"].float() * s_metric.view(B, 1, 1)
            out["scene_query_uv"] = sq_raw["uv_2d"].float()
            out["_aux_zero"] = out["_aux_zero"] + 0.0 * sum(v.mean() for v in sq_raw.values())
        return out


def load_soma4d_checkpoint(
    model: Soma4DModel,
    ckpt_or_state: str | Path | dict[str, Any],
    use_ema: bool = True,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load a Soma4D checkpoint cleanly (supports raw state dicts, `model`, or `ema` keys)."""
    if isinstance(ckpt_or_state, (str, Path)):
        payload = torch.load(ckpt_or_state, map_location="cpu", weights_only=False)
    else:
        payload = ckpt_or_state

    if isinstance(payload, dict):
        if use_ema and "ema" in payload and isinstance(payload["ema"], dict):
            sd = payload["ema"]
        elif "model" in payload and isinstance(payload["model"], dict):
            sd = payload["model"]
        elif "state_dict" in payload and isinstance(payload["state_dict"], dict):
            sd = payload["state_dict"]
        else:
            sd = payload
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)}")

    filtered = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items() if torch.is_tensor(v)}
    if model.mano_mlp is None:
        filtered = {k: v for k, v in filtered.items() if not k.startswith("mano_mlp.")}
    filtered = {k: v for k, v in filtered.items() if not k.startswith("foveal_patch_proj.")}
    res = model.load_state_dict(filtered, strict=strict)
    return list(res.missing_keys), list(res.unexpected_keys)


def _masked_smooth_l1(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, beta: float = 0.02) -> torch.Tensor:
    diff = F.smooth_l1_loss(pred.float(), gt.float(), reduction="none", beta=beta)
    while diff.ndim > mask.ndim:
        diff = diff.mean(dim=-1)
    m = mask.float()
    return (diff * m).sum() / m.sum().clamp(min=1.0)


def compute_soma4d_loss(
    pred: dict[str, Any],
    batch: dict[str, Any],
    ref_cam_idx: int = 0,
    image_hw: tuple[int, int] = (256, 256),
    require_causal_covis: bool = True,
    temporal_vel_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified multi-task loss for Soma4D training (3D/2D hands, universal camera, causal SE(3), velocity)."""
    H, W = image_hw
    device = pred["T_wc"].device

    cam_T_raw = batch["cam_T_raw"].to(device).float()
    cam_valid = batch["cam_valid"].to(device)
    J_cam_gt = batch["J_cam_gt"].to(device).float()
    hand_valid = batch["hand_valid"].to(device)
    K_gt = batch["K_gt"].to(device).float()
    B, T = cam_valid.shape

    if "cam_params_gt" in batch:
        cam_p_gt = batch["cam_params_gt"].to(device).float()
    else:
        cam_p_gt = torch.stack(
            [K_gt[:, 0, 0], K_gt[:, 1, 1], K_gt[:, 0, 2], K_gt[:, 1, 2], torch.ones(B, device=device), torch.zeros(B, device=device)],
            dim=-1,
        )

    T_ref = cam_T_raw[:, ref_cam_idx]
    R_ref_inv = T_ref[:, :3, :3].transpose(-1, -2)
    T_ref_inv = torch.zeros_like(T_ref)
    T_ref_inv[:, :3, :3] = R_ref_inv
    T_ref_inv[:, :3, 3] = -(R_ref_inv @ T_ref[:, :3, 3].unsqueeze(-1)).squeeze(-1)
    T_ref_inv[:, 3, 3] = 1.0

    T_ref_from_t_gt = T_ref_inv.unsqueeze(1) @ cam_T_raw
    ref_pair_valid = cam_valid & cam_valid[:, ref_cam_idx : ref_cam_idx + 1]
    J_ref_gt = (J_cam_gt @ T_ref_from_t_gt[:, :, :3, :3].unsqueeze(2).transpose(-1, -2)) + T_ref_from_t_gt[:, :, :3, 3].view(B, T, 1, 1, 3)

    P_self, P_ref = pred["static_pts_self"], pred["static_pts_ref"]
    R_gt_s = T_ref_from_t_gt[:, :, :3, :3]
    P_self_in_ref_gt = (P_self @ R_gt_s.transpose(-1, -2)) + T_ref_from_t_gt[:, :, :3, 3].unsqueeze(2)

    with torch.no_grad():
        p_det = P_self_in_ref_gt.detach()
        uv_in_ref = project_universal_camera(p_det, cam_p_gt, image_hw)
        pt_covis_gt = (
            (p_det[..., 2] > 0.10) & (p_det[..., 2] < 20.0)
            & (uv_in_ref[..., 0] >= -0.05) & (uv_in_ref[..., 0] <= 1.05)
            & (uv_in_ref[..., 1] >= -0.05) & (uv_in_ref[..., 1] <= 1.05)
        )
        causal_after_ref = torch.arange(T, device=device).unsqueeze(0) >= int(ref_cam_idx)
        covis_frame_valid = (
            ref_pair_valid & causal_after_ref & (R_gt_s[:, :, 2, 2] > 0.10) & (pt_covis_gt.sum(dim=-1) >= 10)
            if require_causal_covis
            else ref_pair_valid
        )
        hand_ref_valid = hand_valid & covis_frame_valid.unsqueeze(-1)

    uv_gt_3d = project_universal_camera(J_cam_gt, cam_p_gt, image_hw)
    front_z = J_cam_gt[..., 2] > 0.06
    in_img_3d = hand_valid.unsqueeze(-1) & front_z & (uv_gt_3d[..., 0] >= -0.05) & (uv_gt_3d[..., 0] <= 1.05) & (uv_gt_3d[..., 1] >= -0.05) & (uv_gt_3d[..., 1] <= 1.05)

    has_cam_gt = batch["has_cam_params_gt"].to(device).bool().reshape(B) if "has_cam_params_gt" in batch else torch.ones(B, device=device, dtype=torch.bool)
    has_direct_2d = (
        batch["has_uv_2d_gt"].to(device).bool().reshape(B)
        if ("has_uv_2d_gt" in batch and "uv_2d_gt" in batch and "hand_2d_valid" in batch)
        else torch.zeros(B, device=device, dtype=torch.bool)
    )
    if has_direct_2d.any():
        uv_direct = batch["uv_2d_gt"].to(device).float()
        h2d_val = batch["hand_2d_valid"].to(device).bool()
        use_2d = has_direct_2d.view(B, 1, 1, 1)
        uv_gt = torch.where(use_2d.unsqueeze(-1), uv_direct, uv_gt_3d)
        in_img_2d = h2d_val & (uv_direct[..., 0] >= -0.05) & (uv_direct[..., 0] <= 1.05) & (uv_direct[..., 1] >= -0.05) & (uv_direct[..., 1] <= 1.05)
        in_img_j = torch.where(use_2d, in_img_2d, in_img_3d)
    else:
        uv_gt, in_img_j = uv_gt_3d, in_img_3d

    # 1. Hand query losses
    J_local_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    parents = list(OPENPOSE21_PARENTS)[1:]
    bones_gt = J_local_gt[..., 1:, :] - J_local_gt[..., parents, :]

    x_q_local = pred["query_xyz_cam"] - pred["query_xyz_cam"][..., 0:1, :]
    bones_q = x_q_local[..., 1:, :] - x_q_local[..., parents, :]
    vis_known_j = batch["exist_known"].to(device).unsqueeze(-1).expand_as(in_img_j).float()
    loss_q_vis = (F.binary_cross_entropy_with_logits(pred["query_vis_logits"].float(), in_img_j.float(), reduction="none") * vis_known_j).sum() / vis_known_j.sum().clamp(min=1.0)
    L_hand_query = (
        6.0 * _masked_smooth_l1(pred["query_xyz_cam"], J_cam_gt, hand_valid, beta=0.02)
        + 6.0 * _masked_smooth_l1(pred["query_xyz_ref"], J_ref_gt, hand_ref_valid, beta=0.02)
        + 8.0 * _masked_smooth_l1(x_q_local, J_local_gt, hand_valid, beta=0.01)
        + 6.0 * _masked_smooth_l1(bones_q, bones_gt, hand_valid, beta=0.005)
        + 4.0 * _masked_smooth_l1(pred["query_uv_p1"], uv_gt, in_img_j, beta=0.01)
        + 6.0 * _masked_smooth_l1(pred["query_uv"], uv_gt, in_img_j, beta=0.01)
        + 0.25 * loss_q_vis
    )

    # 2. MANO & camera unification losses
    bones_mano = pred["mano_xyz_local"][..., 1:, :] - pred["mano_xyz_local"][..., parents, :]
    uncal_2d = has_direct_2d & (~has_cam_gt)
    mano_uv_eff = (
        torch.where(uncal_2d.view(B, 1, 1, 1, 1), project_universal_camera(pred["mano_xyz_cam"], pred["cam_params"].detach(), image_hw), pred["mano_uv"])
        if uncal_2d.any()
        else pred["mano_uv"]
    )
    exist_known = batch["exist_known"].to(device).float()
    loss_exist = (F.binary_cross_entropy_with_logits(pred["hand_exist_logits"].float(), batch["exists_gt"].to(device).float(), reduction="none") * exist_known).sum() / exist_known.sum().clamp(min=1.0)
    loss_beta = _masked_smooth_l1(pred["betas"], batch["betas_gt"].to(device), batch["has_beta_gt"].to(device), beta=0.1)

    cp = pred["cam_params"].float()
    loss_cam_model = (
        0.5 * (_masked_smooth_l1(torch.log(cp[:, 0].clamp(min=30.0)), torch.log(cam_p_gt[:, 0].clamp(min=30.0)), has_cam_gt, beta=0.05)
               + _masked_smooth_l1(torch.log(cp[:, 1].clamp(min=30.0)), torch.log(cam_p_gt[:, 1].clamp(min=30.0)), has_cam_gt, beta=0.05))
        + 0.75 * (_masked_smooth_l1(cp[:, 2] / float(W), cam_p_gt[:, 2] / float(W), has_cam_gt, beta=0.02)
                  + _masked_smooth_l1(cp[:, 3] / float(H), cam_p_gt[:, 3] / float(H), has_cam_gt, beta=0.02))
        + 0.4 * (_masked_smooth_l1(cp[:, 4], cam_p_gt[:, 4], has_cam_gt, beta=0.05) + _masked_smooth_l1(cp[:, 5], cam_p_gt[:, 5], has_cam_gt, beta=0.02))
    )

    is_2d_only = has_direct_2d & (~hand_valid.any(dim=(1, 2)))
    loss_reg_2d = torch.tensor(0.0, device=device)
    if is_2d_only.any():
        m2d = is_2d_only.float()
        den = m2d.sum().clamp(min=1.0)
        reg_b = ((pred["betas"].float() ** 2).mean(dim=(1, 2)) * m2d).sum() / den
        eye3 = torch.eye(3, device=device, dtype=torch.float32).view(1, 1, 1, 1, 3, 3)
        reg_p = (((pred["pose_R"].float() - eye3) ** 2).mean(dim=(1, 2, 3, 4, 5)) * m2d).sum() / den
        reg_sm = torch.tensor(0.0, device=device)
        if T >= 16:
            jl = pred["mano_xyz_local"][:, 12:].float()
            acc = jl[:, 2:] - 2.0 * jl[:, 1:-1] + jl[:, :-2]
            reg_sm = (F.smooth_l1_loss(acc, torch.zeros_like(acc), reduction="none", beta=0.01).mean(dim=(1, 2, 3, 4)) * m2d).sum() / den
        len_q_2d = (x_q_local[..., 1:, :] - x_q_local[..., parents, :]).norm(dim=-1)
        len_m_2d = (pred["mano_xyz_local"][..., 1:, :] - pred["mano_xyz_local"][..., parents, :]).norm(dim=-1).detach()
        reg_bs = (F.smooth_l1_loss(len_q_2d, len_m_2d, reduction="none", beta=0.005).mean(dim=(1, 2, 3)) * m2d).sum() / den
        loss_reg_2d = 0.03 * reg_b + 0.015 * reg_p + 0.40 * reg_sm + 1.0 * reg_bs

    L_mano_unify = (
        8.0 * _masked_smooth_l1(pred["mano_xyz_local"], J_local_gt, hand_valid, beta=0.01)
        + 6.0 * _masked_smooth_l1(bones_mano, bones_gt, hand_valid, beta=0.005)
        + 6.0 * _masked_smooth_l1(pred["mano_xyz_cam"], J_cam_gt, hand_valid, beta=0.02)
        + 4.0 * _masked_smooth_l1(mano_uv_eff, uv_gt, in_img_j, beta=0.01)
        + 1.0 * _masked_smooth_l1(mano_uv_eff, pred["query_uv"].detach(), in_img_j, beta=0.005)
        + 0.3 * loss_exist
        + 0.2 * loss_beta
        + 1.0 * loss_cam_model
        + loss_reg_2d
    )

    # 3. Static-anchor SE(3) pose & causal odometry losses
    T_wc_pred = pred["T_wc"].float()
    rigidity_err = F.smooth_l1_loss(P_self_in_ref_gt, P_ref, reduction="none", beta=0.03).mean(dim=-1)
    w_rig = pred["static_weights"] * covis_frame_valid.unsqueeze(-1).float() * pt_covis_gt.float()
    loss_static_rigidity = (rigidity_err * w_rig).sum() / w_rig.sum().clamp(min=1.0)

    err_3d = (P_self_in_ref_gt - P_ref).detach().norm(dim=-1)
    target_conf = (pt_covis_gt.float() * torch.exp(-err_3d / 0.05)).clamp(0.0, 1.0)
    conf_mask = (ref_pair_valid & causal_after_ref).unsqueeze(-1).expand_as(target_conf).float()
    loss_anc_conf = (F.binary_cross_entropy_with_logits(pred["static_conf_ref_logits"].float(), target_conf, reduction="none") * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)

    t_prev = pred["t_prev_idx"]
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T)
    T_prev_gt = cam_T_raw[b_idx, t_prev]
    R_p_inv = T_prev_gt[..., :3, :3].transpose(-1, -2)
    T_p_inv = torch.zeros_like(T_prev_gt)
    T_p_inv[..., :3, :3], T_p_inv[..., :3, 3], T_p_inv[..., 3, 3] = R_p_inv, -(R_p_inv @ T_prev_gt[..., :3, 3].unsqueeze(-1)).squeeze(-1), 1.0
    T_prev_from_t_gt = T_p_inv @ cam_T_raw
    prev_pair_valid = cam_valid & cam_valid[b_idx, t_prev]
    if require_causal_covis and "frame_indices" in batch:
        fi_b = batch["frame_indices"].to(device)
        prev_pair_valid = prev_pair_valid & ((fi_b - fi_b[b_idx, t_prev]).abs() <= 4)

    T_prev_pred = pred["T_prev_c"].float()
    P_self_in_prev = (P_self @ T_prev_from_t_gt[:, :, :3, :3].transpose(-1, -2)) + T_prev_from_t_gt[:, :, :3, 3].unsqueeze(2)
    w_prev = pred["static_weights_prev"] * prev_pair_valid.unsqueeze(-1).float()
    loss_prev_rig = (F.smooth_l1_loss(P_self_in_prev, pred["static_pts_prev"], reduction="none", beta=0.03).mean(dim=-1) * w_prev).sum() / w_prev.sum().clamp(min=1.0)

    loss_scene_q = torch.tensor(0.0, device=device)
    if "scene_query_xyz" in pred and "scene_queries" in batch:
        sq = batch["scene_queries"]
        sq_val = sq["valid"].to(device)
        if sq_val.sum() > 0:
            loss_scene_q = _masked_smooth_l1(pred["scene_query_xyz"], sq["xyz_gt"].to(device), sq_val, beta=0.03)

    L_static_cam = (
        3.0 * _masked_smooth_l1(T_wc_pred[..., :3, 3], T_ref_from_t_gt[..., :3, 3], covis_frame_valid, beta=0.02)
        + 2.0 * _masked_smooth_l1(T_wc_pred[..., :3, :3], T_ref_from_t_gt[..., :3, :3], covis_frame_valid, beta=0.02)
        + 2.0 * loss_static_rigidity
        + 5.0 * _masked_smooth_l1(pred["mano_xyz_world"], J_ref_gt, hand_ref_valid, beta=0.02)
        + 3.0 * loss_scene_q
        + 2.5 * _masked_smooth_l1(T_prev_pred[..., :3, 3], T_prev_from_t_gt[..., :3, 3], prev_pair_valid, beta=0.02)
        + 1.5 * _masked_smooth_l1(T_prev_pred[..., :3, :3], T_prev_from_t_gt[..., :3, :3], prev_pair_valid, beta=0.02)
        + 1.5 * loss_prev_rig
        + 0.40 * loss_anc_conf
    )

    # 4. Inter-frame velocity & acceleration continuity loss
    roll_cut_slot = pred.get("rollover_cut_slot", None)
    if "frame_indices" in batch:
        fi_t = batch["frame_indices"].to(device)
        dt_1 = fi_t[:, 1:] - fi_t[:, :-1]
        contig_1 = (dt_1 >= 1) & (dt_1 <= 2)
        contig_2 = contig_1[:, :-1] & contig_1[:, 1:] & (dt_1[:, :-1] == dt_1[:, 1:])
    else:
        contig_1 = torch.arange(1, T, device=device).unsqueeze(0).expand(B, T - 1) >= 13
        contig_2 = contig_1[:, :-1] & contig_1[:, 1:]

    vel_valid = hand_valid[:, 1:] & hand_valid[:, :-1] & contig_1.unsqueeze(-1)
    acc_valid = hand_valid[:, 2:] & hand_valid[:, 1:-1] & hand_valid[:, :-2] & contig_2.unsqueeze(-1)
    t_dst = torch.arange(1, T, device=device)
    is_inter_t = (t_dst % 2 == 0)
    is_roll_t = (t_dst == (2 * int(roll_cut_slot))) if roll_cut_slot is not None else torch.zeros_like(is_inter_t)

    L_temp_hand = torch.tensor(0.0, device=device)
    if float(temporal_vel_weight) > 0.0 and T >= 3:
        w_t = torch.where(is_inter_t, 2.5, 1.0)
        if roll_cut_slot is not None:
            w_t = torch.where(is_roll_t, 4.0, w_t)
        w_vel = (vel_valid.float() * w_t.view(1, T - 1, 1)).unsqueeze(-1).unsqueeze(-1)
        denom_vel = (w_vel.sum() * 21.0 * 3.0).clamp(min=1.0)
        dJ_gt = J_cam_gt[:, 1:] - J_cam_gt[:, :-1]
        loss_vel_m = (F.smooth_l1_loss(pred["mano_xyz_cam"][:, 1:] - pred["mano_xyz_cam"][:, :-1], dJ_gt, reduction="none", beta=0.005) * w_vel).sum() / denom_vel
        loss_vel_q = (F.smooth_l1_loss(pred["query_xyz_cam"][:, 1:] - pred["query_xyz_cam"][:, :-1], dJ_gt, reduction="none", beta=0.005) * w_vel).sum() / denom_vel
        if acc_valid.any():
            ddJ_gt = J_cam_gt[:, 2:] - 2.0 * J_cam_gt[:, 1:-1] + J_cam_gt[:, :-2]
            loss_acc_m = _masked_smooth_l1(pred["mano_xyz_cam"][:, 2:] - 2.0 * pred["mano_xyz_cam"][:, 1:-1] + pred["mano_xyz_cam"][:, :-2], ddJ_gt, acc_valid, beta=0.005)
            loss_acc_q = _masked_smooth_l1(pred["query_xyz_cam"][:, 2:] - 2.0 * pred["query_xyz_cam"][:, 1:-1] + pred["query_xyz_cam"][:, :-2], ddJ_gt, acc_valid, beta=0.005)
        else:
            loss_acc_m = loss_acc_q = torch.tensor(0.0, device=device)
        L_temp_hand = float(temporal_vel_weight) * (6.0 * loss_vel_m + 4.0 * loss_vel_q + 3.0 * loss_acc_m + 2.0 * loss_acc_q)

    total_loss = L_hand_query + L_mano_unify + L_static_cam + L_temp_hand + pred.get("_aux_zero", 0.0)

    with torch.no_grad():
        mano_cam_mm = float(((pred["mano_xyz_cam"] - J_cam_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item()) if hand_valid.any() else 0.0
        mano_rr_mm = float(((pred["mano_xyz_local"] - J_local_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item()) if hand_valid.any() else 0.0
        mano_world_mm = float(((pred["mano_xyz_world"] - J_ref_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_ref_valid].mean().item()) if hand_ref_valid.any() else 0.0
        cam_ate_mm = float(((T_wc_pred[..., :3, 3] - T_ref_from_t_gt[..., :3, 3]).norm(dim=-1) * 1000.0)[covis_frame_valid].mean().item()) if covis_frame_valid.any() else 0.0
        scale_px = torch.tensor([float(W - 1), float(H - 1)], device=device)
        mano_uv_px = float((((pred["mano_uv"] - uv_gt) * scale_px).norm(dim=-1))[in_img_j].mean().item()) if in_img_j.any() else 0.0

    metrics = {
        "loss": float(total_loss.item()),
        "L_q": float(L_hand_query.item()),
        "L_mano": float(L_mano_unify.item()),
        "L_cam": float(L_static_cam.item()),
        "L_temp": float(L_temp_hand.item()),
        "mano_cam_mm": mano_cam_mm,
        "mano_rr_mm": mano_rr_mm,
        "mano_world_mm": mano_world_mm,
        "cam_ate_mm": cam_ate_mm,
        "mano_2d_px": mano_uv_px,
        "s_metric": float(pred["s_metric"].mean().item()),
    }
    return total_loss, metrics
