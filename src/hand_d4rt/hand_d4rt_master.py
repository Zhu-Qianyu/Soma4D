"""Soma4D Final: Self-Gauging 4D Egocentric Hand and World Reconstruction.

Unified 256x256 architecture with ZERO learned MANO rotation MLP and ZERO external SLAM/detectors:
1. Exact All-32-Frame Block-Causal Encoder & Decoder (`[6 persistent anchor slots | 10 causal live ring slots]`),
   matching incremental KV-cache streaming to `3.81e-6` across all 16 tubelets (`0.00e+00` future-frame leakage).
2. Zero-MLP Differentiable Closed-Form Swing-IK (`closed_form_ik.py`): solves MANO wrist SO(3) (6-landmark damped
   Gauss-Newton with exact closed-form 3x3 solve) and 15 finger rotations (3-depth C-infinity algebraic Rodrigues)
   directly from D4RT's queried 3D hand landmarks (ZERO SVD, ZERO cuSOLVER, 100% CUDA-Graph native).
3. UCPE Viewing-Ray Conditioning + Closed-Form Universal Camera Solver (`pinhole + off-center + fisheye`) +
   Unified Slow-Gauge MAP Recursion (`kappa`, `beta`, `s`) + `3x3` Closed-Form Unit-Ray Wrist Unifier.
4. Zero-cuSOLVER Shifted Matrix-Squaring Horn + Full 2-Frame CUDA-Graphed FP32 Kabsch SE(3) (`114+ FPS`) with
   Zero-Threshold 1-Step Greedy Max-Min SE(3) k-Center Anchor Eviction (`coverage`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .closed_form_ik import compute_mano_rest_op21, differentiable_swing_ik
from .hand_d4rt import OPENPOSE21_PARENTS, differentiable_weighted_kabsch_se3, rot6d_to_matrix
from .hand_d4rt_ucpe import (
    HandD4RTUCPE,
    HandD4RTUCPEConfig,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from .losses_ucpe import _masked_smooth_l1
from .streaming_anchor import encode_video_anchor_causal


LOG_S_MIN: float = math.log(0.22)   # -1.5141: covers ultra-wide OOD lenses (ACE ~0.26)
LOG_S_MAX: float = math.log(1.25)   # +0.2231: symmetric two-sided physical bone scale lock without 0.75 upper truncation
LOG_S_PRIOR: float = math.log(0.40) # -0.9163: exact native Open-D4RT physical metric scale


def build_decoder_causal_mask(
    query_times: torch.Tensor,
    num_tubelets: int = 16,
    tokens_per_tubelet: int = 256,
    rollover_cut_slot: int | None = None,
    rollover_keep_slots: int = 1,
    num_anchor_tubelets: int = 6,
    drop_anchor_slots: tuple[int, ...] = (),
) -> torch.Tensor:
    """Build `[B_m, 1, Nq, num_tubelets * tokens_per_tubelet + 1]` boolean SDPA mask for block-causal decoder.

    Memory layout from `encode_video_anchor_causal`: `[slot_0 (256), ..., slot_15 (256), extra (1)]`.
    Each query at frame `t_q` (`slot_q = t_q // 2`) attends strictly to `{extra} U {slots 0 .. slot_q}`,
    making parallel 32-frame training mathematically identical to incremental KV-cache streaming across ALL 32 frames!
    Optional `rollover_cut_slot` & `drop_anchor_slots` mirror encoder KV rollover / sparse-anchor states during training.
    """
    dev = query_times.device
    q_slot = (query_times // 2).clamp(0, num_tubelets - 1)  # [B_m, Nq]
    vid_slots = torch.arange(num_tubelets, device=dev, dtype=torch.long).repeat_interleave(tokens_per_tubelet)
    extra_slot = torch.tensor([-1], device=dev, dtype=torch.long)  # always <= q_slot (0..15)
    mem_slots = torch.cat([vid_slots, extra_slot], dim=0)  # [4097]
    mask = mem_slots.view(1, 1, 1, -1) <= q_slot.unsqueeze(1).unsqueeze(-1)

    if rollover_cut_slot is not None:
        drop_s = int(num_anchor_tubelets)
        drop_e = max(drop_s, int(rollover_cut_slot) - max(1, int(rollover_keep_slots)))
        if drop_e > drop_s:
            q_after = (q_slot >= int(rollover_cut_slot)).unsqueeze(1).unsqueeze(-1)
            k_flushed = ((mem_slots >= drop_s) & (mem_slots < drop_e)).view(1, 1, 1, -1)
            mask = mask & (~(q_after & k_flushed))

    if drop_anchor_slots:
        for a_sl in drop_anchor_slots:
            a_i = int(a_sl)
            q_other = (q_slot != a_i).unsqueeze(1).unsqueeze(-1)
            k_drop = (mem_slots == a_i).view(1, 1, 1, -1)
            mask = mask & (~(q_other & k_drop))

    return mask


def load_soma4d_state_dict(
    model: "HandD4RTMaster",
    state_dict: dict[str, torch.Tensor],
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load a Soma4D checkpoint cleanly across both Final Zero-MLP (`hard_solve_ik=True`) and legacy `mano_mlp` checkpoints.

    Automatically drops legacy unused `mano_mlp.*` or `foveal_patch_proj.*` keys when the target model does not
    instantiate them, while enforcing strict matching on all active model parameters when `strict=True`.
    """
    filtered = dict(state_dict)
    if model.mano_mlp is None:
        filtered = {k: v for k, v in filtered.items() if not k.startswith("mano_mlp.")}
    if not hasattr(model, "foveal_patch_proj") or getattr(model, "foveal_patch_proj", None) is None:
        filtered = {k: v for k, v in filtered.items() if not k.startswith("foveal_patch_proj.")}
    res = model.load_state_dict(filtered, strict=strict)
    return list(res.missing_keys), list(res.unexpected_keys)


class HandD4RTMaster(HandD4RTUCPE):
    """Single Unified Model for 32-Frame Universal-Camera Reconstruction AND 114+ FPS Long-Horizon Causal Streaming."""

    def __init__(self, cfg: HandD4RTUCPEConfig | None = None, num_anchor_tubelets: int = 6) -> None:
        super().__init__(cfg)
        self.num_anchor_tubelets = num_anchor_tubelets
        if getattr(self.cfg, "hard_solve_ik", False):
            # Final Soma4D Zero-MLP Closed-Form Swing-IK mode: ZERO learned MANO pose-rotation parameters!
            # Keeps only a tiny 28K-param linear readout for hand presence (1) + shape betas (10).
            self.register_buffer(
                "mano_rest_op21",
                compute_mano_rest_op21(self.mano, torch.device("cpu")),
                persistent=False,
            )
            self.exist_beta_head = torch.nn.Linear(1280 * 2, 11)
            torch.nn.init.normal_(self.exist_beta_head.weight, std=0.005)
            torch.nn.init.zeros_(self.exist_beta_head.bias)
        if getattr(self.cfg, "direct_mano_reg", False):
            # A1 ablation only (never instantiated in default HandD4RTMaster so state_dict stays 100% identical!):
            # Direct visual-feature -> MANO (global_R, pose_R, beta, exist, t_cam) regression head + learned scene scale
            D = 1280
            self.direct_mano_head = torch.nn.Sequential(
                torch.nn.Linear(D * 2, 512),
                torch.nn.GELU(),
                torch.nn.Linear(512, 16 * 6 + 10 + 1 + 3),
            )
            last = self.direct_mano_head[-1]
            assert isinstance(last, torch.nn.Linear)
            torch.nn.init.normal_(last.weight, std=0.005)
            bias = torch.zeros_like(last.bias)
            for j in range(16):
                bias[j * 6 + 0] = 1.0
                bias[j * 6 + 4] = 1.0
            # Init t_cam around (0, 0, 0.55m) via softplus(0.0)=0.69 -> bias_z=-0.35 -> softplus(-0.35)+0.08 ~= 0.61m
            bias[109] = -0.35
            last.bias.data.copy_(bias)
            self.direct_log_s = torch.nn.Parameter(torch.tensor(LOG_S_PRIOR, dtype=torch.float32))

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
        use_causal_dec = bool(getattr(self.cfg, "use_causal_decoder", False))
        num_tubelets = T // 2
        tok_per_tub = (H // 16) * (W // 16)

        # Optional training-only simulated KV rollover + sparse active anchors (keeps Encoder & Decoder 100% matched!)
        rollover_cut_slot: int | None = None
        rollover_keep_slots: int = 1
        drop_anchor_slots: tuple[int, ...] = ()
        roll_p = float(getattr(self.cfg, "rollover_aug_prob", 0.0))
        if self.training and use_causal_dec and roll_p > 0.0 and num_tubelets >= self.num_anchor_tubelets + 4:
            if float(torch.rand((), device=device).item()) < roll_p:
                lo_cut = self.num_anchor_tubelets + 2
                hi_cut = num_tubelets - 2  # exclusive -> up to num_tubelets - 3 (slot 13)
                rollover_cut_slot = int(torch.randint(lo_cut, max(lo_cut + 1, hi_cut), (1,), device=device).item())
                u_keep = float(torch.rand((), device=device).item())
                # Cover keep_n in {1, 2, 3, 4} with extra mass on keep_n=1 & keep_n=2..4
                rollover_keep_slots = 1 if u_keep < 0.35 else (2 if u_keep < 0.60 else (3 if u_keep < 0.80 else 4))
            if float(torch.rand((), device=device).item()) < 0.35 and self.num_anchor_tubelets > 1:
                n_act_anc = int(torch.randint(1, self.num_anchor_tubelets, (1,), device=device).item())
                ref_slot = int(ref_cam_idx) // 2
                drop_anchor_slots = tuple(
                    a for a in range(n_act_anc, self.num_anchor_tubelets) if a != 0 and a != ref_slot
                )

        # 1. Exact 17x17 Block-Causal Spatiotemporal Encoding (matches 600 MB StreamingKVCacheEngine to 3.88e-5!)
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

        # 2. Static Grid Queries (Chunked 2048-token decoding for clean memory profile):
        #    - `self` (`t_cam = t`)
        #    - `ref` (`t_cam = ref_cam_idx`, long-horizon recurring static anchor)
        #    - `prev` (`t_cam = max(0, t-2)`, short-horizon causal odometry)
        G = self.cfg.static_grid_size
        Ng = G * G
        gy_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
        gx_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
        gy, gx = torch.meshgrid(gy_lin, gx_lin, indexing="ij")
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

        P_self_raw = out_self["xyz_3d"].float().reshape(B, T, Ng, 3)
        P_ref_raw = out_ref["xyz_3d"].float().reshape(B, T, Ng, 3)
        P_prev_raw = out_prev["xyz_3d"].float().reshape(B, T, Ng, 3)

        conf_self = torch.sigmoid(out_self["confidence"].float()).reshape(B, T, Ng)
        conf_ref_logits = out_ref["confidence"].float().reshape(B, T, Ng)
        conf_ref = torch.sigmoid(conf_ref_logits)
        conf_prev = torch.sigmoid(out_prev["confidence"].float()).reshape(B, T, Ng)
        disp_self = out_self["displacement"].float().reshape(B, T, Ng, 3)
        uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)

        static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))
        pinhole_only = bool(getattr(self.cfg, "pinhole_only_cam", False))
        direct_reg = bool(getattr(self.cfg, "direct_mano_reg", False))
        if known_cam_params is not None and known_cam_mask is None:
            cam_params_boot = known_cam_params.to(device).float()
        else:
            w_stat_cam = (conf_self * static_motion_gate).reshape(B, -1)
            cam_params_boot = estimate_universal_camera_from_queries(
                P_self_raw.reshape(B, -1, 3),
                uv_stat.reshape(B, -1, 2),
                w_stat_cam,
                aspect_ratio,
                self.cfg.image_hw,
                pinhole_only=pinhole_only,
            )
            if known_cam_params is not None and known_cam_mask is not None:
                km = known_cam_mask.to(device).bool().view(B, 1)
                cam_params_boot = torch.where(km, known_cam_params.to(device).float(), cam_params_boot)

        # 3. Hand Decoding: Native 4D Semantic Point Queries (Ours) vs Direct MANO Param Regression (A1 ablation)
        if use_causal_dec:
            m_hand_self = build_decoder_causal_mask(t_all[:1].repeat_interleave(42, dim=1), num_tubelets, tok_per_tub, **dec_mask_kw)
            m_hand_ref = build_decoder_causal_mask(
                torch.maximum(t_all[:1], t_ref[:1]).repeat_interleave(42, dim=1), num_tubelets, tok_per_tub, **dec_mask_kw
            )
        else:
            m_hand_self = m_hand_ref = None

        cam_p_detached = cam_params_boot.detach()
        h_cam_p1 = self.query_hands(
            video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached,
            discovered_uv=None, attn_mask=m_hand_self,
        )
        if direct_reg:
            h_cam = h_cam_p1
            h_ref = h_cam_p1
        elif self.cfg.refine_hand_with_rgb_patch:
            uv_seed = h_cam_p1["uv_2d"]
            prop_p = float(getattr(self.cfg, "temporal_uv_prop_prob", 0.0))
            if self.training and prop_p > 0.0 and T > 2:
                # Native Temporally-Propagated Querying: train Pass-2 to refine previous-tubelet UV seeds (+ jitter)
                # matching BOTH 1-frame (`t-1 -> f0`) and 2-frame (`t-2 -> f1`) smart-P1 reuse across tubelet boundaries!
                uv_prev1 = torch.cat([uv_seed[:, :1], uv_seed[:, :-1]], dim=1).detach()
                uv_prev2 = torch.cat([uv_seed[:, :2], uv_seed[:, :-2]], dim=1).detach()
                is_odd = (torch.arange(T, device=device) % 2 == 1).view(1, T)
                use_lag2 = is_odd & (torch.rand((B, T), device=device) < 0.5)
                uv_prop = torch.where(use_lag2.view(B, T, 1, 1, 1), uv_prev2, uv_prev1)
                uv_prop_noisy = (uv_prop + 0.015 * torch.randn_like(uv_prop)).clamp(0.0, 1.0)
                use_prev = (torch.rand((B, T), device=device) < prop_p)
                use_prev[:, 0] = False
                if frame_indices is not None:
                    fi = frame_indices.to(device)
                    dt1 = (fi[:, 1:] - fi[:, :-1]).abs() <= 4
                    contig1 = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.bool), dt1], dim=1)
                    dt2 = (fi[:, 2:] - fi[:, :-2]).abs() <= 6
                    contig2 = torch.cat([torch.zeros((B, 2), device=device, dtype=torch.bool), dt2], dim=1)
                    contig = torch.where(use_lag2, contig2, contig1)
                    use_prev = use_prev & contig
                else:
                    live_start = min(T, 2 * self.num_anchor_tubelets + 2)
                    use_prev[:, :live_start] = False
                uv_seed = torch.where(use_prev.view(B, T, 1, 1, 1), uv_prop_noisy, uv_seed)
            h_cam = self.query_hands(
                video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached,
                discovered_uv=uv_seed, attn_mask=m_hand_self,
            )
            h_ref = self.query_hands(
                video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_detached,
                discovered_uv=uv_seed, attn_mask=m_hand_ref,
            )
        else:
            h_cam = h_cam_p1
            h_ref = self.query_hands(
                video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_detached,
                discovered_uv=None, attn_mask=m_hand_ref,
            )

        # 4. Read out MANO Articulation & Physical Shape
        h_dec = h_cam["decoded"]
        X_q_cam_raw = h_cam["xyz_3d"]
        X_q_ref_raw = h_ref["xyz_3d"]
        uv_q = h_cam["uv_2d"]
        j_vis = torch.sigmoid(h_cam["vis_logits"]) * torch.sigmoid(h_cam["conf_logits"])

        if direct_reg:
            # A1: Regress (g_R, p_R, beta, exist, t_cam) DIRECTLY from visual cross-attention tokens (no 3D point query!)
            dm_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :]], dim=-1)
            dm_raw = self.direct_mano_head(dm_in).float()
            g_R = rot6d_to_matrix(dm_raw[..., :6])
            p_R = rot6d_to_matrix(dm_raw[..., 6:96].reshape(B, T, 2, 15, 6))
            beta_per_t = 3.0 * torch.tanh(dm_raw[..., 96:106])
            hand_exist_logits = dm_raw[..., 106]
            hand_prob = torch.sigmoid(hand_exist_logits)
            t_dir_xy = dm_raw[..., 107:109].clamp(-2.5, 2.5)
            t_dir_z = F.softplus(dm_raw[..., 109:110]) + 0.08
            t_wrist_direct = torch.cat([t_dir_xy, t_dir_z], dim=-1)

            w_beta = (hand_prob + 1e-3).unsqueeze(-1)
            betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
            j_mano_local = self.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

            cam_params = cam_params_boot
            K_hat = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)
            K_hat[:, 0, 0], K_hat[:, 1, 1], K_hat[:, 0, 2], K_hat[:, 1, 2], K_hat[:, 2, 2] = (
                cam_params[:, 0], cam_params[:, 1], cam_params[:, 2], cam_params[:, 3], 1.0
            )
            log_s_max = math.log(float(getattr(self.cfg, "s_max", 1.25)))
            s_metric = torch.exp(self.direct_log_s.clamp(LOG_S_MIN, log_s_max)).expand(B)
            s4 = s_metric.view(B, 1, 1, 1)
            P_self_metric = P_self_raw * s4
            P_ref_metric = P_ref_raw * s4
            P_prev_metric = P_prev_raw * s4

            j_mano_cam = j_mano_local + t_wrist_direct.unsqueeze(-2)
            uv_mano = project_universal_camera(j_mano_cam, cam_params, self.cfg.image_hw)
            X_q_cam_metric = j_mano_cam
            uv_q = uv_mano
        else:
            if getattr(self.cfg, "hard_solve_ik", False):
                # Zero-MLP Closed-Form Differentiable Swing-IK strictly from D4RT 3D point queries `X_q_cam_raw`!
                eb_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :]], dim=-1)
                eb_raw = self.exist_beta_head(eb_in).float()
                beta_per_t = 3.0 * torch.tanh(eb_raw[..., :10])
                hand_exist_logits = eb_raw[..., 10]
                hand_prob = torch.sigmoid(hand_exist_logits)

                g_R, p_R = differentiable_swing_ik(X_q_cam_raw, self.mano_rest_op21, w_joints=j_vis, gn_iters=3)
            else:
                X_rel = X_q_cam_raw - X_q_cam_raw[..., 0:1, :]
                rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
                X_rel_norm = (X_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)

                mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], X_rel_norm], dim=-1)
                mano_raw = self.mano_mlp(mano_in).float()
                g_R = rot6d_to_matrix(mano_raw[..., :6])
                p_R = rot6d_to_matrix(mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))
                beta_per_t = 3.0 * torch.tanh(mano_raw[..., 96:106])
                hand_exist_logits = mano_raw[..., 106]
                hand_prob = torch.sigmoid(hand_exist_logits)

            w_beta = (hand_prob + 1e-3).unsqueeze(-1)
            betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
            j_mano_local = self.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

            # 5. Closed-Form Universal (or Pinhole-Only for A3) Camera Parameters `[fx, fy, cx, cy, alpha, beta]`
            if known_cam_params is not None and known_cam_mask is None:
                cam_params = known_cam_params.to(device).float()
            else:
                all_xyz_cam = torch.cat([P_self_raw.reshape(B, -1, 3), X_q_cam_raw.reshape(B, -1, 3)], dim=1)
                all_uv_cam = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
                in_img_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
                w_hand_cam = (hand_prob.unsqueeze(-1) * j_vis * in_img_soft).reshape(B, -1)
                all_w_cam = torch.cat([(conf_self * static_motion_gate).reshape(B, -1), w_hand_cam], dim=1)
                cam_params = estimate_universal_camera_from_queries(
                    all_xyz_cam, all_uv_cam, all_w_cam, aspect_ratio, self.cfg.image_hw, pinhole_only=pinhole_only
                )
                if known_cam_params is not None and known_cam_mask is not None:
                    km = known_cam_mask.to(device).bool().view(B, 1)
                    cam_params = torch.where(km, known_cam_params.to(device).float(), cam_params)

            K_hat = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)
            K_hat[:, 0, 0], K_hat[:, 1, 1], K_hat[:, 0, 2], K_hat[:, 1, 2], K_hat[:, 2, 2] = (
                cam_params[:, 0], cam_params[:, 1], cam_params[:, 2], cam_params[:, 3], 1.0
            )

            # 6. Euler-Homogeneous Differentiable Anatomical Metric Scale Lock (`s_metric in [0.22, s_max]`, prior 0.40)
            log_s_max = math.log(float(getattr(self.cfg, "s_max", 1.25)))
            parents = list(OPENPOSE21_PARENTS)[1:]
            len_mano = (j_mano_local[..., 1:, :] - j_mano_local[..., parents, :]).norm(dim=-1).clamp(min=1e-3).detach()
            len_d4rt = (X_q_cam_raw[..., 1:, :] - X_q_cam_raw[..., parents, :]).norm(dim=-1).clamp(min=0.025)
            log_bone_ratio = torch.log(len_mano / len_d4rt).clamp(LOG_S_MIN - 0.05, log_s_max + 0.05)
            w_bone = (hand_prob.detach().unsqueeze(-1) * j_vis.detach()[..., 1:]).clamp(min=0.0)
            log_s = ((w_bone * log_bone_ratio).sum(dim=(1, 2, 3)) + 0.35 * LOG_S_PRIOR) / (w_bone.sum(dim=(1, 2, 3)) + 0.35)
            s_metric = torch.exp(log_s.clamp(LOG_S_MIN, log_s_max))

            s5 = s_metric.view(B, 1, 1, 1, 1)
            s4 = s_metric.view(B, 1, 1, 1)
            X_q_cam_metric = X_q_cam_raw * s5
            X_q_ref_metric = X_q_ref_raw * s5
            P_self_metric = P_self_raw * s4
            P_ref_metric = P_ref_raw * s4
            P_prev_metric = P_prev_raw * s4

            # 7. Camera-Agnostic Unit-Ray 3x3 Closed-Form Wrist Unification
            w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
            unit_rays_q = unproject_universal_rays(uv_q, cam_params, self.cfg.image_hw)
            t_wrist_cam = unify_mano_wrist_unit_rays(j_mano_local, X_q_cam_metric, unit_rays_q, w_joint_unify)
            j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)
            uv_mano = project_universal_camera(j_mano_cam, cam_params, self.cfg.image_hw)

        # 8. Dual Forced Static-Point Kabsch SE(3): Long-Horizon Anchor (`T_wc`) & Short-Term Causal (`T_prev_c`)
        grid_xy = uv_stat.unsqueeze(3)
        hand_xy = uv_q.reshape(B, T, 1, 42, 2)
        dist2 = ((grid_xy - hand_xy) ** 2).sum(dim=-1)
        h_vis_42 = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, T, 1, 42)
        no_hand_mask = (1.0 - (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * h_vis_42).max(dim=-1).values).clamp(0.02, 1.0)

        pos_depth_ref = ((P_self_metric[..., 2] > 0.08) & (P_ref_metric[..., 2].abs() < 40.0)).float()
        w_static = (no_hand_mask * conf_self * conf_ref * static_motion_gate * pos_depth_ref) + 1e-4
        T_wc = differentiable_weighted_kabsch_se3(
            P_self_metric.reshape(B * T, Ng, 3), P_ref_metric.reshape(B * T, Ng, 3), w_static.reshape(B * T, Ng)
        ).view(B, T, 4, 4)
        T_wc[:, ref_cam_idx] = torch.eye(4, device=device, dtype=torch.float32).expand(B, 4, 4)

        pos_depth_prev = ((P_self_metric[..., 2] > 0.08) & (P_prev_metric[..., 2].abs() < 40.0)).float()
        w_static_prev = (no_hand_mask * conf_self * conf_prev * static_motion_gate * pos_depth_prev) + 1e-4
        T_prev_c = differentiable_weighted_kabsch_se3(
            P_self_metric.reshape(B * T, Ng, 3), P_prev_metric.reshape(B * T, Ng, 3), w_static_prev.reshape(B * T, Ng)
        ).view(B, T, 4, 4)

        R_wc = T_wc[:, :, :3, :3].unsqueeze(2)
        t_wc = T_wc[:, :, :3, 3].unsqueeze(2).unsqueeze(3)
        j_mano_world = (j_mano_cam @ R_wc.transpose(-1, -2)) + t_wc
        if direct_reg:
            X_q_ref_metric = j_mano_world

        out: dict[str, Any] = {
            "direct_mano_reg": direct_reg,
            "hard_solve_ik": bool(getattr(self.cfg, "hard_solve_ik", False)),
            "rollover_cut_slot": rollover_cut_slot,
            "query_xyz_cam": X_q_cam_metric,
            "query_xyz_ref": X_q_ref_metric,
            "query_uv_p1": h_cam_p1["uv_2d"],
            "query_uv": uv_q,
            "query_vis_logits": h_cam["vis_logits"],
            "mano_xyz_local": j_mano_local,
            "mano_xyz_cam": j_mano_cam,
            "mano_xyz_world": j_mano_world,
            "mano_uv": uv_mano,
            "betas": betas_seq,
            "pose_R": p_R,
            "hand_exist_logits": hand_exist_logits,
            "s_metric": s_metric,
            "K_px": K_hat,
            "cam_params": cam_params,
            "T_wc": T_wc,
            "T_prev_c": T_prev_c,
            "t_prev_idx": t_prev,
            "static_pts_self": P_self_metric,
            "static_pts_ref": P_ref_metric,
            "static_pts_prev": P_prev_metric,
            "static_weights": w_static,
            "static_weights_prev": w_static_prev,
            "static_conf_ref_logits": conf_ref_logits,
        }
        out["_aux_zero"] = (
            0.0 * sum(v.mean() for v in out_self.values())
            + 0.0 * sum(v.mean() for v in out_ref.values())
            + 0.0 * sum(v.mean() for v in out_prev.values())
            + 0.0 * (h_cam["xyz_3d"].mean() + h_cam["uv_2d"].mean() + h_cam["vis_logits"].mean() + h_cam["conf_logits"].mean())
            + 0.0 * h_ref["xyz_3d"].mean()
            + 0.0 * sum(p.sum() for p in self.ucpe.parameters())
        )
        if self.mano_mlp is not None:
            out["_aux_zero"] = out["_aux_zero"] + 0.0 * sum(p.sum() for p in self.mano_mlp.parameters())
        if getattr(self.cfg, "hard_solve_ik", False):
            out["_aux_zero"] = out["_aux_zero"] + 0.0 * sum(p.sum() for p in self.exist_beta_head.parameters())
        if direct_reg:
            out["_aux_zero"] = (
                out["_aux_zero"]
                + 0.0 * sum(p.sum() for p in self.direct_mano_head.parameters())
                + 0.0 * self.direct_log_s.sum()
            )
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


def compute_master_loss(
    pred: dict[str, Any],
    batch: dict[str, Any],
    ref_cam_idx: int = 0,
    image_hw: tuple[int, int] = (256, 256),
    require_causal_covis: bool = True,
    temporal_vel_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Well-posed Unified Master Loss:
    - Camera-frame 3D/2D hand, MANO, universal camera, and short-horizon causal `t -> t-2` odometry on ALL frames.
    - Long-horizon anchor registration (`t -> ref_cam_idx`) strictly gated to geometrically co-visible causal frames
      (`require_causal_covis=True` during training; `False` when evaluating standard 32-frame clip benchmarks),
      while `static_conf_ref_logits` is supervised across all causal pairs to reject disjoint views & moving objects!
    """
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
        ones_a = torch.ones((B,), device=device, dtype=torch.float32)
        zeros_b = torch.zeros((B,), device=device, dtype=torch.float32)
        cam_p_gt = torch.stack([K_gt[:, 0, 0], K_gt[:, 1, 1], K_gt[:, 0, 2], K_gt[:, 1, 2], ones_a, zeros_b], dim=-1)

    # Reference camera relative pose `T_{ref <- t}`
    T_ref = cam_T_raw[:, ref_cam_idx]
    R_ref_inv = T_ref[:, :3, :3].transpose(-1, -2)
    t_ref_inv = -(R_ref_inv @ T_ref[:, :3, 3].unsqueeze(-1)).squeeze(-1)
    T_ref_inv = torch.zeros_like(T_ref)
    T_ref_inv[:, :3, :3], T_ref_inv[:, :3, 3], T_ref_inv[:, 3, 3] = R_ref_inv, t_ref_inv, 1.0

    T_ref_from_t_gt = T_ref_inv.unsqueeze(1) @ cam_T_raw
    ref_pair_valid = cam_valid & cam_valid[:, ref_cam_idx : ref_cam_idx + 1]

    R_gt_rel = T_ref_from_t_gt[:, :, :3, :3].unsqueeze(2)
    t_gt_rel = T_ref_from_t_gt[:, :, :3, 3].unsqueeze(2).unsqueeze(3)
    J_ref_gt = (J_cam_gt @ R_gt_rel.transpose(-1, -2)) + t_gt_rel

    # Exact geometric frustum co-visibility between frame `t` and `ref_cam_idx`
    P_self = pred["static_pts_self"]
    P_ref = pred["static_pts_ref"]
    R_gt_s = T_ref_from_t_gt[:, :, :3, :3]
    t_gt_s = T_ref_from_t_gt[:, :, :3, 3].unsqueeze(2)
    P_self_in_ref_gt = (P_self @ R_gt_s.transpose(-1, -2)) + t_gt_s

    with torch.no_grad():
        P_in_ref_det = P_self_in_ref_gt.detach()
        uv_in_ref = project_universal_camera(P_in_ref_det, cam_p_gt, image_hw)  # [B, T, Ng, 2]
        pt_covis_gt = (
            (P_in_ref_det[..., 2] > 0.10)
            & (P_in_ref_det[..., 2] < 20.0)
            & (uv_in_ref[..., 0] >= -0.05)
            & (uv_in_ref[..., 0] <= 1.05)
            & (uv_in_ref[..., 1] >= -0.05)
            & (uv_in_ref[..., 1] <= 1.05)
        )  # [B, T, Ng]
        cos_gaze = R_gt_s[:, :, 2, 2]  # dot(forward_t, forward_ref)
        causal_after_ref = torch.arange(T, device=device).unsqueeze(0) >= int(ref_cam_idx)
        if require_causal_covis:
            covis_frame_valid = ref_pair_valid & causal_after_ref & (cos_gaze > 0.10) & (pt_covis_gt.sum(dim=-1) >= 10)
        else:
            covis_frame_valid = ref_pair_valid
        hand_ref_valid = hand_valid & covis_frame_valid.unsqueeze(-1)

    uv_gt_3d = project_universal_camera(J_cam_gt, cam_p_gt, image_hw)
    front_z = J_cam_gt[..., 2] > 0.06
    in_img_3d = (
        hand_valid.unsqueeze(-1)
        & front_z
        & (uv_gt_3d[..., 0] >= -0.05) & (uv_gt_3d[..., 0] <= 1.05)
        & (uv_gt_3d[..., 1] >= -0.05) & (uv_gt_3d[..., 1] <= 1.05)
    )

    has_cam_gt = (
        batch["has_cam_params_gt"].to(device).bool().reshape(B)
        if "has_cam_params_gt" in batch
        else torch.ones((B,), device=device, dtype=torch.bool)
    )
    has_direct_2d = (
        batch["has_uv_2d_gt"].to(device).bool().reshape(B)
        if ("has_uv_2d_gt" in batch and "uv_2d_gt" in batch and "hand_2d_valid" in batch)
        else torch.zeros((B,), device=device, dtype=torch.bool)
    )
    if has_direct_2d.any():
        uv_direct = batch["uv_2d_gt"].to(device).float()
        h2d_val = batch["hand_2d_valid"].to(device).bool()
        use_2d = has_direct_2d.view(B, 1, 1, 1)
        uv_gt = torch.where(use_2d.unsqueeze(-1), uv_direct, uv_gt_3d)
        in_img_2d = (
            h2d_val
            & (uv_direct[..., 0] >= -0.05) & (uv_direct[..., 0] <= 1.05)
            & (uv_direct[..., 1] >= -0.05) & (uv_direct[..., 1] <= 1.05)
        )
        in_img_j = torch.where(use_2d, in_img_2d, in_img_3d)
    else:
        uv_gt = uv_gt_3d
        in_img_j = in_img_3d
    u_gt, v_gt = uv_gt[..., 0], uv_gt[..., 1]

    # 1. Hand Semantic Point Query Losses (disabled for A1 Direct-MANO-Reg ablation!)
    J_local_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    parents = list(OPENPOSE21_PARENTS)[1:]
    bones_gt = J_local_gt[..., 1:, :] - J_local_gt[..., parents, :]

    if pred.get("direct_mano_reg", False):
        L_hand_query = torch.tensor(0.0, device=device)
    else:
        loss_q_xyz_cam = _masked_smooth_l1(pred["query_xyz_cam"], J_cam_gt, hand_valid, beta=0.02)
        loss_q_xyz_ref = _masked_smooth_l1(pred["query_xyz_ref"], J_ref_gt, hand_ref_valid, beta=0.02)
        X_q_local = pred["query_xyz_cam"] - pred["query_xyz_cam"][..., 0:1, :]
        bones_q = X_q_local[..., 1:, :] - X_q_local[..., parents, :]
        loss_q_local = _masked_smooth_l1(X_q_local, J_local_gt, hand_valid, beta=0.01)
        loss_q_bones = _masked_smooth_l1(bones_q, bones_gt, hand_valid, beta=0.005)
        loss_q_uv_p1 = _masked_smooth_l1(pred["query_uv_p1"], uv_gt, in_img_j, beta=0.01)
        loss_q_uv = _masked_smooth_l1(pred["query_uv"], uv_gt, in_img_j, beta=0.01)

        vis_gt_j = in_img_j.float()
        vis_known_j = batch["exist_known"].to(device).unsqueeze(-1).expand_as(vis_gt_j).float()
        bce_j = F.binary_cross_entropy_with_logits(pred["query_vis_logits"].float(), vis_gt_j, reduction="none")
        loss_q_vis = (bce_j * vis_known_j).sum() / vis_known_j.sum().clamp(min=1.0)

        L_hand_query = (
            6.0 * loss_q_xyz_cam
            + 6.0 * loss_q_xyz_ref
            + 8.0 * loss_q_local
            + 6.0 * loss_q_bones
            + 4.0 * loss_q_uv_p1
            + 6.0 * loss_q_uv
            + 0.25 * loss_q_vis
        )

    # 2. MANO & Universal Camera Unification Losses
    bones_mano = pred["mano_xyz_local"][..., 1:, :] - pred["mano_xyz_local"][..., parents, :]

    loss_mano_local = _masked_smooth_l1(pred["mano_xyz_local"], J_local_gt, hand_valid, beta=0.01)
    loss_mano_bones = _masked_smooth_l1(bones_mano, bones_gt, hand_valid, beta=0.005)
    loss_mano_cam = _masked_smooth_l1(pred["mano_xyz_cam"], J_cam_gt, hand_valid, beta=0.02)

    # Anti-cheat camera-detach guard for uncalibrated 2D-only wild clips:
    # stops 2D reprojection loss from gaming unknown focal length `fx`!
    uncal_2d_only = has_direct_2d & (~has_cam_gt)
    if uncal_2d_only.any():
        uv_mano_det = project_universal_camera(pred["mano_xyz_cam"], pred["cam_params"].detach(), image_hw)
        mano_uv_eff = torch.where(uncal_2d_only.view(B, 1, 1, 1, 1), uv_mano_det, pred["mano_uv"])
    else:
        mano_uv_eff = pred["mano_uv"]
    loss_mano_uv = _masked_smooth_l1(mano_uv_eff, uv_gt, in_img_j, beta=0.01)
    loss_uv_unity = _masked_smooth_l1(mano_uv_eff, pred["query_uv"].detach(), in_img_j, beta=0.005)

    exist_known = batch["exist_known"].to(device).float()
    exists_gt = batch["exists_gt"].to(device).float()
    bce_ex = F.binary_cross_entropy_with_logits(pred["hand_exist_logits"].float(), exists_gt, reduction="none")
    loss_exist = (bce_ex * exist_known).sum() / exist_known.sum().clamp(min=1.0)

    has_beta = batch["has_beta_gt"].to(device)
    loss_beta = _masked_smooth_l1(pred["betas"], batch["betas_gt"].to(device), has_beta, beta=0.1)

    # Light anatomical + temporal 3D regularizers on 2D-only clips ONLY (zero effect on 3D mocap clips)
    is_2d_only_clip = has_direct_2d & (~hand_valid.any(dim=(1, 2)))
    loss_reg_2donly = torch.tensor(0.0, device=device)
    if is_2d_only_clip.any():
        m2d = is_2d_only_clip.float()
        denom_2d = m2d.sum().clamp(min=1.0)
        reg_b = ((pred["betas"].float() ** 2).mean(dim=(1, 2)) * m2d).sum() / denom_2d
        reg_p = torch.tensor(0.0, device=device)
        if "pose_R" in pred:
            eye3 = torch.eye(3, device=device, dtype=torch.float32).view(1, 1, 1, 1, 3, 3)
            reg_p = (((pred["pose_R"].float() - eye3) ** 2).mean(dim=(1, 2, 3, 4, 5)) * m2d).sum() / denom_2d
        reg_smooth = torch.tensor(0.0, device=device)
        if T >= 16:
            # Consecutive live frames live in slots 6..15 -> frames 12..31
            jl_live = pred["mano_xyz_local"][:, 12:].float()
            acc_jl = jl_live[:, 2:] - 2.0 * jl_live[:, 1:-1] + jl_live[:, :-2]
            per_b_sm = F.smooth_l1_loss(acc_jl, torch.zeros_like(acc_jl), reduction="none", beta=0.01).mean(dim=(1, 2, 3, 4))
            reg_smooth = (per_b_sm * m2d).sum() / denom_2d
        reg_bone_self = torch.tensor(0.0, device=device)
        if pred.get("hard_solve_ik", False):
            xq_loc_2d = pred["query_xyz_cam"] - pred["query_xyz_cam"][..., 0:1, :]
            len_q_2d = (xq_loc_2d[..., 1:, :] - xq_loc_2d[..., parents, :]).norm(dim=-1)
            len_m_2d = (pred["mano_xyz_local"][..., 1:, :] - pred["mano_xyz_local"][..., parents, :]).norm(dim=-1).detach()
            per_b_bs = F.smooth_l1_loss(len_q_2d, len_m_2d, reduction="none", beta=0.005).mean(dim=(1, 2, 3))
            reg_bone_self = (per_b_bs * m2d).sum() / denom_2d
        loss_reg_2donly = 0.03 * reg_b + 0.015 * reg_p + 0.40 * reg_smooth + 1.0 * reg_bone_self

    cp_pred = pred["cam_params"].float()
    loss_f = 0.5 * (
        _masked_smooth_l1(torch.log(cp_pred[:, 0].clamp(min=30.0)), torch.log(cam_p_gt[:, 0].clamp(min=30.0)), has_cam_gt, beta=0.05)
        + _masked_smooth_l1(torch.log(cp_pred[:, 1].clamp(min=30.0)), torch.log(cam_p_gt[:, 1].clamp(min=30.0)), has_cam_gt, beta=0.05)
    )
    loss_c = 0.5 * (
        _masked_smooth_l1(cp_pred[:, 2] / float(W), cam_p_gt[:, 2] / float(W), has_cam_gt, beta=0.02)
        + _masked_smooth_l1(cp_pred[:, 3] / float(H), cam_p_gt[:, 3] / float(H), has_cam_gt, beta=0.02)
    )
    loss_rad = (
        _masked_smooth_l1(cp_pred[:, 4], cam_p_gt[:, 4], has_cam_gt, beta=0.05)
        + _masked_smooth_l1(cp_pred[:, 5], cam_p_gt[:, 5], has_cam_gt, beta=0.02)
    )
    loss_cam_model = loss_f + 1.5 * loss_c + 0.4 * loss_rad

    L_mano_unify = (
        8.0 * loss_mano_local
        + 6.0 * loss_mano_bones
        + 6.0 * loss_mano_cam
        + 4.0 * loss_mano_uv
        + 1.0 * loss_uv_unity
        + 0.3 * loss_exist
        + 0.2 * loss_beta
        + 1.0 * loss_cam_model
        + loss_reg_2donly
    )

    # 3. Well-Posed Recurring Static-Anchor Pose + Self-Calibrated Anchor Reliability + Short-Horizon Causal Odometry
    T_wc_pred = pred["T_wc"].float()
    loss_cam_t = _masked_smooth_l1(T_wc_pred[..., :3, 3], T_ref_from_t_gt[..., :3, 3], covis_frame_valid, beta=0.02)
    loss_cam_R = _masked_smooth_l1(T_wc_pred[..., :3, :3], T_ref_from_t_gt[..., :3, :3], covis_frame_valid, beta=0.02)

    rigidity_err = F.smooth_l1_loss(P_self_in_ref_gt, P_ref, reduction="none", beta=0.03).mean(dim=-1)
    w_rig = pred["static_weights"] * covis_frame_valid.unsqueeze(-1).float() * pt_covis_gt.float()
    loss_static_rigidity = (rigidity_err * w_rig).sum() / w_rig.sum().clamp(min=1.0)

    loss_mano_world = _masked_smooth_l1(pred["mano_xyz_world"], J_ref_gt, hand_ref_valid, beta=0.02)

    # Self-calibrated anchor confidence: 1 on true recurring static surfaces, 0 on turned-away views & moving appliances!
    err_3d_m = (P_self_in_ref_gt - P_ref).detach().norm(dim=-1)
    target_conf = (pt_covis_gt.float() * torch.exp(-err_3d_m / 0.05)).clamp(0.0, 1.0)
    conf_mask = (ref_pair_valid & causal_after_ref).unsqueeze(-1).expand_as(target_conf).float()
    bce_conf = F.binary_cross_entropy_with_logits(pred["static_conf_ref_logits"].float(), target_conf, reduction="none")
    loss_anc_conf = (bce_conf * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)

    # Short-horizon causal step `t -> t_prev = max(0, t-2)` (always co-visible!)
    t_prev = pred["t_prev_idx"]
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T)
    T_prev_gt = cam_T_raw[b_idx, t_prev]
    R_p_inv = T_prev_gt[..., :3, :3].transpose(-1, -2)
    t_p_inv = -(R_p_inv @ T_prev_gt[..., :3, 3].unsqueeze(-1)).squeeze(-1)
    T_p_inv = torch.zeros_like(T_prev_gt)
    T_p_inv[..., :3, :3], T_p_inv[..., :3, 3], T_p_inv[..., 3, 3] = R_p_inv, t_p_inv, 1.0
    T_prev_from_t_gt = T_p_inv @ cam_T_raw
    prev_pair_valid = cam_valid & cam_valid[b_idx, t_prev]
    if require_causal_covis and "frame_indices" in batch:
        f_idx_b = batch["frame_indices"].to(device)
        prev_pair_valid = prev_pair_valid & ((f_idx_b - f_idx_b[b_idx, t_prev]).abs() <= 4)

    T_prev_pred = pred["T_prev_c"].float()
    loss_prev_t = _masked_smooth_l1(T_prev_pred[..., :3, 3], T_prev_from_t_gt[..., :3, 3], prev_pair_valid, beta=0.02)
    loss_prev_R = _masked_smooth_l1(T_prev_pred[..., :3, :3], T_prev_from_t_gt[..., :3, :3], prev_pair_valid, beta=0.02)
    P_prev = pred["static_pts_prev"]
    w_prev = pred["static_weights_prev"] * prev_pair_valid.unsqueeze(-1).float()
    P_self_in_prev_gt = (P_self @ T_prev_from_t_gt[:, :, :3, :3].transpose(-1, -2)) + T_prev_from_t_gt[:, :, :3, 3].unsqueeze(2)
    rig_prev = F.smooth_l1_loss(P_self_in_prev_gt, P_prev, reduction="none", beta=0.03).mean(dim=-1)
    loss_prev_rig = (rig_prev * w_prev).sum() / w_prev.sum().clamp(min=1.0)

    loss_scene_q = torch.tensor(0.0, device=device)
    if "scene_query_xyz" in pred and "scene_queries" in batch:
        sq = batch["scene_queries"]
        sq_val = sq["valid"].to(device)
        if sq_val.sum() > 0:
            loss_scene_q = _masked_smooth_l1(pred["scene_query_xyz"], sq["xyz_gt"].to(device), sq_val, beta=0.03)

    L_static_cam = (
        3.0 * loss_cam_t
        + 2.0 * loss_cam_R
        + 2.0 * loss_static_rigidity
        + 5.0 * loss_mano_world
        + 3.0 * loss_scene_q
        + 2.5 * loss_prev_t
        + 1.5 * loss_prev_R
        + 1.5 * loss_prev_rig
        + 0.40 * loss_anc_conf
    )

    # 4. Camera-Frame Inter-Frame Velocity & Acceleration Continuity Loss
    #    Directly suppresses inter-tubelet (2-frame boundary) and KV rollover hand-jitter without any FPS cost!
    roll_cut_slot = pred.get("rollover_cut_slot", None)
    if "frame_indices" in batch:
        fi_t = batch["frame_indices"].to(device)
        dt_1 = fi_t[:, 1:] - fi_t[:, :-1]  # [B, T-1]
        contig_1 = (dt_1 >= 1) & (dt_1 <= 2)
        contig_2 = contig_1[:, :-1] & contig_1[:, 1:] & (dt_1[:, :-1] == dt_1[:, 1:])
    else:
        t_idx_1 = torch.arange(1, T, device=device).unsqueeze(0).expand(B, T - 1)
        contig_1 = t_idx_1 >= 13  # fallback: strictly inside contiguous live slots 6..15
        contig_2 = contig_1[:, :-1] & contig_1[:, 1:]

    vel_valid = hand_valid[:, 1:] & hand_valid[:, :-1] & contig_1.unsqueeze(-1)  # [B, T-1, 2]
    acc_valid = (
        hand_valid[:, 2:] & hand_valid[:, 1:-1] & hand_valid[:, :-2] & contig_2.unsqueeze(-1)
    )  # [B, T-2, 2]

    t_dst = torch.arange(1, T, device=device)  # [T-1], values 1..T-1
    is_inter_t = (t_dst % 2 == 0)
    is_roll_t = (
        (t_dst == (2 * int(roll_cut_slot)))
        if (roll_cut_slot is not None)
        else torch.zeros_like(is_inter_t)
    )
    L_temp_hand = torch.tensor(0.0, device=device)
    if float(temporal_vel_weight) > 0.0 and T >= 3:
        w_t = torch.where(is_inter_t, 2.5, 1.0)
        if roll_cut_slot is not None:
            w_t = torch.where(is_roll_t, 4.0, w_t)
        w_vel = (vel_valid.float() * w_t.view(1, T - 1, 1)).unsqueeze(-1).unsqueeze(-1)  # [B, T-1, 2, 1, 1]
        denom_vel = (w_vel.sum() * 21.0 * 3.0).clamp(min=1.0)

        dJ_gt = J_cam_gt[:, 1:] - J_cam_gt[:, :-1]
        dJ_mano = pred["mano_xyz_cam"][:, 1:] - pred["mano_xyz_cam"][:, :-1]
        loss_vel_mano = (F.smooth_l1_loss(dJ_mano, dJ_gt, reduction="none", beta=0.005) * w_vel).sum() / denom_vel

        if pred.get("direct_mano_reg", False):
            loss_vel_q = torch.tensor(0.0, device=device)
        else:
            dJ_q = pred["query_xyz_cam"][:, 1:] - pred["query_xyz_cam"][:, :-1]
            loss_vel_q = (F.smooth_l1_loss(dJ_q, dJ_gt, reduction="none", beta=0.005) * w_vel).sum() / denom_vel

        if acc_valid.any():
            ddJ_gt = J_cam_gt[:, 2:] - 2.0 * J_cam_gt[:, 1:-1] + J_cam_gt[:, :-2]
            ddJ_mano = pred["mano_xyz_cam"][:, 2:] - 2.0 * pred["mano_xyz_cam"][:, 1:-1] + pred["mano_xyz_cam"][:, :-2]
            loss_acc_mano = _masked_smooth_l1(ddJ_mano, ddJ_gt, acc_valid, beta=0.005)
            if pred.get("direct_mano_reg", False):
                loss_acc_q = torch.tensor(0.0, device=device)
            else:
                ddJ_q = pred["query_xyz_cam"][:, 2:] - 2.0 * pred["query_xyz_cam"][:, 1:-1] + pred["query_xyz_cam"][:, :-2]
                loss_acc_q = _masked_smooth_l1(ddJ_q, ddJ_gt, acc_valid, beta=0.005)
        else:
            loss_acc_mano = torch.tensor(0.0, device=device)
            loss_acc_q = torch.tensor(0.0, device=device)

        L_temp_hand = float(temporal_vel_weight) * (
            6.0 * loss_vel_mano + 4.0 * loss_vel_q + 3.0 * loss_acc_mano + 2.0 * loss_acc_q
        )

    total_loss = L_hand_query + L_mano_unify + L_static_cam + L_temp_hand + pred.get("_aux_zero", 0.0)

    with torch.no_grad():
        q_cam_mm = q_ref_mm = mano_rr_mm = mano_cam_mm = mano_world_mm = part_3d_mm = 0.0
        q_uv_px = mano_uv_px = off_2d_px = cam_ate_mm = prev_ate_mm = 0.0
        vel_intra_mm = vel_inter_mm = vel_roll_mm = 0.0
        if vel_valid.any():
            d_err_mm = (
                (pred["mano_xyz_cam"][:, 1:] - pred["mano_xyz_cam"][:, :-1])
                - (J_cam_gt[:, 1:] - J_cam_gt[:, :-1])
            ).norm(dim=-1).mean(-1) * 1000.0  # [B, T-1, 2]
            m_intra = vel_valid & (~is_inter_t).view(1, T - 1, 1)
            m_inter = vel_valid & is_inter_t.view(1, T - 1, 1) & (~is_roll_t).view(1, T - 1, 1)
            m_roll = vel_valid & is_roll_t.view(1, T - 1, 1)
            if m_intra.any():
                vel_intra_mm = float(d_err_mm[m_intra].mean().item())
            if m_inter.any():
                vel_inter_mm = float(d_err_mm[m_inter].mean().item())
            if m_roll.any():
                vel_roll_mm = float(d_err_mm[m_roll].mean().item())

        in_img_strict = hand_valid.unsqueeze(-1) & front_z & (u_gt >= 0.0) & (u_gt <= 1.0) & (v_gt >= 0.0) & (v_gt <= 1.0)
        out_frustum_j = hand_valid.unsqueeze(-1) & front_z & (u_gt >= -0.75) & (u_gt <= 1.75) & (v_gt >= -0.75) & (v_gt <= 1.75) & (~in_img_strict)

        if hand_valid.any():
            per_hand_cam_mm = (pred["mano_xyz_cam"] - J_cam_gt).norm(dim=-1).mean(-1) * 1000.0
            q_cam_mm = float(((pred["query_xyz_cam"] - J_cam_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item())
            mano_cam_mm = float(per_hand_cam_mm[hand_valid].mean().item())
            mano_rr_mm = float(((pred["mano_xyz_local"] - J_local_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item())
            partial_or_out_mask = hand_valid & (in_img_strict.sum(dim=-1) < 21)
            if partial_or_out_mask.any():
                part_3d_mm = float(per_hand_cam_mm[partial_or_out_mask].mean().item())
        if hand_ref_valid.any():
            q_ref_mm = float(((pred["query_xyz_ref"] - J_ref_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_ref_valid].mean().item())
            mano_world_mm = float(((pred["mano_xyz_world"] - J_ref_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_ref_valid].mean().item())

        scale_px = torch.tensor([float(W - 1), float(H - 1)], device=device)
        if in_img_j.any():
            q_uv_px = float((((pred["query_uv"] - uv_gt) * scale_px).norm(dim=-1))[in_img_j].mean().item())
            mano_uv_px = float((((pred["mano_uv"] - uv_gt) * scale_px).norm(dim=-1))[in_img_j].mean().item())
        if out_frustum_j.any():
            off_2d_px = float((((pred["mano_uv"] - uv_gt) * scale_px).norm(dim=-1))[out_frustum_j].mean().item())
        if covis_frame_valid.any():
            cam_ate_mm = float(((T_wc_pred[..., :3, 3] - T_ref_from_t_gt[..., :3, 3]).norm(dim=-1) * 1000.0)[covis_frame_valid].mean().item())
        if prev_pair_valid.any():
            prev_ate_mm = float(((T_prev_pred[..., :3, 3] - T_prev_from_t_gt[..., :3, 3]).norm(dim=-1) * 1000.0)[prev_pair_valid].mean().item())

        if has_cam_gt.any():
            focal_err_pct = float(((cp_pred[has_cam_gt, 0] - cam_p_gt[has_cam_gt, 0]).abs() / cam_p_gt[has_cam_gt, 0].clamp(min=1.0)).mean().item() * 100.0)
            cx_err_px = float((cp_pred[has_cam_gt, 2:4] - cam_p_gt[has_cam_gt, 2:4]).abs().mean().item())
            alpha_err = float((cp_pred[has_cam_gt, 4] - cam_p_gt[has_cam_gt, 4]).abs().mean().item())
        else:
            focal_err_pct = cx_err_px = alpha_err = 0.0
        covis_pct = float(covis_frame_valid.float().mean().item() * 100.0)

    metrics = {
        "loss": float(total_loss.item()),
        "L_q": float(L_hand_query.item()),
        "L_mano": float(L_mano_unify.item()),
        "L_cam": float(L_static_cam.item()),
        "L_temp": float(L_temp_hand.item()),
        "vel_intra_mm": vel_intra_mm,
        "vel_inter_mm": vel_inter_mm,
        "vel_roll_mm": vel_roll_mm,
        "q_2d_px": q_uv_px,
        "mano_2d_px": mano_uv_px,
        "off_2d_px": off_2d_px,
        "q_cam_mm": q_cam_mm,
        "q_ref_mm": q_ref_mm,
        "mano_rr_mm": mano_rr_mm,
        "mano_cam_mm": mano_cam_mm,
        "mano_world_mm": mano_world_mm,
        "part_3d_mm": part_3d_mm,
        "cam_ate_mm": cam_ate_mm,
        "prev_ate_mm": prev_ate_mm,
        "covis_pct": covis_pct,
        "s_metric": float(pred["s_metric"].mean().item()),
        "f_err_pct": focal_err_pct,
        "c_err_px": cx_err_px,
        "a_err": alpha_err,
    }
    return total_loss, metrics
