"""Module 2 (v2): Gauge-Coupled Trunk with Framewise Velocity Integration,
Bounded Loop-Closure Relocalization, and In-Loop Hand-ROI Feature Sampling.

Key v2 upgrades validated from 600-step fast iteration:
1. Decouples camera decoding into two orthogonal heads:
   - `cam_step_head`: high-frequency frame-to-frame SE(3) velocity step (scaled by Bone-Ray Gauge),
     integrated uniformly across both intra-chunk and cross-chunk boundaries -> eliminates boundary jumps!
   - `cam_reloc_head`: global World-Ray SE(3) relocalization head attending to Tier-3 Static Revisit Map,
     handling Gap-Jumps directly and applying a smooth bounded complementary-filter pull during streaming!
2. In-Loop 21-Joint Reprojected ROI Feature Sampling:
   At each gauge layer, samples local visual features at the predicted 21 2D joint coordinates `(u, v)`
   from the spatial feature map and feeds them back into `HandQueries` for sub-pixel finger alignment.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import (
    apply_1d_temporal_rope,
    bone_ray_gauge_solve,
    log_time_offset,
    make_se3,
    matrix_to_rot6d,
    rot6d_to_matrix,
    transform_points,
)
from .mano_layer import BimanualMANO
from .memory import StreamingMemoryState, TriTierWorldRayMemory


class TrunkDecoderLayer(nn.Module):
    """Joint Self-Attention among structured queries + Temporal-RoPE Cross-Attention to World-Ray Memory."""

    def __init__(self, dim: int = 768, num_heads: int = 12, mem_dim: int = 1280, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, dim * 3)
        self.self_proj = nn.Linear(dim, dim)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(mem_dim)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(mem_dim, dim * 2)
        self.cross_proj = nn.Linear(dim, dim)

        ff_dim = int(dim * mlp_ratio)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, dim),
        )

    def forward(
        self,
        q_tokens: torch.Tensor,
        q_log_times: torch.Tensor,
        mem_tokens: torch.Tensor,
        mem_log_times: torch.Tensor,
    ) -> torch.Tensor:
        B, Nq, D = q_tokens.shape
        Nm = mem_tokens.shape[1]

        # 1. Structured Query Self-Attention (Camera <-> L/R Hands <-> Coarse Scene)
        x1 = self.norm1(q_tokens)
        sq, sk, sv = self.self_qkv(x1).chunk(3, dim=-1)
        sq = sq.reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        sk = sk.reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        sv = sv.reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        sq, sk = apply_1d_temporal_rope(sq, sk, q_log_times, q_log_times, rope_fraction=0.25)
        s_out = F.scaled_dot_product_attention(sq, sk, sv).transpose(1, 2).reshape(B, Nq, D)
        x = q_tokens + self.self_proj(s_out)

        # 2. World-Ray Memory Cross-Attention
        xq = self.cross_q(self.norm_q(x)).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        ck, cv = self.cross_kv(self.norm_kv(mem_tokens)).chunk(2, dim=-1)
        ck = ck.reshape(B, Nm, self.num_heads, self.head_dim).transpose(1, 2)
        cv = cv.reshape(B, Nm, self.num_heads, self.head_dim).transpose(1, 2)
        xq, ck = apply_1d_temporal_rope(xq, ck, q_log_times, mem_log_times, rope_fraction=0.25)
        c_out = F.scaled_dot_product_attention(xq, ck, cv).transpose(1, 2).reshape(B, Nq, D)
        x = x + self.cross_proj(c_out)

        # 3. FFN
        x = x + self.ff(self.norm_ff(x))
        return x


class GaugeCoupledTrunk(nn.Module):
    """12-layer Gauge-Coupled Trunk with Framewise Odometry + Soft Loop-Closure + Hand-ROI Sampling."""

    N_SCENE = 16
    TOKENS_PER_FRAME = 4 + N_SCENE  # 20 tokens/frame

    def __init__(
        self,
        dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        mem_dim: int = 1280,
        enc_dim: int = 1408,
        gauge_layers: tuple[int, ...] = (3, 7, 11),
        image_hw: tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.gauge_layers = set(gauge_layers)
        self.image_hw = image_hw

        self.cam_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.hand_queries = nn.Parameter(torch.randn(1, 2, dim) * 0.02)       # 0: Left, 1: Right
        self.inv_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)          # Focal & Beta observer
        self.scene_queries = nn.Parameter(torch.randn(1, self.N_SCENE, dim) * 0.02)

        self.frame_parity_emb = nn.Embedding(2, dim)
        self.prior_cond_proj = nn.Linear(22, dim)

        self.layers = nn.ModuleList(
            [TrunkDecoderLayer(dim=dim, num_heads=num_heads, mem_dim=mem_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(dim)

        # Hand prediction head: 6D global R (6) + 15*6D finger R (90) + free wrist t (3) + 21*2D uv (42) + vis (1) = 142
        self.hand_head = nn.Linear(dim, 6 + 90 + 3 + 42 + 1)
        self._init_hand_head()

        # Invariant observation head (log_fx_delta, log_fy_delta, f_conf(2), beta_LR(20), beta_conf(2)) = 26
        self.inv_head = nn.Linear(dim, 26)
        nn.init.zeros_(self.inv_head.weight)
        nn.init.zeros_(self.inv_head.bias)

        # Orthogonal Camera Heads:
        # 1) `cam_step_head`: frame-to-frame relative SE(3) step [6D rot (6) + 3D step t (3) + log_scale_res (1)] = 10
        self.cam_step_head = nn.Linear(dim, 10)
        self._init_identity_se3_head(self.cam_step_head, gate_bias=0.0)

        # 2) `cam_reloc_head`: global World-Ray SE(3) relocalization pose [6D rot (6) + 3D world t (3) + loop_gate_logit (1)] = 10
        self.cam_reloc_head = nn.Linear(dim, 10)
        self._init_identity_se3_head(self.cam_reloc_head, gate_bias=-2.5)

        # In-Loop Gauge Feedback Projectors
        self.gauge_to_cam = nn.Sequential(nn.Linear(13, dim), nn.GELU(), nn.Linear(dim, dim))
        self.gauge_to_hand = nn.Sequential(nn.Linear(7, dim), nn.GELU(), nn.Linear(dim, dim))
        self.gauge_to_scene = nn.Sequential(nn.Linear(13, dim), nn.GELU(), nn.Linear(dim, dim))

        # In-Loop 21-Joint Reprojected ROI Feature Sampler (samples local ViT + RGB features at 21 predicted joints!)
        self.joint_feat_compress = nn.Linear(enc_dim + 3, 48)
        self.hand_roi_feedback = nn.Sequential(
            nn.Linear(21 * 48, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        for mod in (self.gauge_to_cam, self.gauge_to_hand, self.gauge_to_scene, self.hand_roi_feedback):
            nn.init.zeros_(mod[-1].weight)
            nn.init.zeros_(mod[-1].bias)

    def _init_hand_head(self) -> None:
        nn.init.normal_(self.hand_head.weight, std=0.005)
        bias = torch.zeros_like(self.hand_head.bias)
        for j in range(16):
            bias[j * 6 + 0] = 1.0
            bias[j * 6 + 4] = 1.0
        bias[96:99] = torch.tensor([0.0, 0.05, 0.45])
        self.hand_head.bias.data.copy_(bias)

    @staticmethod
    def _init_identity_se3_head(head: nn.Linear, gate_bias: float = 0.0) -> None:
        nn.init.zeros_(head.weight)
        bias = torch.zeros_like(head.bias)
        bias[0] = 1.0  # Identity 6D rotation [1,0,0, 0,1,0]
        bias[4] = 1.0
        bias[9] = gate_bias
        head.bias.data.copy_(bias)

    def _sample_hand_roi_features(
        self,
        cur_enc_tokens: torch.Tensor,
        cur_rgb: torch.Tensor,
        uv_norm: torch.Tensor,
        grid_hw: tuple[int, int] = (16, 16),
    ) -> torch.Tensor:
        """Sample fine-grained local ViT + high-res RGB features at predicted 21 joint 2D locations.

        Args:
            cur_enc_tokens: [B, Tp, S, 1408]
            cur_rgb: [B, C, 3, H, W]
            uv_norm: [B, C, 2, 21, 2] in [0, 1]

        Returns:
            roi_emb: [B, C, 2, dim] per-hand articulated local visual feedback
        """
        B, Tp, S, C_enc = cur_enc_tokens.shape
        C = cur_rgb.shape[1]
        Hp, Wp = grid_hw
        dtype = cur_enc_tokens.dtype

        # Expand tubelets to per-frame spatial feature map [B*C, 1408, 16, 16]
        feat_map = (
            cur_enc_tokens.repeat_interleave(C // Tp, dim=1)
            .reshape(B * C, Hp, Wp, C_enc)
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
        )
        rgb_map = cur_rgb.reshape(B * C, 3, self.image_hw[0], self.image_hw[1]).float()

        # Grid coordinates in [-1, 1] for 2 hands x 21 joints = 42 points per frame
        grid = (uv_norm.float() * 2.0 - 1.0).reshape(B * C, 42, 1, 2)
        s_vit = F.grid_sample(feat_map, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)  # [B*C, 1408, 42]
        s_rgb = F.grid_sample(rgb_map, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)   # [B*C, 3, 42]

        joint_f = torch.cat([s_vit, s_rgb], dim=1).transpose(1, 2).to(dtype)  # [B*C, 42, 1411]
        comp = F.gelu(self.joint_feat_compress(joint_f)).reshape(B, C, 2, 21 * 48)
        return self.hand_roi_feedback(comp)  # [B, C, 2, dim]

    def _decode_hands_at_layer(
        self,
        h_tok: torch.Tensor,
        beta_locked: torch.Tensor,
        K_hat: torch.Tensor,
        mano: BimanualMANO,
    ) -> dict[str, torch.Tensor]:
        B, C, _, _ = h_tok.shape
        raw = self.hand_head(h_tok)  # [B, C, 2, 142]

        g_rot6d = raw[..., :6]
        p_rot6d = raw[..., 6:96].reshape(B, C, 2, 15, 6)
        t_free_raw = raw[..., 96:99]
        uv_raw = raw[..., 99:141].reshape(B, C, 2, 21, 2)
        vis_logits = raw[..., 141]
        hand_conf = torch.sigmoid(vis_logits)

        global_R = rot6d_to_matrix(g_rot6d)
        pose_R = rot6d_to_matrix(p_rot6d)

        side_x = torch.tensor([-0.10, 0.10], device=h_tok.device, dtype=t_free_raw.dtype).view(1, 1, 2)
        tx_free = t_free_raw[..., 0] + side_x
        ty_free = t_free_raw[..., 1]
        tz_free = F.softplus(t_free_raw[..., 2] + 0.35) + 0.10
        t_free = torch.stack([tx_free, ty_free, tz_free], dim=-1)

        base_u = torch.tensor([0.38, 0.62], device=h_tok.device, dtype=uv_raw.dtype).view(1, 1, 2, 1)
        u_norm = torch.sigmoid(uv_raw[..., 0] + torch.logit(base_u))
        v_norm = torch.sigmoid(uv_raw[..., 1] + 0.3)
        uv_norm = torch.stack([u_norm, v_norm], dim=-1)

        beta_exp = beta_locked.to(h_tok.dtype).unsqueeze(1).expand(B, C, 2, 10)
        j_local = mano(global_R, pose_R, beta_exp)

        K_exp = K_hat.unsqueeze(1).unsqueeze(2).expand(B, C, 2, 3, 3)
        t_gauge, w_gauge = bone_ray_gauge_solve(
            j_local_m=j_local,
            uv_norm=uv_norm,
            K_px=K_exp,
            hand_conf=hand_conf,
            image_hw=self.image_hw,
        )

        w_exp = w_gauge.unsqueeze(-1)
        t_wrist = (1.0 - w_exp) * t_free + w_exp * t_gauge

        log_ratio_lr = torch.log(t_gauge[..., 2].clamp(min=0.10) / t_free[..., 2].clamp(min=0.10)).clamp(-0.7, 0.7)
        w_sum = (w_gauge[..., 0] + w_gauge[..., 1]).clamp(min=1e-4)
        frame_gauge_conf = (w_gauge.max(dim=-1).values).clamp(0.0, 1.0)
        delta_log_scale = ((w_gauge * log_ratio_lr).sum(dim=-1) / w_sum) * frame_gauge_conf

        return {
            "global_R": global_R,
            "pose_R": pose_R,
            "j_local": j_local,
            "t_free": t_free,
            "t_gauge": t_gauge,
            "t_wrist": t_wrist,
            "j_cam": j_local + t_wrist.unsqueeze(-2),
            "uv_norm": uv_norm,
            "vis_logits": vis_logits,
            "w_gauge": w_gauge,
            "frame_gauge_conf": frame_gauge_conf,
            "delta_log_scale": delta_log_scale,
        }

    def forward(
        self,
        cur_rgb: torch.Tensor,
        cur_enc_tokens: torch.Tensor,
        cur_frame_times: torch.Tensor,
        cur_tubelet_times: torch.Tensor,
        state: StreamingMemoryState,
        memory_module: TriTierWorldRayMemory,
        mano: BimanualMANO,
        is_first_chunk: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, Tp, S, _ = cur_enc_tokens.shape
        C = cur_frame_times.shape[1]
        dtype = cur_enc_tokens.dtype
        device = cur_enc_tokens.device

        K_prev = memory_module.current_intrinsics(state, dtype=dtype)
        init_Twc_tub = state.last_T_wc.to(dtype).unsqueeze(1).expand(B, Tp, 4, 4)
        cur_mem_kv = memory_module.inject_world_rays(cur_enc_tokens, init_Twc_tub, K_prev)
        cur_mem_flat = cur_mem_kv.reshape(B, Tp * S, -1)

        chunk_desc = cur_mem_flat.float().mean(dim=1)
        hist_kv, hist_times = memory_module.retrieve_context(state, chunk_desc, dtype=dtype)

        t_anchor = cur_frame_times[:, 0:1].float()
        cur_mem_t = cur_tubelet_times.repeat_interleave(S, dim=1)
        if hist_kv is not None and hist_times is not None:
            all_mem_kv = torch.cat([hist_kv, cur_mem_flat], dim=1)
            all_mem_times = torch.cat([hist_times.float(), cur_mem_t.float()], dim=1)
        else:
            all_mem_kv = cur_mem_flat
            all_mem_times = cur_mem_t.float()
        all_mem_log_t = log_time_offset(all_mem_times - t_anchor, tau0=float(C))

        prior_vec = torch.cat([state.log_focal_mean, state.beta_mean.reshape(B, 20)], dim=-1).to(dtype)
        prior_emb = self.prior_cond_proj(prior_vec).view(B, 1, 1, self.dim)
        parity = torch.arange(C, device=device) % 2
        parity_emb = self.frame_parity_emb(parity).view(1, C, 1, self.dim).to(dtype)

        q_frame = torch.cat([
            self.cam_query.expand(B, 1, -1),
            self.hand_queries.expand(B, 2, -1),
            self.inv_query.expand(B, 1, -1),
            self.scene_queries.expand(B, self.N_SCENE, -1),
        ], dim=1).to(dtype)

        q = q_frame.unsqueeze(1).expand(B, C, self.TOKENS_PER_FRAME, self.dim) + prior_emb + parity_emb
        q_flat = q.reshape(B, C * self.TOKENS_PER_FRAME, self.dim)
        q_times = cur_frame_times.float().repeat_interleave(self.TOKENS_PER_FRAME, dim=1)
        q_log_t = log_time_offset(q_times - t_anchor, tau0=float(C))

        hand_out: dict[str, torch.Tensor] = {}
        K_live = K_prev
        beta_live = state.beta_mean.to(dtype)

        for l_idx, layer in enumerate(self.layers):
            q_flat = layer(q_flat, q_log_t, all_mem_kv, all_mem_log_t)

            if l_idx in self.gauge_layers:
                q_3d = q_flat.reshape(B, C, self.TOKENS_PER_FRAME, self.dim)
                if l_idx == max(self.gauge_layers):
                    q_3d = self.final_norm(q_3d)

                inv_tok = q_3d[:, :, 3, :].mean(dim=1)
                inv_pred = self.inv_head(inv_tok)
                obs_log_f = state.log_focal_mean.to(dtype) + 0.35 * torch.tanh(inv_pred[:, 0:2])
                obs_f_w = torch.sigmoid(inv_pred[:, 2:4]) * 2.0
                obs_beta = 3.0 * torch.tanh(inv_pred[:, 4:24].reshape(B, 2, 10))
                obs_b_w = torch.sigmoid(inv_pred[:, 24:26]) * 2.0

                if l_idx == max(self.gauge_layers):
                    memory_module.update_bayesian_invariants(state, obs_log_f, obs_f_w, obs_beta, obs_b_w)
                    K_live = memory_module.current_intrinsics(state, dtype=dtype)
                    beta_live = state.beta_mean.to(dtype)

                h_tok = q_3d[:, :, 1:3, :]
                hand_out = self._decode_hands_at_layer(h_tok, beta_live, K_live, mano)

                if l_idx < self.num_layers - 1:
                    uv_wrist = hand_out["uv_norm"][:, :, :, 0, :].reshape(B, C, 4)
                    cam_fb_in = torch.cat([
                        hand_out["t_wrist"].reshape(B, C, 6),
                        hand_out["w_gauge"],
                        hand_out["delta_log_scale"].unsqueeze(-1),
                        uv_wrist,
                    ], dim=-1)
                    hand_fb_in = torch.cat([
                        hand_out["t_wrist"],
                        hand_out["w_gauge"].unsqueeze(-1),
                        hand_out["delta_log_scale"].unsqueeze(-1).unsqueeze(-2).expand(B, C, 2, 1),
                        hand_out["uv_norm"][:, :, :, 0, :],
                    ], dim=-1)

                    # Reprojected 21-joint local ROI visual feature refinement!
                    roi_fb = self._sample_hand_roi_features(cur_enc_tokens, cur_rgb, hand_out["uv_norm"])

                    q_next = q_3d.clone()
                    q_next[:, :, 0, :] = q_next[:, :, 0, :] + self.gauge_to_cam(cam_fb_in)
                    q_next[:, :, 1:3, :] = q_next[:, :, 1:3, :] + self.gauge_to_hand(hand_fb_in) + roi_fb
                    q_next[:, :, 4:, :] = q_next[:, :, 4:, :] + self.gauge_to_scene(cam_fb_in).unsqueeze(2)
                    q_flat = q_next.reshape(B, C * self.TOKENS_PER_FRAME, self.dim)

        q_final = self.final_norm(q_flat.reshape(B, C, self.TOKENS_PER_FRAME, self.dim))
        cam_tok = q_final[:, :, 0, :]  # [B, C, D]

        # 1. Frame-to-frame high-frequency SE(3) velocity step (scaled by In-Loop Bone-Ray Gauge!)
        step_raw = self.cam_step_head(cam_tok)  # [B, C, 10]
        R_step = rot6d_to_matrix(step_raw[..., :6]).float()
        cam_log_s = 0.3 * torch.tanh(step_raw[..., 9].float())
        metric_scale = torch.exp((hand_out["delta_log_scale"].float() + cam_log_s).clamp(-0.7, 0.7)).unsqueeze(-1)
        t_step = step_raw[..., 6:9].float() * metric_scale
        T_step_all = make_se3(R_step, t_step)  # [B, C, 4, 4]

        # 2. Global World-Ray SE(3) relocalization pose from Tier-3 Static Revisit Map
        reloc_raw = self.cam_reloc_head(cam_tok)  # [B, C, 10]
        R_reloc = rot6d_to_matrix(reloc_raw[..., :6]).float()
        t_reloc = reloc_raw[..., 6:9].float()
        T_reloc_all = make_se3(R_reloc, t_reloc)  # [B, C, 4, 4]
        loop_gate = torch.sigmoid(reloc_raw[..., 9].float())  # [B, C] in [0, 1]

        # 3. Seamless Framewise Integration + Bounded Complementary Loop-Closure!
        T_prev = state.last_T_wc.float()
        prev_time = cur_frame_times[:, 0].float() if state.last_frame_time is None else state.last_frame_time.float()
        has_map = (state.map_count > 1)
        T_wc_frames: list[torch.Tensor] = []

        for f_i in range(C):
            cur_time = cur_frame_times[:, f_i].float()
            if is_first_chunk and f_i == 0:
                T_cur = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).expand(B, 4, 4)
            else:
                dt_phys = (cur_time - prev_time).abs()  # [B]
                is_gap_jump = (dt_phys > 4.5)           # [B] true when jumping across 50..900 frames!

                # Continuous integration branch (identical across intra-chunk and cross-chunk boundaries!)
                T_odom = T_prev @ T_step_all[:, f_i]

                if has_map:
                    # Soft bounded complementary pull towards Tier-3 relocalization pose (max ~2.2mm/frame -> zero jump!)
                    eta_t = (0.15 * loop_gate[:, f_i]).unsqueeze(-1)  # [B, 1]
                    t_diff = T_reloc_all[:, f_i, :3, 3] - T_odom[:, :3, 3]
                    t_pull = torch.tanh(t_diff / 0.025) * 0.025       # bounded within +-25mm * 0.15 <= 3.7mm/frame
                    t_fused = T_odom[:, :3, 3] + eta_t * t_pull

                    eta_r = (0.10 * loop_gate[:, f_i]).unsqueeze(-1)
                    d6_odom = matrix_to_rot6d(T_odom[:, :3, :3])
                    d6_reloc = matrix_to_rot6d(T_reloc_all[:, f_i, :3, :3])
                    R_fused = rot6d_to_matrix((1.0 - eta_r) * d6_odom + eta_r * d6_reloc)
                    T_stream = make_se3(R_fused, t_fused)
                else:
                    T_stream = T_odom

                # If Gap-Jump (>4 frames jump in training episode), jump directly via World-Ray Relocalization!
                gap_mask = is_gap_jump.view(B, 1, 1)
                T_cur = torch.where(gap_mask, T_reloc_all[:, f_i], T_stream)

            T_wc_frames.append(T_cur)
            T_prev = T_cur
            prev_time = cur_time

        state.last_frame_time = prev_time
        T_wc = torch.stack(T_wc_frames, dim=1)  # [B, C, 4, 4]

        T_wc_h = T_wc.unsqueeze(2).expand(B, C, 2, 4, 4)
        j_world = transform_points(T_wc_h, hand_out["j_cam"].float())

        return {
            "T_wc": T_wc,
            "T_reloc": T_reloc_all,
            "loop_gate": loop_gate,
            "K_px": K_live.float(),
            "betas": beta_live.float(),
            "j_cam": hand_out["j_cam"].float(),
            "j_world": j_world,
            "j_local": hand_out["j_local"].float(),
            "global_R": hand_out["global_R"].float(),
            "pose_R": hand_out["pose_R"].float(),
            "t_wrist": hand_out["t_wrist"].float(),
            "t_free": hand_out["t_free"].float(),
            "t_gauge": hand_out["t_gauge"].float(),
            "uv_norm": hand_out["uv_norm"].float(),
            "vis_logits": hand_out["vis_logits"].float(),
            "w_gauge": hand_out["w_gauge"].float(),
            "frame_gauge_conf": hand_out["frame_gauge_conf"].float(),
            "scene_tokens": q_final[:, :, 4:, :],
        }
