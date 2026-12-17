"""Module 3: Tri-Tier World-Ray KV Memory & Persistent Bayesian Invariants.

Maintains O(1)-bounded streaming state across arbitrary-length videos (minutes / thousands of frames):
1. Bayesian Invariants (K_hat, beta_hat): online inverse-variance posterior fusion for constant
   camera focal lengths (fx, fy) and wearer anatomical hand shape parameters (beta in R^10).
2. World-Space 6D Plücker Ray Injection: embeds predicted T_{w<-c} & K_hat into visual memory
   tokens so cross-attention operates directly in a unified 3D metric world ray frame.
3. Three specialized bounded memory tiers:
   - Tier 1 (`Recent Buffer`): FIFO sliding window of dense recent tubelets for smooth high-freq motion.
   - Tier 2 (`Hand Gauge Pins`): Top-K highest-SNR hand-scene co-occurrence tubelets locking metric scale.
   - Tier 3 (`Static Revisit Map`): Large viewpoint-diverse landmark pool with dynamic hand/object
     tokens suppressed, retrieving Top-K co-visible keyframes per step in O(1) compute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import build_intrinsics_from_focal, compute_world_plucker_rays


@dataclass
class StreamingMemoryState:
    """Mutable O(1)-bounded streaming state carried across chunks."""

    # Bayesian posterior for log-focal [B, 2] (log fx, log fy) and precision [B, 2]
    log_focal_mean: torch.Tensor
    log_focal_prec: torch.Tensor

    # Bayesian posterior for wearer bimanual hand shape beta [B, 2, 10] and precision [B, 2, 1]
    beta_mean: torch.Tensor
    beta_prec: torch.Tensor

    # Latest camera pose T_{w<-c} [B, 4, 4] and physical frame timestamp [B] for seamless cross-chunk integration
    last_T_wc: torch.Tensor
    last_frame_time: torch.Tensor | None = None

    # Tier 1: Recent dense buffer (list/ring of [B, S, D] tubelet KV tokens & timestamps [B])
    recent_kv: list[torch.Tensor] = field(default_factory=list)
    recent_times: list[torch.Tensor] = field(default_factory=list)

    # Tier 2: Hand Gauge Pins [B, K_gauge, S_pin, D], scores [B, K_gauge], times [B, K_gauge]
    gauge_kv: torch.Tensor | None = None
    gauge_scores: torch.Tensor | None = None
    gauge_times: torch.Tensor | None = None

    # Tier 3: Static Revisit Map [B, K_map, S_map, D], cam_dirs [B, K_map, 3], descriptors [B, K_map, D]
    map_kv: torch.Tensor | None = None
    map_dirs: torch.Tensor | None = None
    map_desc: torch.Tensor | None = None
    map_times: torch.Tensor | None = None
    map_count: int = 0

    def detach_state(self) -> "StreamingMemoryState":
        """Detach gradients across rollout boundary (Asymmetric Self-Induced Memory Rollout)."""
        return StreamingMemoryState(
            log_focal_mean=self.log_focal_mean.detach(),
            log_focal_prec=self.log_focal_prec.detach(),
            beta_mean=self.beta_mean.detach(),
            beta_prec=self.beta_prec.detach(),
            last_T_wc=self.last_T_wc.detach(),
            last_frame_time=None if self.last_frame_time is None else self.last_frame_time.detach(),
            recent_kv=[t.detach() for t in self.recent_kv],
            recent_times=[t.detach() for t in self.recent_times],
            gauge_kv=None if self.gauge_kv is None else self.gauge_kv.detach(),
            gauge_scores=None if self.gauge_scores is None else self.gauge_scores.detach(),
            gauge_times=None if self.gauge_times is None else self.gauge_times.detach(),
            map_kv=None if self.map_kv is None else self.map_kv.detach(),
            map_dirs=None if self.map_dirs is None else self.map_dirs.detach(),
            map_desc=None if self.map_desc is None else self.map_desc.detach(),
            map_times=None if self.map_times is None else self.map_times.detach(),
            map_count=self.map_count,
        )


class TriTierWorldRayMemory(nn.Module):
    """Projects encoder tokens into 1280-d World-Ray KV space and manages Tri-Tier Memory."""

    def __init__(
        self,
        enc_dim: int = 1408,
        mem_dim: int = 1280,
        max_recent_tubelets: int = 6,     # 12 frames dense recent history
        max_gauge_pins: int = 4,          # 4 top-SNR hand-scene anchor tubelets (pooled 8x8=64 tokens each)
        max_static_pool: int = 64,        # Up to 64 static landmark keyframes (covers multi-room minutes!)
        retrieve_static_topk: int = 8,    # Retrieve Top-8 co-visible static keyframes per query chunk
        image_hw: tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self.mem_dim = mem_dim
        self.max_recent_tubelets = max_recent_tubelets
        self.max_gauge_pins = max_gauge_pins
        self.max_static_pool = max_static_pool
        self.retrieve_static_topk = retrieve_static_topk
        self.image_hw = image_hw

        # Exact upstream name `memory_proj` compatibility (1408 -> 1280)
        self.memory_proj = nn.Linear(enc_dim, mem_dim)

        # Zero-initialized World-Space 6D Plücker Ray geometric adapter so step-0 features match D4RT
        self.ray_mlp = nn.Sequential(
            nn.Linear(6, mem_dim // 2),
            nn.GELU(),
            nn.Linear(mem_dim // 2, mem_dim),
        )
        nn.init.zeros_(self.ray_mlp[-1].weight)
        nn.init.zeros_(self.ray_mlp[-1].bias)

    def init_state(
        self,
        batch_size: int,
        aspect_ratio: torch.Tensor | None,
        device: torch.device,
    ) -> StreamingMemoryState:
        """Initialize neutral physical priors (~90 deg HFOV -> f ~ 128px on 256x256, beta = 0)."""
        H, W = self.image_hw
        if aspect_ratio is None:
            ar = torch.ones((batch_size, 1), device=device, dtype=torch.float32)
        else:
            ar = aspect_ratio.float().to(device).view(batch_size, 1).clamp(0.5, 2.5)

        # Isotropic physical focal corresponds to fy = fx * aspect when W_src/H_src = aspect compressed to square
        fx_init = torch.full((batch_size, 1), float(W) * 0.65, device=device, dtype=torch.float32)
        fy_init = fx_init * ar
        log_f = torch.log(torch.cat([fx_init, fy_init], dim=-1))
        log_f_prec = torch.full((batch_size, 2), 1.0, device=device, dtype=torch.float32)

        beta_mean = torch.zeros((batch_size, 2, 10), device=device, dtype=torch.float32)
        beta_prec = torch.full((batch_size, 2, 1), 1.0, device=device, dtype=torch.float32)

        eye4 = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)
        return StreamingMemoryState(
            log_focal_mean=log_f,
            log_focal_prec=log_f_prec,
            beta_mean=beta_mean,
            beta_prec=beta_prec,
            last_T_wc=eye4,
        )

    def current_intrinsics(self, state: StreamingMemoryState, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return locked posterior camera intrinsics K_hat [B, 3, 3] in pixels."""
        focal_xy = torch.exp(state.log_focal_mean).clamp(50.0, 800.0)
        return build_intrinsics_from_focal(focal_xy, self.image_hw).to(dtype)

    @staticmethod
    def update_bayesian_invariants(
        state: StreamingMemoryState,
        obs_log_focal: torch.Tensor,
        obs_focal_weight: torch.Tensor,
        obs_beta: torch.Tensor,
        obs_beta_weight: torch.Tensor,
    ) -> None:
        """Online inverse-variance Bayesian fusion of constant (K, beta) across the video."""
        wf = obs_focal_weight.float().clamp(0.0, 10.0)  # [B, 2]
        new_f_prec = state.log_focal_prec + wf
        state.log_focal_mean = (state.log_focal_prec * state.log_focal_mean + wf * obs_log_focal.float()) / new_f_prec
        state.log_focal_prec = new_f_prec.clamp(max=200.0)

        wb = obs_beta_weight.float().clamp(0.0, 10.0).unsqueeze(-1)  # [B, 2, 1]
        new_b_prec = state.beta_prec + wb
        state.beta_mean = (state.beta_prec * state.beta_mean + wb * obs_beta.float()) / new_b_prec
        state.beta_prec = new_b_prec.clamp(max=200.0)

    def inject_world_rays(
        self,
        enc_tokens: torch.Tensor,
        T_wc_tubelets: torch.Tensor,
        K_px: torch.Tensor,
        grid_hw: tuple[int, int] = (16, 16),
    ) -> torch.Tensor:
        """Project encoder tokens [B, Tp, S, 1408] -> [B, Tp, S, 1280] with 6D World Plücker Rays."""
        mem_base = self.memory_proj(enc_tokens)  # [B, Tp, S, 1280]
        plucker = compute_world_plucker_rays(T_wc_tubelets, K_px, grid_hw=grid_hw, image_hw=self.image_hw)
        return mem_base + self.ray_mlp(plucker.to(mem_base.dtype))

    @staticmethod
    def _pool_spatial_8x8(tokens: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        """Compress [B, S=256, D] -> [B, 64, D] via 2x2 average pooling to save 4x KV cache space."""
        B, S, D = tokens.shape
        Hp, Wp = grid_hw
        if Hp <= 8 and Wp <= 8:
            return tokens
        x = tokens.transpose(1, 2).reshape(B, D, Hp, Wp)
        x_pool = F.adaptive_avg_pool2d(x, output_size=(8, 8))
        return x_pool.flatten(2).transpose(1, 2)

    def retrieve_context(
        self,
        state: StreamingMemoryState,
        query_chunk_desc: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Assemble bounded historical World-Ray KV tokens & timestamps from Tiers 1 + 2 + 3.

        Args:
            state: current streaming memory state
            query_chunk_desc: [B, D] normalized visual descriptor of incoming chunk for Top-K map retrieval
            dtype: target compute dtype

        Returns:
            hist_kv: [B, N_hist, D] or None if chunk 0
            hist_times: [B, N_hist] physical frame timestamps of each historical token
        """
        kv_parts: list[torch.Tensor] = []
        time_parts: list[torch.Tensor] = []

        # Tier 1: Recent dense buffer
        for kv_t, tm_t in zip(state.recent_kv, state.recent_times):
            S = kv_t.shape[1]
            kv_parts.append(kv_t.to(dtype))
            time_parts.append(tm_t.unsqueeze(1).expand(-1, S))

        # Tier 2: Hand Gauge Pins (valid slots have score > 0)
        if state.gauge_kv is not None and state.gauge_scores is not None and state.gauge_times is not None:
            B, Kg, Sg, D = state.gauge_kv.shape
            kv_parts.append(state.gauge_kv.reshape(B, Kg * Sg, D).to(dtype))
            time_parts.append(state.gauge_times.unsqueeze(-1).expand(B, Kg, Sg).reshape(B, Kg * Sg))

        # Tier 3: Static Revisit Map (Top-K visual co-visibility retrieval out of up to 64+ slots!)
        if state.map_kv is not None and state.map_desc is not None and state.map_times is not None and state.map_count > 0:
            n_avail = state.map_count
            pool_kv = state.map_kv[:, :n_avail]      # [B, n_avail, Sm, D]
            pool_desc = state.map_desc[:, :n_avail]  # [B, n_avail, D]
            pool_tm = state.map_times[:, :n_avail]   # [B, n_avail]
            B, _, Sm, D = pool_kv.shape

            k_sel = min(self.retrieve_static_topk, n_avail)
            q_norm = F.normalize(query_chunk_desc.float(), dim=-1)  # [B, D]
            d_norm = F.normalize(pool_desc.float(), dim=-1)         # [B, n_avail, D]
            sim = torch.einsum("bd,bnd->bn", q_norm, d_norm)        # [B, n_avail]
            _, top_idx = torch.topk(sim, k=k_sel, dim=-1)           # [B, k_sel]

            idx_kv = top_idx.view(B, k_sel, 1, 1).expand(B, k_sel, Sm, D)
            sel_kv = torch.gather(pool_kv, dim=1, index=idx_kv).reshape(B, k_sel * Sm, D)
            sel_tm = torch.gather(pool_tm, dim=1, index=top_idx).unsqueeze(-1).expand(B, k_sel, Sm).reshape(B, k_sel * Sm)
            kv_parts.append(sel_kv.to(dtype))
            time_parts.append(sel_tm)

        if not kv_parts:
            return None, None
        return torch.cat(kv_parts, dim=1), torch.cat(time_parts, dim=1)

    def write_chunk(
        self,
        state: StreamingMemoryState,
        world_ray_kv: torch.Tensor,
        tubelet_times: torch.Tensor,
        T_wc_tubelets: torch.Tensor,
        gauge_reliability: torch.Tensor,
        dynamic_patch_prob: torch.Tensor | None,
        grid_hw: tuple[int, int] = (16, 16),
    ) -> None:
        """Write processed chunk's World-Ray KV tokens into Tiers 1, 2, and 3.

        Args:
            world_ray_kv: [B, Tp, S, D] world-ray-injected memory tokens
            tubelet_times: [B, Tp] physical timestamps
            T_wc_tubelets: [B, Tp, 4, 4] predicted camera poses
            gauge_reliability: [B, Tp] hand-ray metric gauge SNR in [0, 1]
            dynamic_patch_prob: [B, Tp, S] predicted dynamic foreground mask in [0, 1] (hands/moving objects)
        """
        B, Tp, S, D = world_ray_kv.shape
        device = world_ray_kv.device

        for t_i in range(Tp):
            kv_i = world_ray_kv[:, t_i]       # [B, S, D]
            tm_i = tubelet_times[:, t_i]      # [B]
            Twc_i = T_wc_tubelets[:, t_i]     # [B, 4, 4]
            g_score = gauge_reliability[:, t_i].float()  # [B]

            # 1. Update Tier 1: FIFO Recent Buffer
            state.recent_kv.append(kv_i)
            state.recent_times.append(tm_i)
            if len(state.recent_kv) > self.max_recent_tubelets:
                state.recent_kv.pop(0)
                state.recent_times.pop(0)

            # 2. Update Tier 2: Hand Gauge Pins (replace lowest-scoring slot when higher-SNR hand appears)
            pin_kv = self._pool_spatial_8x8(kv_i, grid_hw)  # [B, 64, D]
            Sg = pin_kv.shape[1]
            if state.gauge_kv is None:
                state.gauge_kv = pin_kv.unsqueeze(1).repeat(1, self.max_gauge_pins, 1, 1)
                init_sc = torch.full((B, self.max_gauge_pins), -1.0, device=device, dtype=torch.float32)
                init_sc[:, 0] = g_score
                state.gauge_scores = init_sc
                state.gauge_times = tm_i.unsqueeze(1).repeat(1, self.max_gauge_pins)
            else:
                min_sc, min_idx = state.gauge_scores.min(dim=-1)  # [B]
                do_update = g_score > (min_sc + 0.05)
                if do_update.any():
                    new_gkv = state.gauge_kv.clone()
                    new_gsc = state.gauge_scores.clone()
                    new_gtm = state.gauge_times.clone()
                    for b_idx in range(B):
                        if bool(do_update[b_idx]):
                            slot = int(min_idx[b_idx].item())
                            new_gkv[b_idx, slot] = pin_kv[b_idx]
                            new_gsc[b_idx, slot] = g_score[b_idx]
                            new_gtm[b_idx, slot] = tm_i[b_idx]
                    state.gauge_kv = new_gkv
                    state.gauge_scores = new_gsc
                    state.gauge_times = new_gtm

            # 3. Update Tier 3: Static Revisit Map (suppress dynamic hand tokens + viewpoint novelty check!)
            if dynamic_patch_prob is not None:
                static_w = (1.0 - dynamic_patch_prob[:, t_i].unsqueeze(-1).to(kv_i.dtype)).clamp(0.05, 1.0)
                static_kv_raw = kv_i * static_w
            else:
                static_kv_raw = kv_i

            map_slot_kv = self._pool_spatial_8x8(static_kv_raw, grid_hw)  # [B, 64, D]
            Sm = map_slot_kv.shape[1]
            slot_desc = F.normalize(map_slot_kv.float().mean(dim=1), dim=-1)  # [B, D]
            cam_fwd = F.normalize(Twc_i[:, :3, 2].float(), dim=-1)            # [B, 3] optical Z axis in world

            if state.map_kv is None:
                state.map_kv = torch.zeros((B, self.max_static_pool, Sm, D), dtype=map_slot_kv.dtype, device=device)
                state.map_dirs = torch.zeros((B, self.max_static_pool, 3), dtype=torch.float32, device=device)
                state.map_desc = torch.zeros((B, self.max_static_pool, D), dtype=torch.float32, device=device)
                state.map_times = torch.zeros((B, self.max_static_pool), dtype=tm_i.dtype, device=device)
                state.map_kv[:, 0] = map_slot_kv
                state.map_dirs[:, 0] = cam_fwd
                state.map_desc[:, 0] = slot_desc
                state.map_times[:, 0] = tm_i
                state.map_count = 1
            elif t_i == Tp - 1:
                # Attempt keyframe insertion once per chunk based on viewpoint/appearance novelty
                n_cur = state.map_count
                max_cos = torch.einsum("bd,bnd->bn", slot_desc, state.map_desc[:, :n_cur]).max(dim=-1).values
                max_dir = torch.einsum("bc,bnc->bn", cam_fwd, state.map_dirs[:, :n_cur]).max(dim=-1).values
                is_novel = (max_cos < 0.92) | (max_dir < 0.94)  # >~20 deg rotation or novel visual view

                if is_novel.any() or n_cur < 4:
                    new_mkv = state.map_kv.clone()
                    new_mdir = state.map_dirs.clone()
                    new_mdesc = state.map_desc.clone()
                    new_mtm = state.map_times.clone()
                    if n_cur < self.max_static_pool:
                        new_mkv[:, n_cur] = map_slot_kv
                        new_mdir[:, n_cur] = cam_fwd
                        new_mdesc[:, n_cur] = slot_desc
                        new_mtm[:, n_cur] = tm_i
                        state.map_count = n_cur + 1
                    else:
                        # Evict most redundant keyframe (highest descriptor similarity, sparing anchor slot 0)
                        red_idx = torch.einsum("bd,bnd->bn", slot_desc, state.map_desc[:, 1:]).argmax(dim=-1) + 1
                        for b_idx in range(B):
                            s_id = int(red_idx[b_idx].item())
                            new_mkv[b_idx, s_id] = map_slot_kv[b_idx]
                            new_mdir[b_idx, s_id] = cam_fwd[b_idx]
                            new_mdesc[b_idx, s_id] = slot_desc[b_idx]
                            new_mtm[b_idx, s_id] = tm_i[b_idx]
                    state.map_kv = new_mkv
                    state.map_dirs = new_mdir
                    state.map_desc = new_mdesc
                    state.map_times = new_mtm

        state.last_T_wc = T_wc_tubelets[:, -1]
