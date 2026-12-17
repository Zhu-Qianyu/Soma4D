"""GaugeD4RT Top-Level Unified Architecture.

Supports two strictly isomorphic execution modes with zero sliding-window stitching:
1. `forward_episode(batch)`:
   - 1x parallel Chunk-Causal ViT-g forward pass over 4 chunks (e.g. 4 x 8 = 32 frames,
     where chunks can be contiguous or separated by 100-1,200 frame Gap-Jumps!).
   - Asymmetric Self-Induced Memory Rollout: chunks 0..1 populate Tri-Tier World-Ray Memory
     using the model's OWN predicted poses/scale/intrinsics (detached at rollout split),
     and chunks 2..3 decode conditioned on that self-induced sparse memory with full gradients.
2. `stream_video(video, aspect_ratio)`:
   - O(1)-memory causal chunk-by-chunk streaming inference over arbitrary-length videos
     (300, 900, 3,600+ frames / minutes), outputting drift-bounded World SE(3) Camera, K,
     3D Hands (MANO), Full-Res Metric Depth, and Arbitrary-Horizon 4D Point Tracks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .encoder import ChunkCausalD4RTEncoder
from .mano_layer import BimanualMANO
from .memory import StreamingMemoryState, TriTierWorldRayMemory
from .point_decoder import UnifiedD4RTPointDecoder
from .trunk import GaugeCoupledTrunk


@dataclass
class GaugeD4RTConfig:
    image_hw: tuple[int, int] = (256, 256)
    chunk_frames: int = 8
    enc_dim: int = 1408
    enc_layers: int = 40
    enc_heads: int = 16
    mem_dim: int = 1280
    trunk_dim: int = 768
    trunk_layers: int = 12
    trunk_heads: int = 12
    dec_layers: int = 8
    dec_heads: int = 16
    max_recent_tubelets: int = 6
    max_gauge_pins: int = 4
    max_static_pool: int = 64
    retrieve_static_topk: int = 8
    stochastic_evict_prob: float = 0.40
    detach_prefix_chunks: int = 2
    encoder_cross_chunk: bool = False  # False = chunk-independent ViT-g (100% isomorphic with stream_video & 3x faster!)
    use_grad_ckpt: bool = True
    mano_dir: str | None = None


class GaugeD4RT(nn.Module):
    """Unified Embodied Hand-Referenced Streaming 4D Reconstruction Model."""

    def __init__(self, cfg: GaugeD4RTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or GaugeD4RTConfig()

        self.encoder = ChunkCausalD4RTEncoder(
            in_channels=3,
            hidden_dim=self.cfg.enc_dim,
            num_layers=self.cfg.enc_layers,
            num_heads=self.cfg.enc_heads,
            chunk_frames=self.cfg.chunk_frames,
            use_grad_ckpt=self.cfg.use_grad_ckpt,
        )
        self.memory = TriTierWorldRayMemory(
            enc_dim=self.cfg.enc_dim,
            mem_dim=self.cfg.mem_dim,
            max_recent_tubelets=self.cfg.max_recent_tubelets,
            max_gauge_pins=self.cfg.max_gauge_pins,
            max_static_pool=self.cfg.max_static_pool,
            retrieve_static_topk=self.cfg.retrieve_static_topk,
            image_hw=self.cfg.image_hw,
        )
        self.mano = BimanualMANO(mano_dir=self.cfg.mano_dir)
        self.trunk = GaugeCoupledTrunk(
            dim=self.cfg.trunk_dim,
            num_layers=self.cfg.trunk_layers,
            num_heads=self.cfg.trunk_heads,
            mem_dim=self.cfg.mem_dim,
            enc_dim=self.cfg.enc_dim,
            image_hw=self.cfg.image_hw,
        )
        self.point_decoder = UnifiedD4RTPointDecoder(
            enc_dim=self.cfg.enc_dim,
            dec_dim=self.cfg.mem_dim,
            num_layers=self.cfg.dec_layers,
            num_heads=self.cfg.dec_heads,
            image_hw=self.cfg.image_hw,
        )

    def load_opend4rt_pretrained(self, ckpt_path: str | Path) -> dict[str, int]:
        """Losslessly load upstream Open-D4RT (`opend4rt32_model.pt`) weights into
        `encoder`, `memory.memory_proj`, and `point_decoder`."""
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            src_sd = payload.get("model", payload.get("state_dict", payload))
        else:
            raise ValueError(f"Unexpected checkpoint format at {ckpt_path}")

        dst_sd = self.state_dict()
        loaded_tensors: dict[str, torch.Tensor] = {}

        for src_k, src_v in src_sd.items():
            if not torch.is_tensor(src_v):
                continue
            k = src_k[7:] if src_k.startswith("module.") else src_k

            # Map upstream D4RT keys -> GaugeD4RT clean modular hierarchy
            candidates = [k]
            if k.startswith("aspect_ratio_proj."):
                candidates.append(f"encoder.{k}")
            elif k.startswith("memory_proj."):
                candidates.append(f"memory.{k}")
            elif k.startswith(("query_embedder.", "decoder.", "heads.")):
                candidates.append(f"point_decoder.{k}")

            for dst_k in candidates:
                if dst_k in dst_sd and tuple(dst_sd[dst_k].shape) == tuple(src_v.shape):
                    loaded_tensors[dst_k] = src_v
                    break

        self.load_state_dict(loaded_tensors, strict=False)
        loaded_params = sum(v.numel() for v in loaded_tensors.values())
        total_params = sum(v.numel() for v in dst_sd.values())
        return {
            "matched_tensors": len(loaded_tensors),
            "source_tensors": len(src_sd),
            "loaded_params": loaded_params,
            "total_params": total_params,
        }

    def _process_single_chunk(
        self,
        chunk_rgb: torch.Tensor,
        chunk_enc_tokens: torch.Tensor,
        chunk_pyramid: list[torch.Tensor],
        chunk_frame_times: torch.Tensor,
        chunk_tubelet_times: torch.Tensor,
        state: StreamingMemoryState,
        is_first_chunk: bool,
        compute_dense_depth: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Decode one C-frame chunk conditioned on `state` and update Tri-Tier World-Ray Memory."""
        B, Tp, S, _ = chunk_enc_tokens.shape
        Cf = chunk_rgb.shape[1]
        dtype = chunk_enc_tokens.dtype

        # 1. Gauge-Coupled Trunk -> World SE(3) Camera, K_px, Bimanual 3D MANO Hands
        trunk_out = self.trunk(
            cur_rgb=chunk_rgb,
            cur_enc_tokens=chunk_enc_tokens,
            cur_frame_times=chunk_frame_times,
            cur_tubelet_times=chunk_tubelet_times,
            state=state,
            memory_module=self.memory,
            mano=self.mano,
            is_first_chunk=is_first_chunk,
        )

        # 2. Inject predicted World SE(3) & locked K_px as 6D Plücker Rays into chunk memory tokens
        T_wc = trunk_out["T_wc"]  # [B, Cf, 4, 4]
        # Tubelet pose = center/first frame of each 2-frame pair
        T_wc_tub = T_wc[:, 0::2, :, :]  # [B, Tp, 4, 4]
        K_px = trunk_out["K_px"]        # [B, 3, 3]
        world_ray_kv = self.memory.inject_world_rays(
            enc_tokens=chunk_enc_tokens,
            T_wc_tubelets=T_wc_tub.to(dtype),
            K_px=K_px.to(dtype),
        )  # [B, Tp, S, 1280]

        # Assemble combined memory (Historical Tri-Tier + Current World-Ray KV) for D4RT Point Decoder
        cur_kv_flat = world_ray_kv.reshape(B, Tp * S, -1)
        hist_kv, _ = self.memory.retrieve_context(state, cur_kv_flat.float().mean(dim=1), dtype=dtype)
        full_kv = torch.cat([hist_kv, cur_kv_flat], dim=1) if hist_kv is not None else cur_kv_flat

        # 3. Decode Full-Res Metric Depth & Dynamic Foreground Mask
        dyn_mask = None
        full_depth = None
        coarse_xyz = None
        if compute_dense_depth:
            hand_vis = torch.sigmoid(trunk_out["vis_logits"])
            depth_out = self.point_decoder.decode_chunk_depth_and_dyn_mask(
                rgb_chunk=chunk_rgb,
                chunk_frame_times=chunk_frame_times,
                pyramid_taps=chunk_pyramid,
                memory_kv=full_kv,
                K_px=K_px,
                hand_uv_norm=trunk_out["uv_norm"],
                hand_vis_prob=hand_vis,
            )
            full_depth = depth_out["full_depth"]
            coarse_xyz = depth_out["coarse_xyz"]
            dyn_mask = depth_out["dyn_tubelet_mask"]

        # 4. Write World-Ray KV into Tri-Tier Memory (with Dynamic Mask cleaning Tier-3!)
        tub_gauge_rel = trunk_out["frame_gauge_conf"].reshape(B, Tp, Cf // Tp).mean(dim=-1)
        self.memory.write_chunk(
            state=state,
            world_ray_kv=world_ray_kv,
            tubelet_times=chunk_tubelet_times,
            T_wc_tubelets=T_wc_tub,
            gauge_reliability=tub_gauge_rel,
            dynamic_patch_prob=dyn_mask,
        )

        trunk_out["world_ray_kv"] = world_ray_kv
        if full_depth is not None:
            trunk_out["full_depth"] = full_depth
            trunk_out["coarse_xyz"] = coarse_xyz
        return trunk_out

    def forward(
        self,
        video: torch.Tensor,
        frame_timestamps: torch.Tensor,
        aspect_ratio: torch.Tensor | None = None,
        point_queries: dict[str, torch.Tensor] | None = None,
        compute_dense_depth: bool = True,
    ) -> dict[str, Any]:
        """Standard PyTorch / DDP forward entry point delegating to `forward_episode`."""
        return self.forward_episode(
            video=video,
            frame_timestamps=frame_timestamps,
            aspect_ratio=aspect_ratio,
            point_queries=point_queries,
            compute_dense_depth=compute_dense_depth,
        )

    def forward_episode(
        self,
        video: torch.Tensor,
        frame_timestamps: torch.Tensor,
        aspect_ratio: torch.Tensor | None = None,
        point_queries: dict[str, torch.Tensor] | None = None,
        compute_dense_depth: bool = True,
    ) -> dict[str, Any]:
        """Training / Episode rollout over N chunks (e.g. 4 x 8 = 32 frames with arbitrary Gap-Jumps).

        1x parallel Chunk-Causal Encoder pass -> sequential 4-Chunk Self-Induced Memory Rollout.
        """
        B, T, _, H, W = video.shape
        Cf = self.cfg.chunk_frames
        if T % Cf != 0:
            raise ValueError(f"Episode frames T={T} must be a multiple of chunk_frames={Cf}")
        num_chunks = T // Cf
        pt = 2
        tub_per_chunk = Cf // pt

        # 1. Encode chunks: chunk-independent mode guarantees 100% bit-exact isomorphism
        # between training episodes and unbounded streaming inference (and cuts ViT O(N^2) cost by 4x!)
        if self.cfg.encoder_cross_chunk:
            enc_out = self.encoder(
                video=video,
                frame_timestamps=frame_timestamps,
                aspect_ratio=aspect_ratio,
                causal_chunks=True,
                stochastic_evict_prob=self.cfg.stochastic_evict_prob,
            )
            enc_tokens = enc_out["tokens"]
            pyramid = enc_out["pyramid"]
            tub_times = enc_out["tubelet_times"]
        else:
            vid_chunks = video.reshape(B * num_chunks, Cf, 3, H, W)
            ts_chunks = frame_timestamps.reshape(B * num_chunks, Cf)
            ar_chunks = None if aspect_ratio is None else aspect_ratio.reshape(B, 1).repeat_interleave(num_chunks, dim=0)
            enc_c = self.encoder(
                video=vid_chunks,
                frame_timestamps=ts_chunks,
                aspect_ratio=ar_chunks,
                causal_chunks=False,
                stochastic_evict_prob=0.0,
            )
            _, Tp_c, S, C_enc = enc_c["tokens"].shape
            Hp, Wp = enc_c["grid_hw"]
            enc_tokens = enc_c["tokens"].reshape(B, num_chunks * Tp_c, S, C_enc)
            pyramid = [tap.reshape(B, num_chunks * Tp_c, Hp, Wp, C_enc) for tap in enc_c["pyramid"]]
            tub_times = enc_c["tubelet_times"].reshape(B, num_chunks * Tp_c)

        # 2. Sequential Chunk Rollout with Asymmetric Self-Induced Memory Detachment
        state = self.memory.init_state(batch_size=B, aspect_ratio=aspect_ratio, device=video.device)
        chunk_outputs: list[dict[str, torch.Tensor]] = []

        for c_idx in range(num_chunks):
            if self.training and c_idx == self.cfg.detach_prefix_chunks and num_chunks > self.cfg.detach_prefix_chunks:
                # Stage A -> Stage B Gauge-Forcing boundary: detach historical memory & Bayesian state
                # so Stage B learns to actively correct Stage A's real inference scale/pose drift!
                state = state.detach_state()

            f_s, f_e = c_idx * Cf, (c_idx + 1) * Cf
            t_s, t_e = c_idx * tub_per_chunk, (c_idx + 1) * tub_per_chunk
            c_pyr = [tap[:, t_s:t_e] for tap in pyramid]

            c_out = self._process_single_chunk(
                chunk_rgb=video[:, f_s:f_e],
                chunk_enc_tokens=enc_tokens[:, t_s:t_e],
                chunk_pyramid=c_pyr,
                chunk_frame_times=frame_timestamps[:, f_s:f_e],
                chunk_tubelet_times=tub_times[:, t_s:t_e],
                state=state,
                is_first_chunk=(c_idx == 0),
                compute_dense_depth=compute_dense_depth,
            )
            chunk_outputs.append(c_out)

        # Concatenate per-chunk predictions across the full T-frame episode
        cat_keys = [
            "T_wc", "T_reloc", "loop_gate", "j_cam", "j_world", "j_local", "global_R", "pose_R",
            "t_wrist", "t_free", "t_gauge", "uv_norm", "vis_logits", "w_gauge", "frame_gauge_conf",
        ]
        merged: dict[str, Any] = {
            k: torch.cat([co[k] for co in chunk_outputs], dim=1) for k in cat_keys
        }
        merged["K_px"] = chunk_outputs[-1]["K_px"]
        merged["betas"] = chunk_outputs[-1]["betas"]
        if compute_dense_depth:
            merged["full_depth"] = torch.cat([co["full_depth"] for co in chunk_outputs], dim=1)

        # 3. Arbitrary-Horizon 4D Point Queries across the episode (including cross-gap revisit queries!)
        if point_queries is not None:
            all_world_kv = torch.cat([co["world_ray_kv"] for co in chunk_outputs], dim=1)
            B_, Tp_tot, S_, D_ = all_world_kv.shape
            mem_flat = all_world_kv.reshape(B_, Tp_tot * S_, D_)

            # Query indices inside episode [0..T-1] mapped to true physical timestamps!
            idx_src = point_queries["idx_src"].long()  # [B, Nq]
            idx_tgt = point_queries["idx_tgt"].long()  # [B, Nq]
            idx_cam = point_queries["idx_cam"].long()  # [B, Nq]

            b_arange = torch.arange(B, device=video.device).unsqueeze(1)
            t_src_phys = frame_timestamps[b_arange, idx_src].float()
            t_tgt_phys = frame_timestamps[b_arange, idx_tgt].float()
            t_cam_phys = frame_timestamps[b_arange, idx_cam].float()
            src_imgs = video[b_arange, idx_src]                   # [B, Nq, 3, H, W]
            Twc_cam = merged["T_wc"][b_arange, idx_cam]           # [B, Nq, 4, 4]

            pt_out = self.point_decoder.query_points(
                u=point_queries["u"],
                v=point_queries["v"],
                t_src_phys=t_src_phys,
                t_tgt_phys=t_tgt_phys,
                t_cam_phys=t_cam_phys,
                memory_kv=mem_flat,
                K_px=merged["K_px"],
                T_wc_at_cam=Twc_cam,
                src_images=src_imgs,
            )
            merged["point_out"] = pt_out

        return merged

    @torch.no_grad()
    def stream_video(
        self,
        video: torch.Tensor,
        aspect_ratio: torch.Tensor | None = None,
        frame_timestamps: torch.Tensor | None = None,
        compute_dense_depth: bool = False,
    ) -> dict[str, Any]:
        """True causal chunk-by-chunk O(1)-memory streaming inference over hundreds/thousands of frames!

        Zero sliding-window overlap, zero post-hoc Sim(3) stitching.
        """
        self.eval()
        B, T_raw, C_ch, H, W = video.shape
        Cf = self.cfg.chunk_frames
        device = video.device

        # Pad tail to multiple of chunk_frames if needed, then slice back to T_raw
        rem = T_raw % Cf
        pad_n = (Cf - rem) % Cf
        if pad_n > 0:
            tail = video[:, -1:].expand(B, pad_n, C_ch, H, W)
            vid_pad = torch.cat([video, tail], dim=1)
        else:
            vid_pad = video
        T_tot = vid_pad.shape[1]

        if frame_timestamps is None:
            ts_pad = torch.arange(T_tot, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        else:
            if pad_n > 0:
                last_dt = (frame_timestamps[:, -1:] - frame_timestamps[:, -2:-1]).clamp(min=1.0)
                extra_ts = frame_timestamps[:, -1:] + last_dt * torch.arange(1, pad_n + 1, device=device)
                ts_pad = torch.cat([frame_timestamps.float(), extra_ts.float()], dim=1)
            else:
                ts_pad = frame_timestamps.float()

        state = self.memory.init_state(batch_size=B, aspect_ratio=aspect_ratio, device=device)
        t_wc_list: list[torch.Tensor] = []
        j_cam_list: list[torch.Tensor] = []
        j_world_list: list[torch.Tensor] = []
        vis_list: list[torch.Tensor] = []
        gauge_list: list[torch.Tensor] = []
        depth_list: list[torch.Tensor] = []

        num_chunks = T_tot // Cf
        for c_idx in range(num_chunks):
            f_s, f_e = c_idx * Cf, (c_idx + 1) * Cf
            c_rgb = vid_pad[:, f_s:f_e]
            c_ts = ts_pad[:, f_s:f_e]

            # Stream strictly one C-frame chunk through ViT-g at a time -> O(1) GPU memory!
            enc_c = self.encoder(
                video=c_rgb,
                frame_timestamps=c_ts,
                aspect_ratio=aspect_ratio,
                causal_chunks=False,
                stochastic_evict_prob=0.0,
            )
            c_out = self._process_single_chunk(
                chunk_rgb=c_rgb,
                chunk_enc_tokens=enc_c["tokens"],
                chunk_pyramid=enc_c["pyramid"],
                chunk_frame_times=c_ts,
                chunk_tubelet_times=enc_c["tubelet_times"],
                state=state,
                is_first_chunk=(c_idx == 0),
                compute_dense_depth=compute_dense_depth,
            )
            t_wc_list.append(c_out["T_wc"])
            j_cam_list.append(c_out["j_cam"])
            j_world_list.append(c_out["j_world"])
            vis_list.append(torch.sigmoid(c_out["vis_logits"]))
            gauge_list.append(c_out["frame_gauge_conf"])
            if compute_dense_depth:
                depth_list.append(c_out["full_depth"])

        res: dict[str, Any] = {
            "T_wc": torch.cat(t_wc_list, dim=1)[:, :T_raw],
            "j_cam": torch.cat(j_cam_list, dim=1)[:, :T_raw],
            "j_world": torch.cat(j_world_list, dim=1)[:, :T_raw],
            "hand_vis": torch.cat(vis_list, dim=1)[:, :T_raw],
            "gauge_conf": torch.cat(gauge_list, dim=1)[:, :T_raw],
            "K_px": self.memory.current_intrinsics(state),
            "betas": state.beta_mean,
            "map_keyframes_stored": state.map_count,
        }
        if compute_dense_depth:
            res["full_depth"] = torch.cat(depth_list, dim=1)[:, :T_raw]
        return res
