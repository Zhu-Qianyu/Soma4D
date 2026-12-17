"""Real-Time Constant-Memory (600 MB KV) Streaming Engine for Soma4D (115+ FPS).

Combines:
1. `FlashCUDAGraphKVCacheEngine`: Contiguous packed-prefix KV cache (`600.1 MB`) across
   20 odd ViT-g encoder layers and 8 decoder cross-attention layers, executing unmasked
   FlashAttention-2 (`attn_mask=None`) inside lazily captured CUDA Graphs.
2. `Soma4DStreamer`: Infinite-horizon causal streaming with:
   - Two-tier memory (`[6 persistent static anchors | 10 causal live ring slots]`),
   - Max-Min SE(3) k-Center anchor eviction (Slot 0 permanently pinned to world origin),
   - Unified slow-gauge MAP recursion (`cam_params`, `betas`, `s_metric`),
   - CUDA-Graphed closed-form Swing-IK, FastBimanualMANO, 3x3 unit-ray wrist solver,
     and zero-cuSOLVER Horn-Power Kabsch SE(3),
   - Built-in online fixed-lookahead (`66 ms`) 2nd-order acceleration regularization on
     both camera-frame hands and SE(3) camera poses.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .backbone import PretrainedOpenD4RT, sinusoidal_position_embedding
from .camera import (
    compute_universal_camera_normal_eqs,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    solve_universal_camera_from_normal_eqs,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from .ik import (
    OPENPOSE21_PARENTS,
    differentiable_swing_ik,
    fast_weighted_kabsch_se3,
    horn_3x3_to_rotmat,
    rot6d_to_matrix,
)
from .mano import FastBimanualMANO
from .model import Soma4DModel
from .smoother import _get_accel2_inv_cache, smooth_accel2_joints_3d, smooth_accel2_poses_se3


@dataclass
class AnchorSlotState:
    slot_idx: int
    global_frame_pair: tuple[int, int]
    frames_rgb: torch.Tensor
    T_w_from_f0: torch.Tensor
    last_active_frame: int = 0
    hit_count: int = 0


def _se3_norm_dist(Ta: torch.Tensor, Tb: torch.Tensor) -> float:
    dt = float((Ta[:3, 3] - Tb[:3, 3]).norm().item()) / 0.50
    tr = float(((Ta[:3, :3].T @ Tb[:3, :3]).trace().item() - 1.0) * 0.5)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, tr)))) / 30.0
    return dt + ang


def select_anchor_eviction_slot(
    anchors: dict[int, AnchorSlotState],
    max_anchors: int,
    next_anchor_slot: int,
    num_promoted: int,
    policy: str = "coverage",
    last_active_map: dict[int, int] | None = None,
    hit_count_map: dict[int, int] | None = None,
    new_pose: torch.Tensor | None = None,
) -> int:
    """Select anchor slot for promotion (Slot 0 is permanently pinned and never evicted)."""
    if next_anchor_slot < max_anchors:
        return next_anchor_slot
    candidates = [s for s in range(1, max_anchors) if s in anchors]
    if not candidates:
        return 1
    if policy == "fifo":
        return 1 + ((num_promoted - 1) % max(1, max_anchors - 1))

    def _la(s: int) -> int:
        return int(last_active_map.get(s, 0)) if last_active_map is not None else int(anchors[s].last_active_frame)

    def _hc(s: int) -> int:
        return int(hit_count_map.get(s, 0)) if hit_count_map is not None else int(anchors[s].hit_count)

    if policy == "coverage" and len(anchors) >= 2:
        all_slots = sorted(anchors.keys())
        poses = {s: anchors[s].T_w_from_f0.detach().float().cpu() for s in all_slots}
        new_p = new_pose.detach().float().cpu() if new_pose is not None else None
        best_slot = candidates[0]
        best_score: tuple[float, float, int, int] = (-1.0, -1.0, 10**9, 10**9)
        for s in candidates:
            kept = [poses[b] for b in all_slots if b != s]
            if new_p is not None:
                kept.append(new_p)
            n_k = len(kept)
            min_pair = 1e9
            nn_sum = 0.0
            for i in range(n_k):
                d_nn = 1e9
                for j in range(n_k):
                    if i == j:
                        continue
                    d = _se3_norm_dist(kept[i], kept[j])
                    if d < d_nn:
                        d_nn = d
                    if i < j and d < min_pair:
                        min_pair = d
                nn_sum += d_nn
            score = (round(min_pair, 4), round(nn_sum, 4), -_la(s), -_hc(s))
            if score > best_score:
                best_score = score
                best_slot = s
        return best_slot

    return min(candidates, key=lambda s: (_la(s), _hc(s)))


class FlashCUDAGraphKVCacheEngine:
    """Contiguous packed-prefix KV-cache engine (`600.1 MB`) with unmasked FlashAttention-2 & CUDA Graphs."""

    def __init__(
        self,
        d4rt: PretrainedOpenD4RT,
        num_tubelets: int = 16,
        num_anchor_tubelets: int = 6,
        tokens_per_tubelet: int = 256,
        dec_buckets: tuple[int, ...] = (128, 256, 384, 512, 640, 768, 1024, 1280),
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.bfloat16,
        use_cuda_graph: bool = True,
    ) -> None:
        self.d4rt = d4rt
        self.num_tubelets = num_tubelets
        self.num_anchor_tubelets = num_anchor_tubelets
        self.S = tokens_per_tubelet
        self.total_tok = 1 + num_tubelets * tokens_per_tubelet
        self.device = device
        self.dtype = dtype
        self._use_amp = (device.type == "cuda") and (dtype in (torch.bfloat16, torch.float16))
        self.use_cuda_graph = bool(use_cuda_graph and device.type == "cuda")

        self.num_odd = len(d4rt.encoder.blocks) // 2
        self.enc_heads = d4rt.encoder.blocks[0].num_heads
        self.enc_hdim = d4rt.encoder.blocks[0].head_dim
        self.num_dec = len(d4rt.decoder.blocks)
        self.dec_heads = d4rt.decoder.blocks[0].num_heads
        self.dec_hdim = d4rt.decoder.blocks[0].head_dim

        self.k_enc = [torch.zeros((1, self.enc_heads, self.total_tok, self.enc_hdim), device=device, dtype=dtype) for _ in range(self.num_odd)]
        self.v_enc = [torch.zeros_like(t) for t in self.k_enc]
        self.k_dec = [torch.zeros((1, self.dec_heads, self.total_tok, self.dec_hdim), device=device, dtype=dtype) for _ in range(self.num_dec)]
        self.v_dec = [torch.zeros_like(t) for t in self.k_dec]

        self.pos_all = sinusoidal_position_embedding(num_tubelets * tokens_per_tubelet, d4rt.encoder.hidden_dim, device).to(dtype)
        self._slot_pos = [self.pos_all[s * self.S : (s + 1) * self.S].unsqueeze(0).contiguous() for s in range(num_tubelets)]
        self._active_logical: list[int] = []
        self.initialized_extra = False

        self._enc_frames_buf = torch.zeros((1, 2, 3, 256, 256), device=device, dtype=dtype)
        self._enc_pos_buf = torch.zeros((1, self.S, d4rt.encoder.hidden_dim), device=device, dtype=dtype)
        self.dec_buckets = tuple(sorted(dec_buckets))
        self._dec_q_bufs = {nq: torch.zeros((1, nq, 1280), device=device, dtype=dtype) for nq in self.dec_buckets}
        self._dec_out_bufs = {nq: torch.zeros((1, nq, 1280), device=device, dtype=dtype) for nq in self.dec_buckets}

        self._enc_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._dec_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._capture_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._kv_graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None

    def kv_cache_megabytes(self) -> float:
        n_bytes = sum(t.numel() * t.element_size() for t in self.k_enc + self.v_enc + self.k_dec + self.v_dec)
        return float(n_bytes) / (1024.0 * 1024.0)

    def clear_live_slots(self) -> None:
        self._active_logical = [k for k in self._active_logical if k < self.num_anchor_tubelets]

    def _alloc_physical_slot(self, slot_idx: int) -> int:
        if slot_idx in self._active_logical:
            return self._active_logical.index(slot_idx)
        ins = 0
        while ins < len(self._active_logical) and self._active_logical[ins] < slot_idx:
            ins += 1
        n_tail = len(self._active_logical) - ins
        if n_tail > 0:
            src_s = 1 + ins * self.S
            src_e = src_s + n_tail * self.S
            dst_s, dst_e = src_s + self.S, src_e + self.S
            for i in range(self.num_odd):
                self.k_enc[i][:, :, dst_s:dst_e, :].copy_(self.k_enc[i][:, :, src_s:src_e, :].clone())
                self.v_enc[i][:, :, dst_s:dst_e, :].copy_(self.v_enc[i][:, :, src_s:src_e, :].clone())
            for i in range(self.num_dec):
                self.k_dec[i][:, :, dst_s:dst_e, :].copy_(self.k_dec[i][:, :, src_s:src_e, :].clone())
                self.v_dec[i][:, :, dst_s:dst_e, :].copy_(self.v_dec[i][:, :, src_s:src_e, :].clone())
        self._active_logical.insert(ins, slot_idx)
        return ins

    def _enc_slice_body(self, frames_2: torch.Tensor, pos_256: torch.Tensor, kv_start: int, kv_end: int) -> torch.Tensor:
        enc = self.d4rt.encoder
        S = self.S
        tok = enc.patch_embed(frames_2.permute(0, 2, 1, 3, 4)).flatten(2).transpose(1, 2) + pos_256

        odd_i = 0
        for idx, blk in enumerate(enc.blocks):
            if idx % 2 == 0:
                tok = blk(tok)
            else:
                qkv = F.linear(blk.norm_attn(tok), blk.attn.in_proj_weight, blk.attn.in_proj_bias)
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.reshape(1, S, self.enc_heads, self.enc_hdim).transpose(1, 2)
                k = k.reshape(1, S, self.enc_heads, self.enc_hdim).transpose(1, 2)
                v = v.reshape(1, S, self.enc_heads, self.enc_hdim).transpose(1, 2)
                self.k_enc[odd_i][:, :, kv_start:kv_end, :].copy_(k)
                self.v_enc[odd_i][:, :, kv_start:kv_end, :].copy_(v)
                out = F.scaled_dot_product_attention(q, self.k_enc[odd_i][:, :, :kv_end, :], self.v_enc[odd_i][:, :, :kv_end, :]).transpose(1, 2).reshape(1, S, -1)
                h = tok + blk.attn.out_proj(out)
                tok = h + blk.ff(blk.norm_ff(h))
                odd_i += 1

        mem_slot = self.d4rt.memory_proj(enc.final_norm(tok))
        for d_idx, dblk in enumerate(self.d4rt.decoder.blocks):
            kv_in = dblk.norm_kv(mem_slot)
            _, w_k, w_v = dblk.cross_attn.in_proj_weight.chunk(3, dim=0)
            _, b_k, b_v = dblk.cross_attn.in_proj_bias.chunk(3, dim=0)
            kd = F.linear(kv_in, w_k, b_k).reshape(1, S, self.dec_heads, self.dec_hdim).transpose(1, 2)
            vd = F.linear(kv_in, w_v, b_v).reshape(1, S, self.dec_heads, self.dec_hdim).transpose(1, 2)
            self.k_dec[d_idx][:, :, kv_start:kv_end, :].copy_(kd)
            self.v_dec[d_idx][:, :, kv_start:kv_end, :].copy_(vd)
        return mem_slot

    def _dec_slice_body(self, q_tok: torch.Tensor, total_active: int) -> torch.Tensor:
        Nq = q_tok.shape[1]
        x = q_tok
        for d_idx, dblk in enumerate(self.d4rt.decoder.blocks):
            w_q, _, _ = dblk.cross_attn.in_proj_weight.chunk(3, dim=0)
            b_q, _, _ = dblk.cross_attn.in_proj_bias.chunk(3, dim=0)
            q = F.linear(dblk.norm_q(x), w_q, b_q).reshape(1, Nq, self.dec_heads, self.dec_hdim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, self.k_dec[d_idx][:, :, :total_active, :], self.v_dec[d_idx][:, :, :total_active, :]).transpose(1, 2).reshape(1, Nq, -1)
            h = x + dblk.cross_attn.out_proj(out)
            x = h + dblk.ff(dblk.norm_ff(h))
        return self.d4rt.decoder.out_norm(x)

    @torch.no_grad()
    def warmup_common_graphs(self) -> float:
        if not self.use_cuda_graph or self._capture_stream is None:
            return 0.0
        t0 = time.perf_counter()
        s = self._capture_stream
        torch.cuda.synchronize(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=self.dtype, enabled=self._use_amp, cache_enabled=False):
            for _ in range(2):
                _ = self._enc_slice_body(self._enc_frames_buf, self._enc_pos_buf, 1, 257)
                _ = self._dec_slice_body(self._dec_q_bufs[256], 257)
            for p_idx in range(self.num_tubelets):
                if p_idx not in self._enc_graphs:
                    kv_s = 1 + p_idx * self.S
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._kv_graph_pool, stream=s):
                        _ = self._enc_slice_body(self._enc_frames_buf, self._enc_pos_buf, kv_s, kv_s + self.S)
                    self._enc_graphs[p_idx] = g
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    @torch.no_grad()
    def init_stream(self, aspect_ratio: torch.Tensor | None = None) -> None:
        self._active_logical.clear()
        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=self._use_amp):
            ar = torch.ones((1, 1), dtype=self.dtype, device=self.device) if aspect_ratio is None else aspect_ratio.to(self.device, self.dtype).reshape(1, 1)
            extra = self.d4rt.aspect_ratio_proj(ar).unsqueeze(1)
            odd_i = 0
            for idx, blk in enumerate(self.d4rt.encoder.blocks):
                if idx % 2 == 1:
                    qkv = F.linear(blk.norm_attn(extra.to(blk.norm_attn.weight.dtype)), blk.attn.in_proj_weight, blk.attn.in_proj_bias)
                    _, k, v = qkv.chunk(3, dim=-1)
                    k = k.reshape(1, 1, self.enc_heads, self.enc_hdim).transpose(1, 2).to(self.dtype)
                    v = v.reshape(1, 1, self.enc_heads, self.enc_hdim).transpose(1, 2).to(self.dtype)
                    self.k_enc[odd_i][:, :, 0:1, :].copy_(k)
                    self.v_enc[odd_i][:, :, 0:1, :].copy_(v)
                    h = extra + blk.attn.out_proj(v.transpose(1, 2).reshape(1, 1, -1))
                    extra = h + blk.ff(blk.norm_ff(h.to(blk.norm_ff.weight.dtype)))
                    odd_i += 1
            mem_extra = self.d4rt.memory_proj(self.d4rt.encoder.final_norm(extra.to(self.d4rt.encoder.final_norm.weight.dtype)))
            for d_idx, dblk in enumerate(self.d4rt.decoder.blocks):
                kv_in = dblk.norm_kv(mem_extra.to(dblk.norm_kv.weight.dtype))
                _, w_k, w_v = dblk.cross_attn.in_proj_weight.chunk(3, dim=0)
                _, b_k, b_v = dblk.cross_attn.in_proj_bias.chunk(3, dim=0)
                self.k_dec[d_idx][:, :, 0:1, :].copy_(F.linear(kv_in, w_k, b_k).reshape(1, 1, self.dec_heads, self.dec_hdim).transpose(1, 2).to(self.dtype))
                self.v_dec[d_idx][:, :, 0:1, :].copy_(F.linear(kv_in, w_v, b_v).reshape(1, 1, self.dec_heads, self.dec_hdim).transpose(1, 2).to(self.dtype))
        self.initialized_extra = True

    @torch.no_grad()
    def push_tubelet(self, frames_2: torch.Tensor, slot_idx: int) -> None:
        assert self.initialized_extra
        p_idx = self._alloc_physical_slot(slot_idx)
        self._enc_frames_buf.copy_(frames_2.to(self.dtype))
        self._enc_pos_buf.copy_(self._slot_pos[slot_idx])

        kv_s = 1 + p_idx * self.S
        kv_e = kv_s + self.S
        if self.use_cuda_graph and self._capture_stream is not None:
            if p_idx not in self._enc_graphs:
                s = self._capture_stream
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=self.dtype, enabled=self._use_amp, cache_enabled=False):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._kv_graph_pool, stream=s):
                        _ = self._enc_slice_body(self._enc_frames_buf, self._enc_pos_buf, kv_s, kv_e)
                torch.cuda.current_stream(self.device).wait_stream(s)
                self._enc_graphs[p_idx] = g
            self._enc_graphs[p_idx].replay()
        else:
            with torch.amp.autocast("cuda", dtype=self.dtype, enabled=self._use_amp):
                _ = self._enc_slice_body(self._enc_frames_buf, self._enc_pos_buf, kv_s, kv_e)

    @torch.no_grad()
    def decode_queries(self, query_tokens: torch.Tensor) -> torch.Tensor:
        Nq = query_tokens.shape[1]
        n_act = len(self._active_logical)
        total_active = 1 + n_act * self.S

        bucket = next((b for b in self.dec_buckets if Nq <= b), None)
        if bucket is None:
            bmax = self.dec_buckets[-1]
            return torch.cat([self.decode_queries(query_tokens[:, i : i + bmax]) for i in range(0, Nq, bmax)], dim=1)

        q_buf = self._dec_q_bufs[bucket]
        q_buf[:, :Nq].copy_(query_tokens.to(self.dtype))

        if self.use_cuda_graph and self._capture_stream is not None:
            key = (n_act, bucket)
            if key not in self._dec_graphs:
                s = self._capture_stream
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=self.dtype, enabled=self._use_amp, cache_enabled=False):
                    _ = self._dec_slice_body(q_buf, total_active)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._kv_graph_pool, stream=s):
                        self._dec_out_bufs[bucket].copy_(self._dec_slice_body(q_buf, total_active))
                torch.cuda.current_stream(self.device).wait_stream(s)
                self._dec_graphs[key] = g
            self._dec_graphs[key].replay()
            return self._dec_out_bufs[bucket][:, :Nq].clone()

        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=self._use_amp):
            return self._dec_slice_body(q_buf, total_active)[:, :Nq]


class Soma4DStreamer:
    """Real-time (115+ FPS) infinite-horizon streaming engine for Soma4D."""

    @classmethod
    def from_model(
        cls,
        model: Soma4DModel,
        device: torch.device | str = "cuda",
        **overrides: Any,
    ) -> "Soma4DStreamer":
        """Create a canonical Soma4D Final streamer with 2nd-order hand + SE(3) camera smoothing."""
        dev = torch.device(device)
        kwargs: dict[str, Any] = dict(
            use_static_anchors=True,
            num_anchor_tubelets=6,
            promote_min_frame_gap=16,
            keep_n=1,
            live_ref_mode="sym2",
            smart_p1_refresh=3,
            smart_p1_prob_thresh=0.75,
            cam_update_interval=16,
            use_cuda_graph=(dev.type == "cuda"),
            use_unified_slow_gauge=True,
            anchor_eviction="coverage",
            use_kabsch_graph=(dev.type == "cuda"),
            accel2_lam=6.0,
            cam_accel2_lam=6.0,
            accel2_lookahead=2,
            accel2_win=16,
            accel2_prob_thresh=0.35,
            device=dev,
        )
        kwargs.update(overrides)
        return cls(model, **kwargs)

    def __init__(
        self,
        model: Soma4DModel,
        use_static_anchors: bool = True,
        num_anchor_tubelets: int = 6,
        promote_min_frame_gap: int = 16,
        keep_n: int = 1,
        live_ref_mode: str = "sym2",
        smart_p1_refresh: int = 3,
        smart_p1_prob_thresh: float = 0.75,
        cam_update_interval: int = 16,
        use_cuda_graph: bool = True,
        device: torch.device = torch.device("cuda"),
        shared_kv_engine: FlashCUDAGraphKVCacheEngine | None = None,
        use_unified_slow_gauge: bool = True,
        beta_prior_w: float = 0.05,
        scale_prior_w: float = 0.35,
        scale_prior_val: float = 0.40,
        scale_min: float = 0.22,
        scale_max: float = 1.25,
        anchor_eviction: str = "coverage",
        use_kabsch_graph: bool = True,
        accel2_lam: float = 6.0,
        cam_accel2_lam: float = 6.0,
        accel2_lookahead: int = 2,
        accel2_win: int = 16,
        accel2_prob_thresh: float = 0.35,
    ) -> None:
        self.model = model.eval()
        self.use_static_anchors = use_static_anchors
        self.K_a = num_anchor_tubelets
        self.K_l = 16 - num_anchor_tubelets
        self.promote_min_frame_gap = promote_min_frame_gap
        self.keep_n = max(1, min(4, int(keep_n)))
        self.live_ref_mode = live_ref_mode
        self.smart_p1_refresh = int(smart_p1_refresh)
        self.smart_p1_prob_thresh = float(smart_p1_prob_thresh)
        self.cam_update_interval = max(1, int(cam_update_interval))
        self.device = torch.device(device)
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self.use_kabsch_graph = bool(use_kabsch_graph and self.use_cuda_graph)

        self.use_cam_normal_accum = bool(use_unified_slow_gauge)
        self.use_beta_accum = bool(use_unified_slow_gauge)
        self.use_unified_scale = bool(use_unified_slow_gauge)
        self.beta_prior_w = float(beta_prior_w)
        self.scale_prior_w = float(scale_prior_w)
        self.scale_prior_val = float(scale_prior_val)
        self._log_s_min = math.log(float(scale_min))
        self._log_s_max = math.log(float(scale_max))
        self.anchor_eviction = str(anchor_eviction)

        self.accel2_lam = float(accel2_lam)
        self.cam_accel2_lam = float(cam_accel2_lam)
        self.accel2_lookahead = int(accel2_lookahead)
        self.accel2_win = max(4, int(accel2_win))
        self.accel2_prob_thresh = float(accel2_prob_thresh)
        if self.accel2_lookahead >= 0:
            if self.accel2_lam > 0.0:
                _get_accel2_inv_cache(self.accel2_lam, self.accel2_win, self.device)
            if self.cam_accel2_lam > 0.0:
                _get_accel2_inv_cache(self.cam_accel2_lam, self.accel2_win, self.device)

        self.kv_engine = shared_kv_engine or FlashCUDAGraphKVCacheEngine(
            model.d4rt,
            num_tubelets=16,
            num_anchor_tubelets=self.K_a,
            device=self.device,
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            use_cuda_graph=self.use_cuda_graph,
        )

        G = model.cfg.static_grid_size
        self.Ng = G * G
        lin = (torch.arange(G, device=self.device, dtype=torch.float32) + 0.5) / float(G)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.u_grid_1 = gx.reshape(1, self.Ng)
        self.v_grid_1 = gy.reshape(1, self.Ng)
        self.uv_grid_64 = torch.stack([self.u_grid_1[0], self.v_grid_1[0]], dim=-1)
        self.uv_s2 = torch.stack([self.u_grid_1.repeat(1, 2), self.v_grid_1.repeat(1, 2)], dim=-1)
        self._parents_gpu = torch.tensor(list(OPENPOSE21_PARENTS)[1:], device=self.device, dtype=torch.long)
        self._arange32 = torch.arange(32, device=self.device, dtype=torch.long)
        self.fast_mano = FastBimanualMANO(model.mano, device=self.device)

        qe = self.model.d4rt.query_embedder
        self._slot_video = torch.zeros((1, 32, 3, 256, 256), device=self.device, dtype=torch.float32)
        self._pair_rgb_buf = torch.zeros((2, 3, 256, 256), device=self.device, dtype=torch.float32)
        self._uv_tok_1 = qe.uv_proj(qe.uv_encoder(self.uv_grid_64.unsqueeze(0)).to(qe.uv_proj.weight.dtype)).detach()

        p_sz = qe.local_patch_size
        offs = torch.linspace(-(p_sz - 1) / 2.0, (p_sz - 1) / 2.0, p_sz, device=self.device, dtype=torch.float32) * (2.0 / 255.0)
        gy_p, gx_p = torch.meshgrid(offs, offs, indexing="ij")
        self._patch_base_grid = torch.stack([gx_p, gy_p], dim=-1).view(1, 1, p_sz, p_sz, 2).contiguous()
        self._u_grid_2xNg = self.u_grid_1.expand(2, self.Ng).contiguous()
        self._v_grid_2xNg = self.v_grid_1.expand(2, self.Ng).contiguous()

        self._t_pair_buf = torch.zeros((1, 2), device=self.device, dtype=torch.long)
        self._cam_buf = torch.tensor([[140.0, 140.0, 127.5, 127.5, 1.0, 0.0]], device=self.device, dtype=torch.float32)
        self._uv_seed_buf = torch.full((1, 2, 2, 21, 2), 0.5, device=self.device, dtype=torch.float32)
        self._dec_hp2_buf = torch.zeros((1, 84, 1280), device=self.device, dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self._scale_num_buf = torch.zeros((), device=self.device, dtype=torch.float32)
        self._scale_den_buf = torch.full((), self.scale_prior_w, device=self.device, dtype=torch.float32)
        self._s_run_buf = torch.tensor(self.scale_prior_val, device=self.device, dtype=torch.float32)
        self._beta_num_buf = torch.zeros((1, 1, 2, 10), device=self.device, dtype=torch.float32)
        self._beta_den_buf = torch.full((1, 1, 2, 1), self.beta_prior_w, device=self.device, dtype=torch.float32)
        self._horn_M_buf = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0)
        self._eye4_1 = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0)
        self._slot_poses = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(32, 1, 1)
        self._anc_last_active = torch.zeros((self.K_a,), device=self.device, dtype=torch.int32)
        self._anc_hit_count = torch.zeros((self.K_a,), device=self.device, dtype=torch.int32)
        self._g0_buf = torch.zeros((), device=self.device, dtype=torch.int32)
        self._t_cam_emb_table = qe.t_cam_embed(self._arange32.clamp(0, qe.max_frames - 1)).detach().unsqueeze(1)
        self._ref_idx_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._prob_pin = torch.zeros((), dtype=torch.float32, pin_memory=(self.device.type == "cuda"))
        self._prob_ev = torch.cuda.Event() if self.device.type == "cuda" else None

        self._helper_graphs_ready = False
        self._g_q_stat: torch.cuda.CUDAGraph | None = None
        self._g_q_hp1: torch.cuda.CUDAGraph | None = None
        self._g_q_hp2: torch.cuda.CUDAGraph | None = None
        self._g_post_hand: torch.cuda.CUDAGraph | None = None
        self._g_horn_3x3: torch.cuda.CUDAGraph | None = None
        self._kab_graph_pool = torch.cuda.graph_pool_handle() if self.use_kabsch_graph else None
        self._kab_out_T = torch.zeros((2, 4, 4), device=self.device, dtype=torch.float32)
        self._kab_out_mano = torch.zeros((2, 2, 21, 3), device=self.device, dtype=torch.float32)
        self._kab_out_reapp = torch.zeros((2,), device=self.device, dtype=torch.float32)
        self._kab_out_promote = torch.zeros((), device=self.device, dtype=torch.float32)
        self._kabsch_pair_graphs: dict[tuple[int, int, int, int], dict[str, Any]] = {}

    def _fast_extract_patches_2f(self, u_2k: torch.Tensor, v_2k: torch.Tensor) -> torch.Tensor:
        K = u_2k.shape[1]
        p = self._patch_base_grid.shape[2]
        centers = torch.stack([u_2k.float() * 2.0 - 1.0, v_2k.float() * 2.0 - 1.0], dim=-1).view(2, K, 1, 1, 2)
        grid = (self._patch_base_grid + centers).reshape(2, K * p, p, 2)
        pch = F.grid_sample(self._pair_rgb_buf, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return pch.reshape(2, 3, K, p, p).permute(0, 2, 1, 3, 4).reshape(1, 2 * K, 3 * p * p)

    def _q_stat_body(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qe = self.model.d4rt.query_embedder
        dtype = qe.uv_proj.weight.dtype
        tp = self._t_pair_buf[0].clamp(0, qe.max_frames - 1)
        p_tok = qe.patch_proj(self._fast_extract_patches_2f(self._u_grid_2xNg, self._v_grid_2xNg).to(dtype)).view(2, self.Ng, -1)
        base = self._uv_tok_1 + (qe.t_src_embed(tp) + qe.t_tgt_embed(tp)).unsqueeze(1) + p_tok
        tc_self = qe.t_cam_embed(tp)
        q_stat_self = torch.cat(
            [qe.out_norm(base[0] + tc_self[0:1].unsqueeze(0)), qe.out_norm(base[1] + tc_self[1:2].unsqueeze(0))],
            dim=1,
        )
        return base[0], base[1], q_stat_self

    def _q_hp2_body(self) -> torch.Tensor:
        qe = self.model.d4rt.query_embedder
        dtype = qe.uv_proj.weight.dtype
        tt = self._t_pair_buf.clamp(0, qe.max_frames - 1)
        tok = self.model.hand_joint_embed.to(dtype).view(1, 1, 2, 21, -1) + (
            qe.t_src_embed(tt) + qe.t_tgt_embed(tt) + qe.t_cam_embed(tt)
        ).view(1, 2, 1, 1, -1)
        if self.model.cfg.use_ucpe_rays:
            tok = tok + self.model.ucpe.encode_camera_fov(self._cam_buf, (256, 256), dtype).view(1, 1, 1, 1, -1)
        uv_flat = self._uv_seed_buf.reshape(1, 84, 2)
        u_f, v_f = uv_flat[..., 0].clamp(0.0, 1.0), uv_flat[..., 1].clamp(0.0, 1.0)
        uv_tok = qe.uv_proj(qe.uv_encoder(torch.stack([u_f, v_f], dim=-1)).to(dtype))
        patches = self._fast_extract_patches_2f(u_f.view(2, 42), v_f.view(2, 42)).to(dtype)
        tok = tok + (uv_tok + qe.patch_proj(patches)).view(1, 2, 2, 21, -1)
        if self.model.cfg.use_ucpe_rays:
            joint_rays = unproject_universal_rays(self._uv_seed_buf, self._cam_buf, (256, 256))
            tok = tok + self.model.ucpe.encode_joint_rays(joint_rays, self._cam_buf, (256, 256), dtype)
        return qe.out_norm(tok.reshape(1, 84, -1))

    def _post_hand_body(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hp2_raw = self.model.d4rt.heads(self._dec_hp2_buf)
        h_dec = self._dec_hp2_buf.view(1, 2, 2, 21, -1)
        x_q_raw = hp2_raw["xyz_3d"].float().view(1, 2, 2, 21, 3)
        uv_q = hp2_raw["uv_2d"].float().view(1, 2, 2, 21, 2)
        j_vis = torch.sigmoid(hp2_raw["visibility"].float().view(1, 2, 2, 21)) * torch.sigmoid(
            hp2_raw["confidence"].float().view(1, 2, 2, 21)
        )

        if self.model.cfg.hard_solve_ik:
            assert self.model.exist_beta_head is not None
            eb_raw = self.model.exist_beta_head(torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :]], dim=-1)).float()
            betas = 3.0 * torch.tanh(eb_raw[..., :10])
            hand_prob = torch.sigmoid(eb_raw[..., 10])
            g_r, p_r = differentiable_swing_ik(x_q_raw, self.model.mano_rest_op21, w_joints=j_vis, gn_iters=3)
        else:
            assert self.model.mano_mlp is not None
            x_rel = x_q_raw - x_q_raw[..., 0:1, :]
            rms = x_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
            mano_raw = self.model.mano_mlp(
                torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], (x_rel / rms).reshape(1, 2, 2, 63).to(h_dec.dtype)], dim=-1)
            ).float()
            g_r = rot6d_to_matrix(mano_raw[..., :6])
            p_r = rot6d_to_matrix(mano_raw[..., 6:96].reshape(1, 2, 2, 15, 6))
            betas = 3.0 * torch.tanh(mano_raw[..., 96:106])
            hand_prob = torch.sigmoid(mano_raw[..., 106])

        if self.use_beta_accum:
            w_beta = (hand_prob * j_vis.mean(dim=-1)).unsqueeze(-1)
            new_b_num = self._beta_num_buf + (betas * w_beta).sum(dim=1, keepdim=True)
            new_b_den = self._beta_den_buf + w_beta.sum(dim=1, keepdim=True)
            self._beta_num_buf.copy_(new_b_num)
            self._beta_den_buf.copy_(new_b_den)
            betas_eff = (new_b_num / new_b_den).expand(1, 2, 2, 10)
        else:
            betas_eff = betas

        j_mano_local = self.fast_mano(g_r, p_r, betas_eff)

        len_m = (j_mano_local[..., 1:, :] - j_mano_local.index_select(-2, self._parents_gpu)).norm(dim=-1).clamp(min=1e-3)
        len_d = (x_q_raw[..., 1:, :] - x_q_raw.index_select(-2, self._parents_gpu)).norm(dim=-1).clamp(min=0.025)
        w_b = (hand_prob.unsqueeze(-1) * j_vis[..., 1:]).clamp(min=0.0)
        log_r = torch.log(len_m / len_d).clamp(self._log_s_min - 0.05, self._log_s_max + 0.05)
        new_num = self._scale_num_buf + (w_b * log_r).sum()
        new_den = self._scale_den_buf + w_b.sum()
        self._scale_num_buf.copy_(new_num)
        self._scale_den_buf.copy_(new_den)
        self._s_run_buf.copy_(torch.exp((new_num / new_den).clamp(self._log_s_min, self._log_s_max)))

        x_q_metric = x_q_raw * self._s_run_buf
        w_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
        rays_q = unproject_universal_rays(uv_q, self._cam_buf, (256, 256))
        t_wrist = unify_mano_wrist_unit_rays(j_mano_local, x_q_metric, rays_q, w_unify)
        j_mano_cam = (j_mano_local + t_wrist.unsqueeze(-2))[0]
        uv_mano = project_universal_camera(j_mano_cam.unsqueeze(0), self._cam_buf, (256, 256))[0]

        h_xy_2 = uv_q[0].reshape(2, 1, 42, 2)
        h_v_2 = (hand_prob[0].unsqueeze(-1) * j_vis[0]).reshape(2, 1, 42)
        dist2_2 = ((self.uv_grid_64.view(1, self.Ng, 1, 2) - h_xy_2) ** 2).sum(dim=-1)
        no_hand_2 = (1.0 - (torch.exp(-dist2_2 / (2.0 * 0.06 ** 2)) * h_v_2).max(dim=-1).values).clamp(0.0, 1.0)
        return j_mano_cam, uv_mano, x_q_raw, uv_q, hand_prob, j_vis, no_hand_2

    @torch.no_grad()
    def warmup_helpers(self) -> None:
        if self._helper_graphs_ready or not self.use_cuda_graph or self.kv_engine._capture_stream is None:
            return
        s = self.kv_engine._capture_stream
        torch.cuda.synchronize(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            _ = self._q_stat_body()
            _ = self.model.build_hand_queries(self._slot_video, self._t_pair_buf, self._t_pair_buf, cam_params=self._cam_buf, discovered_uv=None)
            _ = self._q_hp2_body()
            _ = self._post_hand_body()
            _ = horn_3x3_to_rotmat(self._horn_M_buf)

            self._g_q_stat = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_q_stat, stream=s):
                self._out_base0, self._out_base1, self._out_qstat = self._q_stat_body()

            self._g_q_hp1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_q_hp1, stream=s):
                self._out_qhp1 = self.model.build_hand_queries(self._slot_video, self._t_pair_buf, self._t_pair_buf, cam_params=self._cam_buf, discovered_uv=None)

            self._g_q_hp2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_q_hp2, stream=s):
                self._out_qhp2 = self._q_hp2_body()

            self._g_post_hand = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_post_hand, stream=s):
                self._out_post_hand = self._post_hand_body()

            self._g_horn_3x3 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_horn_3x3, stream=s):
                self._out_horn_R = horn_3x3_to_rotmat(self._horn_M_buf)

        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        self._helper_graphs_ready = True

    def _fast_horn_rot(self, M: torch.Tensor) -> torch.Tensor:
        if self._g_horn_3x3 is not None and M.shape[0] == 1:
            self._horn_M_buf.copy_(M)
            self._g_horn_3x3.replay()
            return self._out_horn_R
        return horn_3x3_to_rotmat(M)

    def _get_idx_tensor(self, slots: list[int]) -> torch.Tensor:
        key = tuple(slots)
        t = self._ref_idx_cache.get(key)
        if t is None:
            t = torch.tensor(slots, device=self.device, dtype=torch.long)
            self._ref_idx_cache[key] = t
        return t

    def _make_ref_queries(self, base_f: torch.Tensor, ref_slots: list[int]) -> torch.Tensor:
        qe = self.model.d4rt.query_embedder
        tc = self._get_idx_tensor([min(max(0, s), 31) for s in ref_slots])
        return qe.out_norm(base_f.unsqueeze(0) + self._t_cam_emb_table.index_select(0, tc)).reshape(1, len(ref_slots) * self.Ng, -1)

    @torch.amp.autocast("cuda", enabled=False)
    def _kabsch_frame_step(
        self,
        P_cur: torch.Tensor,
        no_hand: torch.Tensor,
        j_mano_cam_f: torch.Tensor,
        P_live: torch.Tensor,
        c_live: torch.Tensor,
        T_live: torch.Tensor,
        P_anc: torch.Tensor | None,
        c_anc: torch.Tensor | None,
        T_anc: torch.Tensor | None,
        anc_slot_idx: torch.Tensor | None,
        g_frame_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_live = P_live.shape[0]
        pos_z = (P_cur[:, 2] > 0.0).float()
        x_w_live = torch.bmm(P_live, T_live[:, :3, :3].transpose(1, 2)) + T_live[:, :3, 3].unsqueeze(1)
        w_live = pos_z.unsqueeze(0) * (P_live[..., 2] > 0.0).float() * no_hand.unsqueeze(0) * c_live
        live_mass = w_live.sum() / float(n_live)
        src_l = P_cur.unsqueeze(0).expand(n_live, self.Ng, 3).reshape(-1, 3)
        dst_l = x_w_live.reshape(-1, 3)
        w_l = (w_live / float(n_live)).reshape(-1)

        if P_anc is not None and c_anc is not None and T_anc is not None and anc_slot_idx is not None:
            n_anc = P_anc.shape[0]
            uv_anc = project_universal_camera(P_anc.reshape(1, n_anc * self.Ng, 3), self._cam_buf, (256, 256)).view(n_anc, self.Ng, 2)
            in_anc = ((P_anc[..., 2] > 0.0) & (uv_anc[..., 0] >= 0.0) & (uv_anc[..., 0] <= 1.0) & (uv_anc[..., 1] >= 0.0) & (uv_anc[..., 1] <= 1.0)).float()
            w_anc = pos_z.unsqueeze(0) * in_anc * no_hand.unsqueeze(0) * c_anc
            anc_masses = w_anc.sum(dim=-1)
            max_anc = anc_masses.max()
            live_clamp = live_mass.clamp(min=1e-6)
            act_mask = anc_masses >= (0.25 * live_clamp)
            old_la = self._anc_last_active.index_select(0, anc_slot_idx)
            self._anc_last_active.index_copy_(0, anc_slot_idx, torch.where(act_mask, g_frame_t.expand_as(old_la), old_la))
            self._anc_hit_count.index_copy_(0, anc_slot_idx, self._anc_hit_count.index_select(0, anc_slot_idx) + act_mask.to(torch.int32))
            reapp = (max_anc >= 0.25 * live_clamp).float()
            promote = (max_anc < 0.35 * live_clamp).float()
            x_w_anc = torch.bmm(P_anc, T_anc[:, :3, :3].transpose(1, 2)) + T_anc[:, :3, 3].unsqueeze(1)
            src_all = torch.cat([src_l, P_cur.unsqueeze(0).expand(n_anc, self.Ng, 3).reshape(-1, 3)], dim=0).unsqueeze(0)
            dst_all = torch.cat([dst_l, x_w_anc.reshape(-1, 3)], dim=0).unsqueeze(0)
            w_all = (torch.cat([w_l, w_anc.reshape(-1)], dim=0) + 1e-6).unsqueeze(0)
        else:
            reapp = torch.zeros((), device=self.device, dtype=torch.float32)
            promote = torch.ones((), device=self.device, dtype=torch.float32)
            src_all, dst_all, w_all = src_l.unsqueeze(0), dst_l.unsqueeze(0), (w_l + 1e-6).unsqueeze(0)

        t_w = fast_weighted_kabsch_se3(src_all, dst_all, w_all, eye4=self._eye4_1)[0]
        mano_w = (j_mano_cam_f @ t_w[:3, :3].T) + t_w[:3, 3].view(1, 1, 3)
        return t_w, mano_w, reapp, promote

    def _kabsch_pair_body(
        self,
        dec_kab: torch.Tensor,
        P_self_2: torch.Tensor,
        no_hand_2: torch.Tensor,
        j_mano_cam: torch.Tensor,
        live0_idx: torch.Tensor,
        anc0_idx: torch.Tensor | None,
        anc0_slot: torch.Tensor | None,
        live1_extra_idx: torch.Tensor | None,
        anc1_idx: torch.Tensor | None,
        anc1_slot: torch.Tensor | None,
        n_live0: int,
        n_anc0: int,
        n_live1: int,
        n_anc1: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kab_xyz = self.model.d4rt.heads.xyz_head(dec_kab)[0].float() * self._s_run_buf
        kab_conf = torch.sigmoid(self.model.d4rt.heads.confidence_head(dec_kab)[0].squeeze(-1).float())
        p_self_m = P_self_2 * self._s_run_buf

        c0 = 0
        e_l0 = c0 + n_live0 * self.Ng
        p_l0, c_l0 = kab_xyz[c0:e_l0].view(n_live0, self.Ng, 3), kab_conf[c0:e_l0].view(n_live0, self.Ng)
        t_l0 = self._slot_poses.index_select(0, live0_idx)
        c0 = e_l0

        p_a0 = c_a0 = t_a0 = None
        if n_anc0 > 0 and anc0_idx is not None:
            e_a0 = c0 + n_anc0 * self.Ng
            p_a0, c_a0 = kab_xyz[c0:e_a0].view(n_anc0, self.Ng, 3), kab_conf[c0:e_a0].view(n_anc0, self.Ng)
            t_a0 = self._slot_poses.index_select(0, anc0_idx)
            c0 = e_a0

        t_w0, mw0, r0, prom0 = self._kabsch_frame_step(p_self_m[0], no_hand_2[0], j_mano_cam[0], p_l0, c_l0, t_l0, p_a0, c_a0, t_a0, anc0_slot, self._g0_buf)

        e_l1 = c0 + n_live1 * self.Ng
        p_l1, c_l1 = kab_xyz[c0:e_l1].view(n_live1, self.Ng, 3), kab_conf[c0:e_l1].view(n_live1, self.Ng)
        t_l1 = t_w0.unsqueeze(0) if (n_live1 == 1 or live1_extra_idx is None) else torch.cat([t_w0.unsqueeze(0), self._slot_poses.index_select(0, live1_extra_idx)], dim=0)
        c0 = e_l1

        p_a1 = c_a1 = t_a1 = None
        if n_anc1 > 0 and anc1_idx is not None:
            e_a1 = c0 + n_anc1 * self.Ng
            p_a1, c_a1 = kab_xyz[c0:e_a1].view(n_anc1, self.Ng, 3), kab_conf[c0:e_a1].view(n_anc1, self.Ng)
            t_a1 = self._slot_poses.index_select(0, anc1_idx)

        t_w1, mw1, r1, _ = self._kabsch_frame_step(p_self_m[1], no_hand_2[1], j_mano_cam[1], p_l1, c_l1, t_l1, p_a1, c_a1, t_a1, anc1_slot, self._g0_buf + 1)
        return torch.stack([t_w0, t_w1], dim=0), torch.stack([mw0, mw1], dim=0), torch.stack([r0, r1], dim=0), prom0

    def _run_kabsch_pair_graphed(
        self,
        dec_kab: torch.Tensor,
        P_self_2: torch.Tensor,
        no_hand_2: torch.Tensor,
        j_mano_cam: torch.Tensor,
        live0_slots: list[int],
        anc0_frame_slots: list[int],
        anc0_ids: list[int],
        live1_extra_slots: list[int],
        anc1_frame_slots: list[int],
        anc1_ids: list[int],
        g0: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_live0, n_anc0 = len(live0_slots), len(anc0_frame_slots)
        n_live1, n_anc1 = 1 + len(live1_extra_slots), len(anc1_frame_slots)
        key = (n_live0, n_anc0, n_live1, n_anc1)
        entry = self._kabsch_pair_graphs.get(key)
        if entry is None:
            total_q = (n_live0 + n_anc0 + n_live1 + n_anc1) * self.Ng
            dec_b = torch.zeros((1, total_q, dec_kab.shape[-1]), device=self.device, dtype=dec_kab.dtype)
            p_b = torch.zeros((2, self.Ng, 3), device=self.device, dtype=torch.float32)
            nh_b = torch.zeros((2, self.Ng), device=self.device, dtype=torch.float32)
            jm_b = torch.zeros((2, 2, 21, 3), device=self.device, dtype=torch.float32)
            l0_b = torch.zeros((n_live0,), device=self.device, dtype=torch.long)
            a0_b = torch.zeros((n_anc0,), device=self.device, dtype=torch.long) if n_anc0 > 0 else None
            a0s_b = torch.zeros((n_anc0,), device=self.device, dtype=torch.long) if n_anc0 > 0 else None
            l1e_b = torch.zeros((len(live1_extra_slots),), device=self.device, dtype=torch.long) if live1_extra_slots else None
            a1_b = torch.zeros((n_anc1,), device=self.device, dtype=torch.long) if n_anc1 > 0 else None
            a1s_b = torch.zeros((n_anc1,), device=self.device, dtype=torch.long) if n_anc1 > 0 else None

            dec_b.copy_(dec_kab); p_b.copy_(P_self_2); nh_b.copy_(no_hand_2); jm_b.copy_(j_mano_cam)
            l0_b.copy_(self._get_idx_tensor(live0_slots))
            if a0_b is not None and a0s_b is not None:
                a0_b.copy_(self._get_idx_tensor(anc0_frame_slots)); a0s_b.copy_(self._get_idx_tensor(anc0_ids))
            if l1e_b is not None:
                l1e_b.copy_(self._get_idx_tensor(live1_extra_slots))
            if a1_b is not None and a1s_b is not None:
                a1_b.copy_(self._get_idx_tensor(anc1_frame_slots)); a1s_b.copy_(self._get_idx_tensor(anc1_ids))
            self._g0_buf.fill_(g0)

            la_save, hc_save = self._anc_last_active.clone(), self._anc_hit_count.clone()
            s = self.kv_engine._capture_stream
            assert s is not None
            torch.cuda.synchronize(self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=self.kv_engine.dtype, enabled=True, cache_enabled=False):
                _ = self._kabsch_pair_body(dec_b, p_b, nh_b, jm_b, l0_b, a0_b, a0s_b, l1e_b, a1_b, a1s_b, n_live0, n_anc0, n_live1, n_anc1)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._kab_graph_pool, stream=s):
                    t2, mw2, r2, p0 = self._kabsch_pair_body(dec_b, p_b, nh_b, jm_b, l0_b, a0_b, a0s_b, l1e_b, a1_b, a1s_b, n_live0, n_anc0, n_live1, n_anc1)
                    self._kab_out_T.copy_(t2); self._kab_out_mano.copy_(mw2); self._kab_out_reapp.copy_(r2); self._kab_out_promote.copy_(p0)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)
            self._anc_last_active.copy_(la_save); self._anc_hit_count.copy_(hc_save)
            entry = {"graph": g, "dec": dec_b, "p": p_b, "nh": nh_b, "jm": jm_b, "l0": l0_b, "a0": a0_b, "a0s": a0s_b, "l1e": l1e_b, "a1": a1_b, "a1s": a1s_b}
            self._kabsch_pair_graphs[key] = entry
        else:
            entry["dec"].copy_(dec_kab); entry["p"].copy_(P_self_2); entry["nh"].copy_(no_hand_2); entry["jm"].copy_(j_mano_cam)
            entry["l0"].copy_(self._get_idx_tensor(live0_slots))
            if entry["a0"] is not None:
                entry["a0"].copy_(self._get_idx_tensor(anc0_frame_slots)); entry["a0s"].copy_(self._get_idx_tensor(anc0_ids))
            if entry["l1e"] is not None:
                entry["l1e"].copy_(self._get_idx_tensor(live1_extra_slots))
            if entry["a1"] is not None:
                entry["a1"].copy_(self._get_idx_tensor(anc1_frame_slots)); entry["a1s"].copy_(self._get_idx_tensor(anc1_ids))
            self._g0_buf.fill_(g0)

        entry["graph"].replay()
        return self._kab_out_T, self._kab_out_mano, self._kab_out_reapp, self._kab_out_promote

    @torch.no_grad()
    def run_sequence(
        self,
        video_long: torch.Tensor,
        aspect_ratio: float = 1.0,
        known_cam_params: torch.Tensor | None = None,
        return_extra: bool = False,
    ) -> dict[str, Any]:
        """Run blind or calibrated causal 4D streaming over an `[N, 3, 256, 256]` RGB video in `[0, 1]`."""
        self.kv_engine.warmup_common_graphs()
        self.warmup_helpers()

        N_total = (video_long.shape[0] // 2) * 2
        if N_total < 2:
            raise ValueError(f"Expected at least 2 frames, got {video_long.shape[0]}")
        _, _, H, W = video_long.shape
        num_pairs = N_total // 2

        ar_t = torch.tensor([[float(aspect_ratio)]], device=self.device, dtype=torch.float32)
        cam_p_fixed = known_cam_params.to(self.device).float().view(1, 6) if known_cam_params is not None else None
        cam_params_running: torch.Tensor | None = cam_p_fixed

        cam_Hx = torch.zeros((1, 4, 4), device=self.device, dtype=torch.float64)
        cam_gx = torch.zeros((1, 4), device=self.device, dtype=torch.float64)
        cam_Hy = torch.zeros((1, 4, 4), device=self.device, dtype=torch.float64)
        cam_gy = torch.zeros((1, 4), device=self.device, dtype=torch.float64)
        cam_Ex = torch.zeros((1,), device=self.device, dtype=torch.float64)
        cam_Ey = torch.zeros((1,), device=self.device, dtype=torch.float64)
        cam_W = torch.zeros((1,), device=self.device, dtype=torch.float64)

        self._scale_num_buf.fill_(self.scale_prior_w * math.log(self.scale_prior_val))
        self._scale_den_buf.fill_(self.scale_prior_w)
        self._s_run_buf.fill_(self.scale_prior_val)
        self._beta_num_buf.zero_()
        self._beta_den_buf.fill_(self.beta_prior_w)
        self._slot_video.zero_()
        self._slot_poses.copy_(self._eye4_1.expand(32, 4, 4))
        self._anc_last_active.zero_()
        self._anc_hit_count.zero_()
        self.kv_engine.init_stream(aspect_ratio=ar_t)

        anchors: dict[int, AnchorSlotState] = {}
        next_anchor_slot = 0
        last_promoted_global = -1000
        promoted_frames: list[int] = []

        T_world_all = torch.zeros((N_total, 4, 4), device=self.device, dtype=torch.float32)
        mano_cam_all = torch.zeros((N_total, 2, 21, 3), device=self.device, dtype=torch.float32)
        mano_world_all = torch.zeros((N_total, 2, 21, 3), device=self.device, dtype=torch.float32)
        mano_uv_all = torch.zeros((N_total, 2, 21, 2), device=self.device, dtype=torch.float32)
        reappear_counts = torch.zeros((N_total,), device=self.device, dtype=torch.float32)
        hand_prob_all = torch.zeros((N_total, 2), device=self.device, dtype=torch.float32)
        cam_hist_all = torch.zeros((N_total, 6), device=self.device, dtype=torch.float32)
        query_uv_all = torch.zeros((N_total, 2, 21, 2), device=self.device, dtype=torch.float32) if return_extra else None
        s_hist_all = torch.zeros((N_total,), device=self.device, dtype=torch.float32) if return_extra else None

        prev_live_slot: int | None = None
        prev_live_T = torch.eye(4, device=self.device, dtype=torch.float32)
        live_slot_poses: list[tuple[int, torch.Tensor]] = []
        live_cursor = self.K_a
        eye4_gpu = torch.eye(4, device=self.device, dtype=torch.float32)

        prev_uv_mano: torch.Tensor | None = None
        prev_hand_prob_min = 0.0
        prob_ev_pending = False
        since_p1 = 999
        roll_events = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        for p_idx in range(num_pairs):
            g0 = 2 * p_idx
            pair_rgb = video_long[g0 : g0 + 2].to(self.device, non_blocking=True).float()
            self._pair_rgb_buf.copy_(pair_rgb)

            if p_idx == 0 and self.use_static_anchors:
                s_cur = 0
                self._slot_video[0, 0:2] = pair_rgb
                self.kv_engine.push_tubelet(pair_rgb.unsqueeze(0), slot_idx=0)
                next_anchor_slot = 1
            else:
                if live_cursor >= 16:
                    roll_events += 1
                    src_s0 = 16 - self.keep_n
                    keep_rgb = self._slot_video[0, 2 * src_s0 : 32].clone()
                    self._slot_video[0, 2 * self.K_a : 2 * (self.K_a + self.keep_n)] = keep_rgb
                    self._slot_poses[2 * self.K_a : 2 * (self.K_a + self.keep_n)].copy_(self._slot_poses[2 * src_s0 : 32].clone())
                    self.kv_engine.clear_live_slots()
                    for ki in range(self.keep_n):
                        self.kv_engine.push_tubelet(keep_rgb[2 * ki : 2 * ki + 2].unsqueeze(0), slot_idx=self.K_a + ki)
                    live_cursor = self.K_a + self.keep_n
                    shift = 2 * (src_s0 - self.K_a)
                    live_slot_poses = [(sl - shift, T_sl) for sl, T_sl in live_slot_poses if sl >= 2 * src_s0]
                    prev_live_slot = live_slot_poses[-1][0] if live_slot_poses else (2 * (self.K_a + self.keep_n - 1) + 1)

                s_cur = live_cursor
                live_cursor += 1
                self._slot_video[0, 2 * s_cur : 2 * s_cur + 2] = pair_rgb
                self.kv_engine.push_tubelet(pair_rgb.unsqueeze(0), slot_idx=s_cur)

            f0, f1 = 2 * s_cur, 2 * s_cur + 1
            self._t_pair_buf[0].copy_(self._arange32[f0 : f0 + 2])

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                if self._g_q_stat is not None:
                    self._g_q_stat.replay()
                    base_f0, base_f1, q_stat_self = self._out_base0, self._out_base1, self._out_qstat
                else:
                    base_f0, base_f1, q_stat_self = self._q_stat_body()
                n_stat2 = 2 * self.Ng

                if prob_ev_pending and self._prob_ev is not None:
                    self._prob_ev.synchronize()
                    prev_hand_prob_min = float(self._prob_pin.item())
                    prob_ev_pending = False

                can_skip_p1 = (
                    self.smart_p1_refresh > 0
                    and cam_params_running is not None
                    and prev_uv_mano is not None
                    and prev_hand_prob_min >= self.smart_p1_prob_thresh
                    and since_p1 < self.smart_p1_refresh
                )

                if cam_params_running is None:
                    stat_raw = self.model.d4rt.heads(self.kv_engine.decode_queries(q_stat_self))
                    P_self_2 = stat_raw["xyz_3d"].float().view(2, self.Ng, 3)
                    conf_self_2 = torch.sigmoid(stat_raw["confidence"].float()).view(2, self.Ng)
                    mot_gate_2 = torch.exp(-2.0 * stat_raw["displacement"].float().view(2, self.Ng, 3).norm(dim=-1))
                    cam_params_running = estimate_universal_camera_from_queries(
                        P_self_2.view(1, -1, 3), self.uv_s2, (conf_self_2 * mot_gate_2).view(1, -1), ar_t, (H, W)
                    )
                    self._cam_buf.copy_(cam_params_running)
                    q_hp1 = self._out_qhp1 if (self._g_q_hp1 is not None and (self._g_q_hp1.replay() or True)) else self.model.build_hand_queries(self._slot_video, self._t_pair_buf, self._t_pair_buf, cam_params=self._cam_buf)
                    uv_seed = self.model.d4rt.heads.uv_head(self.kv_engine.decode_queries(q_hp1)).float().view(1, 2, 2, 21, 2)
                    since_p1 = 0
                elif can_skip_p1:
                    stat_raw = self.model.d4rt.heads(self.kv_engine.decode_queries(q_stat_self))
                    P_self_2 = stat_raw["xyz_3d"].float().view(2, self.Ng, 3)
                    conf_self_2 = torch.sigmoid(stat_raw["confidence"].float()).view(2, self.Ng)
                    mot_gate_2 = torch.exp(-2.0 * stat_raw["displacement"].float().view(2, self.Ng, 3).norm(dim=-1))
                    assert prev_uv_mano is not None
                    uv_seed = prev_uv_mano.view(1, 1, 2, 21, 2).expand(1, 2, 2, 21, 2)
                    since_p1 += 1
                else:
                    self._cam_buf.copy_(cam_params_running)
                    if self._g_q_hp1 is not None:
                        self._g_q_hp1.replay()
                        q_hp1 = self._out_qhp1
                    else:
                        q_hp1 = self.model.build_hand_queries(self._slot_video, self._t_pair_buf, self._t_pair_buf, cam_params=self._cam_buf)
                    dec_1 = self.kv_engine.decode_queries(torch.cat([q_stat_self, q_hp1], dim=1))
                    stat_raw = self.model.d4rt.heads(dec_1[:, :n_stat2])
                    P_self_2 = stat_raw["xyz_3d"].float().view(2, self.Ng, 3)
                    conf_self_2 = torch.sigmoid(stat_raw["confidence"].float()).view(2, self.Ng)
                    mot_gate_2 = torch.exp(-2.0 * stat_raw["displacement"].float().view(2, self.Ng, 3).norm(dim=-1))
                    uv_seed = self.model.d4rt.heads.uv_head(dec_1[:, n_stat2:]).float().view(1, 2, 2, 21, 2)
                    since_p1 = 0

                self._cam_buf.copy_(cam_params_running)
                self._uv_seed_buf.copy_(uv_seed)
                if self._g_q_hp2 is not None:
                    self._g_q_hp2.replay()
                    q_hp2 = self._out_qhp2
                else:
                    q_hp2 = self._q_hp2_body()
                n_hp2 = q_hp2.shape[1]

                cur_anc_pool = list(anchors.values()) if self.use_static_anchors else []
                live_refs_0: list[tuple[int, torch.Tensor]] = []
                anc_list_0: list[AnchorSlotState] = []
                q_call2_parts: list[torch.Tensor] = [q_hp2]

                back_ks_0 = (1, 4, 8) if self.live_ref_mode == "full" else (1, 4)
                back_ks_1 = (3, 7) if self.live_ref_mode == "full" else (3,)

                if g0 > 0:
                    used_0: set[int] = set()
                    for back_k in back_ks_0:
                        if len(live_slot_poses) >= back_k:
                            r_sl, r_T = live_slot_poses[-back_k]
                            if r_sl < f0 and r_sl not in used_0:
                                live_refs_0.append((r_sl, r_T))
                                used_0.add(r_sl)
                    if not live_refs_0:
                        assert prev_live_slot is not None
                        live_refs_0.append((prev_live_slot, prev_live_T))
                    anc_list_0 = [anc for anc in cur_anc_pool if (2 * anc.slot_idx) < f0]
                    q_call2_parts.append(self._make_ref_queries(base_f0, [sl for sl, _ in live_refs_0] + [2 * a.slot_idx for a in anc_list_0]))

                live_extra_1: list[tuple[int, torch.Tensor]] = []
                if g0 > 0:
                    used_1 = {f0}
                    for back_k in back_ks_1:
                        if len(live_slot_poses) >= back_k:
                            r_sl, r_T = live_slot_poses[-back_k]
                            if r_sl < f1 and r_sl not in used_1:
                                live_extra_1.append((r_sl, r_T))
                                used_1.add(r_sl)

                anc_slots_1 = [0] if (g0 == 0 and self.use_static_anchors) else [2 * a.slot_idx for a in cur_anc_pool if (2 * a.slot_idx) < f1]
                q_call2_parts.append(self._make_ref_queries(base_f1, [f0] + [sl for sl, _ in live_extra_1] + anc_slots_1))

                dec_2 = self.kv_engine.decode_queries(torch.cat(q_call2_parts, dim=1))
                dec_hp2, dec_kab = dec_2[:, :n_hp2], dec_2[:, n_hp2:]

                self._dec_hp2_buf.copy_(dec_hp2)
                if self._g_post_hand is not None:
                    self._g_post_hand.replay()
                    j_mano_cam, uv_mano, x_q_raw, uv_q, hand_prob, j_vis, no_hand_2 = self._out_post_hand
                else:
                    j_mano_cam, uv_mano, x_q_raw, uv_q, hand_prob, j_vis, no_hand_2 = self._post_hand_body()

                if cam_p_fixed is None and (p_idx < 16 or (p_idx % self.cam_update_interval == 0)):
                    in_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
                    all_xyz_c = torch.cat([P_self_2.view(1, -1, 3), x_q_raw.view(1, -1, 3)], dim=1)
                    all_uv_c = torch.cat([self.uv_s2, uv_q.view(1, -1, 2)], dim=1)
                    all_w_c = torch.cat([(conf_self_2 * mot_gate_2).view(1, -1), (hand_prob.unsqueeze(-1) * j_vis * in_soft).view(1, -1)], dim=1)
                    dHx, dgx, dHy, dgy, dEx, dEy, dW = compute_universal_camera_normal_eqs(all_xyz_c, all_uv_c, all_w_c, (H, W))
                    cam_Hx.add_(dHx.double()); cam_gx.add_(dgx.double())
                    cam_Hy.add_(dHy.double()); cam_gy.add_(dgy.double())
                    cam_Ex.add_(dEx.double()); cam_Ey.add_(dEy.double()); cam_W.add_(dW.double())
                    cam_params_running = solve_universal_camera_from_normal_eqs(cam_Hx, cam_gx, cam_Hy, cam_gy, cam_Ex, cam_Ey, cam_W, ar_t, (H, W))
                    self._cam_buf.copy_(cam_params_running)

                use_graph_kab = self.use_kabsch_graph and g0 > 0 and len(live_refs_0) > 0
                if not use_graph_kab:
                    kab_xyz_all = self.model.d4rt.heads.xyz_head(dec_kab)[0].float() * self._s_run_buf
                    kab_conf_all = torch.sigmoid(self.model.d4rt.heads.confidence_head(dec_kab)[0].squeeze(-1).float())
                    P_self_metric = P_self_2 * self._s_run_buf

            mano_cam_all[g0 : g0 + 2] = j_mano_cam
            mano_uv_all[g0 : g0 + 2] = uv_mano
            hand_prob_all[g0 : g0 + 2] = hand_prob[0]
            cam_hist_all[g0 : g0 + 2] = cam_params_running[0]
            if return_extra and query_uv_all is not None and s_hist_all is not None:
                query_uv_all[g0 : g0 + 2] = uv_q[0]
                s_hist_all[g0 : g0 + 2] = self._s_run_buf

            if self.smart_p1_refresh > 0:
                prev_uv_mano = uv_mano[1].clone()
                if self._prob_ev is not None:
                    self._prob_pin.copy_(hand_prob[0, 1].min(), non_blocking=True)
                    self._prob_ev.record()
                    prob_ev_pending = True
                else:
                    prev_hand_prob_min = float(hand_prob[0, 1].min().item())

            if use_graph_kab:
                anc1_list = [a for a in cur_anc_pool if (2 * a.slot_idx) < f1]
                T_w_2, mano_w_2, reapp_2, promote_0 = self._run_kabsch_pair_graphed(
                    dec_kab, P_self_2, no_hand_2, j_mano_cam,
                    [sl for sl, _ in live_refs_0], [2 * a.slot_idx for a in anc_list_0], [a.slot_idx for a in anc_list_0],
                    [sl for sl, _ in live_extra_1], [2 * a.slot_idx for a in anc1_list], [a.slot_idx for a in anc1_list], g0,
                )
                T_world_all[g0 : g0 + 2].copy_(T_w_2)
                mano_world_all[g0 : g0 + 2].copy_(mano_w_2)
                reappear_counts[g0 : g0 + 2].copy_(reapp_2)
                self._slot_poses[f0 : f0 + 2].copy_(T_w_2)

                if self.use_static_anchors and self.K_a > 1 and (g0 - last_promoted_global) >= self.promote_min_frame_gap and bool(promote_0.item() > 0.5):
                    la_cpu, hc_cpu = self._anc_last_active.cpu().tolist(), self._anc_hit_count.cpu().tolist()
                    T_w0_c = T_w_2[0].detach().clone()
                    p_slot = select_anchor_eviction_slot(
                        anchors, self.K_a, next_anchor_slot, len(promoted_frames), policy=self.anchor_eviction,
                        last_active_map={s: la_cpu[s] for s in range(self.K_a)},
                        hit_count_map={s: hc_cpu[s] for s in range(self.K_a)},
                        new_pose=T_w0_c,
                    )
                    next_anchor_slot = min(self.K_a, next_anchor_slot + 1)
                    pair_copy = self._slot_video[0, 2 * s_cur : 2 * s_cur + 2].detach().clone()
                    self._slot_video[0, 2 * p_slot : 2 * p_slot + 2] = pair_copy
                    self.kv_engine.push_tubelet(pair_copy.unsqueeze(0), slot_idx=p_slot)
                    self._slot_poses[2 * p_slot].copy_(T_w0_c)
                    anchors[p_slot] = AnchorSlotState(p_slot, (g0, g0 + 1), pair_copy, T_w0_c, g0, 1)
                    self._anc_last_active[p_slot], self._anc_hit_count[p_slot] = g0, 1
                    last_promoted_global = g0
                    promoted_frames.append(g0)

                prev_live_slot = f1
                prev_live_T = T_w_2[1].detach().clone()
                live_slot_poses.append((f0, T_w_2[0].detach().clone()))
                live_slot_poses.append((f1, prev_live_T))
            else:
                kab_cursor = 0
                for sub_i in (0, 1):
                    g_frame = g0 + sub_i
                    f_slot = f0 if sub_i == 0 else f1
                    if g_frame == 0:
                        T_world_all[0] = eye4_gpu
                        mano_world_all[0] = j_mano_cam[0]
                        self._slot_poses[f_slot].copy_(eye4_gpu)
                        if self.use_static_anchors:
                            self._slot_poses[0].copy_(eye4_gpu)
                            anchors[0] = AnchorSlotState(0, (0, 1), self._slot_video[0, 0:2].detach().clone(), eye4_gpu.clone(), 0, 1)
                            self._anc_last_active[0], self._anc_hit_count[0] = 0, 1
                            last_promoted_global = 0
                            promoted_frames.append(0)
                        prev_live_slot, prev_live_T = f_slot, eye4_gpu
                        live_slot_poses.append((f_slot, eye4_gpu))
                        continue

                    live_refs_cur = live_refs_0 if sub_i == 0 else ([(f0, prev_live_T)] + live_extra_1)
                    anc_cur = anc_list_0 if sub_i == 0 else ([anchors[0]] if (g0 == 0 and self.use_static_anchors) else [a for a in cur_anc_pool if (2 * a.slot_idx) < f1])
                    n_live, n_anc = len(live_refs_cur), len(anc_cur)
                    p_live = kab_xyz_all[kab_cursor : kab_cursor + n_live * self.Ng].view(n_live, self.Ng, 3)
                    c_live = kab_conf_all[kab_cursor : kab_cursor + n_live * self.Ng].view(n_live, self.Ng)
                    kab_cursor += n_live * self.Ng
                    T_live = torch.stack([r_T for _, r_T in live_refs_cur], dim=0)

                    p_anc = c_anc = T_anc = anc_slots_t = None
                    if n_anc > 0:
                        p_anc = kab_xyz_all[kab_cursor : kab_cursor + n_anc * self.Ng].view(n_anc, self.Ng, 3)
                        c_anc = kab_conf_all[kab_cursor : kab_cursor + n_anc * self.Ng].view(n_anc, self.Ng)
                        kab_cursor += n_anc * self.Ng
                        T_anc = torch.stack([a.T_w_from_f0 for a in anc_cur], dim=0)
                        anc_slots_t = self._get_idx_tensor([a.slot_idx for a in anc_cur])

                    T_w_cur, mw_cur, reapp_cur, prom_cur = self._kabsch_frame_step(
                        P_self_metric[sub_i], no_hand_2[sub_i], j_mano_cam[sub_i],
                        p_live, c_live, T_live, p_anc, c_anc, T_anc, anc_slots_t,
                        torch.tensor(g_frame, device=self.device, dtype=torch.int32),
                    )
                    T_world_all[g_frame] = T_w_cur
                    self._slot_poses[f_slot].copy_(T_w_cur)
                    mano_world_all[g_frame] = mw_cur
                    reappear_counts[g_frame] = reapp_cur

                    if sub_i == 0 and self.use_static_anchors and self.K_a > 1 and (g_frame - last_promoted_global) >= self.promote_min_frame_gap and bool(prom_cur.item() > 0.5):
                        la_cpu, hc_cpu = self._anc_last_active.cpu().tolist(), self._anc_hit_count.cpu().tolist()
                        T_wc = T_w_cur.detach().clone()
                        p_slot = select_anchor_eviction_slot(
                            anchors, self.K_a, next_anchor_slot, len(promoted_frames), policy=self.anchor_eviction,
                            last_active_map={s: la_cpu[s] for s in range(self.K_a)},
                            hit_count_map={s: hc_cpu[s] for s in range(self.K_a)},
                            new_pose=T_wc,
                        )
                        next_anchor_slot = min(self.K_a, next_anchor_slot + 1)
                        pair_copy = self._slot_video[0, 2 * s_cur : 2 * s_cur + 2].detach().clone()
                        self._slot_video[0, 2 * p_slot : 2 * p_slot + 2] = pair_copy
                        self.kv_engine.push_tubelet(pair_copy.unsqueeze(0), slot_idx=p_slot)
                        self._slot_poses[2 * p_slot].copy_(T_wc)
                        anchors[p_slot] = AnchorSlotState(p_slot, (g_frame, g_frame + 1), pair_copy, T_wc, g_frame, 1)
                        self._anc_last_active[p_slot], self._anc_hit_count[p_slot] = g_frame, 1
                        last_promoted_global = g_frame
                        promoted_frames.append(g_frame)

                    prev_live_slot, prev_live_T = f_slot, T_w_cur
                    live_slot_poses.append((f_slot, T_w_cur.detach().clone()))

        # Built-in 2nd-order acceleration regularization on SE(3) camera poses AND camera-frame hands
        did_smooth = False
        if self.cam_accel2_lam > 0.0 and N_total >= 3:
            T_world_all = smooth_accel2_poses_se3(
                T_world_all, lam=self.cam_accel2_lam, lookahead=self.accel2_lookahead, win=self.accel2_win, preserve_frame0=True
            )
            did_smooth = True
        if self.accel2_lam > 0.0 and N_total >= 3:
            mano_cam_all = smooth_accel2_joints_3d(
                mano_cam_all, hand_prob_all > self.accel2_prob_thresh, lam=self.accel2_lam, lookahead=self.accel2_lookahead, win=self.accel2_win
            )
            mano_uv_all = project_universal_camera(mano_cam_all.reshape(N_total, 42, 3), cam_hist_all, (H, W)).reshape(N_total, 2, 21, 2)
            did_smooth = True
        if did_smooth:
            mano_world_all = torch.einsum("nij,nskj->nski", T_world_all[:, :3, :3], mano_cam_all) + T_world_all[:, None, None, :3, 3]

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = max(time.perf_counter() - t_start, 1e-6)
        vram_mb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0) if self.device.type == "cuda" else 0.0

        out: dict[str, Any] = {
            "num_frames": N_total,
            "T_w_cam": T_world_all.cpu(),
            "mano_xyz_cam": mano_cam_all.cpu(),
            "mano_xyz_world": mano_world_all.cpu(),
            "mano_uv": mano_uv_all.cpu(),
            "hand_prob": hand_prob_all.cpu(),
            "cam_params": cam_params_running[0].cpu() if cam_params_running is not None else torch.zeros(6),
            "cam_hist": cam_hist_all.cpu(),
            "s_metric": float(self._s_run_buf.item()),
            "reappear_counts": reappear_counts.cpu(),
            "promoted_frames": promoted_frames,
            "fps": float(N_total) / elapsed,
            "elapsed_sec": elapsed,
            "peak_vram_mb": vram_mb,
            "kv_cache_mb": self.kv_engine.kv_cache_megabytes(),
            "roll_events": roll_events,
        }
        if return_extra and query_uv_all is not None and s_hist_all is not None:
            out["query_uv"] = query_uv_all.cpu()
            out["s_hist"] = s_hist_all.cpu()
        return out
