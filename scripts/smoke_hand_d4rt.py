#!/usr/bin/env python3
"""15-Second Sanity Check for Pure Version 1 HandD4RT (1.45M new params) before 10k-Step 8xA100 Run."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset import HandD4RTClipDataset
from hand_d4rt.hand_d4rt import HandD4RT, HandD4RTConfig
from hand_d4rt.losses import compute_hand_d4rt_loss


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = "/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt"
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    data_root = "/global/scratch/users/ghr/zqy/fe2_data"

    model = HandD4RT(HandD4RTConfig(mano_dir=mano_dir, use_grad_ckpt=True))
    st = model.load_opend4rt_pretrained(ckpt)
    d4rt_ids = {id(p) for p in model.d4rt.parameters()}
    n_new = sum(p.numel() for p in model.parameters() if id(p) not in d4rt_ids) / 1e6
    assert abs(n_new - 1.45) < 0.02, f"Expected pure Version 1 (~1.45M new params), got {n_new:.2f}M!"
    print(f"[Smoke 1/3] Pure Version 1 Open-D4RT strict=True loaded {st['loaded_tensors']}/627 tensors | New params={n_new:.2f}M")

    model = model.to(device)
    ds = HandD4RTClipDataset(data_root=data_root, split="train", virtual_size=8, fov_aug=False)
    batch = torch.utils.data.default_collate([ds[0], ds[1]])

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred = model(
            video=batch["video"].to(device),
            aspect_ratio=batch["aspect_ratio"].to(device),
            ref_cam_idx=5,
            extra_scene_queries={k: v.to(device) for k, v in batch["scene_queries"].items()},
        )
        loss, metrics = compute_hand_d4rt_loss(pred, batch, ref_cam_idx=5)
    loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert len(unused) == 0, f"Unused parameters detected: {unused}"
    has_nan = any(torch.isnan(p.grad).any().item() for p in model.parameters() if p.grad is not None)
    assert not has_nan, "NaN gradient detected!"

    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    print(f"[Smoke 2/3] B=2 forward+backward (ref_cam=5) passed | 0 unused params | 0 NaN grads | VRAM={vram_gb:.2f} GB")
    print(f"[Smoke 3/3] Initial metrics: {metrics}")


if __name__ == "__main__":
    main()
