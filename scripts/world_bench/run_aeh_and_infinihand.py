#!/usr/bin/env python3
"""Same-Protocol Evaluation Runner for ACE-Ego-Hand (K-free & K-given) and InfiniHand (World-Space Dual-Stream)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def run_ace_ego_hand(aeh_repo: Path, bench_root: Path) -> None:
    import yaml
    os.chdir(str(aeh_repo))
    sys.path.insert(0, str(aeh_repo))

    from ace_ego_hand.inference import predict_video
    from ace_ego_hand.models.geodit_model import GeoDitModel
    from ace_ego_hand.video_vae import decode_video, encode, load_vae

    device = torch.device("cuda")
    manifest = json.loads((bench_root / "manifest/manifest.json").read_text())
    preds_root = bench_root / "preds"

    vae = load_vae(device)

    def _encode_mp4(mp4_path: Path, n_frames: int) -> torch.Tensor:
        n_enc = max(5, 4 * ((n_frames + 2) // 4) + 1)
        pixels = decode_video(str(mp4_path), n_frames, resize_hw=(256, 256))
        if n_enc > n_frames:
            pixels = torch.cat([pixels, pixels[-1:].repeat(n_enc - n_frames, 1, 1, 1)])
        return encode(vae, pixels, device).float()

    # Pre-encode all manifest videos through Wan2.2 VAE once (shared across K-free & K-given!)
    lat_cache: dict[str, tuple[torch.Tensor, float]] = {}
    all_items: list[tuple[str, str, str, Path, int]] = []
    for ds, seq_list in manifest["long600"].items():
        for item in seq_list:
            all_items.append(("long600", ds, item["unit_id"], Path(item["dir"]), int(item["num_frames"])))
    for suite, clip_list in manifest["clip32"].items():
        for item in clip_list:
            all_items.append(("clip32", suite, item["clip_id"], Path(item["dir"]), int(item["num_frames"])))

    for grp, sub, iid, idir, nf in all_items:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        ctrl = _encode_mp4(idir / "video.mp4", nf).cpu()
        torch.cuda.synchronize(device)
        lat_cache[f"{grp}/{sub}/{iid}"] = (ctrl, time.perf_counter() - t0)

    del vae
    torch.cuda.empty_cache()

    configs = [
        ("aeh_kfree", "options/ace_ego_hand_kfree.yml", "checkpoints/ace_ego_hand_kfree.pt", False),
        ("aeh_kgiven", "options/ace_ego_hand_k.yml", "checkpoints/ace_ego_hand_k.pt", True),
    ]
    for tag, opt_rel, ckpt_rel, use_cal in configs:
        opt = yaml.safe_load((aeh_repo / opt_rel).read_text())
        model = GeoDitModel(opt, device)
        model.load_inference(str((aeh_repo / ckpt_rel).resolve()))

        for grp, sub, iid, idir, nf in all_items:
            out_dir = preds_root / tag / grp / sub
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"{iid}.npz"
            if out_p.exists():
                continue

            gt = np.load(idir / "gt.npz", allow_pickle=False)
            cp = gt["cam_params_gt"]
            if use_cal:
                intr = {"fx": float(cp[0]), "fy": float(cp[1]), "cx": float(cp[2]), "cy": float(cp[3]), "image_width": 256, "image_height": 256}
            else:
                foc = 0.5 * 256.0 / float(np.tan(np.deg2rad(30.0)))
                intr = {"fx": foc, "fy": foc, "cx": 128.0, "cy": 128.0, "image_width": 256, "image_height": 256}

            ctrl_cpu, vae_sec = lat_cache[f"{grp}/{sub}/{iid}"]
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            pred = predict_video(model, 15, ctrl_cpu.to(device), intr, "tiled", device, tile_w=22)
            torch.cuda.synchronize(device)
            tot_sec = vae_sec + (time.perf_counter() - t1)
            fps = float(nf) / max(1e-6, tot_sec)

            j_dir = pred["direct_joints_cam"][:nf].astype(np.float32)  # [F, 2, 21, 3]
            w_dir = pred["direct_wrist_cam"][:nf].astype(np.float32)   # [F, 2, 3]
            # Check if direct_joints_cam is wrist-centered root-relative (`wrist ~ 0`)
            if float(np.linalg.norm(j_dir[:, :, 0, :], axis=-1).mean()) < 1e-3:
                j_cam = j_dir + w_dir[:, :, None, :]
            else:
                j_cam = j_dir

            uv_2d = pred["direct_joints2d"][:nf].astype(np.float32)
            claim = (np.asarray(pred["exists_2d"][:nf]) > 0.5) | (np.asarray(pred["exists_3d"][:nf]) > 0.5)

            pk = pred.get("_pred_K")
            if pk is not None and not use_cal:
                cp_pred = np.array([pk["fx"], pk["fy"], pk["cx"], pk["cy"], 1.0, 0.0], dtype=np.float32)
            elif use_cal:
                cp_pred = cp.astype(np.float32)
            else:
                cp_pred = np.array([-1.0, -1.0, 128.0, 128.0, 1.0, 0.0], dtype=np.float32)

            np.savez_compressed(
                out_p,
                J_cam_pred=j_cam,
                uv_pred=uv_2d,
                cam_params_pred=cp_pred,
                pred_valid=claim.astype(bool),
                has_world_cam=False,
                fps=np.float32(fps),
            )
        print(f"[ACE-Ego-Hand {tag}] completed all long600 & clip32 items", flush=True)
        del model
        torch.cuda.empty_cache()


def run_infinihand(infh_root: Path, bench_root: Path) -> None:
    repo_dir = infh_root / "repo"
    chumpy_dir = infh_root / "chumpy_0.70/chumpy-0.70"
    sys.path.insert(0, str(repo_dir))
    if chumpy_dir.exists():
        sys.path.insert(0, str(chumpy_dir))
    hawor_sp = Path("/tmp/cmp_hawor_rt/env/lib/python3.10/site-packages")
    if hawor_sp.exists() and str(hawor_sp) not in sys.path:
        sys.path.append(str(hawor_sp))

    import infinihand.infer as infer
    from infinihand.postprocess import refine_hands

    cfg_orig = json.loads((repo_dir / "configs/infinihand_v1.json").read_text())
    cfg_orig["wilor_root"] = str(repo_dir / "infinihand/wilor")
    cfg_orig["lingbotmap_root"] = str(repo_dir / "infinihand/lingbot_map")
    cfg_orig["wilor_cfg"] = str(repo_dir / "infinihand/wilor/pretrained_models/model_config.yaml")
    cfg_orig["mano_model_path"] = str(infh_root / "weights/mano")
    tmp_cfg = Path("/tmp/infinihand_v1_resolved.json")
    tmp_cfg.write_text(json.dumps(cfg_orig, indent=2))

    device = torch.device("cuda:0")
    ckpt_p = infh_root / "weights/infinihand_v1.pt"
    model, _ = infer.build_model(ckpt_p, device, tmp_cfg)
    mano_path = Path(cfg_orig["mano_model_path"])

    manifest = json.loads((bench_root / "manifest/manifest.json").read_text())
    preds_root = bench_root / "preds"

    all_items: list[tuple[str, str, str, Path, int]] = []
    for ds, seq_list in manifest["long600"].items():
        for item in seq_list:
            all_items.append(("long600", ds, item["unit_id"], Path(item["dir"]), int(item["num_frames"])))
    for suite, clip_list in manifest["clip32"].items():
        for item in clip_list:
            all_items.append(("clip32", suite, item["clip_id"], Path(item["dir"]), int(item["num_frames"])))

    for use_cal, tag in ((True, "infinihand_cal"), (False, "infinihand_blind")):
        for grp, sub, iid, idir, nf in all_items:
            out_dir = preds_root / tag / grp / sub
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"{iid}.npz"
            if out_p.exists():
                continue

            gt = np.load(idir / "gt.npz", allow_pickle=False)
            cp = gt["cam_params_gt"]
            frames_rgb = [
                cv2.resize(cv2.imread(str(idir / "frames" / f"{t:05d}.jpg")), (518, 378))[:, :, ::-1]
                for t in range(nf)
            ]
            images = torch.from_numpy(np.ascontiguousarray(np.stack(frames_rgb))).permute(0, 3, 1, 2).float().div_(255.0).unsqueeze(0).to(device)

            if use_cal:
                fx, fy, cx, cy = float(cp[0]), float(cp[1]), float(cp[2]), float(cp[3])
            else:
                fx, fy, cx, cy = 256.0, 256.0, 128.0, 128.0
            K_base = np.array([[fx * (518.0 / 256.0), 0.0, cx * (518.0 / 256.0)], [0.0, fy * (378.0 / 256.0), cy * (378.0 / 256.0)], [0.0, 0.0, 1.0]], dtype=np.float32)
            Ks = np.broadcast_to(K_base, (nf, 3, 3)).copy()
            intr = torch.from_numpy(Ks).unsqueeze(0).to(device)

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out, _, _ = infer.run_dual_stream(
                    model, images, intr,
                    postprocess_storage="cpu", bbox_source="mask", mask_threshold=0.9, capture_postprocess=True,
                )
                world, _ = infer.camera_to_predicted_global(out)
            arr = {k: (v.cpu().numpy() if v.dtype == torch.bool else v.float().cpu().numpy()) for k, v in out.items()}
            poses = world["pred_camera_to_anchor"].float().cpu().numpy()  # [N, 4, 4]
            valid_rl = arr["presence_mask"] > 0.5                         # [N, 2] (`0=right, 1=left`!)
            masks = arr.pop("postprocess_masks")
            timestamps = np.arange(nf, dtype=np.float64) / 30.0
            try:
                arr_ref, _ = refine_hands(
                    dict(arr, valid=valid_rl), Ks, masks, timestamps, mano_path,
                    lambda_fp=0.5, frame_batch=512, raster_batch=2048,
                )
                j_cam_rl = arr_ref["camera_joints"]
            except Exception as e:
                print(f"[InfiniHand] refine_hands fallback on {iid} ({e})", flush=True)
                j_cam_rl = arr["camera_joints"]
            torch.cuda.synchronize(device)
            fps = float(nf) / max(1e-6, time.perf_counter() - t0)

            # Swap InfiniHand `[right, left]` -> Unified `[left, right]` (`slot 0 = left, slot 1 = right`)!
            j_cam_lr = j_cam_rl[:, [1, 0]].astype(np.float32)
            valid_lr = valid_rl[:, [1, 0]].astype(bool)
            j_world_lr = np.einsum("nij,nskj->nski", poses[:, :3, :3], j_cam_lr) + poses[:, None, None, :3, 3]

            z_s = np.maximum(j_cam_lr[..., 2], 1e-4)
            u_n = (fx * (j_cam_lr[..., 0] / z_s) + cx) / 255.0
            v_n = (fy * (j_cam_lr[..., 1] / z_s) + cy) / 255.0
            uv_lr = np.stack([u_n, v_n], axis=-1).astype(np.float32)

            np.savez_compressed(
                out_p,
                T_c2w_pred=poses.astype(np.float32),
                J_cam_pred=j_cam_lr,
                J_world_pred=j_world_lr.astype(np.float32),
                uv_pred=uv_lr,
                cam_params_pred=np.array([fx, fy, cx, cy, 1.0, 0.0], dtype=np.float32),
                pred_valid=valid_lr,
                has_world_cam=True,
                fps=np.float32(fps),
            )
            if grp == "long600":
                print(f"[{tag}] long600 {sub}/{iid} cov={valid_lr.mean()*100:.1f}% fps={fps:.2f}", flush=True)
        print(f"[InfiniHand {tag}] completed all items", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", choices=["aeh", "infinihand"], required=True)
    ap.add_argument("--aeh-repo", type=Path, default=Path("/global/scratch/users/ghr/zqy/third_party_eval/ace_ego_hand/ACE-Ego-Hand"))
    ap.add_argument("--infh-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/third_party_eval/infinihand"))
    ap.add_argument("--bench-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench"))
    args = ap.parse_args()

    if args.runner == "aeh":
        run_ace_ego_hand(args.aeh_repo, args.bench_root)
    else:
        run_infinihand(args.infh_root, args.bench_root)


if __name__ == "__main__":
    main()
