#!/usr/bin/env python3
"""Render a crisp 1440x720 30-FPS 20-second (600-frame uncut) zero-shot BuildAI wild factory demo MP4
locally on macOS from real Soma4D-Final step-3500 EMA streaming outputs.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from PIL import Image

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

_G: dict[str, Any] = {}


def level_world(pts_w: np.ndarray, cam_pos: np.ndarray, j_ref: np.ndarray):
    hc = j_ref.reshape(-1, 3).mean(axis=0)
    cc = cam_pos.mean(axis=0)
    cam_up = (cc - hc) / (np.linalg.norm(cc - hc) + 1e-8)
    d = np.linalg.norm(pts_w - hc, axis=-1)
    near = pts_w[d < 0.70]
    if len(near) < 200:
        near = pts_w
    _, _, vt = np.linalg.svd(near - near.mean(0), full_matrices=False)
    z_up = vt[2]
    if np.dot(z_up, cam_up) < 0:
        z_up = -z_up
    z_up = 0.40 * cam_up + 0.60 * z_up
    z_up /= np.linalg.norm(z_up)

    y_fwd = (hc - cc) - np.dot(hc - cc, z_up) * z_up
    y_fwd /= (np.linalg.norm(y_fwd) + 1e-8)
    x_right = np.cross(y_fwd, z_up)
    x_right /= (np.linalg.norm(x_right) + 1e-8)
    y_fwd = np.cross(z_up, x_right)
    return np.stack([x_right, y_fwd, z_up], axis=0), hc


def make_camera_proj(azim_deg: float, elev_deg: float, cam_dist: float, look_target: np.ndarray):
    az, el = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    eye = look_target + cam_dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = look_target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R_cam = np.stack([right, up, fwd], axis=0)
    return eye, R_cam


def proj_pts(P: np.ndarray, eye: np.ndarray, R_cam: np.ndarray):
    Q = (P - eye) @ R_cam.T
    z = np.clip(Q[..., 2], 0.15, 50.0)
    return Q[..., 0] / z, Q[..., 1] / z, z


def prerender_static_3d_bg(pack: dict[str, Any]) -> np.ndarray:
    fig = plt.figure(figsize=(8.6, 6.0), dpi=140, facecolor="#FAFDFE")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FAFDFE")
    eye, R_cam = pack["eye"], pack["R_cam"]
    z_floor = pack["z_floor"]
    xlim, ylim = pack["xlim"], pack["ylim"]

    for g in np.linspace(-0.75, 0.75, 13):
        uA, vA, _ = proj_pts(np.array([[g, -0.75, z_floor - 0.02], [g, 0.75, z_floor - 0.02]]), eye, R_cam)
        uB, vB, _ = proj_pts(np.array([[-0.75, g, z_floor - 0.02], [0.75, g, z_floor - 0.02]]), eye, R_cam)
        ax.plot(uA, vA, color="#E2E8F0", lw=0.75, alpha=0.85, zorder=1.0)
        ax.plot(uB, vB, color="#E2E8F0", lw=0.75, alpha=0.85, zorder=1.0)

    pts_k, rgb_k = pack["pts_k"], pack["rgb_k"]
    px, py, pz = proj_pts(pts_k, eye, R_cam)
    ord_p = np.argsort(-pz)
    sz = pack["s_pt"] * (pack["cam_dist"] / np.clip(pz[ord_p], 0.4, 4.0)) ** 1.75
    ax.scatter(px[ord_p], py[ord_p], c=rgb_k[ord_p], s=sz, alpha=0.95, linewidths=0, zorder=2.0)

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)[:, :, :3].copy()
    plt.close(fig)
    return buf


def render_one_frame(t: int) -> tuple[int, np.ndarray]:
    pack = _G["pack"]
    T = pack["total_T"]

    fig = plt.figure(figsize=(12.0, 6.0), dpi=120, facecolor="#FFFFFF")
    fig.text(
        0.022, 0.948,
        f"Soma4D (Step-{pack['step']} EMA) — Zero-Shot In-the-Wild BuildAI Factory (20s Uncut · 600 Frames)",
        color="#0F172A", fontsize=11.8, fontweight="bold", va="center",
    )
    fig.text(
        0.022, 0.905,
        f"100% Unseen Domain · Blind Lens (Solved fx={pack['fx']:.0f}, fy={pack['fy']:.0f}, α={pack['alpha']:.2f}, s={pack['s_metric']:.2f}) · "
        f"0 Detector · 0 SLAM · {pack['fps']:.1f} FPS · {pack['path_m']:.2f} m path",
        color="#475569", fontsize=8.3, va="center",
    )

    # LEFT PANE (Top): Crisp 16:9 Native BuildAI RGB + Live 2D Skeleton
    ax_rgb = fig.add_axes([0.022, 0.425, 0.365, 0.415])
    rgb_img = pack["rgb_u8"][t]
    H_d, W_d = rgb_img.shape[:2]
    ax_rgb.imshow(rgb_img)
    hp = pack["hand_prob"][t]
    muv = pack["mano_uv"][t]
    for side, col in [(0, "#0284C7"), (1, "#E11D48")]:
        if hp[side] > 0.40:
            u_px = muv[side, :, 0] * float(W_d - 1)
            v_px = muv[side, :, 1] * float(H_d - 1)
            for i, j in HAND_EDGES:
                ax_rgb.plot([u_px[i], u_px[j]], [v_px[i], v_px[j]], color=col, lw=1.9, alpha=0.95)
            ax_rgb.scatter(u_px, v_px, s=12, facecolor="#FFFFFF", edgecolor=col, lw=0.8, zorder=5)
    ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
    for sp in ax_rgb.spines.values():
        sp.set_edgecolor("#0F766E"); sp.set_linewidth(2.0)
    ax_rgb.set_title("Wild Ego-RGB (16:9 Unseen Factory) + Live 2D Projection", color="#1E293B", fontsize=8.8, fontweight="bold", pad=5)

    # LEFT PANE (Bottom): Clean Bird's-Eye Metric Trajectory Mini-Map + Live Telemetry Card
    ax_bev = fig.add_axes([0.022, 0.165, 0.365, 0.230], facecolor="#FAFDFE")
    cams = pack["cams"]
    # Static tabletop footprint dots (light)
    ax_bev.scatter(pack["pts_bev"][:, 0], pack["pts_bev"][:, 1], c=pack["rgb_bev"], s=2.5, alpha=0.35, linewidths=0, zorder=1)
    if t >= 1:
        ax_bev.plot(cams[: t + 1, 0], cams[: t + 1, 1], color="#0284C7", lw=1.8, alpha=0.9, zorder=3)
    active_ancs = [p for p in pack["prom"] if p <= t]
    for p_a in active_ancs:
        ax_bev.scatter([cams[p_a, 0]], [cams[p_a, 1]], s=28, facecolor="#0F766E", edgecolor="#FFFFFF", lw=0.7, zorder=4)
    ax_bev.scatter([cams[t, 0]], [cams[t, 1]], s=34, facecolor="#1C3557", edgecolor="#FFFFFF", lw=0.8, zorder=5)
    # Live hand centers on BEV
    for side, col in [(0, "#E06D53"), (1, "#C84B31")]:
        if hp[side] > 0.40:
            hc = pack["vL"][t].mean(axis=0) if side == 0 else pack["vR"][t].mean(axis=0)
            ax_bev.scatter([hc[0]], [hc[1]], s=26, facecolor=col, edgecolor="#FFFFFF", lw=0.7, zorder=5)
    ax_bev.set_xlim(pack["bev_xlim"]); ax_bev.set_ylim(pack["bev_ylim"])
    ax_bev.set_aspect("equal", adjustable="datalim")
    ax_bev.set_xticks([]); ax_bev.set_yticks([])
    for sp in ax_bev.spines.values():
        sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(1.1)
    ax_bev.text(0.025, 0.92, "Top-Down World Map (Cam · Anchor · Hands)", transform=ax_bev.transAxes,
                color="#334155", fontsize=7.8, fontweight="bold", va="top")

    # HUD bar at bottom-left
    ax_hud = fig.add_axes([0.022, 0.04, 0.365, 0.105], facecolor="#F8FAFC")
    ax_hud.set_xlim(0, 1); ax_hud.set_ylim(0, 1); ax_hud.set_xticks([]); ax_hud.set_yticks([])
    for sp in ax_hud.spines.values():
        sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(1.1)
    anc_str = ", ".join(f"t={p}" for p in active_ancs[:5])
    ax_hud.text(0.035, 0.72, f"t = {t:03d} / {T:03d} ({t/30.0:4.1f}s / {T/30.0:.0f}s)   |   {pack['fps']:.1f} FPS",
                color="#0F172A", fontsize=8.6, fontweight="bold", va="center")
    ax_hud.text(0.035, 0.40, f"World Anchors ({len(active_ancs)}): [{anc_str}]   |   KV Cache: 600 MB",
                color="#0F766E", fontsize=7.8, fontweight="bold", va="center")
    prog = float(t + 1) / float(T)
    ax_hud.add_patch(Rectangle((0.035, 0.09), 0.93, 0.14, facecolor="#E2E8F0", edgecolor="none"))
    ax_hud.add_patch(Rectangle((0.035, 0.09), 0.93 * prog, 0.14, facecolor="#0F766E", edgecolor="none"))

    # RIGHT PANE: White-Studio Over-the-Shoulder 3/4 World 4D Reconstruction
    ax3 = fig.add_axes([0.405, 0.04, 0.573, 0.822], facecolor="#FAFDFE")
    xlim, ylim = pack["xlim"], pack["ylim"]
    ax3.imshow(pack["bg_img"], extent=[xlim[0], xlim[1], ylim[0], ylim[1]], origin="upper", aspect="auto", zorder=1.0)

    eye, R_cam = pack["eye"], pack["R_cam"]
    R_cams = pack["R_cams"]

    if t >= 1:
        tx, ty, _ = proj_pts(cams[: t + 1], eye, R_cam)
        tpts = np.column_stack([tx, ty]).reshape(-1, 1, 2)
        tsegs = np.concatenate([tpts[:-1], tpts[1:]], axis=1)
        cmap = mpl.colors.LinearSegmentedColormap.from_list("soma_w", ["#0F766E", "#14B8A6", "#0284C7", "#1C3557"])
        ax3.add_collection(LineCollection(tsegs, colors=cmap(np.linspace(0, 1, len(tsegs))), linewidths=2.2, capstyle="round", zorder=4.2))

    s_fr = 0.075
    cc_pts = np.array([[-0.92*s_fr, -0.52*s_fr, 1.15*s_fr], [0.92*s_fr, -0.52*s_fr, 1.15*s_fr],
                       [0.92*s_fr, 0.52*s_fr, 1.15*s_fr], [-0.92*s_fr, 0.52*s_fr, 1.15*s_fr]])

    def draw_fr(idx_f, col, fill, lab=None, off=(0.0, 0.0), zb=5.0):
        c_pos, R_f = cams[idx_f], R_cams[idx_f]
        cw = cc_pts @ R_f.T + c_pos
        cu, cv, _ = proj_pts(c_pos[None, :], eye, R_cam)
        bu, bv, _ = proj_pts(cw, eye, R_cam)
        ax3.add_patch(Polygon(np.column_stack([bu, bv]), closed=True, facecolor=fill, edgecolor=col, lw=1.1, alpha=0.45, zorder=zb))
        for k in range(4):
            ax3.plot([cu[0], bu[k]], [cv[0], bv[k]], color=col, lw=0.9, zorder=zb + 0.1)
        ax3.scatter([cu[0]], [cv[0]], s=22, facecolor=col, edgecolor="#FFFFFF", lw=0.65, zorder=zb + 0.2)
        if lab is not None:
            lx, ly = cu[0] + off[0], cv[0] + off[1]
            ax3.plot([cu[0], lx], [cv[0], ly], color=col, lw=0.7, alpha=0.5, zorder=zb + 0.3)
            ax3.text(lx, ly, lab, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col,
                     bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=col, lw=0.8, alpha=0.94), zorder=zb + 0.5)
        return np.array([cu[0], cv[0]])

    c0_2d = draw_fr(0, "#0F766E", "#99F6E4", "Anchor t=0", pack["off_a0"], zb=5.0)
    for ai, p_anc in enumerate(active_ancs[1:4]):
        draw_fr(p_anc, "#14B8A6", "#CCFBF1", f"Anchor t={p_anc}" if ai == 0 else None, pack["off_a1"], zb=5.05)
    ct_2d = draw_fr(t, "#1C3557", "#DBEAFE", f"Cam t={t}", pack["off_ct"], zb=5.2)

    for au, av in pack["anc_pts_2d"]:
        ax3.plot([ct_2d[0], au], [ct_2d[1], av], color="#1C3557", lw=0.65, ls=":", alpha=0.42, zorder=4.5)
        ax3.plot([c0_2d[0], au], [c0_2d[1], av], color="#0F766E", lw=0.65, ls=":", alpha=0.42, zorder=4.5)
        ax3.scatter([au], [av], s=20, facecolor="#0F766E", edgecolor="#FFFFFF", lw=0.6, zorder=4.8)

    l1 = np.array([0.35, -0.45, 0.85]); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.55, 0.45, 0.55]); l2 /= np.linalg.norm(l2)
    tris_all, cols_all, z_all = [], [], []
    for side, verts, faces, bcol in [
        (0, pack["vL"][t], pack["fL"], np.array([0.95, 0.50, 0.39])),
        (1, pack["vR"][t], pack["fR"], np.array([0.88, 0.39, 0.29])),
    ]:
        if hp[side] <= 0.40:
            continue
        vx, vy, vz = proj_pts(verts, eye, R_cam)
        t2d = np.stack([vx[faces], vy[faces]], axis=-1)
        t3d = verts[faces]
        nrm = np.cross(t3d[:, 1] - t3d[:, 0], t3d[:, 2] - t3d[:, 0])
        nrm /= (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-8)
        vv = eye[None, :] - t3d.mean(axis=1); vv /= (np.linalg.norm(vv, axis=-1, keepdims=True) + 1e-8)
        nrm = np.where(np.sum(nrm * vv, axis=-1, keepdims=True) < 0, -nrm, nrm)
        d1 = np.clip(nrm @ l1, 0, 1); d2 = np.clip(nrm @ l2, 0, 1)
        hv = l1[None, :] + vv; hv /= (np.linalg.norm(hv, axis=-1, keepdims=True) + 1e-8)
        spec = np.clip(np.sum(nrm * hv, axis=-1), 0, 1) ** 20
        col = np.clip(bcol[None, :] * (0.30 + 0.56 * d1 + 0.22 * d2)[:, None] + spec[:, None] * 0.30, 0, 1)
        tris_all.append(t2d); cols_all.append(col); z_all.append(vz[faces].mean(axis=1))
    if tris_all:
        tris_all, cols_all, z_all = np.concatenate(tris_all), np.concatenate(cols_all), np.concatenate(z_all)
        ot = np.argsort(-z_all)
        ax3.add_collection(PolyCollection(tris_all[ot], facecolors=cols_all[ot], edgecolors="none", antialiaseds=True, zorder=5.8))

    ax3.set_xlim(xlim); ax3.set_ylim(ylim)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xticks([]); ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(1.2)

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    arr = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)[:, :, :3].copy()
    plt.close(fig)
    return t, arr


def main() -> None:
    t0 = time.time()
    in_npz = Path("/Users/zhuqianyu/selfguage/paper/demos/assets/demo_buildai_red_parts_600f.npz")
    out_dir = Path("/Users/zhuqianyu/selfguage/paper/demos")
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(in_npz, allow_pickle=True)
    step_val = int(d["step"])
    T = int(d["total_T"])
    T_wc = d["T_w_cam"]
    cam_pos = T_wc[:, :3, 3]
    pts_w, rgb_pts, conf_pts = d["scene_pts_w"], d["scene_rgb"].clip(0, 1), d["scene_conf"]
    j_w = d["mano_xyz_world"]
    mid_t = T // 2

    R_lvl, origin = level_world(pts_w, cam_pos, j_w[mid_t])
    pts = (pts_w - origin) @ R_lvl.T
    cams = (cam_pos - origin) @ R_lvl.T
    R_cams = np.einsum("ij,tjk->tik", R_lvl, T_wc[:, :3, :3])
    vL_l = (d["verts_world_L"] - origin) @ R_lvl.T
    vR_l = (d["verts_world_R"] - origin) @ R_lvl.T

    # Mask dynamic hand/arm dots around the 3 cloud capture frames (60, 280, 480) so factory workbench & red boxes stay solid
    mask_centers = []
    for cf in (60, 280, 480):
        if cf < T:
            jf = (j_w[cf] - origin) @ R_lvl.T
            mask_centers.append(jf.reshape(-1, 3))
            for side in (0, 1):
                w_pt = jf[side, 0]
                dir_arm = cams[cf] - w_pt
                dir_arm[2] *= 0.25
                dir_arm /= (np.linalg.norm(dir_arm) + 1e-8)
                for st in (0.04, 0.09, 0.15, 0.22):
                    mask_centers.append((w_pt + dir_arm * st)[None, :])
    mask_c = np.vstack(mask_centers)
    min_d = np.full(len(pts), 99.0)
    for c_pt in mask_c:
        min_d = np.minimum(min_d, np.linalg.norm(pts - c_pt, axis=-1))

    near_m = np.linalg.norm(pts, axis=-1) < 0.80
    z_floor = float(np.percentile(pts[near_m, 2], 15))
    keep = (
        (np.linalg.norm(pts[:, :2], axis=-1) < 0.70)
        & (pts[:, 2] > z_floor - 0.10)
        & (pts[:, 2] < z_floor + 0.34)
        & (min_d > 0.045)
    )
    pts_k, rgb_k, conf_k = pts[keep], rgb_pts[keep], conf_pts[keep]
    if len(pts_k) > 18000:
        idx_t = np.argsort(conf_k)[-18000:]
        pts_k, rgb_k = pts_k[idx_t], rgb_k[idx_t]

    # Over-the-shoulder right 3/4 view looking down across the factory workbench
    cam_dist = 1.28
    eye, R_cam = make_camera_proj(-50.0, 38.0, cam_dist, np.array([0.0, 0.0, 0.08]))
    foc = np.concatenate([vL_l[mid_t], vR_l[mid_t], cams], axis=0)
    fu, fv, _ = proj_pts(foc, eye, R_cam)
    cx = 0.5 * (fu.min() + fu.max()) - 0.01
    cy = 0.5 * (fv.min() + fv.max()) - 0.05
    half = max(fu.max() - fu.min(), fv.max() - fv.min()) * 0.70
    xlim = (cx - half * 1.18, cx + half * 1.18)
    ylim = (cy - half * 0.86, cy + half * 0.86)

    tbl_m = (np.abs(pts_k[:, 2] - z_floor) < 0.09) & (np.linalg.norm(pts_k[:, :2], axis=-1) < 0.48)
    anc_pts_2d = []
    if tbl_m.sum() > 10:
        cand = pts_k[tbl_m]
        for pa in [cand[np.argmin(cand[:, 0])], cand[np.argmax(cand[:, 0])]]:
            au, av, _ = proj_pts(pa[None, :], eye, R_cam)
            anc_pts_2d.append((float(au[0]), float(av[0])))

    # Subsample points for fast BEV map
    step_bev = max(1, len(pts_k) // 2500)
    pts_bev, rgb_bev = pts_k[::step_bev, :2], rgb_k[::step_bev]
    bx0, bx1 = min(cams[:, 0].min(), -0.45) - 0.12, max(cams[:, 0].max(), 0.45) + 0.12
    by0, by1 = min(cams[:, 1].min(), -0.45) - 0.12, max(cams[:, 1].max(), 0.45) + 0.12
    cp = d["cam_params_last"]

    pack = dict(
        step=step_val,
        total_T=T,
        fps=float(d["fps"]),
        path_m=float(d["path_m"]),
        s_metric=float(d["s_metric"]),
        fx=float(cp[0]),
        fy=float(cp[1]),
        alpha=float(cp[4]),
        prom=[int(x) for x in d["promoted_frames"]],
        rgb_u8=d["rgb_u8"],
        hand_prob=d["hand_prob"],
        mano_uv=d["mano_uv"],
        cams=cams,
        R_cams=R_cams,
        vL=vL_l,
        vR=vR_l,
        fL=d["faces_L"],
        fR=d["faces_R"],
        pts_k=pts_k,
        rgb_k=rgb_k,
        pts_bev=pts_bev,
        rgb_bev=rgb_bev,
        bev_xlim=(bx0, bx1),
        bev_ylim=(by0, by1),
        z_floor=z_floor,
        s_pt=20.0,
        cam_dist=cam_dist,
        eye=eye,
        R_cam=R_cam,
        xlim=xlim,
        ylim=ylim,
        off_a0=(-0.18, -0.04),
        off_a1=(-0.20, -0.10),
        off_ct=(0.18, 0.04),
        anc_pts_2d=anc_pts_2d,
    )
    pack["bg_img"] = prerender_static_3d_bg(pack)
    _G["pack"] = pack

    out_mp4 = out_dir / f"soma4d_step{step_val}_buildai_600f_demo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, 30.0, (1440, 720))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_mp4), fourcc, 30.0, (1440, 720))
    assert writer.isOpened()

    ctx = mp.get_context("fork")
    n_workers = min(10, os.cpu_count() or 6)
    print(f"[BuildAI-Local] Rendering {T} frames (20s @ 30 FPS) across {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for fi, rgb_arr in ex.map(render_one_frame, range(T), chunksize=5):
            writer.write(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))
            if fi in (120, 360):
                Image.fromarray(rgb_arr).save(out_dir / f"demo_preview_buildai_t{fi}.png")
    writer.release()
    print(f"[BuildAI-Local] DONE in {time.time() - t0:.1f}s -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
