#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Chinese/bilingual figures for the Soma4D group-meeting PPTX."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path("/Users/zhuqianyu/selfguage/output/assets/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Typography & restrained Nature-style palette
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

C_INK = "#1E293B"
C_MUTED = "#64748B"
C_LIGHT = "#F8FAFC"
C_GRID = "#E2E8F0"
C_NAVY = "#0F4C81"
C_TEAL = "#0D7377"
C_CORAL = "#C84B31"
C_AMBER = "#D97706"
C_GRAY = "#94A3B8"
C_PALE_BLUE = "#EBF3FA"
C_PALE_TEAL = "#E6F4F4"
C_PALE_CORAL = "#FCEEEB"
C_PALE_AMBER = "#FEF3E2"
C_PALE_GRAY = "#F1F5F9"


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=C_INK, labelsize=9.2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=C_NAVY, lw=1.4,
             title_color=C_INK, body_color=C_MUTED, title_size=10.5, body_size=8.6,
             radius=0.02, title_y_frac=0.68, bold=True):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2, y + h * title_y_frac, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold" if bold else "normal", color=title_color, zorder=4
        )
        ax.text(
            x + w / 2, y + h * 0.30, body,
            ha="center", va="center", fontsize=body_size,
            color=body_color, linespacing=1.35, zorder=4
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold" if bold else "normal", color=title_color,
            linespacing=1.3, zorder=4
        )


def draw_arrow(ax, p1, p2, color=C_NAVY, lw=1.6, rad=0.0, style="-|>"):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=13,
        color=color, linewidth=lw, zorder=5
    )
    ax.add_patch(arr)


def prepare_qualitative_assets():
    # Slide 1 Cover Hero: Step-3500 EMA real H2O sculptural 3D + 2D projection render
    src_h2o = Path("/Users/zhuqianyu/selfguage/paper/demos/demo_preview_h2o.png")
    im_h = Image.open(src_h2o).convert("RGB")
    wh, hh = im_h.size
    # Trim English top header strip cleanly so Chinese slide caption frames it cleanly
    im_h.crop((0, int(hh * 0.115), wh, hh)).save(OUT_DIR / "fig_s1_hero_s3500.png", quality=95)

    # Slide 3 Core Insight: Publication Figure 2 (real ARCTIC 600f paradigm + gauge closure)
    src_fig2 = Path("/Users/zhuqianyu/selfguage/paper/figures/fig2_soma4d_paradigm_real.png")
    Image.open(src_fig2).convert("RGB").save(OUT_DIR / "fig_s3_fig2_real.png", quality=95)

    # Slide 7 Anchor 3D Showdown (preserved)
    src3 = Path("/Users/zhuqianyu/selfguage/demo_720p_p0002/hero_3_anchor_showdown.png")
    im3 = Image.open(src3).convert("RGB")
    w, h = im3.size
    im3.crop((0, 0, w, int(h * 0.84))).save(OUT_DIR / "fig_s7_anchor_3d_showdown.png", quality=95)

    # Slide 10 Stage-2 Live Curves (Step 1 -> 4,000 / 5,000 on v3_pure_ego_100h)
    src_s2 = Path("/Users/zhuqianyu/selfguage/paper/diagnostics/soma4d_stage2_curves.png")
    im_s2 = Image.open(src_s2).convert("RGB")
    ws2, hs2 = im_s2.size
    # Trim top whitespace above title slightly for crisp full-slide fit
    im_s2.crop((0, int(hs2 * 0.015), ws2, hs2)).save(OUT_DIR / "fig_s10_stage2_curves.png", quality=95)

    # Slide 11a Zero-Shot Wild BuildAI 600f Factory Demo (Step-3500 EMA, Cam label cleanly inside frame)
    src_b = Path("/Users/zhuqianyu/selfguage/paper/demos/demo_preview_buildai_t120.png")
    im_b = Image.open(src_b).convert("RGB")
    wb, hb = im_b.size
    im_b.crop((0, int(hb * 0.115), wb, hb)).save(OUT_DIR / "fig_s11_buildai_wild.png", quality=95)

    # Slide 11b Multi-Person Static Confidence Rejection (top 3 crowded coworker/conveyor rows)
    src_mp = Path("/Users/zhuqianyu/selfguage/paper/demos/multiperson_s3500/mp_2_static_conf_rejection.png")
    im_mp = Image.open(src_mp).convert("RGB")
    wm, hm = im_mp.size
    # Keep header + rows 1-3 (pink_conveyor_4hands, pink_conveyor_late, assemble_coworker) cleanly
    im_mp.crop((0, int(hm * 0.02), wm, int(hm * 0.515))).save(OUT_DIR / "fig_s11_multiperson_reject.png", quality=95)


def make_fig_s2_paradigm():
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    rows = [
        (
            5.0, "范式 A：级联 SLAM + 外部手部检测", C_PALE_GRAY, C_GRAY, C_MUTED,
            [("RGB + 标定 K", C_PALE_GRAY), ("DROID-SLAM\n相机位姿", "#FFFFFF"),
             ("外部检测器\n+ 裁剪手部", "#FFFFFF"), ("后处理融合\n2–5 FPS", C_PALE_CORAL)],
            "依赖已知内参 · 模块误差级联 · 速度慢"
        ),
        (
            2.75, "范式 B：解耦域在线模型（如 InfiniHand / EgoHSI3R）", C_PALE_AMBER, C_AMBER, "#92400E",
            [("视频帧", C_PALE_GRAY), ("分支 1：MANO\n旋转参数回归", "#FFFFFF"),
             ("分支 2：投影\n场景 / 相机", "#FFFFFF"), ("松耦合拼接\n域失配", C_PALE_CORAL)],
            "解剖尺度与 3D 世界输出域分离 · 跨镜头漂移"
        ),
        (
            0.4, "Soma4D：共享 4D 点查询 + 闭式几何规范闭合", C_PALE_BLUE, C_NAVY, C_NAVY,
            [("未标定视频\n任意镜头", C_PALE_TEAL), ("统一 D4RT\n4D 点查询", C_PALE_BLUE),
             ("手部骨长定尺\n+ Zero-MLP IK", C_PALE_BLUE), ("静态锚点 Kabsch\n114.8 FPS", C_PALE_TEAL)],
            "同一 3D 点输出域闭式闭合镜头、尺度与长程漂移"
        ),
    ]

    for y0, header, bg, ec, hc, steps, foot in rows:
        band = FancyBboxPatch(
            (0.15, y0), 9.7, 1.98,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=bg, edgecolor=ec, linewidth=1.6 if "Soma4D" in header else 1.1, zorder=1
        )
        ax.add_patch(band)
        ax.text(0.42, y0 + 1.66, header, fontsize=10.5, fontweight="bold", color=hc, va="center")
        ax.text(9.6, y0 + 1.66, foot, fontsize=8.4, color=hc if "Soma4D" in header else C_MUTED,
                ha="right", va="center")

        xs = [0.42, 2.75, 5.08, 7.41]
        bw, bh = 2.02, 0.96
        for i, (label, fc) in enumerate(steps):
            draw_box(
                ax, xs[i], y0 + 0.30, bw, bh, label,
                fc=fc, ec=ec if "Soma4D" in header else "#CBD5E1",
                lw=1.3 if "Soma4D" in header else 1.0,
                title_color=C_INK, title_size=8.8, radius=0.10, bold=("Soma4D" in header and i > 0)
            )
            if i < len(steps) - 1:
                draw_arrow(
                    ax, (xs[i] + bw + 0.04, y0 + 0.78), (xs[i + 1] - 0.04, y0 + 0.78),
                    color=ec if "Soma4D" in header else C_GRAY, lw=1.6
                )

    plt.tight_layout(pad=0.2)
    plt.savefig(OUT_DIR / "fig_s2_paradigm_gap.png", facecolor="white")
    plt.close(fig)


def make_fig_s3_dual_loop():
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    draw_box(
        ax, 5.25, 1.55, 3.9, 2.15,
        "共享 4D 点查询坐标系\n(Open-D4RT 统一输出域)",
        "给定 (u, v, t_src, t_tgt, t_cam)\n直接查询任意点在任意相机下的 3D 位置",
        fc=C_PALE_BLUE, ec=C_NAVY, lw=2.2,
        title_color=C_NAVY, body_color=C_INK, title_size=11.2, body_size=8.7,
        radius=0.16, title_y_frac=0.69
    )

    draw_box(
        ax, 5.55, 4.25, 3.3, 0.72,
        "未标定第一视角视频流（针孔 / 鱼眼）",
        fc=C_PALE_GRAY, ec="#94A3B8", lw=1.2, title_color=C_INK, title_size=9.3, radius=0.10
    )
    draw_arrow(ax, (7.2, 4.22), (7.2, 3.74), color=C_NAVY, lw=1.8)

    # Left Loop A
    loop_a = FancyBboxPatch(
        (0.20, 0.52), 4.45, 4.20,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=C_PALE_CORAL, edgecolor=C_CORAL, linewidth=1.6, zorder=1
    )
    ax.add_patch(loop_a)
    ax.text(2.42, 4.40, "闭环 A：手为世界提供米制标尺", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=C_CORAL)
    draw_box(
        ax, 0.44, 2.95, 3.97, 1.05,
        "两遍语义手关节 4D 点查询",
        "Pass-1 定位掌心 → Pass-2 采 21 关节局部 3D",
        fc="#FFFFFF", ec=C_CORAL, lw=1.2, title_size=9.5, body_size=8.2, radius=0.10
    )
    draw_box(
        ax, 0.44, 1.65, 3.97, 1.05,
        "Zero-MLP 闭式 Swing-IK + 骨长锁尺",
        "解析恢复 MANO 姿态；骨长比定全场景米制尺度 s",
        fc="#FFFFFF", ec=C_CORAL, lw=1.2, title_size=9.3, body_size=8.2, radius=0.10
    )
    draw_box(
        ax, 0.44, 0.76, 3.97, 0.66,
        "收益：世界手误差 -33% · 深度 AbsRel 6.6%",
        fc=C_CORAL, ec=C_CORAL, lw=1.0, title_color="#FFFFFF", title_size=8.4, radius=0.08
    )
    draw_arrow(ax, (2.42, 2.93), (2.42, 2.72), color=C_CORAL, lw=1.5)
    draw_arrow(ax, (5.22, 2.95), (4.45, 3.45), color=C_CORAL, lw=1.8)
    draw_arrow(ax, (4.45, 2.15), (5.22, 2.25), color=C_CORAL, lw=1.8)

    # Right Loop B
    loop_b = FancyBboxPatch(
        (9.75, 0.52), 4.45, 4.20,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=C_PALE_TEAL, edgecolor=C_TEAL, linewidth=1.6, zorder=1
    )
    ax.add_patch(loop_b)
    ax.text(11.98, 4.40, "闭环 B：静态背景为手维持世界坐标", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=C_TEAL)
    draw_box(
        ax, 9.99, 2.95, 3.97, 1.05,
        "跨相机静态场景点查询（8×8 网格）",
        "固定当前像素，切换 t_cam 直查历史锚帧 3D 坐标",
        fc="#FFFFFF", ec=C_TEAL, lw=1.2, title_size=9.5, body_size=8.2, radius=0.10
    )
    draw_box(
        ax, 9.99, 1.65, 3.97, 1.05,
        "加权 Horn-Kabsch SE(3) + k-Center 驱逐",
        "以历史静态锚点配准当前相机位姿，抑制漂移",
        fc="#FFFFFF", ec=C_TEAL, lw=1.2, title_size=9.3, body_size=8.2, radius=0.10
    )
    draw_box(
        ax, 9.99, 0.76, 3.97, 0.66,
        "收益：相机 ATE 降 4.04× · 数分钟降 10–21×",
        fc=C_TEAL, ec=C_TEAL, lw=1.0, title_color="#FFFFFF", title_size=8.4, radius=0.08
    )
    draw_arrow(ax, (11.98, 2.93), (11.98, 2.72), color=C_TEAL, lw=1.5)
    draw_arrow(ax, (9.18, 2.95), (9.95, 3.45), color=C_TEAL, lw=1.8)
    draw_arrow(ax, (9.95, 2.15), (9.18, 2.25), color=C_TEAL, lw=1.8)

    # Bottom shared output badge
    draw_box(
        ax, 4.95, 0.24, 4.5, 0.94,
        "米制世界输出（手 + 相机 + 稠密点云 + 内参）",
        "额外仅 +760K (+0.065%) 参数 · 恒定 600 MB KV 缓存",
        fc="#FFFFFF", ec=C_NAVY, lw=1.6, title_color=C_NAVY, body_color=C_MUTED,
        title_size=9.1, body_size=8.1, radius=0.10, title_y_frac=0.66
    )
    draw_arrow(ax, (7.2, 1.52), (7.2, 1.21), color=C_NAVY, lw=1.8)

    plt.tight_layout(pad=0.15)
    plt.savefig(OUT_DIR / "fig_s3_dual_loop.png", facecolor="white")
    plt.close(fig)


def make_fig_s4_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 4.35))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    s1 = FancyBboxPatch((0.15, 0.45), 3.35, 4.45, boxstyle="round,pad=0.02,rounding_size=0.15",
                        facecolor=C_PALE_GRAY, edgecolor="#94A3B8", linewidth=1.3, zorder=1)
    ax.add_patch(s1)
    ax.text(1.82, 4.60, "① 纯 256×256 块因果编码", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=C_INK)
    draw_box(ax, 0.38, 3.25, 2.88, 1.00,
             "双帧块 ViT-g 编码器", "每 2 帧入栈，去除 384×384 分支\n原生支持实时在线流式输入",
             fc="#FFFFFF", ec=C_NAVY, lw=1.2, title_size=9.2, body_size=7.9, radius=0.08)
    draw_box(ax, 0.38, 1.95, 1.38, 0.98,
             "6 静态锚点槽", "SE(3) k-Center\n空间覆盖驱逐",
             fc=C_PALE_TEAL, ec=C_TEAL, lw=1.3, title_color=C_TEAL, title_size=8.6, body_size=7.6, radius=0.08)
    draw_box(ax, 1.88, 1.95, 1.38, 0.98,
             "10 滑窗槽", "恒定 600 MB\nKV-cache",
             fc=C_PALE_BLUE, ec=C_NAVY, lw=1.3, title_color=C_NAVY, title_size=8.6, body_size=7.6, radius=0.08)
    draw_box(ax, 0.38, 0.72, 2.88, 0.92,
             "训练 / 流式严格等价 + 滚动增强", "未来泄漏 0.0 · KV 差 2.38e-6\n模拟 KV 滚动 (p=0.5) + 时序平滑",
             fc="#FFFFFF", ec=C_TEAL, lw=1.2, title_color=C_TEAL, title_size=8.5, body_size=7.6, radius=0.08)
    draw_arrow(ax, (1.82, 3.23), (1.82, 2.96), color=C_NAVY, lw=1.4)
    draw_arrow(ax, (1.82, 1.93), (1.82, 1.67), color=C_TEAL, lw=1.4)

    s2 = FancyBboxPatch((3.85, 0.45), 3.30, 4.45, boxstyle="round,pad=0.02,rounding_size=0.15",
                        facecolor=C_PALE_BLUE, edgecolor=C_NAVY, linewidth=1.5, zorder=1)
    ax.add_patch(s2)
    ax.text(5.50, 4.60, "② 全 32 帧块因果解码器", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=C_NAVY)
    draw_box(ax, 4.08, 3.25, 2.84, 1.00,
             "掩码交叉注意力解码", "每双帧块仅见已到达历史记忆\n消除首 28 帧因果失配",
             fc="#FFFFFF", ec=C_NAVY, lw=1.3, title_size=9.1, body_size=7.9, radius=0.08)
    draw_box(ax, 4.08, 2.00, 2.84, 0.98,
             "单批并行 3 类 4D 点查询", "• 8×8 背景/跨锚点网格\n• Pass-1/2 语义 21 关节 + 时序 UV",
             fc="#FFFFFF", ec=C_NAVY, lw=1.2, title_size=8.9, body_size=7.8, radius=0.08)
    draw_box(ax, 4.08, 0.72, 2.84, 0.98,
             "轻量新增头（+760K 参数）", "joint_embed 54K · ucpe 678K\nexist+beta 28K · 旋转 MLP = 0",
             fc=C_PALE_CORAL, ec=C_CORAL, lw=1.3, title_color=C_CORAL, title_size=8.8, body_size=7.8, radius=0.08)
    draw_arrow(ax, (3.52, 2.65), (3.83, 2.65), color=C_NAVY, lw=2.0)
    draw_arrow(ax, (5.50, 3.23), (5.50, 3.00), color=C_NAVY, lw=1.4)
    draw_arrow(ax, (5.50, 1.98), (5.50, 1.73), color=C_CORAL, lw=1.4)

    s3 = FancyBboxPatch((7.50, 0.45), 4.60, 4.45, boxstyle="round,pad=0.02,rounding_size=0.15",
                        facecolor="#FFFFFF", edgecolor=C_TEAL, linewidth=1.6, zorder=1)
    ax.add_patch(s3)
    ax.text(9.80, 4.60, "③ 五大闭式几何规范求解器（无黑盒 MLP）", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=C_TEAL)

    solvers = [
        (3.55, "S1. UCPE 万能径向相机 + 慢变量 MAP", "4×4 闭式解 (f, cx, cy, α)，统一针孔与等距鱼眼", C_PALE_TEAL, C_TEAL),
        (2.75, "S2. Zero-MLP 闭式 Swing-IK", "从 3D 关节解析求 SO(3) 姿态，无 SVD 梯度发散", C_PALE_CORAL, C_CORAL),
        (1.95, "S3. 动态骨长米制锁尺", "MANO 骨长对数比在线标定全场景米制尺度 s", C_PALE_AMBER, C_AMBER),
        (1.15, "S4. 腕部射线对齐（2D/3D 统一）", "沿反投影射线闭式贴合手腕深度与图像重投影", C_PALE_BLUE, C_NAVY),
        (0.55, "S5. 静态锚点 Horn-Kabsch SE(3)", "移位矩阵平方解析四元数，CUDA Graph 零同步", C_PALE_TEAL, C_TEAL),
    ]
    for y_s, t_s, b_s, fc_s, ec_s in solvers:
        h_s = 0.68 if y_s > 0.7 else 0.52
        box = FancyBboxPatch((7.72, y_s), 4.16, h_s, boxstyle="round,pad=0.015,rounding_size=0.07",
                             facecolor=fc_s, edgecolor=ec_s, linewidth=1.1, zorder=3)
        ax.add_patch(box)
        ax.text(7.88, y_s + h_s * 0.67, t_s, fontsize=8.6 if h_s > 0.6 else 8.4, fontweight="bold", color=C_INK, va="center", zorder=4)
        ax.text(7.88, y_s + h_s * 0.26, b_s, fontsize=7.5 if h_s > 0.6 else 7.3, color=C_MUTED, va="center", zorder=4)

    draw_arrow(ax, (7.17, 2.65), (7.48, 2.65), color=C_TEAL, lw=2.0)

    s4 = FancyBboxPatch((12.42, 0.45), 2.42, 4.45, boxstyle="round,pad=0.02,rounding_size=0.15",
                        facecolor=C_PALE_BLUE, edgecolor=C_NAVY, linewidth=1.5, zorder=1)
    ax.add_patch(s4)
    ax.text(13.63, 4.60, "④ 实时世界输出", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=C_NAVY)
    outs = [
        (3.45, "世界系 3D 手部", "MANO 网格 + 关节"),
        (2.48, "世界系相机位姿", "6-DoF SE(3) 轨迹"),
        (1.51, "米制场景点云", "任意分辨率查询"),
        (0.62, "114.8 FPS 流式", "A100 0.000mm 等价"),
    ]
    for i, (yo, to, bo) in enumerate(outs):
        fc = C_NAVY if i == 3 else "#FFFFFF"
        tc = "#FFFFFF" if i == 3 else C_INK
        bc = "#DBEAFE" if i == 3 else C_MUTED
        draw_box(ax, 12.60, yo, 2.06, 0.78, to, bo, fc=fc, ec=C_NAVY, lw=1.2,
                 title_color=tc, body_color=bc, title_size=8.8, body_size=7.6, radius=0.08, title_y_frac=0.66)
    draw_arrow(ax, (12.12, 2.65), (12.40, 2.65), color=C_NAVY, lw=2.0)

    plt.tight_layout(pad=0.12)
    plt.savefig(OUT_DIR / "fig_s4_architecture.png", facecolor="white")
    plt.close(fig)


def make_fig_s5_ablation_ik():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.85), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # Panel a: Architecture ablation (step 1k)
    ds_a = ["HOT3D\n世界手 (mm)", "ARCTIC\n世界手 (mm)", "ACE 零样本\n相机 ATE (mm)"]
    a1_vals = [174.5, 165.4, 195.9]
    a2_vals = [88.2, 80.6, 202.8]
    a0_vals = [64.0, 49.8, 97.5]

    x = np.arange(len(ds_a))
    w = 0.26
    b1 = ax1.bar(x - w, a1_vals, w, label="A1 直接 MANO 回归", color=C_GRAY, edgecolor="white", zorder=3)
    b2 = ax1.bar(x, a2_vals, w, label="A2 去除 Pass-2 局部特征", color=C_AMBER, edgecolor="white", zorder=3)
    b3 = ax1.bar(x + w, a0_vals, w, label="A0 语义 4D 点查询 (Soma4D)", color=C_NAVY, edgecolor="white", zorder=3)

    for bars, col in [(b1, C_MUTED), (b2, "#92400E"), (b3, C_NAVY)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 3.5, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold" if col == C_NAVY else "normal", color=col)

    # Clean non-overlapping ratio badges well above the blue bar labels
    ax1.annotate("降 2.7×", xy=(0 + w, 82), xytext=(0 + w, 134),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2),
                 fontsize=8.2, fontweight="bold", color=C_CORAL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc=C_PALE_CORAL, ec=C_CORAL, lw=0.8))
    ax1.annotate("降 3.3×", xy=(1 + w, 68), xytext=(1 + w, 122),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2),
                 fontsize=8.2, fontweight="bold", color=C_CORAL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc=C_PALE_CORAL, ec=C_CORAL, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_a, fontsize=8.8)
    ax1.set_ylabel("误差 (mm ↓)", fontsize=9.5, fontweight="bold", color=C_INK)
    ax1.set_ylim(0, 248)
    ax1.set_title("a. 点查询架构消融（1k 步对照）", fontsize=10.3, fontweight="bold", color=C_INK, pad=10, loc="left")
    ax1.legend(frameon=False, fontsize=8.0, loc="upper left")
    style_ax(ax1)

    # Panel b: 1,200-step 8xA100 Fine-Tune A/B — mano_mlp vs Zero-MLP Swing-IK
    ds_b = ["HOT3D\n域内", "ARCTIC\n域内", "HOT3D\n鱼眼", "ARCTIC\n鱼眼", "ACE\n零样本"]
    mlp_w = [45.48, 49.72, 50.72, 58.65, 250.25]
    ik_w = [45.14, 45.55, 46.73, 55.14, 178.71]

    xb = np.arange(len(ds_b))
    wb = 0.38
    bm = ax2.bar(xb - wb / 2 - 0.015, mlp_w, wb, label="mano_mlp 旋转回归 (1.42M)", color=C_AMBER, edgecolor="white", zorder=3)
    bi = ax2.bar(xb + wb / 2 + 0.015, ik_w, wb, label="Zero-MLP 闭式 Swing-IK (0 参数)", color=C_CORAL, edgecolor="white", zorder=3)

    for bars, col, dy in [(bm, "#92400E", 4.0), (bi, C_CORAL, 4.0)]:
        for i, bar in enumerate(bars):
            h = bar.get_height()
            # Stagger slightly only if tight pairs
            y_off = dy + (8.0 if (bars is bm and i < 4) else 0.0)
            ax2.text(bar.get_x() + bar.get_width() / 2, h + y_off, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold" if col == C_CORAL else "normal", color=col)

    ax2.annotate(
        "-71.5 mm\n(-28.6%)",
        xy=(4 + wb / 2 + 0.015, 198), xytext=(3.05, 224),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.5),
        fontsize=9.0, fontweight="bold", color=C_CORAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.26", fc=C_PALE_CORAL, ec=C_CORAL, lw=1.0)
    )
    ax2.text(1.55, 134, "鱼眼盲测均降 3.5–4.0 mm\n6/6 基准 RR-MPJPE 全胜",
             fontsize=8.2, color=C_NAVY, ha="center",
             bbox=dict(boxstyle="round,pad=0.32", fc=C_PALE_BLUE, ec="#93C5FD", lw=0.9))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(ds_b, fontsize=8.8)
    ax2.set_ylabel("世界系手部误差 World-MPJPE (mm ↓)", fontsize=9.3, fontweight="bold", color=C_INK)
    ax2.set_ylim(0, 295)
    ax2.set_title("b. 去除 mano_mlp：1,200 步 8×A100 对照微调", fontsize=10.3, fontweight="bold", color=C_INK, pad=10, loc="left")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper left")
    style_ax(ax2)

    plt.tight_layout(pad=0.9)
    plt.savefig(OUT_DIR / "fig_s5_ablation_ik.png", facecolor="white")
    plt.close(fig)


def make_fig_s6_ablation_gauge():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.25), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel a: Scene Depth AbsRel (%) with clean 3-line x-tick labels & zero overlap
    labels_a = [
        "冻结\nOpen-D4RT\n(H2O)",
        "无标尺\ns=1\n(H2O)",
        "常数标尺\ns=0.66\n(H2O)",
        "Soma4D\n自标尺\n(H2O)",
        "冻结\nOpen-D4RT\n(TACO)",
        "Soma4D\n自标尺\n(TACO)",
    ]
    vals_a = [436.2, 74.4, 14.94, 6.62, 337.1, 3.39]
    cols_a = [C_GRAY, "#94A3B8", C_AMBER, C_NAVY, C_GRAY, C_TEAL]
    xa = np.arange(len(labels_a))
    bars = ax1.bar(xa, vals_a, width=0.56, color=cols_a, edgecolor="white", zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(1.5, 1300)

    for bar, val, col in zip(bars, vals_a, cols_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.16,
                 f"{val:.1f}%" if val >= 10 else f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=8.3,
                 fontweight="bold" if col in (C_NAVY, C_TEAL) else "normal",
                 color=col if col in (C_NAVY, C_TEAL) else C_INK)

    ax1.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.3)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.0)
    ax1.set_ylabel("米制场景深度误差 AbsRel (% ↓, 对数)", fontsize=9.0, fontweight="bold", color=C_INK)
    ax1.set_title("a. 动态手部骨长自标尺：从无尺度前馈到 3.4%–6.6% 米制深度",
                  fontsize=10.0, fontweight="bold", color=C_INK, pad=10, loc="left")
    style_ax(ax1)

    # Place callout cleanly above the short middle bars (x=1..3), totally clear of 436.2% (x=0) & 337.1% (x=4)!
    ax1.text(
        2.10, 880,
        "115 序列世界手：常数 92.2 → 自标尺 61.5 mm (-33%)\n8 名受试者骨长相关：预测 β r=+0.50 | β=0 r=-0.64",
        fontsize=7.7, color=C_INK, ha="center", va="top", linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.32", fc=C_PALE_BLUE, ec=C_NAVY, lw=1.0)
    )

    # Panel b: Universal Camera UCPE + Slow-Gauge MAP
    methods_b = ["HaWoR\n(鱼眼盲测)", "InfiniHand\n(鱼眼盲测)", "Soma4D A3\n(仅针孔假设)", "Soma4D\n(UCPE 万能相机)"]
    vals_b = [205.5, 203.3, 96.5, 54.9]
    cols_b = [C_GRAY, "#94A3B8", C_AMBER, C_TEAL]
    xb = np.arange(len(methods_b))
    bars_b = ax2.bar(xb, vals_b, width=0.52, color=cols_b, edgecolor="white", zorder=3)
    for bar, val, col in zip(bars_b, vals_b, cols_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.1f} mm",
                 ha="center", va="bottom", fontsize=8.4,
                 fontweight="bold" if col == C_TEAL else "normal",
                 color=C_TEAL if col == C_TEAL else C_INK)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(methods_b, fontsize=8.3)
    ax2.set_ylabel("HOT3D-Fish 世界手误差 (mm ↓)", fontsize=9.0, fontweight="bold", color=C_INK)
    ax2.set_ylim(0, 255)
    ax2.set_title("b. 万能相机 UCPE（未知鱼眼）与慢变量 MAP 递归",
                  fontsize=10.0, fontweight="bold", color=C_INK, pad=10, loc="left")
    style_ax(ax2)

    ax2.text(
        2.52, 232,
        "慢变量 MAP 递归（N=115 无偏）\n• 焦距误差：1.94% → 1.35% (-30.4%)\n• 焦距胜率 92/115 · 世界手 80/115\n• 近轴 α 坍塌：0.777 → 0.000",
        fontsize=7.6, color=C_INK, ha="center", va="top", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.30", fc=C_PALE_TEAL, ec=C_TEAL, lw=1.0)
    )

    plt.tight_layout(pad=0.9)
    plt.savefig(OUT_DIR / "fig_s6_ablation_gauge.png", facecolor="white")
    plt.close(fig)


def make_fig_s7_ablation_long():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 5.4), gridspec_kw={"height_ratios": [1.12, 1.0]})

    # Top panel: Multi-minute HOT3D time-bin drift curve
    bins = ["0–600 帧\n(0–20s)", "600–1200 帧\n(20–40s)", "1200–2400 帧\n(40–80s)", "2400+ 帧\n(80–155s)"]
    ate_off = [171.43, 420.30, 682.84, 982.24]
    ate_on = [60.25, 77.07, 88.59, 96.95]
    xb = np.arange(len(bins))

    ax1.plot(xb, ate_off, marker="o", linewidth=2.4, markersize=7, color=C_CORAL,
             linestyle="--", label="关闭静态锚点 (纯因果里程计)", zorder=4)
    ax1.plot(xb, ate_on, marker="s", linewidth=2.6, markersize=7, color=C_NAVY,
             label="开启静态锚点 (6 锚点 + 10 滑窗)", zorder=5)
    ax1.fill_between(xb, ate_on, ate_off, color=C_PALE_CORAL, alpha=0.50, zorder=2)

    for i, (off, on) in enumerate(zip(ate_off, ate_on)):
        ax1.text(i, off + 44, f"{off:.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_CORAL)
        ax1.text(i, on + 36, f"{on:.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)

    ax1.annotate("2400+ 帧降低 10.1×\n(OakInk 降 20.8×)",
                 xy=(2.92, 540), xytext=(1.55, 895),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3),
                 fontsize=8.3, fontweight="bold", color=C_NAVY, ha="center",
                 bbox=dict(boxstyle="round,pad=0.28", fc=C_PALE_BLUE, ec=C_NAVY, lw=0.9))

    ax1.set_xticks(xb)
    ax1.set_xticklabels(bins, fontsize=8.5)
    ax1.set_ylabel("相机 ATE (mm ↓)", fontsize=9.2, fontweight="bold", color=C_INK)
    ax1.set_ylim(-20, 1180)
    ax1.set_title("a. HOT3D 数分钟超长序列漂移曲线（34 条未剪辑，均长 3,617 帧 / 15.6m）",
                  fontsize=9.6, fontweight="bold", color=C_INK, pad=8, loc="left")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")
    style_ax(ax1)

    # Bottom panel: Soma4D Final two long-horizon upgrades (legend cleanly above bars!)
    items = [
        "600f 后段世界手\n(全32f 块因果 vs 旧版)",
        "4.85min 末段 ATE\n(全32f 块因果 vs 旧版)",
        "长程驱逐后段手\n(k-Center vs FIFO)",
        "长程驱逐 ATE\n(k-Center vs FIFO)",
    ]
    base_v = [71.63, 46.08, 306.8, 258.8]
    new_v = [60.09, 36.09, 228.6, 220.0]
    pct_lbl = ["-16.1%", "-21.7%", "-25.5%", "-15.0%"]

    rel_base = [100.0] * 4
    rel_new = [n / b * 100.0 for n, b in zip(new_v, base_v)]

    y = np.arange(len(items))
    h = 0.34
    ax2.barh(y + h / 2, rel_base, h, color="#CBD5E1", label="改进前基准 (100%)", zorder=3)
    ax2.barh(y - h / 2, rel_new, h, color=C_TEAL, label="Soma4D Final 改进后", zorder=4)

    for i in range(4):
        ax2.text(101.8, y[i] + h / 2, f"{base_v[i]:.1f} mm", va="center", ha="left", fontsize=8.0, color=C_MUTED)
        ax2.text(rel_new[i] + 1.8, y[i] - h / 2, f"{new_v[i]:.1f} mm ({pct_lbl[i]})",
                 va="center", ha="left", fontsize=8.2, fontweight="bold", color=C_TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels(items, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 134)
    ax2.set_xlabel("相对误差占比 (% ↓，数值标注为实测 mm)", fontsize=8.8, color=C_INK)
    ax2.set_title("b. Soma4D Final 新增两项长程升级（N=115 块因果 & 5/5 驱逐序列 k-Center）",
                  fontsize=9.5, fontweight="bold", color=C_INK, pad=22, loc="left")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right", bbox_to_anchor=(1.0, 1.18), ncol=2)
    style_ax(ax2, grid_axis="x")

    plt.tight_layout(pad=0.8)
    plt.savefig(OUT_DIR / "fig_s7_ablation_long.png", facecolor="white")
    plt.close(fig)


def make_fig_s8_speed():
    """2-panel streaming engine figure for Slide 9: Progressive FPS + 9.03 ms/f stage breakdown."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.25), gridspec_kw={"height_ratios": [1.55, 0.85]})

    # Top panel: Progressive A100 streaming throughput (verbatim from paper Sec. 4.2)
    methods = [
        "HaWoR (SLAM 级联)",
        "InfiniHand (在线基线)",
        "V0 Eager (4-block roll)",
        "V1 CUDA Graph + Jacobi",
        "V2 1-block roll (30Hz 锚点)",
        "V3 智能 UV 复用 (75% skip)",
        "V3_graph Horn+CUDA Graph",
    ]
    fps = [2.24, 5.19, 35.1, 58.8, 76.5, 82.4, 114.8]
    colors = [C_GRAY, "#94A3B8", "#93C5FD", "#60A5FA", "#38BDF8", C_TEAL, C_NAVY]

    y = np.arange(len(methods))
    bars = ax1.barh(y, fps, height=0.60, color=colors, edgecolor="white", zorder=3)
    for bar, val, col in zip(bars, fps, colors):
        ax1.text(val + 2.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f} FPS",
                 va="center", ha="left", fontsize=8.6,
                 fontweight="bold" if col in (C_NAVY, C_TEAL) else "normal",
                 color=C_NAVY if col == C_NAVY else C_INK)

    ax1.axvline(30.0, color=C_CORAL, linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(32.0, 0.25, "30 FPS 实时线", fontsize=8.1, color=C_CORAL, fontweight="bold", va="center")

    ax1.set_yticks(y)
    ax1.set_yticklabels(methods, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 142)
    ax1.set_xlabel("NVIDIA A100 流式吞吐 (FPS ↑)", fontsize=9.0, fontweight="bold", color=C_INK)
    ax1.set_title("a. 零重训逐步加速轨迹（3.27× 提速，与 Eager 数值差 0.0000 mm）",
                  fontsize=9.8, fontweight="bold", color=C_INK, pad=8, loc="left")
    style_ax(ax1, grid_axis="x")

    ax1.text(
        82, 1.35,
        "V3_graph vs V0 Eager:\n• 延迟 28.5 → 8.71 ms/f\n• 显存 3.76 → 3.05 GB\n• ATE 31.5 → 29.7 mm",
        fontsize=7.9, color=C_INK, ha="left", va="center", linespacing=1.40,
        bbox=dict(boxstyle="round,pad=0.32", fc=C_PALE_BLUE, ec=C_NAVY, lw=1.0)
    )

    # Bottom panel: 9.03 ms/f per-stage profiled latency stacked bar (verbatim from paper line 138)
    stages = [
        ("编码器\n4.89 ms", 4.89, C_NAVY),
        ("解码/查询\n2.34 ms", 2.34, C_TEAL),
        ("Horn-Kabsch 0.62 ms", 0.62, C_CORAL),
        ("滚动 0.52 ms", 0.52, C_AMBER),
        ("MANO/腕 0.45 ms", 0.45, "#64748B"),
        ("其他 0.21", 0.21, "#CBD5E1"),
    ]
    callout_cfg = {
        2: (6.95, 0.44, "right", "bottom"),
        3: (7.95, -0.44, "right", "top"),
        4: (8.65, 0.44, "left", "bottom"),
        5: (8.95, -0.44, "left", "top"),
    }
    left_acc = 0.0
    for idx, (lbl, val, col) in enumerate(stages):
        ax2.barh([0], [val], left=[left_acc], height=0.48, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        mid = left_acc + val / 2.0
        if val >= 2.0:
            ax2.text(mid, 0, lbl, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#FFFFFF", zorder=4)
        else:
            tx, ty, ha, va = callout_cfg[idx]
            ax2.annotate(
                lbl,
                xy=(mid, 0.24 if ty > 0 else -0.24),
                xytext=(tx, ty),
                ha=ha, va=va, fontsize=7.8, fontweight="bold" if idx == 2 else "normal",
                color=col if idx != 5 else C_MUTED,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.9)
            )
        left_acc += val

    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(-0.82, 0.86)
    ax2.set_yticks([])
    ax2.set_xlabel("单帧剖析耗时分布（合计 9.03 ms/f，Kabsch 图融合降 6.66×：4.13 → 0.62 ms/f）",
                   fontsize=8.6, color=C_INK)
    ax2.set_title("b. V3_graph 逐阶段延迟拆解（移位矩阵平方 Horn + CUDA Graph 零同步）",
                  fontsize=9.6, fontweight="bold", color=C_INK, pad=6, loc="left")
    style_ax(ax2, grid_axis="x")
    ax2.spines["left"].set_visible(False)

    plt.tight_layout(pad=0.75)
    plt.savefig(OUT_DIR / "fig_s9_streaming_engine.png", facecolor="white")
    plt.close(fig)


def make_fig_s9_pool_and_mosaic():
    fig, ax = plt.subplots(figsize=(6.2, 4.45))
    groups = [
        "Pillar 1：3D 动捕\n(HOT3D/ARCTIC/H2O 等)",
        "Pillar 2a：Ego-Exo4D\n(17,974 片段 · 野外 2D)",
        "Pillar 2b：Ego4D\n(12,823 片段 · 野外 2D)",
        "Pillar 3：Stera-10M\n(双目第一视角深度)",
        "Pillar 4：4D 场景几何\n(PO/B1K/SN/VK2/ARKit*)",
    ]
    hours = [18.97, 61.85, 51.09, 81.93, 8.57]
    cols = [C_NAVY, C_CORAL, C_AMBER, C_TEAL, "#64748B"]
    y = np.arange(len(groups))
    bars = ax.barh(y, hours, height=0.58, color=cols, edgecolor="white", zorder=3)
    for bar, h_val, col in zip(bars, hours, cols):
        lbl = f"{h_val:.2f} h" if h_val > 9 else f"~{h_val:.1f} h*"
        ax.text(h_val + 1.8, bar.get_y() + bar.get_height() / 2, lbl,
                va="center", ha="left", fontsize=8.8, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(groups, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("有效训练时长（小时 @ 15fps 计）", fontsize=9.0, fontweight="bold", color=C_INK)
    style_ax(ax, grid_axis="x")

    # Place footnote cleanly to the right of ~8.6 h* so ZERO overlap!
    ax.text(
        33, 4.02,
        "*ARKitScenes 已落盘 299 个 .npz\n (~2.45h)，待补写 index.json 并入",
        fontsize=7.6, color=C_MUTED, ha="left", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.26", fc=C_PALE_GRAY, ec="#CBD5E1", lw=0.8)
    )
    fig.suptitle("纯第一视角手部池合计 131.91 h（四支柱总池 >220 h）",
                 x=0.04, y=0.97, ha="left", fontsize=10.3, fontweight="bold", color=C_INK)
    plt.tight_layout(rect=[0, 0, 1, 0.93], pad=0.45)
    plt.savefig(OUT_DIR / "fig_s9_pool_bars.png", facecolor="white")
    plt.close(fig)

    # 9b mosaic already verified clean — regenerate deterministically
    im_exo = Image.open("/Users/zhuqianyu/selfguage/audit_egoexo_wild2d.jpg").convert("RGB")
    im_e4d = Image.open("/Users/zhuqianyu/selfguage/audit_ego4d_wild2d.jpg").convert("RGB")
    w1, h1 = im_exo.size
    w2, h2 = im_e4d.size
    crop_exo = im_exo.crop((0, 0, w1, int(h1 * 0.50)))
    crop_e4d = im_e4d.crop((0, 0, w2, int(h2 * 0.50)))

    fig, (ax_t, ax_b) = plt.subplots(2, 1, figsize=(6.2, 4.35))
    ax_t.imshow(np.asarray(crop_exo))
    ax_t.axis("off")
    ax_t.set_title("Ego-Exo4D 野外纯 Ego 2D 抽检（61.85 h · cam_valid=1.0 · 无左右手互换）",
                   fontsize=8.9, fontweight="bold", color=C_CORAL, loc="left", pad=4)

    ax_b.imshow(np.asarray(crop_e4d))
    ax_b.axis("off")
    ax_b.set_title("Ego4D 野外纯 Ego 2D 抽检（51.09 h · 双教师共识 τ=3.5 px · 10/10 通过）",
                   fontsize=8.9, fontweight="bold", color=C_AMBER, loc="left", pad=4)

    plt.tight_layout(pad=0.35)
    plt.savefig(OUT_DIR / "fig_s9_wild2d_audit.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    prepare_qualitative_assets()
    make_fig_s2_paradigm()
    make_fig_s3_dual_loop()
    make_fig_s4_architecture()
    make_fig_s5_ablation_ik()
    make_fig_s6_ablation_gauge()
    make_fig_s7_ablation_long()
    make_fig_s8_speed()
    make_fig_s9_pool_and_mosaic()
    print("Regenerated all figures cleanly.")
