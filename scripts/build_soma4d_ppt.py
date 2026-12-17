#!/usr/bin/env python3
"""Build the synced 12-slide Nature-style Chinese group-meeting PPTX for Soma4D (Dec 17 progress)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path("/Users/zhuqianyu/selfguage")
FIG_DIR = ROOT / "output/assets/figures"
OUT_PPTX = ROOT / "output/final_presentation_cn.pptx"
OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)

SLIDE_W = 13.333
SLIDE_H = 7.500
LEFT_M = 0.60
RIGHT_M = 12.733
CONTENT_W = RIGHT_M - LEFT_M  # 12.133 in
TOTAL_PAGES = 12

# Restrained Nature palette
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_BG_SOFT = RGBColor(0xF8, 0xFA, 0xFC)
RGB_INK = RGBColor(0x1E, 0x29, 0x3B)
RGB_MUTED = RGBColor(0x64, 0x74, 0x8B)
RGB_RULE = RGBColor(0xCB, 0xD5, 0xE1)
RGB_NAVY = RGBColor(0x0F, 0x4C, 0x81)
RGB_TEAL = RGBColor(0x0D, 0x73, 0x77)
RGB_CORAL = RGBColor(0xC8, 0x4B, 0x31)
RGB_AMBER = RGBColor(0xB4, 0x53, 0x09)
RGB_PALE_BLUE = RGBColor(0xEB, 0xF3, 0xFA)
RGB_PALE_TEAL = RGBColor(0xE6, 0xF4, 0xF4)
RGB_PALE_CORAL = RGBColor(0xFC, 0xEE, 0xEB)
RGB_PALE_GRAY = RGBColor(0xF1, 0xF5, 0xF9)

FONT_CN = "PingFang SC"


def set_slide_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_rgb=None, line_rgb=None, line_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if fill_rgb is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_rgb
    else:
        shp.fill.background()
    if line_rgb is not None:
        shp.line.color.rgb = line_rgb
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    return shp


def add_card_text(slide, left, top, width, height, title: str | None,
                  paragraphs: list[tuple[str, str]],
                  fill_rgb=RGB_BG_SOFT, line_rgb=RGB_RULE, line_pt=1.0,
                  title_color=RGB_NAVY, title_size=12.2,
                  lead_color=RGB_INK, body_color=RGB_INK, body_size=10.8,
                  space_after=5, line_spacing=1.28, valign=MSO_ANCHOR.TOP,
                  bullet_prefix="• "):
    """Unified rounded card holding its own text (clean editing & zero alignment near-miss)."""
    shp = add_rect(slide, left, top, width, height, fill_rgb=fill_rgb, line_rgb=line_rgb,
                   line_pt=line_pt, rounded=True)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.15)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.10)
    tf.margin_bottom = Inches(0.08)

    first = True
    if title:
        p = tf.paragraphs[0]
        first = False
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(5)
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = title
        r.font.name = FONT_CN
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = title_color

    for lead, body in paragraphs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        if lead:
            r0 = p.add_run()
            r0.text = (bullet_prefix if bullet_prefix else "") + lead
            r0.font.name = FONT_CN
            r0.font.size = Pt(body_size)
            r0.font.bold = True
            r0.font.color.rgb = lead_color
        if body:
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_CN
            r1.font.size = Pt(body_size)
            r1.font.bold = False
            r1.font.color.rgb = body_color
    return shp


def add_textbox(slide, left, top, width, height, text="", font_size=14, bold=False,
                color=RGB_INK, align=PP_ALIGN.LEFT, line_spacing=1.25,
                margin_l=0.04, margin_r=0.04, margin_t=0.03, margin_b=0.03,
                valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_l)
    tf.margin_right = Inches(margin_r)
    tf.margin_top = Inches(margin_t)
    tf.margin_bottom = Inches(margin_b)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = text
        run.font.name = FONT_CN
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_rich_bullets(slide, left, top, width, height, items: list[tuple[str, str]],
                     font_size=13.5, lead_color=RGB_NAVY, body_color=RGB_INK,
                     space_after=10, line_spacing=1.28):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "• " + lead
        r0.font.name = FONT_CN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = lead_color
        if body:
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = False
            r1.font.color.rgb = body_color
    return tb


def add_picture_fit(slide, img_path: Path, box_l: float, box_t: float, box_w: float, box_h: float,
                    align_h="left", align_v="top"):
    with Image.open(img_path) as im:
        pw, ph = im.size
    aspect = pw / ph
    box_aspect = box_w / box_h
    if aspect > box_aspect:
        w = box_w
        h = box_w / aspect
    else:
        h = box_h
        w = box_h * aspect
    if align_h == "center":
        l = box_l + (box_w - w) / 2.0
    elif align_h == "right":
        l = box_l + (box_w - w)
    else:
        l = box_l
    if align_v == "center":
        t = box_t + (box_h - h) / 2.0
    elif align_v == "bottom":
        t = box_t + (box_h - h)
    else:
        t = box_t
    return slide.shapes.add_picture(str(img_path), Inches(l), Inches(t), width=Inches(w), height=Inches(h))


def add_header_and_footer(slide, kicker: str, title: str, source: str, page_no: int, accent=RGB_NAVY):
    set_slide_bg(slide, RGB_WHITE)
    add_textbox(slide, LEFT_M, 0.20, CONTENT_W, 0.22, kicker, font_size=10.5, bold=True, color=accent)
    add_textbox(slide, LEFT_M, 0.44, CONTENT_W, 0.56, title, font_size=23.5, bold=True, color=RGB_INK)
    add_rect(slide, LEFT_M, 1.06, CONTENT_W, 0.016, fill_rgb=RGB_RULE)
    add_rect(slide, LEFT_M, 6.86, CONTENT_W, 0.012, fill_rgb=RGB_RULE)
    add_textbox(slide, LEFT_M, 6.93, 10.6, 0.30, source, font_size=9.5, color=RGB_MUTED)
    add_textbox(slide, 11.533, 6.93, 1.20, 0.30, f"{page_no} / {TOTAL_PAGES}", font_size=9.5, bold=True,
                color=RGB_MUTED, align=PP_ALIGN.RIGHT)


def set_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text.strip()


def style_table_cell(cell, text, bg_rgb, fg_rgb=RGB_INK, pt=9.2, bold=False, italic=False, align=PP_ALIGN.CENTER):
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg_rgb
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.04)
    cell.margin_right = Inches(0.04)
    cell.margin_top = Inches(0.015)
    cell.margin_bottom = Inches(0.015)
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.04
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(pt)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = fg_rgb


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER — Asymmetric Typographic Hero + Step-3500 Real 3D Render
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, RGB_WHITE)

    add_rect(s1, LEFT_M, 0.65, 1.15, 0.08, fill_rgb=RGB_NAVY)
    add_textbox(s1, LEFT_M, 0.95, 6.15, 0.34, "组会 / 导师阶段进展汇报 · 2026.12",
                font_size=12.5, bold=True, color=RGB_TEAL)

    add_textbox(s1, LEFT_M, 1.42, 6.15, 1.38,
                "Soma4D：自标尺 4D 第一视角\n手部与世界联合重建",
                font_size=30, bold=True, color=RGB_INK, line_spacing=1.22)

    add_textbox(s1, LEFT_M, 2.94, 6.15, 0.56,
                "Soma4D: Self-Gauging 4D Egocentric Hand and World Reconstruction",
                font_size=12.8, color=RGB_MUTED, line_spacing=1.25)

    add_textbox(s1, LEFT_M, 3.70, 6.15, 1.05,
                "用共享 4D 点查询与五大闭式几何求解器，从未标定单目视频\n实时恢复米制手部、相机轨迹与稠密场景；Stage-2 已在 131.9h\n纯第一视角池推进至 Step 4,000 / 5,000。",
                font_size=13.8, color=RGB_INK, line_spacing=1.40)

    metrics_s1 = [
        ("23.3 mm", "Stage-2 600f 盲测 ATE", RGB_NAVY),
        ("0 旋转 MLP", "+0.065% 极轻新增参数", RGB_CORAL),
        ("114.8 FPS", "A100 恒定 600 MB 流式", RGB_TEAL),
    ]
    for idx, (num, desc, col) in enumerate(metrics_s1):
        xl = LEFT_M + idx * 2.08
        add_rect(s1, xl, 5.20, 1.90, 0.04, fill_rgb=col)
        add_textbox(s1, xl, 5.34, 1.90, 0.46, num, font_size=21, bold=True, color=col)
        add_textbox(s1, xl, 5.84, 1.90, 0.46, desc, font_size=10.4, color=RGB_MUTED)

    # Right hero: Step-3500 EMA sculptural 3D hands + metric point cloud + frustum (aligned top=1.42!)
    add_picture_fit(s1, FIG_DIR / "fig_s1_hero_s3500.png", 6.94, 1.42, 5.79, 4.10, align_h="left", align_v="top")
    add_textbox(s1, 6.94, 4.70, 5.79, 0.88,
                "最新 Stage-2 Step-3,500 EMA 实测（H2O 留出集，纯 256×256 全盲测无内参）：\n同步输出 778 顶点双手机理网格、自标尺米制彩色点云与 600 帧锚定相机轨迹\n（ATE 9.2 mm · 世界手 20.3 mm · 91.5 FPS）。",
                font_size=10.3, color=RGB_MUTED, line_spacing=1.34)

    add_rect(s1, LEFT_M, 6.76, CONTENT_W, 0.012, fill_rgb=RGB_RULE)
    add_textbox(s1, LEFT_M, 6.88, CONTENT_W, 0.30,
                "汇报重点：核心几何机制 · 三组核心消融 · 论文主表 Table 1 · Stage-2 Step 4,000 曲线与野外多人实拍验证",
                font_size=10.4, color=RGB_MUTED)

    set_notes(s1, """
各位老师、同学好，今天向大家同步 Soma4D 的最新阶段进展。
相比上一轮汇报，我们完成了三项关键推进：第一，Soma4D Final（零 MLP Swing-IK + 全 32 帧严格块因果 + 模拟 KV 滚动增强与时序平滑）已在 131.9 小时纯第一视角数据池上启动 Stage-2 主训并跑至 Step 4,000/5,000，600 帧三数据集盲测 ATE 从 32.6 降到 23.3 mm，零样本 ACE 手部 PA 降至 13.3 mm；第二，完成了论文 Figure 2 主图与 Step-3,500 高质量三维演示渲染；第三，在 6 段未见多人拥挤工厂视频上完成了动态旁观者剔除与防漂移实测。
右侧就是 Step-3,500 EMA 在 H2O 留出集上的纯 256×256 盲测输出，ATE 仅 9.2 mm、世界手 20.3 mm、流式速度 91.5 FPS。
""")

    # =========================================================================
    # SLIDE 2: PROBLEM SETUP — Left 3 Concise Theses + Right Paradigm Schematic
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s2, "01 · 研究动机与问题定义",
        "第一视角 4D 重建在未知镜头、米制尺度与长程漂移上存在输出域割裂",
        "依据：第一视角数字资产构建与具身遥操作需求；对比范式见 HaWoR (CVPR'25)、InfiniHand、EgoHSI3R、Open-D4RT",
        2, accent=RGB_NAVY
    )

    add_textbox(s2, LEFT_M, 1.32, 4.35, 0.42,
                "批量把第一视角视频变为可用 4D 资产，需要解决三大瓶颈：",
                font_size=13.5, bold=True, color=RGB_NAVY)

    add_rich_bullets(
        s2, LEFT_M, 1.88, 4.35, 4.55,
        [
            ("级联 SLAM 慢且依赖标定：", "如 HaWoR 需已知内参与外部手部检测，模块误差级联，速度仅 2–5 FPS。"),
            ("MANO 回归与场景域分离：", "现有在线模型分头回归旋转参数与投影深度，解剖尺度与 3D 世界松耦合，导致手景错位与跨域退化。"),
            ("前馈 4D 模型缺少三道规范闭合：", "Open-D4RT 虽具统一 4D 点查询能力，但原生无米制尺度、假设针孔镜头，且 32 帧滑窗外迅速漂移。"),
        ],
        font_size=13.2, lead_color=RGB_INK, body_color=RGB_MUTED, space_after=16, line_spacing=1.32
    )

    add_picture_fit(s2, FIG_DIR / "fig_s2_paradigm_gap.png", 5.20, 1.32, 7.53, 5.25, align_h="left", align_v="top")

    set_notes(s2, """
批量将第一视角视频重建为可用的 4D 空间数字资产，核心需要长序列多模态几何对齐能力。
回顾现有两条路线：范式 A 以 HaWoR 为代表，串联 DROID-SLAM、外部手部检测和后处理融合，既依赖标定内参，又容易在模块之间累积误差，运行只有 2 到 5 FPS。
范式 B 以 InfiniHand、EgoHSI3R 为代表，虽然实现了在线输出，但把参数化 MANO 旋转回归和投影式场景几何放在两个分离的输出域里，导致解剖尺度和 3D 世界坐标只做松耦合拼接，换镜头、换场景或跑长序列就容易错位与漂移。
Soma4D 的出发点很直接：把未知镜头、米制尺度和长程坐标系全部收拢到 Open-D4RT 的单一 4D 点查询输出域里，用闭式几何求解直接闭合。
""")

    # =========================================================================
    # SLIDE 3: CORE INSIGHT — Publication Figure 2 Real Embodied Gauge Closure
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s3, "02 · 核心几何直觉（论文 Figure 2 主图）",
        "手为场景提供米制标尺，反复观测到的静态背景为手维持世界坐标",
        "来源：paper/figures/fig2_soma4d_paradigm_real.png（集成真实 ARCTIC 600f 3.56m 轨迹与米制重建，ATE 25.5 mm）",
        3, accent=RGB_CORAL
    )

    add_card_text(
        s3, LEFT_M, 1.22, CONTENT_W, 0.62, title=None,
        paragraphs=[("统一输出域原则：", "零手部检测器、零裁剪、零 MANO 旋转 MLP、零外部 SLAM——同一块因果 4D 点查询头同步输出 42 个手关节与 8×8 跨相机静态网格。")],
        fill_rgb=RGB_PALE_BLUE, line_rgb=RGB_NAVY, line_pt=1.0,
        lead_color=RGB_NAVY, body_color=RGB_INK, body_size=12.8,
        space_after=0, line_spacing=1.18, valign=MSO_ANCHOR.MIDDLE, bullet_prefix=""
    )

    # Full-width publication Figure 2 (cleanly fitted inside 12.133 x 4.78)
    add_picture_fit(s3, FIG_DIR / "fig_s3_fig2_real.png", LEFT_M, 1.98, CONTENT_W, 4.78, align_h="left", align_v="top")

    set_notes(s3, """
这是刚刚定稿的论文 Figure 2 主图，直接用真实 ARCTIC 600 帧重建呈现整个核心直觉：手为场景提供米制标尺，反复观测到的静态背景为运动中的手维持世界坐标。
左半部分是单一块因果 4D 点查询场：每 2 帧进入恒定 600 MB 的 [6 锚点 | 10 滑窗] 记忆槽，解码器单批并行查询 42 个内部手关节与 8×8 静态背景网格，后者通过切换参考相机 t_cam 直接预测当前点在历史锚帧坐标系下的 3D 坐标。
右半部分展示了零学习参数的闭式具身规范闭合：手关节解析求解姿态、未知镜头和骨长米制尺度 s，跨相机静态点通过 Kabsch 锁定世界系位姿并回写持久锚点，形成闭环。
""")

    # =========================================================================
    # SLIDE 4: SOMA4D FINAL ARCHITECTURE — Full-Width Process Diagram + Spec Strip
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s4, "03 · Soma4D Final 端到端架构",
        "全 32 帧严格块因果 + 模拟 KV 滚动增强 + 五大闭式求解器（+0.065% 参数）",
        "来源：src/hand_d4rt/（12 月 17 日最新合并版，新增 rollover_aug=0.50 与 L_temp 时序速度/加速度平滑）",
        4, accent=RGB_NAVY
    )

    add_picture_fit(s4, FIG_DIR / "fig_s4_architecture.png", LEFT_M, 1.24, CONTENT_W, 4.35, align_h="left", align_v="top")

    specs_s4 = [
        ("参数增量极轻", "总新增 760,331 (+0.0654%)\n旋转回归 MLP 归零（0 参数）", RGB_NAVY),
        ("全块因果 + 滚动增强", "未来泄漏 0.0 · KV 差 2.38e-6\n新增模拟滚动 (p=0.5) 消边界抖动", RGB_TEAL),
        ("纯 256×256 极简", "去除 384×384 冗余分支\n恒定 600.1 MB KV-cache", RGB_CORAL),
        ("零同步实时引擎", "移位矩阵平方 Horn-Kabsch\nCUDA Graph 达 114.8 FPS", RGB_AMBER),
    ]
    col_w = 2.84
    col_gap = 0.258
    for i, (head, body, col) in enumerate(specs_s4):
        xl = LEFT_M + i * (col_w + col_gap)
        add_rect(s4, xl, 5.78, col_w, 0.035, fill_rgb=col)
        add_textbox(s4, xl, 5.88, col_w, 0.30, head, font_size=12.5, bold=True, color=col)
        add_textbox(s4, xl, 6.20, col_w, 0.54, body, font_size=11.0, color=RGB_MUTED, line_spacing=1.28)

    set_notes(s4, """
这张图总结了 Soma4D Final 的完整端到端流程以及昨晚刚加进 Stage-2 的一项关键稳定性升级。
前面四步保持极简：纯 256×256 双帧块编码、[6 锚点 | 10 滑窗] 恒定 600 MB KV 缓存、全 32 帧严格块因果解码（未来帧扰动泄漏 0.0），以及零旋转 MLP 的五大闭式求解器，总新增参数仅 76 万（0.065%）。
最新加入的改进在左下角：训练时以 50% 概率施加模拟 KV 滚动掩码（rollover_cut_slot）并配合时序速度/加速度平滑损失 L_temp，让训练态的记忆截断分布与推理时环形缓存滚动完全一致，直接把流式滚动边界的帧间抖动压到数毫米级别。
""")

    # =========================================================================
    # SLIDE 5: CORE ABLATION 1 — Point Queries & Zero-MLP Swing-IK
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s5, "04 · 核心消融 ①：表征与求解器",
        "语义 4D 点查询 + 零 MLP 闭式 Swing-IK 消除过拟合，零样本 OOD 降 28.6%",
        "来源：ablations_2k_v2 (1k 步, A0–A2)、ab_hard_ik_ft_results.json (1.2k 对照) 与 Stage-2 Step-4,000 实测",
        5, accent=RGB_CORAL
    )

    add_picture_fit(s5, FIG_DIR / "fig_s5_ablation_ik.png", LEFT_M, 1.26, 8.25, 5.30, align_h="left", align_v="top")

    rx = 9.08
    rw = RIGHT_M - rx
    add_textbox(s5, rx, 1.26, rw, 0.36, "为什么点查询与零 MLP 更强？", font_size=14.5, bold=True, color=RGB_CORAL)

    add_rich_bullets(
        s5, rx, 1.74, rw, 3.55,
        [
            ("统一 3D 输出域：", "A0 相比 A1 直接回归降误差 2.7–4.5×，Pass-2 局部像素特征将 H2O 误差从 101.9 压至 68.4 mm。"),
            ("删去 1.42M 旋转 MLP：", "用无 SVD 可微 Swing-IK 直接硬解 3D 关节，6/6 基准 RR-MPJPE 全胜、鱼眼均降 3.5–4.0 mm。"),
            ("跨域泛化暴涨：", "1.2k 微调零样本 ACE 世界手降 71.5 mm (-28.6%)；Stage-2 s4k 下 ACE PA 进一步降至 13.3 mm。"),
        ],
        font_size=12.4, lead_color=RGB_INK, body_color=RGB_MUTED, space_after=11, line_spacing=1.30
    )

    add_card_text(
        s5, rx, 5.42, rw, 1.24, title=None,
        paragraphs=[("最新突破（12.17）：", "此前 1.2k 微调版在 600f 流式上暂略逊 MLP；现 Stage-2 Step-4,000 零 MLP 已达 44.9 mm 世界手 / 23.3 mm ATE，全面超越旧版 s12k（53.2 / 32.6 mm）！")],
        fill_rgb=RGB_PALE_TEAL, line_rgb=RGB_TEAL, line_pt=1.0,
        lead_color=RGB_TEAL, body_color=RGB_INK, body_size=10.6,
        space_after=0, line_spacing=1.28, valign=MSO_ANCHOR.MIDDLE, bullet_prefix=""
    )

    set_notes(s5, """
第一组核心消融验证语义 4D 点查询与零 MLP 闭式 Swing-IK 的必要性。
左图 a 的 1k 步架构对照表明，相比直接 MANO 回归 A1，点查询 A0 在域内与鱼眼上降误差 2.7 到 4.5 倍，去掉 Pass-2 局部特征也会明显退化。
右图 b 是 1,200 步 8×A100 严格对照微调：砍掉 1.42M 旋转回归 MLP 后，6/6 基准 RR-MPJPE 全胜、合成鱼眼再降 3.5–4.0 mm，零样本 OOD ACE 世界手直降 71.5 mm（-28.6%）。
重点同步一下右下角绿框的最新进展：上一轮 1.2k 微调在 600 帧流式上还略逊于训了 21.2k 步的 MLP；而在今天刚跑到的 Stage-2 Step 4,000 上，零 MLP 版本已经打到 44.9 mm 世界手、40.1 mm 后段世界手和 23.3 mm ATE，并且零样本 ACE PA 降到 13.3 mm，彻底补齐了短板。
""")

    # =========================================================================
    # SLIDE 6: CORE ABLATION 2 — Self-Gauging Scale & UCPE Optics
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s6, "05 · 核心消融 ②：自标尺与未知镜头",
        "动态骨长自标尺将米制场景深度误差压至 3.4%–6.6%，慢变量 MAP 焦距再降 30.4%",
        "来源：p0_eval_s13k/p0_summary.json (N=115 无偏留出序列, 8 名 HOT3D 受试者) 与 verify_soma4d_final_results.json",
        6, accent=RGB_TEAL
    )

    add_picture_fit(s6, FIG_DIR / "fig_s6_ablation_gauge.png", LEFT_M, 1.22, CONTENT_W, 4.30, align_h="left", align_v="top")

    strips_s6 = [
        ("动态骨长决定米制精度", "115 条序列流式对比：替换训练集常数尺度后，世界手误差从 92.2 降至 61.5 mm (-33%)，H2O 深度 AbsRel 从 14.9% 降至 6.62%。", RGB_NAVY),
        ("预测手形 β 避免尺度反转", "8 名 HOT3D 受试者检验：预测 β 使尺度与真值骨长呈正相关 (r=+0.50)，固定平均手 β=0 则出现负相关反转 (r=-0.64)。", RGB_CORAL),
        ("万能相机 + 慢变量 MAP", "UCPE 在未知鱼眼上达 54.9 mm（Stage-2 s4k 进一步压至 48.8 mm）；MAP 递归将盲测焦距误差从 1.94% 压至 1.35%，消除近轴畸变坍塌。", RGB_TEAL),
    ]
    sw = 3.84
    sg = 0.306
    for i, (head, body, col) in enumerate(strips_s6):
        xl = LEFT_M + i * (sw + sg)
        add_card_text(
            s6, xl, 5.58, sw, 1.16, title=head,
            paragraphs=[("", body)],
            fill_rgb=RGB_BG_SOFT, line_rgb=RGB_RULE, line_pt=0.9,
            title_color=col, title_size=11.8, body_color=RGB_INK, body_size=10.3,
            space_after=0, line_spacing=1.25, bullet_prefix=""
        )

    set_notes(s6, """
第二组核心消融检验 Self-Gauging 自标尺与万能镜头 UCPE。
左图 a 表明，冻结 Open-D4RT 的场景深度 AbsRel 高达 436%（H2O）与 337%（TACO）；即使用训练集常数尺度，H2O 深度误差仍有 14.9%，115 序列世界手误差 92.2 mm；启用动态 MANO 骨长自标尺后，世界手降至 61.5 mm，H2O/TACO 深度误差压至 6.62% 与 3.39%。且在 8 名 HOT3D 受试者上，预测手形 β 保持 r=+0.50 正相关，避免了固定平均手 β=0 的尺度反转。
右图 b 验证万能镜头 UCPE：在未知鱼眼 HOT3D-Fish 上，外部基线均超 200 mm，UCPE 降至 54.9 mm（最新 Stage-2 s4k 已压至 48.8 mm，HOT3D 盲测焦距误差低至 0.25%），慢变量 MAP 递归将 115 序列焦距误差再降 30.4% 并消除近轴 α 坍塌。
""")

    # =========================================================================
    # SLIDE 7: CORE ABLATION 3 — Long-Horizon Drift Closure + Real 3D Showdown
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s7, "06 · 核心消融 ③：长程防漂移闭环",
        "静态锚点、全 32 帧块因果与 k-Center 驱逐将数分钟漂移降低 10–21 倍",
        "来源：p0_summary.json (115 条 600f + 38 条数分钟长序列，最长 4,654 帧) 与 verify_soma4d_final_results.json",
        7, accent=RGB_NAVY
    )

    add_picture_fit(s7, FIG_DIR / "fig_s7_ablation_long.png", LEFT_M, 1.24, 7.35, 5.45, align_h="left", align_v="top")

    rx7 = 8.15
    rw7 = RIGHT_M - rx7
    add_textbox(s7, rx7, 1.24, rw7, 0.34, "同权重开关静态锚点实拍对比（HOT3D）",
                font_size=13.0, bold=True, color=RGB_NAVY)

    add_picture_fit(s7, FIG_DIR / "fig_s7_anchor_3d_showdown.png", rx7, 1.66, rw7, 2.35, align_h="left", align_v="top")

    add_textbox(s7, rx7, 3.92, rw7, 0.56,
                "左：关闭锚点轨迹漂移（ATE 263.8 mm, 13.4°）\n右：开启 6 锚点锁回三维房间（ATE 24.5 mm, 1.5°）",
                font_size=10.5, color=RGB_MUTED, line_spacing=1.32)

    add_card_text(
        s7, rx7, 4.62, rw7, 2.02, title=None,
        paragraphs=[
            ("115 条 600f 无偏全胜：", "相机 ATE 153.2→37.9 mm (4.04×)，后段世界手 270.2→72.8 mm (3.71×)，131/131 序列 100% 胜出。"),
            ("坦诚边界（纯单向无回访）：", "n=4 条单向长走序列改善温和（298.4→215.4 mm），说明防漂移主要依托静态场景重访闭环。"),
        ],
        fill_rgb=RGB_PALE_BLUE, line_rgb=RGB_NAVY, line_pt=1.0,
        lead_color=RGB_NAVY, body_color=RGB_INK, body_size=10.8,
        space_after=8, line_spacing=1.28, valign=MSO_ANCHOR.MIDDLE
    )

    set_notes(s7, """
第三组核心消融直接回应审稿人最关注的数分钟长程能力。
左上图是 34 条未剪辑 HOT3D 超长序列（平均 3,617 帧，最长 4,654 帧，运动路径 15.6 米）的分时段 ATE 曲线：关闭静态锚点后发散至 982 mm；开启 6 个静态锚点后 2400 帧以后稳定在 97 mm（降低 10.1 倍；OakInk 降低 20.8 倍）。115 条 600f 无偏留出集达成 131/131 序列 100% 胜率。
左下图展示了全 32 帧块因果（600f 后段世界漂移再降 16.1%，4.85 分钟末段 ATE 降 21.7%）与 SE(3) k-Center 驱逐（5/5 驱逐序列完胜 FIFO，后段手降 25.5%）。右下方也如实保留了 n=4 纯单向无回访的边界说明。
""")

    # =========================================================================
    # SLIDE 8: PAPER TABLE 1 — Full Main Table + ViDiHand2 Measured + Lit Baselines!
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s8, "07 · 论文主表（Table 1 同协议实测 + 文献基线对照 + Stage-2 最新进展）",
        "论文主表：盲测领先世界基线 2.8–10 倍，且克服 ViDiHand2 盲内参/鱼眼坍塌",
        "来源：paper/sections/04_experiments.tex Table 1–2（H2O/HOT3D/ARCTIC 等权均值，mm / deg）与 ViDiHand2 同协议实测",
        8, accent=RGB_NAVY
    )

    # Full-width native editable 18x14 PPTX table (2 header + 8 measured + 5 lit-cited + 3 Soma4D)
    tbl_shape = s8.shapes.add_table(18, 14, Inches(LEFT_M), Inches(1.13), Inches(CONTENT_W), Inches(4.72))
    tbl = tbl_shape.table
    col_widths = [1.98, 0.56, 0.68, 0.64, 0.64, 0.80, 0.74, 0.84, 0.70, 0.74, 0.66, 0.86, 0.86, 1.373]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Merge two-level group headers
    tbl.cell(0, 0).merge(tbl.cell(1, 0))
    tbl.cell(0, 1).merge(tbl.cell(1, 1))
    tbl.cell(0, 2).merge(tbl.cell(0, 4))
    tbl.cell(0, 5).merge(tbl.cell(0, 7))
    tbl.cell(0, 8).merge(tbl.cell(0, 10))
    tbl.cell(0, 11).merge(tbl.cell(0, 12))
    tbl.cell(0, 13).merge(tbl.cell(1, 13))

    style_table_cell(tbl.cell(0, 0), "Method", RGB_NAVY, RGB_WHITE, pt=8.8, bold=True, align=PP_ALIGN.LEFT)
    style_table_cell(tbl.cell(0, 1), "Optics", RGB_NAVY, RGB_WHITE, pt=8.4, bold=True)
    style_table_cell(tbl.cell(0, 2), "Camera Hand (600f) ↓", RGB_NAVY, RGB_WHITE, pt=8.4, bold=True)
    style_table_cell(tbl.cell(0, 5), "World Hand (600f) ↓", RGB_TEAL, RGB_WHITE, pt=8.4, bold=True)
    style_table_cell(tbl.cell(0, 8), "Camera Pose (600f) ↓", RGB_NAVY, RGB_WHITE, pt=8.4, bold=True)
    style_table_cell(tbl.cell(0, 11), "Fisheye (32f) ↓", RGB_TEAL, RGB_WHITE, pt=8.4, bold=True)
    style_table_cell(tbl.cell(0, 13), "FPS ↑", RGB_NAVY, RGB_WHITE, pt=8.6, bold=True)

    sub_hdrs = [
        (2, "Cam", RGB_PALE_BLUE), (3, "RR", RGB_PALE_BLUE), (4, "PA", RGB_PALE_BLUE),
        (5, "W-All", RGB_PALE_TEAL), (6, "W-Late", RGB_PALE_TEAL), (7, "WA-600", RGB_PALE_TEAL),
        (8, "ATE", RGB_PALE_BLUE), (9, "Sim(3)", RGB_PALE_BLUE), (10, "Rot-L", RGB_PALE_BLUE),
        (11, "HOT3D-F", RGB_PALE_TEAL), (12, "ARCTIC-F", RGB_PALE_TEAL),
    ]
    for ci, txt, bg in sub_hdrs:
        style_table_cell(tbl.cell(1, ci), txt, bg, RGB_NAVY, pt=8.1, bold=True)

    # Rows 2..17: (method, optics, values[12], bold_cols, row_kind)
    # row_kind in {"measured", "vdh", "lit", "ours_other", "paper_blind", "s2"}
    t1_rows = [
        ("ACE-Ego-Hand",        "Blind", ["168.1", "35.8", "12.0", "—", "—", "—", "—", "—", "—", "164.0*", "95.5*", "111.5"], set(), "measured"),
        ("ACE-Ego-Hand",        "Cal.",  ["174.3", "37.3", "11.2", "—", "—", "—", "—", "—", "—", "157.5*", "116.0*", "111.7"], set(), "measured"),
        ("ViDiHand2 (480p)",    "Blind", ["230.6", "16.5", "6.9",  "—", "—", "—", "—", "—", "—", "218.7*", "116.3*", "30.7^"], set(), "vdh"),
        ("ViDiHand2 (480p)",    "Cal.",  ["34.8",  "15.3", "6.6",  "—", "—", "—", "—", "—", "—", "101.9*", "66.9*",  "31.1^"], {2, 3, 4}, "vdh"),
        ("HaWoR",               "Blind", ["256.1", "31.3", "10.2", "516.8", "523.9", "121.5", "416.1", "69.0", "11.3", "205.5", "127.4", "2.55"], set(), "measured"),
        ("HaWoR",               "Cal.",  ["100.9", "31.8", "10.0", "236.8", "209.9", "106.2", "205.4", "8.54", "4.0",  "107.4", "106.0", "2.24"], {9}, "measured"),
        ("InfiniHand",          "Blind", ["178.0", "29.4", "10.0", "223.5", "218.2", "74.4",  "107.6", "43.0", "4.6",  "203.3", "147.4", "5.19"], set(), "measured"),
        ("InfiniHand",          "Cal.",  ["66.9",  "30.2", "9.5",  "151.1", "158.4", "67.0",  "107.6", "43.0", "4.6",  "111.4", "68.5",  "5.19"], set(), "measured"),
        ("HaMeR+SLAM §",        "Cal.",  ["—", "29.2§", "14.6§", "232.5§", "—", "59.4§", "—", "—", "—", "—", "—", "1.7§"],  set(), "lit"),
        ("WiLoR+SLAM §",        "Cal.",  ["—", "22.0§", "11.9§", "183.7§", "—", "50.0§", "—", "—", "—", "—", "—", "7.5§"],  set(), "lit"),
        ("Dyn-HaMR §",          "Cal.",  ["—", "33.3§", "8.0§",  "734.3§", "—", "83.6§", "—", "—", "—", "—", "—", "6.5§"],  set(), "lit"),
        ("EgoHSI3R § (Online)", "Blind", ["—", "16.4§", "7.0§",  "108.8§", "—", "25.8§", "—", "—", "—", "—", "—", "10.1§"], set(), "lit"),
        ("EgoX § (Off. 150f)",  "Blind", ["—", "—", "3.7/5.0§", "38.9/24§", "—", "15.5/11§", "—", "—", "—", "—", "—", "10.3§"], set(), "lit"),
        ("Soma4D s12k (No Anc)","Blind", ["43.7", "18.3", "8.3", "169.7", "263.3", "90.9", "135.7", "66.8", "13.8", "—", "—", "40.0"], set(), "ours_other"),
        ("Soma4D s12k (Paper)", "Blind", ["43.3", "18.3", "8.3", "53.2",  "53.5",  "36.3", "32.6",  "22.3", "2.5",  "54.9", "42.2", "35.0 / 114.8**"], {7, 12, 13}, "paper_blind"),
        ("Soma4D Final (S2-4k)","Blind", ["39.0", "17.3#", "8.1#", "44.9", "40.1", "—", "23.3", "—", "2.1", "48.8", "44.8", "91.5 / 114.8**"], {5, 6, 8, 10, 11, 13}, "s2"),
    ]

    RGB_LIT_BG = RGBColor(0xF6, 0xF5, 0xF0)
    RGB_VDH_BG = RGBColor(0xFD, 0xF6, 0xEC)

    for idx_r, (method, optics, vals, bold_cols, kind) in enumerate(t1_rows):
        ri = idx_r + 2
        if kind == "s2":
            bg = RGB_PALE_TEAL
        elif kind == "paper_blind":
            bg = RGB_PALE_BLUE
        elif kind == "ours_other":
            bg = RGB_BG_SOFT
        elif kind == "lit":
            bg = RGB_LIT_BG
        elif kind == "vdh":
            bg = RGB_VDH_BG
        else:
            bg = RGB_WHITE if ri % 2 == 0 else RGB_BG_SOFT

        is_s2 = (kind == "s2")
        is_paper_blind = (kind == "paper_blind")
        is_lit = (kind == "lit")
        is_vdh = (kind == "vdh")

        style_table_cell(
            tbl.cell(ri, 0), method, bg,
            RGB_TEAL if is_s2 else (RGB_NAVY if is_paper_blind else (RGB_MUTED if is_lit else RGB_INK)),
            pt=8.0, bold=(is_s2 or is_paper_blind or is_vdh), italic=is_lit, align=PP_ALIGN.LEFT
        )
        style_table_cell(
            tbl.cell(ri, 1), optics, bg,
            RGB_TEAL if is_s2 else (RGB_NAVY if is_paper_blind else RGB_MUTED),
            pt=7.9, bold=(is_s2 or is_paper_blind), italic=is_lit
        )

        for offset, val in enumerate(vals):
            ci = offset + 2
            is_b = ci in bold_cols
            if method == "HaWoR" and optics == "Cal." and ci == 9:  # HaWoR Cal. Sim(3) 8.54
                fg = RGB_CORAL
            elif is_vdh and is_b:
                fg = RGB_CORAL
            elif is_s2:
                fg = RGB_TEAL
            elif is_paper_blind:
                fg = RGB_NAVY
            elif is_lit:
                fg = RGB_MUTED
            elif is_b:
                fg = RGB_INK
            else:
                fg = RGB_MUTED if val == "—" else RGB_INK
            pt_val = 7.5 if (ci == 13 or "/" in val) else 8.0
            style_table_cell(tbl.cell(ri, ci), val, bg, fg, pt=pt_val, bold=is_b, italic=is_lit)

    add_card_text(
        s8, LEFT_M, 5.92, 6.55, 0.92, title=None,
        paragraphs=[
            ("实测表注：", "* 仅相机系手部（无世界轨迹）；^ ViDiHand2 默认 480p（A5000 31 / A100 57 FPS），同 256p 标定退化为 53.6/29.5/9.0 mm (85.5 FPS)；** A100 V3_graph 114.8 FPS。"),
            ("文献引用 §：", "暖灰行为原论文口径（非 600f W0）：HaMeR/WiLoR+SLAM、Dyn-HaMR、EgoHSI3R 为 ARCTIC 100f Sim(3)；EgoX 为 HOT3D/H2O 150f 离线（EgoX-B W=113.2，A800 10.3 FPS）。"),
        ],
        fill_rgb=RGB_PALE_GRAY, line_rgb=RGB_RULE, line_pt=0.9,
        lead_color=RGB_INK, body_color=RGB_MUTED, body_size=8.0,
        space_after=3, line_spacing=1.15, valign=MSO_ANCHOR.MIDDLE, bullet_prefix=""
    )

    add_card_text(
        s8, 7.25, 5.92, RIGHT_M - 7.25, 0.92, title=None,
        paragraphs=[
            ("ViDiHand2 洞见：", "标定 480p 针孔相机手极强（34.8/15.3/6.6），但盲内参暴涨 6.6×（230.6 mm，HOT3D 431）、鱼眼 101.9–218.7 mm 且无世界轨迹；盲测 Soma4D 稳住全链路 39.0/44.9/23.3 mm。"),
            ("S2-4k & 诚实披露：", "# 为 32f 三库均值（5k 完训补齐 WA/Sim3）；事后 Sim(3) 标定 HaWoR 8.54 mm 更低，本方法胜在无标定在线米制联合对齐与 114.8 FPS。"),
        ],
        fill_rgb=RGB_PALE_BLUE, line_rgb=RGB_NAVY, line_pt=1.0,
        lead_color=RGB_NAVY, body_color=RGB_INK, body_size=8.0,
        space_after=3, line_spacing=1.15, valign=MSO_ANCHOR.MIDDLE, bullet_prefix=""
    )

    set_notes(s8, """
这一页完整呈现论文主表 Table 1，包含三大板块：
第一板块是严格同协议 600 帧在线流式 + 32 帧鱼眼实测，最新加入了当前最强的相机系手部模型 ViDiHand2（官方默认 480p 输入，RTX A5000 实测）：在给定真值内参 K 时，ViDiHand2 的相机系手部精度确实很强（Cam 34.8、RR 15.3、PA 6.6 mm）；但只要拿掉内参盲测，由于其深度依赖针孔射线解算，绝对误差立刻暴涨 6.6 倍到 230.6 mm（HOT3D 飙到 431 mm），鱼眼退化到 101.9–218.7 mm，且完全不输出相机轨迹和世界坐标；若压到与我们相同的 256×256 分辨率，即便标定也退化到 53.6 / 29.5 / 9.0 mm。
第二板块用暖灰底色和 † 清晰区隔，引用了 HaMeR+SLAM、WiLoR+SLAM、Dyn-HaMR、EgoHSI3R（ARCTIC 100 帧 Sim(3) 口径）和 EgoX（HOT3D/H2O 150 帧离线窗口，10.3 FPS）的原论文指标作为全景参照，不与 600 帧无对齐 W0 混表。
第三板块是 Soma4D：最新 Stage-2 Step-4,000（盲测，零旋转 MLP）相机手 39.0 mm、世界手 44.9 mm、后段世界手 40.1 mm、600f ATE 23.3 mm，并以 91.5–114.8 FPS 远超全部世界系基线；同时坦诚标出事后全局 Sim(3) 下标定 HaWoR 的 8.54 mm。
""")

    # =========================================================================
    # SLIDE 9: STREAMING ENGINE & 4.85-MIN ZERO-SHOT XPERIENCE-10M
    # =========================================================================
    s9_sys = prs.slides.add_slide(blank)
    add_header_and_footer(
        s9_sys, "08 · 流式加速引擎与 4.85 分钟零样本实测",
        "零重训 Horn+CUDA Graph 达 114.8 FPS，4.85 分钟零样本漂移降 58.5 倍",
        "来源：paper/sections/04_experiments.tex Sec. 4.2（A100, 恒定 600.1 MB KV-cache）与 Xperience-10M 5,820f 实测",
        9, accent=RGB_TEAL
    )

    add_picture_fit(s9_sys, FIG_DIR / "fig_s9_streaming_engine.png", LEFT_M, 1.24, 7.38, 5.42, align_h="left", align_v="top")

    rx9s = 8.20
    rw9s = RIGHT_M - rx9s

    add_card_text(
        s9_sys, rx9s, 1.24, rw9s, 2.76,
        title="4.85 分钟零样本实测（Xperience-10M）",
        paragraphs=[
            ("严苛外域场景：", "5,820 帧未见长视频含两名旁观者，零标定在线单遍推理。"),
            ("关闭静态锚点：", "相机轨迹发散至 1,635.6 mm（末分钟 2,695.4 mm，旋转 147.7°）。"),
            ("开启静态锚点：", "ATE 稳定在 36.6 mm（末分钟 46.1 mm，降 58.5×；全块因果版再降至 36.1 mm），吞吐 113.0 FPS。"),
        ],
        fill_rgb=RGB_PALE_TEAL, line_rgb=RGB_TEAL, line_pt=1.2,
        title_color=RGB_TEAL, title_size=12.8, lead_color=RGB_INK, body_color=RGB_INK,
        body_size=11.0, space_after=8, line_spacing=1.28
    )

    add_card_text(
        s9_sys, rx9s, 4.24, rw9s, 2.42,
        title="工程定界与数值零漂移等价",
        paragraphs=[
            ("零 cuSOLVER 同步：", "14 步移位矩阵平方 Horn 求解四元数，整段 Kabsch 融合进 CUDA Graph（4.13→0.62 ms/f，降 6.66×）。"),
            ("与 Eager 精确一致：", "600 帧 HOT3D 最大相机/手部差 0.0000 mm；15 Hz 稀疏锚点模式（V4_graph）达 118.1 FPS。"),
            ("恒定有界显存：", "KV-cache 锁死 600.1 MB，A100 峰值显存仅 3.05 GB，支持无限时长连续推流。"),
        ],
        fill_rgb=RGB_BG_SOFT, line_rgb=RGB_RULE, line_pt=1.0,
        title_color=RGB_NAVY, title_size=12.8, lead_color=RGB_INK, body_color=RGB_MUTED,
        body_size=10.8, space_after=7, line_spacing=1.26
    )

    set_notes(s9_sys, """
这一页展示系统吞吐优化与超长零样本实测。
左上图是 A100 上零重训逐步提速轨迹：从 Eager 的 35.1 FPS 推进到 V3_graph 的 114.8 FPS（3.27× 加速，8.71 ms/f），且与 Eager 最大差异严格为 0.0000 mm；左下图展示 9.03 ms/f 的逐阶段拆解，其中 Horn-Kabsch 图融合压缩至 0.62 ms/f。
右侧是完全未见的 4.85 分钟、5,820 帧 Xperience-10M 双旁观者视频：关闭锚点漂移至 2.7 米，开启锚点以 113 FPS 稳在 36.6 mm（末分钟误差降 58.5 倍），全程恒定 600 MB KV 缓存、3.05 GB 峰值显存。
""")

    # =========================================================================
    # SLIDE 10: LIVE STAGE-2 TRAINING PROGRESS (Step 4,000 / 5,000 on 131.9h Pool)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s10, "09 · 最新 Stage-2 训练进展（131.9h 纯第一视角池）",
        "Stage-2 推进至 4k/5k：600f ATE 降至 23.3 mm，零样本 ACE PA 降至 13.3 mm",
        "来源：paper/diagnostics/soma4d_stage2_curves.png & s4d_stage2_train_log.jsonl（8×A100, eff_batch=128 clips = 4,096 帧/步）",
        10, accent=RGB_CORAL
    )

    # Left 64%: Live 4-panel Stage-2 training & eval curves (top=1.24)
    add_picture_fit(s10, FIG_DIR / "fig_s10_stage2_curves.png", LEFT_M, 1.24, 7.82, 5.42, align_h="left", align_v="top")

    # Right 33%: Pool & Setup card + Post-2975 Rollover/Vel-Acc upgrade card (exact top=1.24!)
    rx10 = 8.62
    rw10 = RIGHT_M - rx10  # 4.113 in

    add_card_text(
        s10, rx10, 1.24, rw10, 2.58,
        title="131.91h 纯 Ego 数据池已投入主训",
        paragraphs=[
            ("四支柱混合池（v3_pure_ego_100h）：", "18.97h 精标 3D 动捕 + 112.94h 双教师野外 2D（Ego-Exo4D 61.85h + Ego4D 51.09h）+ 81.93h Stera 深度 + 4D 几何。"),
            ("8×A100 大 Batch 稳定收敛：", "eff_batch=128（4,096 帧/步），总 Loss 2.0→0.96，3-DS Mean PA 8.45→8.08 mm。"),
        ],
        fill_rgb=RGB_PALE_BLUE, line_rgb=RGB_NAVY, line_pt=1.0,
        title_color=RGB_NAVY, title_size=12.4, lead_color=RGB_INK, body_color=RGB_INK,
        body_size=10.6, space_after=7, line_spacing=1.26
    )

    add_card_text(
        s10, rx10, 4.02, rw10, 2.64,
        title="Step 2,975 滚动平滑与跨域突破",
        paragraphs=[
            ("零样本 OOD ACE 大幅下降：", "PA-MPJPE 从 15.03 持续压至 13.26–13.40 mm（较 s20k 降 3.5 mm），盲测焦距误差压至 8.55%（HOT3D 低至 0.25%）。"),
            ("模拟 KV 滚动 + 时序平滑：", "Step 2,975 开启 rollover_aug (0.5) + L_temp，流式帧间抖动收敛至 intra 2.6–4.5 / inter 3.4–6.4 mm，600f ATE 降至 23.3 mm。"),
        ],
        fill_rgb=RGB_PALE_CORAL, line_rgb=RGB_CORAL, line_pt=1.0,
        title_color=RGB_CORAL, title_size=12.4, lead_color=RGB_INK, body_color=RGB_INK,
        body_size=10.6, space_after=7, line_spacing=1.26
    )

    set_notes(s10, """
这一页同步最核心的实时训练进展：基于 131.91 小时纯第一视角手部池（v3_pure_ego_100h）的 Soma4D Final Stage-2 已经在 8×A100（每步 4,096 帧）上稳定跑到了 Step 4,000 / 5,000。
左侧四联诊断图非常清晰：图 a 显示总损失以及手部查询、Swing-IK 和静态锚点损失同步单调下降；图 b 中，三数据集平均 PA-MPJPE 降到 8.08 mm，最亮眼的是紫色曲线——零样本 OOD ACE 的 PA 误差从 15.0 mm 一路砸到 13.3 mm，证明 112.9 小时双教师野外纯 Ego 2D 数据的泛化红利非常实打实。
图 c 中 32 帧世界手和合成鱼眼稳步走低（H2O 36.0、ARCTIC 36.9、HOT3D-Fish 48.8 mm）；图 d 中 600 帧在线流式 ATE 已经压到 23.3 mm（ARCTIC 从 39.8 降到 31.9、HOT3D 降到 22.3、H2O 15.7 mm）。
在 Step 2,975 我们开启了模拟 KV 滚动增强和速度/加速度时序平滑损失，内嵌小图可以看到滚动与帧间抖动迅速收敛到 3–6 mm。
""")

    # =========================================================================
    # SLIDE 11: NEW!! STEP-3500 ZERO-SHOT WILD & MULTI-PERSON CROWD DEMOS
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s11, "10 · 野外零样本与多人拥挤工厂实拍验证（Step 3,500 EMA）",
        "未见工厂场景 90.7 FPS 在线重建，学得静态置信度自动剔除移动同事与传送带",
        "来源：paper/demos/demo_preview_buildai_t120.png & multiperson_s3500/（6 段 600f 拥挤工厂零样本实测，Step 3,500 EMA）",
        11, accent=RGB_TEAL
    )

    # Left 48%: Zero-Shot BuildAI Factory 600f Uncut Demo (top=1.24)
    add_textbox(s11, LEFT_M, 1.24, 5.82, 0.30, "a. 未见 BuildAI 工厂 600f 在线盲测（90.7 FPS · 1.71m 轨迹）",
                font_size=12.0, bold=True, color=RGB_NAVY)
    add_picture_fit(s11, FIG_DIR / "fig_s11_buildai_wild.png", LEFT_M, 1.60, 5.82, 2.95, align_h="left", align_v="top")

    add_card_text(
        s11, LEFT_M, 4.72, 5.82, 1.94,
        title="全盲测零样本稳定性（0 检测器 · 0 SLAM）",
        paragraphs=[
            ("自动解算未知镜头与尺度：", "单目 16:9 工厂视频盲测解出 fx=202, fy=361, α=1.15, s=0.41，全程 600 帧尺度漂移仅 0.03%–1.22%。"),
            ("贴合精度与手部防串扰：", "6 段多人拥挤实拍 2D 重投影一致性 1.66–2.91 px，5/6 片段实现 0 次 >10 cm 手腕跳变（无同事手臂误锁）。"),
        ],
        fill_rgb=RGB_PALE_BLUE, line_rgb=RGB_NAVY, line_pt=1.0,
        title_color=RGB_NAVY, title_size=11.8, lead_color=RGB_INK, body_color=RGB_INK,
        body_size=10.6, space_after=6, line_spacing=1.28
    )

    # Right 49%: Multi-Person Static Confidence Rejection Visual + 6-Clip Quantitative Scorecard (exact top=1.24!)
    rx11 = 6.66
    rw11 = RIGHT_M - rx11  # 6.073 in
    add_textbox(s11, rx11, 1.24, rw11, 0.30, "b. 拥挤多人/传送带动态剔除（绿圈=静态锚点，红叉=剔除动态）",
                font_size=12.0, bold=True, color=RGB_TEAL)
    add_picture_fit(s11, FIG_DIR / "fig_s11_multiperson_reject.png", rx11, 1.60, rw11, 2.95, align_h="left", align_v="top")

    add_card_text(
        s11, rx11, 4.72, rw11, 1.94,
        title="6 段多人拥挤工厂 600f 回访漂移定量对比（关 → 开锚点）",
        paragraphs=[
            ("显著抑制漂移（5/6 胜出）：", "同事交叉伸手 477→70 mm (6.8×)；双臂协同装配 109→31 mm (3.6×)；熔炉托盘交接 233→102 mm；缝纫转身 164→81 mm；4–6 手传送带 76→53 mm。"),
            ("诚实边界（全动态人群行走）：", "factory_walk_crowd 360° 穿行移动人群时 64/64 网格被判动态，回访漂移 266→344 mm。"),
        ],
        fill_rgb=RGB_PALE_TEAL, line_rgb=RGB_TEAL, line_pt=1.0,
        title_color=RGB_TEAL, title_size=11.8, lead_color=RGB_INK, body_color=RGB_INK,
        body_size=10.5, space_after=6, line_spacing=1.26
    )

    set_notes(s11, """
这一页展示我们今天刚跑完的 Step-3,500 EMA 野外零样本实测，重点检验两个实际落地最关心的问题：换到完全没见过的工厂视频能不能直接跑？画面里有很多移动同事和传送带时会不会把相机锚点带偏？
左图是 BuildAI 工厂 600 帧未剪辑盲测，90.7 FPS 实时解出镜头焦距与米制尺度，双手网格和彩色三维工作台非常干净。
右图是 6 段高难度多人拥挤工厂视频的静态置信度可视化：第二列清楚看到，网络学出的 8×8 静态置信度会自动在移动同事手臂和传送带上打红叉剔除，只保留桌面与机台上的绿圈静态点参与 Kabsch 锚定。定量来看，5/6 片段大幅抑制回访漂移，尤其是同事跨桌交叉伸手片段从 477 mm 压到 70 mm（6.8 倍），且 2D 重投影误差稳在 1.7 到 2.9 像素、几乎零手腕跳变。
同时也坦诚展示一个边界案例：在 factory_walk_crowd 穿行密集移动人群做 360 度转身时，画面几乎没有静态背景（64/64 被拒），回访漂移略高于关锚点，这也指明了极端全动态场景的后续改进方向。
""")

    # =========================================================================
    # SLIDE 12: SUMMARY, UPDATED BOUNDARIES & GROUP DISCUSSION
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s12, "11 · 阶段小结与组会讨论",
        "Stage-2 4k 刷新精度上限且野外多人实测闭环，下一步冲刺完训与投稿定稿",
        "汇报完结 · 所有最新指标均可回溯至 s4d_stage2_train_log.jsonl、multiperson_stats.json 与 02_evidence_table.md",
        12, accent=RGB_NAVY
    )

    add_rect(s12, LEFT_M, 1.30, 0.07, 5.20, fill_rgb=RGB_NAVY)
    add_textbox(s12, LEFT_M + 0.24, 1.30, 6.00, 0.38, "截至 12.17 已闭环的四项关键里程碑", font_size=15.8, bold=True, color=RGB_NAVY)

    add_rich_bullets(
        s12, LEFT_M + 0.24, 1.82, 6.00, 4.70,
        [
            ("极简架构彻底收敛：", "Zero-MLP Swing-IK + 全 32 帧严格块因果 + 模拟滚动增强（+0.065% 参数，0 未来泄漏，114.8 FPS）。"),
            ("Stage-2 跑至 Step 4,000 全面刷榜：", "131.9h 纯 Ego 池上 600f ATE 降至 23.3 mm（-28.6%）、后段世界手 40.1 mm（-25.1%）、零样本 ACE PA 降至 13.3 mm。"),
            ("野外多人拥挤实测验证：", "Step-3,500 零样本 BuildAI 90.7 FPS 稳定运行，5/6 拥挤多人片段回访漂移降 1.4–6.8×、2D 一致性 <3 px。"),
            ("论文主图与三组消融齐备：", "Fig 2 主图、高清三维渲染演示视频与 Table 1–3 核心证据链已全部落地。"),
        ],
        font_size=12.8, lead_color=RGB_INK, body_color=RGB_MUTED, space_after=14, line_spacing=1.32
    )

    rx12 = 7.15
    rw12 = RIGHT_M - rx12

    add_card_text(
        s12, rx12, 1.30, rw12, 2.44,
        title="当前坦诚边界（投稿与系统须明示）",
        paragraphs=[
            ("单向无回访 / 全动态人群：", "n=4 纯单向长走及 360° 密集移动人群穿行（64/64 点动态）下，锚点重访增益受限。"),
            ("事后 Sim(3) 对比定位：", "标定 HaWoR 在事后 Sim(3) 轨迹形状上仍占优（8.54 vs 22.3），主叙事紧扣在线盲测米制联合对齐。"),
            ("原生鱼眼深度与基线补齐：", "现有鱼眼为重投影构造；Table 1 尚待补 Dyn-HaMR 同协议评测与 5k 全量刷新。"),
        ],
        fill_rgb=RGB_PALE_GRAY, line_rgb=RGB_RULE, line_pt=1.0,
        title_color=RGB_CORAL, title_size=13.0, lead_color=RGB_INK, body_color=RGB_MUTED,
        body_size=10.9, space_after=6, line_spacing=1.24
    )

    add_card_text(
        s12, rx12, 3.96, rw12, 2.54,
        title="本次组会待决策的下一步计划",
        paragraphs=[
            ("Stage-2 5k 收尾与全量刷新：", "明天完训 Step 5,000 后统一重跑 N=115 无偏集、数分钟长序列与完整 Table 1–3。"),
            ("是否启动 16×A100 从头长训：", "评估现有 Stage-2（热启 + 131.9h）vs 纯从头 30k 训程的投入产出比与投稿时间窗。"),
            ("冲击 Oral/Highlight 补强实验：", "优先级排序：① 数据量 Scaling 曲线（1%–100%）；② 跨相机点查询 vs 特征匹配同锚帧对照；③ Dyn-HaMR 评测。"),
        ],
        fill_rgb=RGB_PALE_TEAL, line_rgb=RGB_TEAL, line_pt=1.2,
        title_color=RGB_TEAL, title_size=13.0, lead_color=RGB_INK, body_color=RGB_INK,
        body_size=11.0, space_after=7, line_spacing=1.26
    )

    set_notes(s12, """
最后总结截至今天的四项进展和需要组会拍板的三件事。
四项闭环：架构收敛到零 MLP Swing-IK 加全块因果与滚动增强；Stage-2 在 131.9 小时池上跑至 Step 4,000，把 600 帧 ATE 刷到 23.3 mm、零样本 ACE PA 刷到 13.3 mm；野外 6 段多人拥挤工厂实测证明了动态旁观者剔除与 90.7 FPS 实时稳定；论文主图 Fig 2、高清演示视频和核心消融全部落地。
右侧上方明确列了三条诚实边界，右侧下方希望今天和老师一起敲定三件事：第一，Stage-2 明天 5,000 步收尾后立即刷新论文全部主表；第二，结合截稿窗口，决定是否再开一轮 16×A100 纯从头 30k 训练；第三，排定 Scaling 曲线、D4RT 跨相机点查询 vs 特征匹配对照、以及 Dyn-HaMR 评测的执行优先级。谢谢大家！
""")

    prs.save(str(OUT_PPTX))
    print(f"Saved synced 12-slide PPTX -> {OUT_PPTX} ({OUT_PPTX.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_deck()
