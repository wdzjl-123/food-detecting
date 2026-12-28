import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_VERTICAL_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "outputs" / "patent_ppt_assets"
VIS_DIR = ASSET_DIR / "csdaf_vis"
PPT_PATH = ROOT / "outputs" / "csdaf_patent_group_meeting.pptx"
PDF_PATH = ROOT / "outputs" / "csdaf_patent_group_meeting.pdf"

VAL_MIOU = {
    "FPN baseline": 0.2977,
    "CSDAF": 0.4668,
    "Swin-L + ASPP": 0.5357,
    "CHAMPION_LOVASZ": 0.5516,
}

TEST_MIOU = {
    "FPN baseline": 0.2907,
    "CSDAF": 0.4584,
    "Swin-L + ASPP": 0.4874,
    "CHAMPION_LOVASZ": 0.5021,
}

RESULT_TABLE = [
    ("FPN baseline", "ResNet50 + FPN", "0.2977", "0.2907"),
    ("CSDAF", "Swin-L + ASPP + CSDAF + FPN", "0.4668", "0.4584"),
    ("Swin-L + ASPP", "Swin-L + FPN + ASPP", "0.5357", "0.4874"),
    ("CHAMPION_LOVASZ", "Swin-L + BiFPN + ASPP + Aug + Lovasz", "0.5516", "0.5021"),
]

PALETTE = {
    "bg": RGBColor(247, 243, 236),
    "panel": RGBColor(255, 252, 246),
    "text": RGBColor(42, 39, 35),
    "muted": RGBColor(111, 102, 91),
    "accent": RGBColor(205, 104, 57),
    "accent_dark": RGBColor(143, 70, 38),
    "accent_soft": RGBColor(239, 221, 205),
    "olive": RGBColor(110, 125, 76),
    "line": RGBColor(212, 201, 189),
    "white": RGBColor(255, 255, 255),
}


def ensure_dirs():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    PPT_PATH.parent.mkdir(parents=True, exist_ok=True)


def build_chart(data, title, output_path):
    labels = list(data.keys())
    values = list(data.values())
    colors = ["#c9c1b7", "#cd6839", "#9db06f", "#5b6b4d"]

    plt.figure(figsize=(7.2, 4.2), dpi=180)
    bars = plt.bar(labels, values, color=colors, edgecolor="#564b42", linewidth=0.8)
    plt.ylim(0, 0.62)
    plt.ylabel("mIoU")
    plt.title(title, fontsize=14, weight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.25)
    plt.gca().set_axisbelow(True)
    plt.xticks(rotation=10)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            weight="bold",
            color="#3f372f",
        )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", facecolor="#fbf8f2")
    plt.close()


def build_contact_sheet(image_paths, output_path, cols=2, bg=(250, 247, 241)):
    images = [Image.open(path).convert("RGB") for path in image_paths]
    max_w = max(image.width for image in images)
    max_h = max(image.height for image in images)
    margin = 28
    header = 36
    rows = math.ceil(len(images) / cols)

    canvas_w = cols * max_w + (cols + 1) * margin
    canvas_h = rows * (max_h + header) + (rows + 1) * margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(canvas)

    for idx, image in enumerate(images):
        row = idx // cols
        col = idx % cols
        x = margin + col * (max_w + margin)
        y = margin + row * (max_h + header + margin)
        framed = ImageOps.pad(image, (max_w, max_h), color=(255, 255, 255), centering=(0.5, 0.5))
        canvas.paste(framed, (x, y + header))
        draw.rounded_rectangle(
            (x - 6, y + header - 6, x + max_w + 6, y + header + max_h + 6),
            radius=12,
            outline=(209, 196, 181),
            width=2,
        )
        draw.text((x, y), f"Case {idx + 1}", fill=(74, 63, 53))

    canvas.save(output_path)


def add_bg(slide, color=PALETTE["bg"]):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text="",
    font_size=20,
    bold=False,
    color=PALETTE["text"],
    align=PP_ALIGN.LEFT,
    font_name="Microsoft YaHei",
    line_spacing=1.15,
):
    shape = slide.shapes.add_textbox(left, top, width, height)
    text_frame = shape.text_frame
    text_frame.clear()
    text_frame.word_wrap = True
    text_frame.vertical_anchor = MSO_VERTICAL_ANCHOR.TOP
    p = text_frame.paragraphs[0]
    run = p.add_run()
    run.text = text
    font = run.font
    font.name = font_name
    font.size = Pt(font_size)
    font.bold = bold
    font.color.rgb = color
    p.alignment = align
    p.line_spacing = line_spacing
    return shape


def add_bullets(slide, left, top, width, height, bullets, font_size=22, color=PALETTE["text"]):
    shape = slide.shapes.add_textbox(left, top, width, height)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()
    for idx, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = bullet
        p.level = 0
        p.font.name = "Microsoft YaHei"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(8)
    return shape


def add_panel(slide, left, top, width, height, fill_rgb=PALETTE["panel"], line_rgb=PALETTE["line"], radius=0.14):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        left,
        top,
        width,
        height,
    )
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.color.rgb = line_rgb
    shape.line.width = Pt(1.25)
    return shape


def add_metric_card(slide, left, top, width, height, title, value, caption):
    add_panel(slide, left, top, width, height, fill_rgb=PALETTE["white"])
    add_textbox(
        slide,
        left + Inches(0.2),
        top + Inches(0.18),
        width - Inches(0.4),
        Inches(0.25),
        title,
        font_size=16,
        color=PALETTE["muted"],
    )
    add_textbox(
        slide,
        left + Inches(0.2),
        top + Inches(0.48),
        width - Inches(0.4),
        Inches(0.42),
        value,
        font_size=26,
        bold=True,
        color=PALETTE["accent_dark"],
    )
    add_textbox(
        slide,
        left + Inches(0.2),
        top + Inches(0.95),
        width - Inches(0.4),
        Inches(0.3),
        caption,
        font_size=11,
        color=PALETTE["muted"],
    )


def add_image(slide, image_path, left, top, width=None, height=None):
    slide.shapes.add_picture(str(image_path), left, top, width=width, height=height)


def add_section_title(slide, title, subtitle=None):
    add_textbox(
        slide,
        Inches(0.55),
        Inches(0.32),
        Inches(8.2),
        Inches(0.42),
        title,
        font_size=28,
        bold=True,
        color=PALETTE["text"],
    )
    slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.55), Inches(0.86), Inches(1.1), Inches(0.06)
    ).fill.solid()
    accent_line = slide.shapes[-1]
    accent_line.fill.fore_color.rgb = PALETTE["accent"]
    accent_line.line.fill.background()
    if subtitle:
        add_textbox(
            slide, Inches(0.55), Inches(0.96), Inches(6.8), Inches(0.3), subtitle, font_size=12, color=PALETTE["muted"]
        )


def add_footer(slide, text="FoodSeg103 / CSDAF / Patent concept"):
    add_textbox(slide, Inches(0.55), Inches(7.0), Inches(4.0), Inches(0.2), text, font_size=9, color=PALETTE["muted"])


def add_architecture_flow(slide):
    y = Inches(2.1)
    h = Inches(0.8)
    boxes = [
        ("Input image", Inches(0.7), Inches(1.45)),
        ("Swin backbone", Inches(2.3), Inches(1.6)),
        ("ASPP on C3", Inches(4.15), Inches(1.45)),
        ("CSDAF", Inches(5.85), Inches(1.45)),
        ("FPN decode", Inches(7.55), Inches(1.45)),
        ("Segmentation", Inches(9.05), Inches(1.45)),
    ]
    for label, left, width in boxes:
        add_panel(slide, left, y, width, h, fill_rgb=PALETTE["white"])
        add_textbox(
            slide,
            left + Inches(0.08),
            y + Inches(0.2),
            width - Inches(0.16),
            Inches(0.28),
            label,
            font_size=17,
            bold=True,
            align=PP_ALIGN.CENTER,
        )

    for idx in range(len(boxes) - 1):
        x1 = boxes[idx][1] + boxes[idx][2]
        x2 = boxes[idx + 1][1]
        conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y + h / 2, x2, y + h / 2)
        conn.line.color.rgb = PALETTE["accent_dark"]
        conn.line.width = Pt(2.0)
        conn.line.end_arrowhead = True

    add_panel(slide, Inches(5.6), Inches(3.45), Inches(2.0), Inches(0.68), fill_rgb=PALETTE["accent_soft"])
    add_textbox(
        slide,
        Inches(5.72),
        Inches(3.62),
        Inches(1.75),
        Inches(0.25),
        "语义 → 细节: 空间注意",
        font_size=14,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_panel(slide, Inches(5.6), Inches(4.36), Inches(2.0), Inches(0.68), fill_rgb=PALETTE["accent_soft"])
    add_textbox(
        slide,
        Inches(5.72),
        Inches(4.53),
        Inches(1.75),
        Inches(0.25),
        "细节 → 语义: 通道注意",
        font_size=14,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    conn1 = slide.shapes.add_connector(MSO_CONNECTOR.ELBOW, Inches(6.85), Inches(3.45), Inches(6.85), Inches(2.9))
    conn1.line.color.rgb = PALETTE["olive"]
    conn1.line.width = Pt(2.0)
    conn1.line.end_arrowhead = True
    conn2 = slide.shapes.add_connector(MSO_CONNECTOR.ELBOW, Inches(6.35), Inches(4.36), Inches(6.35), Inches(2.9))
    conn2.line.color.rgb = PALETTE["olive"]
    conn2.line.width = Pt(2.0)
    conn2.line.end_arrowhead = True


def build_presentation():
    ensure_dirs()

    val_chart = ASSET_DIR / "val_miou_chart.png"
    test_chart = ASSET_DIR / "test_miou_chart.png"
    contact_sheet = ASSET_DIR / "csdaf_contact_sheet.png"

    build_chart(VAL_MIOU, "Validation mIoU Comparison", val_chart)
    build_chart(TEST_MIOU, "Test mIoU Comparison", test_chart)

    vis_images = sorted(VIS_DIR.glob("*.png"))
    if len(vis_images) >= 4:
        selected = vis_images[:4]
    else:
        selected = vis_images
    build_contact_sheet(selected, contact_sheet)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank = prs.slide_layouts[6]

    # Slide 1
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.28)).fill.solid()
    band = slide.shapes[-1]
    band.fill.fore_color.rgb = PALETTE["accent_dark"]
    band.line.fill.background()
    add_textbox(
        slide,
        Inches(0.75),
        Inches(0.85),
        Inches(6.5),
        Inches(1.0),
        "基于双向跨尺度注意融合的\n食物图像语义分割专利方案",
        font_size=26,
        bold=True,
    )
    add_textbox(
        slide,
        Inches(0.78),
        Inches(2.0),
        Inches(5.8),
        Inches(0.55),
        "组会汇报 | CSDAF Patent Concept",
        font_size=16,
        color=PALETTE["accent_dark"],
    )
    add_bullets(
        slide,
        Inches(0.8),
        Inches(2.7),
        Inches(5.5),
        Inches(2.0),
        [
            "面向食物图像分割中的菜品粘连、边界模糊和相似食材混淆",
            "核心模块: 语义引导细节的空间注意 + 细节约束语义的通道注意",
            "当前仓库已有训练日志、测试指标和可视化结果，可直接支撑一版组会展示",
        ],
        font_size=18,
    )
    add_panel(slide, Inches(7.0), Inches(0.9), Inches(5.6), Inches(5.8), fill_rgb=PALETTE["white"])
    if selected:
        add_image(slide, selected[0], Inches(7.2), Inches(1.1), width=Inches(5.2))
    add_textbox(
        slide,
        Inches(7.25),
        Inches(6.15),
        Inches(5.0),
        Inches(0.28),
        "示例结果: Original / GT / Prediction / Overlay",
        font_size=12,
        color=PALETTE["muted"],
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, "Source: champion_csdaf_best.pth + predict_visualize outputs")

    # Slide 2
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "1. 为什么这件专利值得做", "技术问题来自食物场景，而不是泛化分割任务")
    add_panel(slide, Inches(0.6), Inches(1.45), Inches(5.8), Inches(5.15))
    add_bullets(
        slide,
        Inches(0.9),
        Inches(1.82),
        Inches(5.15),
        Inches(3.9),
        [
            "相邻菜品边界粘连，简单拼接式多尺度融合容易把两道菜并成一块。",
            "低层特征保留纹理，但易被餐盘、背景和油渍噪声带偏。",
            "高层特征语义强，但空间分辨率低，常在边缘和细粒度食材上失真。",
            "食物图像更强调边界质量和相似食材的区分，不只是整体 mIoU。",
        ],
        font_size=20,
    )
    add_metric_card(
        slide, Inches(0.95), Inches(5.52), Inches(1.45), Inches(0.92), "关键场景", "3 类", "粘连 / 模糊 / 相似纹理"
    )
    add_metric_card(
        slide, Inches(2.55), Inches(5.52), Inches(1.45), Inches(0.92), "模块目标", "双向", "语义与细节互相约束"
    )
    add_metric_card(
        slide,
        Inches(4.15),
        Inches(5.52),
        Inches(1.45),
        Inches(0.92),
        "专利抓手",
        "结构化",
        "单元边界清晰，便于权利要求",
    )
    add_panel(slide, Inches(6.75), Inches(1.45), Inches(5.95), Inches(5.15), fill_rgb=PALETTE["white"])
    if len(selected) > 1:
        add_image(slide, selected[1], Inches(7.05), Inches(1.8), width=Inches(5.35))
    add_textbox(
        slide,
        Inches(7.05),
        Inches(5.95),
        Inches(5.35),
        Inches(0.38),
        "当前目录中的 CSDAF 推理可视化，可直接作为组会案例页素材。",
        font_size=13,
        color=PALETTE["muted"],
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide)

    # Slide 3
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "2. 当前仓库中的模型定位", "专利关注结构区分度，不只看是否绝对最高分")
    add_panel(slide, Inches(0.65), Inches(1.4), Inches(6.0), Inches(4.55), fill_rgb=PALETTE["white"])
    add_image(slide, val_chart, Inches(0.9), Inches(1.72), width=Inches(5.5))
    add_panel(slide, Inches(6.82), Inches(1.4), Inches(5.85), Inches(4.55), fill_rgb=PALETTE["white"])
    add_image(slide, test_chart, Inches(7.08), Inches(1.72), width=Inches(5.35))
    add_textbox(
        slide,
        Inches(0.9),
        Inches(6.02),
        Inches(11.8),
        Inches(0.58),
        "结论: CSDAF 不是仓库里最高精度模型，但它的模块边界最清楚，适合写成“非对称双向跨尺度注意融合”的专利方案。",
        font_size=18,
        color=PALETTE["accent_dark"],
    )
    add_footer(slide, "Data: model_performance_summary.csv + champion_csdaf_training.log + test evaluation")

    # Slide 4
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "3. 专利创新点", "把分割网络改造成可写权利要求的结构性方案")
    cards = [
        ("创新点 A", "低分辨率语义特征先生成空间注意，去筛选高分辨率细节特征。"),
        ("创新点 B", "高分辨率细节特征再反向生成通道注意，约束低分辨率语义表达。"),
        ("创新点 C", "在同一融合单元内完成双向跨尺度对齐，再交给 FPN 解码。"),
    ]
    for idx, (title, body) in enumerate(cards):
        left = Inches(0.75 + idx * 4.15)
        add_panel(slide, left, Inches(1.95), Inches(3.55), Inches(3.35), fill_rgb=PALETTE["white"])
        badge = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.OVAL, left + Inches(0.18), Inches(2.15), Inches(0.52), Inches(0.52)
        )
        badge.fill.solid()
        badge.fill.fore_color.rgb = PALETTE["accent"]
        badge.line.fill.background()
        add_textbox(
            slide,
            left + Inches(0.34),
            Inches(2.26),
            Inches(0.2),
            Inches(0.2),
            chr(ord("A") + idx),
            font_size=15,
            bold=True,
            color=PALETTE["white"],
            align=PP_ALIGN.CENTER,
        )
        add_textbox(
            slide,
            left + Inches(0.82),
            Inches(2.12),
            Inches(2.3),
            Inches(0.35),
            title,
            font_size=20,
            bold=True,
            color=PALETTE["accent_dark"],
        )
        add_textbox(
            slide,
            left + Inches(0.24),
            Inches(2.72),
            Inches(3.02),
            Inches(1.5),
            body,
            font_size=18,
            color=PALETTE["text"],
        )
    add_panel(
        slide,
        Inches(0.78),
        Inches(5.65),
        Inches(11.9),
        Inches(0.76),
        fill_rgb=PALETTE["accent_soft"],
        line_rgb=PALETTE["accent_soft"],
    )
    add_textbox(
        slide,
        Inches(1.0),
        Inches(5.88),
        Inches(11.3),
        Inches(0.28),
        "关键表述: “低到高的空间引导 + 高到低的通道约束 + 食物场景中的边界/混淆问题”。",
        font_size=17,
        bold=True,
        color=PALETTE["accent_dark"],
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide)

    # Slide 5
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "4. 技术方案与模块结构", "对应代码实现: Swin-L backbone + ASPP + CSDAF + FPN")
    add_panel(slide, Inches(0.62), Inches(1.35), Inches(7.35), Inches(5.65), fill_rgb=PALETTE["white"])
    add_architecture_flow(slide)
    add_panel(slide, Inches(8.15), Inches(1.35), Inches(4.55), Inches(5.65), fill_rgb=PALETTE["white"])
    add_textbox(
        slide,
        Inches(8.45),
        Inches(1.7),
        Inches(3.9),
        Inches(0.35),
        "关键公式",
        font_size=22,
        bold=True,
        color=PALETTE["accent_dark"],
    )
    add_textbox(
        slide,
        Inches(8.48),
        Inches(2.2),
        Inches(3.8),
        Inches(3.8),
        "E_l = G(F_l)\n"
        "A_s = σ(S(Up(E_l)))\n"
        "F_h' = F_h ⊙ A_s\n\n"
        "A_c = σ(W₂δ(W₁GAP(φ_h(F_h))))\n"
        "F_l' = Up(E_l) ⊙ A_c\n\n"
        "F_f = ψ([F_h', F_l'])",
        font_size=20,
        color=PALETTE["text"],
    )
    add_textbox(
        slide,
        Inches(8.48),
        Inches(5.92),
        Inches(3.75),
        Inches(0.55),
        "实现含义: 先语义引导定位，再细节反向过滤语义，最后统一融合解码。",
        font_size=14,
        color=PALETTE["muted"],
    )
    add_footer(slide, "Code: champion_model_csdaf/model.py")

    # Slide 6
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "5. 与常见方案的区别", "专利区分度主要体现在“跨尺度 + 非对称 + 双向”")
    add_panel(slide, Inches(0.72), Inches(1.55), Inches(12.0), Inches(4.85), fill_rgb=PALETTE["white"])
    col_x = [0.95, 3.55, 6.45, 9.4]
    headers = ["方案类型", "特征交互方式", "注意力位置", "对食物场景的意义"]
    for x, header in zip(col_x, headers):
        add_textbox(
            slide,
            Inches(x),
            Inches(1.82),
            Inches(2.25),
            Inches(0.3),
            header,
            font_size=16,
            bold=True,
            color=PALETTE["accent_dark"],
            align=PP_ALIGN.CENTER,
        )
    rows = [
        ("FPN / DeepLab 类", "多尺度聚合，多为单向", "以解码端为主", "能提精度，但难解释边界粘连为什么改善"),
        ("CBAM / 同尺度注意", "同一特征图内部增强", "空间和通道都在单尺度内", "对跨层语义-细节错位处理不足"),
        (
            "本专利 CSDAF",
            "高低分辨率间双向耦合",
            "低→高做空间注意，高→低做通道注意",
            "直接对准菜品边界、相似食材和背景干扰问题",
        ),
    ]
    y = 2.35
    for idx, row in enumerate(rows):
        fill = PALETTE["accent_soft"] if idx == 2 else PALETTE["bg"]
        add_panel(slide, Inches(0.92), Inches(y), Inches(11.6), Inches(1.0), fill_rgb=fill)
        add_textbox(
            slide,
            Inches(1.02),
            Inches(y + 0.18),
            Inches(2.0),
            Inches(0.5),
            row[0],
            font_size=16,
            bold=True,
            color=PALETTE["text"],
        )
        add_textbox(
            slide, Inches(3.35), Inches(y + 0.18), Inches(2.5), Inches(0.5), row[1], font_size=15, color=PALETTE["text"]
        )
        add_textbox(
            slide, Inches(6.2), Inches(y + 0.18), Inches(2.6), Inches(0.5), row[2], font_size=15, color=PALETTE["text"]
        )
        add_textbox(
            slide,
            Inches(9.08),
            Inches(y + 0.12),
            Inches(3.1),
            Inches(0.62),
            row[3],
            font_size=14,
            color=PALETTE["text"],
        )
        y += 1.17
    add_footer(slide)

    # Slide 7
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "6. 定量结果", "已补齐 CSDAF 在 test 集上的结果，可直接作为组会材料")
    add_panel(slide, Inches(0.72), Inches(1.52), Inches(12.0), Inches(4.95), fill_rgb=PALETTE["white"])
    headers = [("Experiment", 0.95), ("Architecture", 2.7), ("Val mIoU", 7.15), ("Test mIoU", 9.05)]
    for text, x in headers:
        add_textbox(
            slide,
            Inches(x),
            Inches(1.78),
            Inches(1.65 if "mIoU" in text else 3.8),
            Inches(0.3),
            text,
            font_size=16,
            bold=True,
            color=PALETTE["accent_dark"],
        )
    row_top = 2.2
    for idx, row in enumerate(RESULT_TABLE):
        fill = PALETTE["accent_soft"] if row[0] == "CSDAF" else PALETTE["bg"]
        add_panel(slide, Inches(0.92), Inches(row_top), Inches(11.6), Inches(0.85), fill_rgb=fill)
        add_textbox(
            slide,
            Inches(1.02),
            Inches(row_top + 0.18),
            Inches(1.45),
            Inches(0.3),
            row[0],
            font_size=15,
            bold=(row[0] == "CSDAF"),
        )
        add_textbox(slide, Inches(2.75), Inches(row_top + 0.12), Inches(4.2), Inches(0.42), row[1], font_size=14)
        add_textbox(
            slide,
            Inches(7.25),
            Inches(row_top + 0.18),
            Inches(1.2),
            Inches(0.3),
            row[2],
            font_size=16,
            bold=True,
            color=PALETTE["accent_dark"] if row[0] == "CSDAF" else PALETTE["text"],
        )
        add_textbox(
            slide,
            Inches(9.15),
            Inches(row_top + 0.18),
            Inches(1.2),
            Inches(0.3),
            row[3],
            font_size=16,
            bold=True,
            color=PALETTE["accent_dark"] if row[0] == "CSDAF" else PALETTE["text"],
        )
        row_top += 0.98
    add_metric_card(
        slide,
        Inches(1.05),
        Inches(5.82),
        Inches(2.05),
        Inches(0.95),
        "CSDAF vs baseline",
        "+0.1691",
        "validation mIoU 增益",
    )
    add_metric_card(
        slide, Inches(3.35), Inches(5.82), Inches(2.05), Inches(0.95), "CSDAF test", "0.4584", "本次重新评估得到"
    )
    add_metric_card(
        slide, Inches(5.65), Inches(5.82), Inches(2.05), Inches(0.95), "mAcc / aAcc", "0.5565 / 0.6958", "test 集"
    )
    add_textbox(
        slide,
        Inches(8.15),
        Inches(5.95),
        Inches(4.15),
        Inches(0.55),
        "解读: 精度并非仓库第一，但结构创新清晰，适合做专利主案，性能足够支撑技术效果。",
        font_size=14,
        color=PALETTE["muted"],
    )
    add_footer(slide, "Data: model_performance_summary.csv + champion_csdaf_training.log + evaluate(test)")

    # Slide 8
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "7. 定性结果", "当前目录中已生成 4 组 CSDAF 可视化，适合直接放组会展示")
    add_panel(slide, Inches(0.68), Inches(1.4), Inches(12.0), Inches(5.6), fill_rgb=PALETTE["white"])
    add_image(slide, contact_sheet, Inches(0.98), Inches(1.72), width=Inches(11.35))
    add_footer(slide, "Images: outputs/patent_ppt_assets/csdaf_vis/*.png")

    # Slide 9
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    add_section_title(slide, "8. 结论与下一步", "组会建议: 先按专利主线推进，再补同骨干消融加强授权把握")
    add_panel(slide, Inches(0.75), Inches(1.6), Inches(5.75), Inches(4.8), fill_rgb=PALETTE["white"])
    add_bullets(
        slide,
        Inches(1.0),
        Inches(2.0),
        Inches(5.1),
        Inches(3.8),
        [
            "当前版本已经能讲清楚技术问题、结构创新和已有实验支撑。",
            "专利主表述建议锁定“低到高空间引导 + 高到低通道约束”。",
            "建议后续补同骨干 no_csdaf / spatial_only / channel_only / full 四组消融。",
        ],
        font_size=20,
    )
    add_panel(slide, Inches(6.75), Inches(1.6), Inches(5.75), Inches(4.8), fill_rgb=PALETTE["white"])
    add_textbox(
        slide,
        Inches(7.05),
        Inches(1.95),
        Inches(2.3),
        Inches(0.35),
        "交付物",
        font_size=21,
        bold=True,
        color=PALETTE["accent_dark"],
    )
    add_bullets(
        slide,
        Inches(7.0),
        Inches(2.45),
        Inches(5.0),
        Inches(2.8),
        ["专利交底书初稿", "权利要求框架和流程图 prompt", "当前 PPT 与可视化图", "后续可补: 消融实验表和边界指标"],
        font_size=18,
    )
    add_panel(
        slide,
        Inches(7.05),
        Inches(5.35),
        Inches(5.0),
        Inches(0.72),
        fill_rgb=PALETTE["accent_soft"],
        line_rgb=PALETTE["accent_soft"],
    )
    add_textbox(
        slide,
        Inches(7.2),
        Inches(5.56),
        Inches(4.7),
        Inches(0.26),
        "建议结论: 作为专利方向可报，重点在“结构区分度”而不是冲榜。",
        font_size=15,
        bold=True,
        color=PALETTE["accent_dark"],
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide)

    prs.save(PPT_PATH)
    return PPT_PATH


if __name__ == "__main__":
    path = build_presentation()
    print(path)
