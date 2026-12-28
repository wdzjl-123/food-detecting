from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "sgde_patent_assets"
NO_CSDAF_VIS_DIR = ROOT / "outputs" / "csdaf_ablation" / "vis" / "no_csdaf"
SGDE_VIS_DIR = ROOT / "outputs" / "csdaf_ablation" / "vis" / "spatial_only"


RESULTS = [
    {
        "config": "no_csdaf",
        "val_mIoU": 0.5045,
        "val_mAcc": 0.6114,
        "val_aAcc": 0.7115,
        "test_mIoU": 0.4624,
        "test_mAcc": 0.5639,
        "test_aAcc": 0.6987,
    },
    {
        "config": "spatial_only",
        "val_mIoU": 0.5016,
        "val_mAcc": 0.6123,
        "val_aAcc": 0.7142,
        "test_mIoU": 0.4698,
        "test_mAcc": 0.5693,
        "test_aAcc": 0.7021,
    },
    {
        "config": "channel_only",
        "val_mIoU": 0.4885,
        "val_mAcc": 0.5989,
        "val_aAcc": 0.7065,
        "test_mIoU": 0.4588,
        "test_mAcc": 0.5627,
        "test_aAcc": 0.6974,
    },
    {
        "config": "full",
        "val_mIoU": 0.4999,
        "val_mAcc": 0.6069,
        "val_aAcc": 0.7071,
        "test_mIoU": 0.4608,
        "test_mAcc": 0.5628,
        "test_aAcc": 0.6971,
    },
]

MAIN_RESULTS = [item for item in RESULTS if item["config"] in {"no_csdaf", "spatial_only"}]


def ensure_dir():
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_tables():
    df_main = pd.DataFrame(MAIN_RESULTS)
    csv_path = OUT_DIR / "sgde_ablation_results.csv"
    xlsx_path = OUT_DIR / "sgde_ablation_results.xlsx"
    md_path = OUT_DIR / "sgde_ablation_results.md"
    df_main.to_csv(csv_path, index=False)
    try:
        df_main.to_excel(xlsx_path, index=False)
    except Exception:
        pass
    with md_path.open("w", encoding="utf-8") as f:
        f.write(df_main.to_markdown(index=False))

    # Keep the full 4-way ablation as a supplementary table for internal reference.
    df_full = pd.DataFrame(RESULTS)
    df_full.to_csv(OUT_DIR / "sgde_ablation_results_full.csv", index=False)
    try:
        df_full.to_excel(OUT_DIR / "sgde_ablation_results_full.xlsx", index=False)
    except Exception:
        pass
    with (OUT_DIR / "sgde_ablation_results_full.md").open("w", encoding="utf-8") as f:
        f.write(df_full.to_markdown(index=False))

    return csv_path, xlsx_path, md_path


def draw_box(ax, x, y, w, h, text, fc="#f8f3eb", ec="#8b6d4a", fontsize=11):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", linewidth=1.5, edgecolor=ec, facecolor=fc
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#2d261f")


def draw_arrow(ax, x1, y1, x2, y2, color="#8b6d4a"):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15, linewidth=1.5, color=color)
    ax.add_patch(arrow)


def generate_logic_diagram():
    fig, ax = plt.subplots(figsize=(14, 8), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#fcfaf6")

    ax.text(0.05, 0.93, "SGDE 逻辑图（跨尺度语义引导细节增强）", fontsize=18, weight="bold", color="#2d261f")
    ax.text(
        0.05, 0.89, "核心逻辑：低分辨率语义特征生成空间注意图，跨尺度增强高分辨率细节特征", fontsize=11, color="#5d5145"
    )

    draw_box(ax, 0.06, 0.70, 0.13, 0.10, "输入食物图像", fc="#fffdf8")
    draw_box(ax, 0.24, 0.70, 0.15, 0.10, "多尺度特征提取网络", fc="#fffdf8")
    draw_box(ax, 0.45, 0.80, 0.18, 0.08, "高分辨率细节特征 F_h", fc="#e9f1fb", ec="#547aa5")
    draw_box(ax, 0.45, 0.62, 0.18, 0.08, "低分辨率语义特征 F_l", fc="#f8ead7", ec="#b57b36")
    draw_box(ax, 0.69, 0.62, 0.17, 0.08, "上下文增强 ASPP", fc="#f8ead7", ec="#b57b36")
    draw_box(ax, 0.69, 0.48, 0.17, 0.08, "上采样 + 通道映射", fc="#f8ead7", ec="#b57b36")
    draw_box(ax, 0.69, 0.34, 0.17, 0.08, "空间注意图 A_s", fc="#fbe1de", ec="#b3554b")
    draw_box(ax, 0.45, 0.34, 0.18, 0.08, "细节增强特征 F_h'", fc="#e9f1fb", ec="#547aa5")
    draw_box(ax, 0.45, 0.18, 0.18, 0.08, "拼接 + 卷积融合 F_f", fc="#f3efe8")
    draw_box(ax, 0.69, 0.18, 0.17, 0.08, "FPN 解码 + 分割头", fc="#fffdf8")
    draw_box(ax, 0.69, 0.05, 0.17, 0.08, "食物图像分割结果", fc="#fffdf8")

    draw_arrow(ax, 0.19, 0.75, 0.24, 0.75)
    draw_arrow(ax, 0.39, 0.75, 0.45, 0.84)
    draw_arrow(ax, 0.39, 0.75, 0.45, 0.66)
    draw_arrow(ax, 0.63, 0.66, 0.69, 0.66)
    draw_arrow(ax, 0.775, 0.62, 0.775, 0.56)
    draw_arrow(ax, 0.775, 0.48, 0.775, 0.42)
    draw_arrow(ax, 0.69, 0.38, 0.63, 0.38)
    draw_arrow(ax, 0.54, 0.80, 0.54, 0.42)
    draw_arrow(ax, 0.54, 0.34, 0.54, 0.26)
    draw_arrow(ax, 0.63, 0.22, 0.69, 0.22)
    draw_arrow(ax, 0.775, 0.18, 0.775, 0.13)

    ax.text(0.06, 0.55, "关键发明点", fontsize=14, weight="bold", color="#2d261f")
    bullets = [
        "1. 由低分辨率语义特征而非细节特征生成空间注意图",
        "2. 空间注意跨尺度作用于高分辨率细节分支",
        "3. 针对食物图像中的菜品粘连、边界模糊和相似纹理混淆",
    ]
    for i, bullet in enumerate(bullets):
        ax.text(0.06, 0.50 - i * 0.06, bullet, fontsize=11, color="#3a332c")

    out = OUT_DIR / "sgde_logic_diagram.png"
    plt.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def generate_result_chart():
    labels = ["no_csdaf", "spatial_only"]
    val_vals = [0.5045, 0.5016]
    test_vals = [0.4624, 0.4698]
    val_macc = [0.6114, 0.6123]
    test_macc = [0.5639, 0.5693]
    colors = ["#c9c1b7", "#cd6839"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=220)
    fig.patch.set_facecolor("#fcfaf6")

    plots = [
        (axes[0, 0], val_vals, "Validation mIoU", 0.49, 0.507),
        (axes[0, 1], test_vals, "Test mIoU", 0.455, 0.473),
        (axes[1, 0], val_macc, "Validation mAcc", 0.60, 0.615),
        (axes[1, 1], test_macc, "Test mAcc", 0.56, 0.571),
    ]

    for ax, vals, title, ymin, ymax in plots:
        bars = ax.bar(labels, vals, color=colors, edgecolor="#4a4037", linewidth=0.8)
        ax.set_ylim(ymin, ymax)
        ax.set_title(title, fontsize=14, weight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", rotation=0)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ymax - ymin) * 0.03,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=10,
                weight="bold",
            )

    fig.suptitle("SGDE 主方案对比结果图", fontsize=18, weight="bold", color="#2d261f")
    fig.text(
        0.5,
        0.02,
        "说明：该图仅围绕 SGDE（spatial_only）与无引导融合 baseline（no_csdaf）展开，不再混入 full/channel_only 结果。",
        ha="center",
        fontsize=11,
        color="#5d5145",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = OUT_DIR / "sgde_ablation_result_chart.png"
    plt.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def generate_metric_table_image():
    df = pd.DataFrame(MAIN_RESULTS)
    fig, ax = plt.subplots(figsize=(12, 2.1), dpi=220)
    ax.axis("off")
    fig.patch.set_facecolor("#fcfaf6")
    tbl = ax.table(cellText=df.round(4).values, colLabels=df.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#8b7b6a")
        if r == 0:
            cell.set_facecolor("#eadcc9")
            cell.set_text_props(weight="bold")
        elif r == 2:
            cell.set_facecolor("#f4e0d6")
        else:
            cell.set_facecolor("#fffdf8")
    out = OUT_DIR / "sgde_ablation_result_table.png"
    plt.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def generate_result_montage():
    no_imgs = sorted(NO_CSDAF_VIS_DIR.glob("*.png"))
    sgde_imgs = sorted(SGDE_VIS_DIR.glob("*.png"))
    if not no_imgs or not sgde_imgs:
        return None

    # same seed/same sampler should produce same basenames
    pairs = []
    sgde_map = {p.name: p for p in sgde_imgs}
    for p in no_imgs:
        if p.name in sgde_map:
            pairs.append((p, sgde_map[p.name]))
    pairs = pairs[:4]
    if not pairs:
        return None

    pil_pairs = [(Image.open(a).convert("RGB"), Image.open(b).convert("RGB"), a.name) for a, b in pairs]
    max_w = max(max(a.width, b.width) for a, b, _ in pil_pairs)
    max_h = max(max(a.height, b.height) for a, b, _ in pil_pairs)
    margin = 24
    header_h = 36
    title_h = 28
    rows = len(pil_pairs)
    canvas = Image.new(
        "RGB", (max_w * 2 + margin * 3, rows * (max_h + header_h) + margin * (rows + 1) + title_h), (252, 250, 246)
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin // 2), "SGDE 结果对比图：左列为 no_csdaf，右列为 spatial_only（SGDE 主方案）", fill=(45, 38, 31)
    )
    for idx, (img_a, img_b, name) in enumerate(pil_pairs):
        y = title_h + margin + idx * (max_h + header_h + margin)
        x1 = margin
        x2 = margin * 2 + max_w
        for x, img, title in [(x1, img_a, "no_csdaf"), (x2, img_b, "spatial_only / SGDE")]:
            frame = Image.new("RGB", (max_w, max_h), (255, 255, 255))
            frame.paste(img.resize((max_w, max_h)))
            canvas.paste(frame, (x, y + header_h))
            draw.rectangle(
                (x - 3, y + header_h - 3, x + max_w + 3, y + header_h + max_h + 3), outline=(143, 119, 92), width=2
            )
            draw.text((x, y), f"{title} | {name}", fill=(58, 49, 41))
    out = OUT_DIR / "sgde_result_montage.png"
    canvas.save(out)
    return out


def main():
    ensure_dir()
    save_tables()
    generate_logic_diagram()
    generate_result_chart()
    generate_metric_table_image()
    generate_result_montage()
    print(OUT_DIR)


if __name__ == "__main__":
    main()
