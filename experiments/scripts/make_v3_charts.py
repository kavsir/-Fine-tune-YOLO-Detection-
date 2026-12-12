"""Generate 5 publication-ready dark-navy PNG comparison charts for M32 V3 (V0 -> V1 -> V2 -> V3 + BDD100K authors)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\build phase1")
V3_JSON = ROOT / "yolo_pilot" / "v3_final_report.json"
OUT_DIR = ROOT / "yolo_pilot" / "report_charts_v3"

BG = "#101827"
CARD = "#19263B"
BORDER = "#34465F"
BORDER_SUB = "#25374C"
SLATE = "#64748B"
BLUE = "#60A5FA"
CYAN = "#38D9D0"
GOLD = "#F8C66A"
GREEN = "#4ADE80"
WHITE = "#F4F7FB"
MUTED = "#A7B9CF"


def _setup_ax(fig, ax):
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=9.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(BORDER)
        ax.spines[sp].set_linewidth(0.8)


def _get_val(ev, model_key, split_key, metric_key):
    d = ev[model_key][split_key]
    if model_key.startswith("V0"):
        return float(d[f"{metric_key}_all10_effective"])
    return float(d[metric_key])


def make_chart_1_progression(ev: dict, out_path: Path):
    """Chart 1: Grouped bars across Test_300, Val_300, ext1000 (V0 -> V1 -> V2 -> V3)."""
    fig, ax = plt.subplots(figsize=(8.2, 4.9), dpi=220)
    _setup_ax(fig, ax)

    groups = [
        "Test_300\n(300 ảnh khóa)",
        "Val_300\n(300 ảnh nhóm)",
        "ext1000\n(1.000 ảnh BDD ngoài)",
    ]
    splits = ["test_300", "val_300", "ext1000"]
    series = [
        ("V0_y26l_960", SLATE, "V0 Pretrained (COCO 8→10 lớp)", MUTED),
        ("V1_y26l_960", BLUE, "V1 Fine-tune (96 ảnh)", WHITE),
        ("V2_y26l_960", CYAN, "V2 Fine-tune (495 ảnh)", WHITE),
        ("V3_y26l_960", GOLD, "V3 Soup70 (3.155 ảnh)", GOLD),
    ]

    x = np.arange(len(groups))
    w = 0.195
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (mk, clr, lbl, txt_clr), off in zip(series, offsets):
        vals = [_get_val(ev, mk, sp, "mAP50_95") for sp in splits]
        bars = ax.bar(x + off, vals, w * 0.92, color=clr, label=lbl, zorder=3)
        for bi, bar in enumerate(bars):
            hv = bar.get_height()
            star = "*" if (mk == "V1_y26l_960" and splits[bi] == "val_300") else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.011,
                f"{hv:.3f}{star}",
                ha="center",
                va="bottom",
                color=txt_clr,
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, color=WHITE, fontsize=9.8, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("mAP50-95 (10 lớp)", color=MUTED, fontsize=9.5)
    ax.yaxis.grid(True, color=BORDER_SUB, linestyle="--", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), frameon=False, labelcolor=WHITE, fontsize=8.3, ncol=2)
    fig.text(
        0.04, 0.02,
        "*V1 đạt 0.643* trên Val_300 do Pre-label Anchoring Bias (chính V1 tạo pre-label cho Val_300).",
        color=MUTED, fontsize=7.6, style="italic",
    )
    fig.suptitle(
        "Tiến triển mAP50-95 (10 lớp): V0 → V1 → V2 → V3 trên 3 bộ đánh giá",
        x=0.04, y=0.98, ha="left", color=WHITE, fontsize=11.4, fontweight="bold",
    )
    fig.tight_layout(rect=[0.01, 0.06, 0.99, 0.88])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_chart_2_perclass_ext1000(ev: dict, out_path: Path):
    """Chart 2: Per-class mAP50-95 on unbiased ext1000 (V0, V1, V2, V3) sorted by V3 score."""
    raw_classes = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
    classes = sorted(raw_classes, key=lambda c: ev["V3_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0), reverse=True)

    v0 = [ev["V0_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]
    v1 = [ev["V1_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]
    v2 = [ev["V2_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]
    v3 = [ev["V3_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]

    fig, ax = plt.subplots(figsize=(8.2, 5.1), dpi=220)
    _setup_ax(fig, ax)
    y = np.arange(len(classes))
    h = 0.20

    ax.barh(y - 1.5 * h, v0, h * 0.9, color=SLATE, label="V0 Pretrained (COCO 8 lớp)", zorder=3)
    ax.barh(y - 0.5 * h, v1, h * 0.9, color=BLUE, label="V1 (96 ảnh)", zorder=3)
    ax.barh(y + 0.5 * h, v2, h * 0.9, color=CYAN, label="V2 (495 ảnh)", zorder=3)
    ax.barh(y + 1.5 * h, v3, h * 0.9, color=GOLD, label="V3 (3.155 ảnh)", zorder=3)

    for idx, (a, b, c_v, d_v) in enumerate(zip(v0, v1, v2, v3)):
        mx = max(a, b, c_v, d_v)
        if classes[idx] == "train":
            ax.text(0.012, idx, "Không có nhãn train trong ext1000", va="center", color=MUTED, fontsize=8.0, style="italic")
        else:
            diff = d_v - c_v
            tag = f" (+{diff*100:.1f}%)" if diff > 0 else ""
            ax.text(mx + 0.010, idx + 0.04, f"{d_v:.3f}", va="center", color=GOLD, fontsize=8.4, fontweight="bold")
            if tag:
                ax.text(mx + 0.068, idx + 0.04, tag, va="center", color=GREEN, fontsize=8.1, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([c + ("*" if c in ("traffic sign", "rider") else "") for c in classes], color=WHITE, fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("mAP50-95 trên 1.000 ảnh BDD100K ngoài (*2 lớp mới không có trong COCO)", color=MUTED, fontsize=8.8)
    ax.xaxis.grid(True, color=BORDER_SUB, linestyle="--", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, labelcolor=WHITE, fontsize=8.2)
    fig.suptitle(
        "mAP50-95 từng lớp trên ext1000 (1.000 ảnh độc lập) — 9/9 lớp có mặt đều tăng vs V2",
        x=0.03, y=0.97, ha="left", color=WHITE, fontsize=10.6, fontweight="bold",
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_chart_3_perclass_test300(ev: dict, out_path: Path):
    """Chart 3: Per-class mAP50 on locked Test_300 (V1, V2, V3) sorted by delta or V3."""
    raw_classes = ["train", "car", "pedestrian", "rider", "traffic light", "bus", "traffic sign", "bicycle", "truck", "motorcycle"]
    v1 = [ev["V1_y26l_960"]["test_300"]["per_class"][c]["mAP50"] for c in raw_classes]
    v2 = [ev["V2_y26l_960"]["test_300"]["per_class"][c]["mAP50"] for c in raw_classes]
    v3 = [ev["V3_y26l_960"]["test_300"]["per_class"][c]["mAP50"] for c in raw_classes]

    fig, ax = plt.subplots(figsize=(8.2, 5.1), dpi=220)
    _setup_ax(fig, ax)
    y = np.arange(len(raw_classes))
    h = 0.25

    ax.barh(y - h, v1, h * 0.9, color=BLUE, label="V1 (96 ảnh)", zorder=3)
    ax.barh(y, v2, h * 0.9, color=CYAN, label="V2 (495 ảnh)", zorder=3)
    ax.barh(y + h, v3, h * 0.9, color=GOLD, label="V3 (3.155 ảnh)", zorder=3)

    for idx, (a, b, c_v) in enumerate(zip(v1, v2, v3)):
        mx = max(a, b, c_v)
        diff = c_v - b
        ax.text(mx + 0.012, idx + 0.04, f"{c_v:.3f}", va="center", color=GOLD, fontsize=8.4, fontweight="bold")
        if diff > 0.0005:
            ax.text(mx + 0.088, idx + 0.04, f"(+{diff*100:.1f}%)", va="center", color=GREEN, fontsize=8.1, fontweight="bold")
        else:
            ax.text(mx + 0.088, idx + 0.04, "(giữ 0.995)", va="center", color=MUTED, fontsize=7.8)

    ax.set_yticks(y)
    ax.set_yticklabels(raw_classes, color=WHITE, fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.24)
    ax.set_xlabel("mAP50 trên Test_300 (300 ảnh khóa của đội · tổng hợp V3 = 0.8586)", color=MUTED, fontsize=8.8)
    ax.xaxis.grid(True, color=BORDER_SUB, linestyle="--", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, labelcolor=WHITE, fontsize=8.4)
    fig.suptitle(
        "mAP50 từng lớp trên Test_300 (V1 → V2 → V3) — 9/9 lớp tăng, rider +26.1% & motorcycle +10.8%",
        x=0.03, y=0.97, ha="left", color=WHITE, fontsize=10.4, fontweight="bold",
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_chart_4_benchmark(ev: dict, out_path: Path):
    """Chart 4: M32 V3 vs V2/V1 vs BDD100K Author Baselines (SysCV/bdd100k-models, 70k train)."""
    rows = [
        ("M32 V3 · Test_300 chuẩn đội (3.155 train)", round(ev["V3_y26l_960"]["test_300"]["mAP50_95"] * 100, 2), GOLD),
        ("Tác giả · ConvNeXt-S Cascade (70k train)", 36.11, BLUE),
        ("Tác giả · Swin-T Cascade (70k train)", 35.95, BLUE),
        ("M32 V3 + TTA · ext1000 ngoài (3.155 train)", round(ev["V3_y26l_960_TTA"]["ext1000"]["mAP50_95"] * 100, 2), GREEN),
        ("M32 V3 · ext1000 ngoài (3.155 train)", round(ev["V3_y26l_960"]["ext1000"]["mAP50_95"] * 100, 2), GOLD),
        ("Tác giả · Faster R-CNN R50 3x (70k train)", 32.51, BLUE),
        ("Tác giả · Faster R-CNN R50 1x (70k train)", 31.04, BLUE),
        ("Tác giả · RetinaNet R50 3x (70k train)", 30.91, BLUE),
        ("M32 V2 · ext1000 ngoài (495 train)", round(ev["V2_y26l_960"]["ext1000"]["mAP50_95"] * 100, 2), CYAN),
        ("Tác giả · RetinaNet R50 1x (70k train)", 28.58, BLUE),
        ("Tác giả · FCOS R50 1x (70k train)", 27.69, BLUE),
        ("M32 V1 · ext1000 ngoài (96 train)", round(ev["V1_y26l_960"]["ext1000"]["mAP50_95"] * 100, 2), SLATE),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=220)
    _setup_ax(fig, ax)
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    y = np.arange(len(rows))

    bars = ax.barh(y, vals, 0.62, color=cols, zorder=3)
    for bar, v, c in zip(bars, vals, cols):
        tc = GOLD if c == GOLD else (GREEN if c == GREEN else WHITE)
        ax.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", color=tc, fontsize=8.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=WHITE, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 72)
    ax.set_xlabel("Box AP / mAP50-95 (%) — 10 lớp BDD100K (V3 dùng 3.155 ảnh = 4,5% dữ liệu tác giả)", color=MUTED, fontsize=8.7)
    ax.xaxis.grid(True, color=BORDER_SUB, linestyle="--", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.suptitle(
        "Đối chiếu mAP50-95 (%) với Model Zoo tác giả BDD100K (SysCV)",
        x=0.03, y=0.97, ha="left", color=WHITE, fontsize=11.0, fontweight="bold",
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_combined_2x2(paths: list[Path], out_path: Path):
    """Assemble all 4 PNG charts into one crisp 1920x1140 dark-navy 2x2 dashboard."""
    W, H = 1920, 1180
    hdr_h = 74
    pad = 18
    cw = (W - pad * 3) // 2
    ch = (H - hdr_h - pad * 3) // 2

    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, W, 6], fill=BLUE)
    try:
        tf = ImageFont.truetype("arialbd.ttf", 26)
        sf = ImageFont.truetype("arial.ttf", 15)
    except Exception:
        tf = ImageFont.load_default()
        sf = tf
    dr.text((24, 14), "M32 · TỔNG HỢP BIỂU ĐỒ SO SÁNH FINE-TUNE YOLO26l (V0 → V1 → V2 → V3)", fill=WHITE, font=tf)
    dr.text((24, 46), "Tập train V3: 3.155 ảnh sạch 100% thủ công (0 rò rỉ)  |  V3 Soup70: Test_300 0.6226 · ext1000 0.3256 (TTA 0.3313) · ~85 FPS", fill=CYAN, font=sf)

    positions = [
        (pad, hdr_h + pad),
        (pad * 2 + cw, hdr_h + pad),
        (pad, hdr_h + pad * 2 + ch),
        (pad * 2 + cw, hdr_h + pad * 2 + ch),
    ]
    for p, (px, py) in zip(paths, positions):
        with Image.open(p) as im:
            resized = im.resize((cw, ch), Image.Resampling.LANCZOS)
        canvas.paste(resized, (px, py))
        dr.rectangle([px, py, px + cw, py + ch], outline=BORDER, width=2)

    canvas.save(out_path, quality=95)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Arial"
    rep = json.loads(V3_JSON.read_text(encoding="utf-8"))
    ev = rep["evaluation"]

    p1 = OUT_DIR / "chart_1_progression_v0_to_v3.png"
    p2 = OUT_DIR / "chart_2_perclass_ext1000_v3.png"
    p3 = OUT_DIR / "chart_3_perclass_test300_v3.png"
    p4 = OUT_DIR / "chart_4_benchmark_authors_v3.png"
    p0 = OUT_DIR / "chart_0_summary_2x2_v3.png"

    make_chart_1_progression(ev, p1)
    make_chart_2_perclass_ext1000(ev, p2)
    make_chart_3_perclass_test300(ev, p3)
    make_chart_4_benchmark(ev, p4)
    make_combined_2x2([p1, p2, p3, p4], p0)

    for p in (p0, p1, p2, p3, p4):
        print(f"Saved: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
