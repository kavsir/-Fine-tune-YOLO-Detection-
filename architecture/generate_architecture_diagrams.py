"""Generate M32 System Architecture & Compression Flow diagrams (HD PNG + SVG)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent

BG = "#0B1220"
PANEL = "#111A2E"
CARD = "#16223B"
BORDER = "#243554"
GOLD = "#FBBF24"
CYAN = "#38BDF8"
GREEN = "#34D399"
BLUE = "#60A5FA"
VIOLET = "#A78BFA"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"


def _box(ax, x, y, w, h, edge, fill=CARD, lw=1.4, r=0.14, zorder=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.8, rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.35",
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def _header(fig, kicker: str, title: str, subtitle: str):
    fig.text(0.032, 0.945, kicker, color=BLUE, fontsize=10.5, fontweight="bold", ha="left")
    fig.text(0.032, 0.902, title, color=WHITE, fontsize=17.5, fontweight="bold", ha="left")
    fig.text(0.032, 0.865, subtitle, color=MUTED, fontsize=10.8, ha="left")


def draw_end_to_end():
    plt.rcParams["font.family"] = "Arial"
    fig = plt.figure(figsize=(14.4, 7.6), dpi=240, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    _header(
        fig,
        "M32  /  SYSTEM ARCHITECTURE (R027)",
        "Kiến trúc Hệ thống Nhận diện Giao thông M32 (YOLO26 + OpenVINO INT8)",
        "Luồng khép kín từ kiểm định dữ liệu HITL -> Huấn luyện YOLO26 -> Chưng cất & Nén INT8 -> Suy luận GPU/CPU",
    )

    stages = [
        (
            0.42,
            BLUE,
            "1. DỮ LIỆU & HITL PIPELINE",
            [
                ("BDD100K (5.000 ảnh)", "10 lớp chuẩn 0..9 · Khóa Val_300 & Test_300"),
                ("V0–V4 Audit & CVAT HITL", "Chuẩn hóa nhãn, rà soát hộp sai & thiếu"),
                ("V5 Dual-Teacher WBF", "7.066 box sạch (YOLO V4 + RT-DETR-L)"),
                ("V8 SAM2.1 Copy-Paste", "+150 ảnh cụm rider+xe -> 3.506 ảnh train"),
            ],
        ),
        (
            3.86,
            GOLD,
            "2. HUẤN LUYỆN & TỐI ƯU",
            [
                ("Backbone YOLO26l (24.75M)", "86.5 GFLOPs · Head NMS-free · Freeze=0"),
                ("Focaler-Inner-CIoU + KD", "Tăng nét box nhỏ · Feature KD từ V5"),
                ("WiSE-FT Model Soup", "Trộn 70/30 giữ lớp train = 0.7960"),
                ("Top 3 Chính xác cao (.pt)", "#1 V8_best 0.6482 · #2 V5 R=0.844 · #3 V6 ext1k"),
            ],
        ),
        (
            7.30,
            GREEN,
            "3. NÉN NHẸ & TĂNG TỐC",
            [
                ("Cross-Scale KD -> YOLO26s", "V8_lite 9.47M (19.44 MB) · giữ 10/10 lớp"),
                ("NNCF MIXED INT8", "Hiệu chuẩn 100 ảnh train + Fast Bias Corr."),
                ("Bảo vệ Detect Head FP32", "Giữ model.23 FP32 -> bảo toàn train"),
                ("OpenVINO IR (.xml + .bin)", "V8_best 25.3MB (6.1 FPS) · V8_lite 10.1MB (15.1)"),
            ],
        ),
        (
            10.74,
            CYAN,
            "4. SUY LUẬN, MVP & QA",
            [
                ("Portable CLI (src/infer.py)", "Tự nhận GPU (.pt) hoặc CPU (OpenVINO IR)"),
                ("Output Chuẩn hóa Nhóm", "Ảnh dự đoán · YOLO TXT+Conf · JSON API"),
                ("QA Suite (src/eval.py)", "Chấm mAP50-95 / P / R / 10 lớp & FPS thực"),
                ("Hiệu năng Thực nghiệm", "GPU 87–404 FPS | CPU INT8 6.07–15.09 FPS"),
            ],
        ),
    ]

    col_w = 3.16
    for idx, (sx, clr, stitle, items) in enumerate(stages):
        _box(ax, sx, 1.05, col_w, 5.25, clr, fill=PANEL, lw=1.8, r=0.18, zorder=1)
        _box(ax, sx + 0.14, 5.72, col_w - 0.28, 0.44, clr, fill=clr, lw=0, r=0.10, zorder=2)
        ax.text(sx + col_w / 2, 5.94, stitle, color=BG, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=3)

        for j, (hd, sub) in enumerate(items):
            by = 4.62 - j * 1.13
            _box(ax, sx + 0.16, by, col_w - 0.32, 0.92, BORDER, fill=CARD, lw=1.1, r=0.12, zorder=2)
            ax.text(sx + 0.30, by + 0.60, hd, color=WHITE, fontsize=9.8, fontweight="bold", ha="left", va="center", zorder=3)
            ax.text(sx + 0.30, by + 0.26, sub, color=MUTED, fontsize=8.3, ha="left", va="center", zorder=3)
            if j < len(items) - 1:
                _arrow(ax, sx + col_w / 2, by - 0.02, sx + col_w / 2, by - 0.19, color=clr, lw=1.4)

        if idx < len(stages) - 1:
            _arrow(ax, sx + col_w + 0.03, 3.68, sx + col_w + 0.25, 3.68, color=GOLD, lw=2.4)

    _box(ax, 0.42, 0.26, 13.48, 0.56, BORDER, fill=CARD, lw=1.1, r=0.12, zorder=2)
    ax.text(
        7.16,
        0.54,
        "Điểm nổi bật M32:  1 mô hình V8_best (0.6482) vượt ensemble WBF (0.6428)   |   V8_lite OpenVINO INT8 (10.11 MB) nhỏ hơn 5.0× nhưng giữ đủ 10/10 lớp & đạt 15.09 FPS CPU @960px",
        color=GOLD,
        fontsize=9.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=3,
    )

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"01_System_Architecture_EndToEnd.{ext}", facecolor=BG)
    plt.close(fig)


def draw_training_compression():
    plt.rcParams["font.family"] = "Arial"
    fig = plt.figure(figsize=(14.4, 7.6), dpi=240, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    _header(
        fig,
        "M32  /  MODEL DISTILLATION & INT8 COMPRESSION ARCHITECTURE (R027)",
        "Kiến trúc Chưng cất Cross-Scale KD & Lượng tử hóa OpenVINO Mixed-Precision INT8",
        "Nén mô hình theo 2 tầng: (A) Nén kiến trúc Teacher 26l -> Student 26s giữ 10/10 lớp  &  (B) Nén 16-bit -> 8-bit bảo toàn đầu Detect FP32",
    )

    # Top Panel A: Cross-Scale KD
    _box(ax, 0.42, 4.02, 13.56, 2.40, BLUE, fill=PANEL, lw=1.6, r=0.18, zorder=1)
    ax.text(0.68, 6.18, "TẦNG A  ·  CHƯNG CẤT TRI THỨC CROSS-SCALE (TEACHER YOLO26l -> STUDENT YOLO26s)", color=BLUE, fontsize=10.5, fontweight="bold", va="center")

    _box(ax, 0.68, 4.22, 3.65, 1.68, GOLD, fill=CARD, lw=1.5, r=0.14, zorder=2)
    ax.text(2.50, 5.56, "Teacher: V8_best (YOLO26l)", color=GOLD, fontsize=11.0, fontweight="bold", ha="center")
    ax.text(2.50, 5.14, "24.75M params · 86.5 GFLOPs · 50.63 MB", color=WHITE, fontsize=9.2, ha="center")
    ax.text(2.50, 4.76, "Test mAP50-95 = 0.6482 · train = 0.7960", color=CYAN, fontsize=9.0, ha="center")
    ax.text(2.50, 4.40, "Trạng thái: Đóng băng (Frozen Feature Extractor)", color=MUTED, fontsize=8.5, ha="center")

    _box(ax, 4.96, 4.22, 4.10, 1.68, VIOLET, fill=CARD, lw=1.5, r=0.14, zorder=2)
    ax.text(7.01, 5.56, "Cross-Scale Feature Distillation", color=VIOLET, fontsize=11.0, fontweight="bold", ha="center")
    ax.text(7.01, 5.14, "Căn chỉnh 3 tầng đặc trưng P3 / P4 / P5", color=WHITE, fontsize=9.2, ha="center")
    ax.text(7.01, 4.76, "1×1 Conv Projectors + MSE Feature Loss", color=CYAN, fontsize=9.0, ha="center")
    ax.text(7.01, 4.40, "+ Focaler-Inner-CIoU + 3.506 ảnh V8 (22+6 ep)", color=MUTED, fontsize=8.5, ha="center")

    _box(ax, 9.68, 4.22, 4.04, 1.68, GREEN, fill=CARD, lw=1.5, r=0.14, zorder=2)
    ax.text(11.70, 5.56, "Student: V8_lite (YOLO26s + Soup50)", color=GREEN, fontsize=11.0, fontweight="bold", ha="center")
    ax.text(11.70, 5.14, "9.47M (-62%) · 20.8 GFLOPs · 19.44 MB", color=WHITE, fontsize=9.2, ha="center")
    ax.text(11.70, 4.76, "Test = 0.5467 · giữ đủ 10/10 lớp (train 0.348)", color=CYAN, fontsize=9.0, ha="center")
    ax.text(11.70, 4.40, "GPU RTX 4070: 403.6 FPS (b8) · CPU: 11.43 FPS", color=MUTED, fontsize=8.5, ha="center")

    _arrow(ax, 4.36, 5.06, 4.93, 5.06, color=GOLD, lw=2.2)
    _arrow(ax, 9.09, 5.06, 9.65, 5.06, color=GREEN, lw=2.2)

    # Clean bridge between Panel A and Panel B (no text overlap)
    _arrow(ax, 7.20, 3.99, 7.20, 3.47, color=CYAN, lw=2.2)
    _box(ax, 7.45, 3.60, 4.35, 0.28, CYAN, fill=CARD, lw=0.9, r=0.08, zorder=4)
    ax.text(9.62, 3.74, "Đầu vào Tầng B: cả V8_best (.pt) và V8_lite (.pt)", color=CYAN, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=5)

    # Bottom Panel B: OpenVINO + NNCF Mixed-Precision INT8
    _box(ax, 0.42, 0.32, 13.56, 3.12, GREEN, fill=PANEL, lw=1.6, r=0.18, zorder=1)
    ax.text(0.68, 3.18, "TẦNG B  ·  LƯỢNG TỬ HÓA OPENVINO + NNCF MIXED-PRECISION INT8 (TỐI ƯU CPU INTEL i5-14400F)", color=GREEN, fontsize=10.5, fontweight="bold", va="center")

    _box(ax, 0.68, 0.56, 3.25, 2.34, CYAN, fill=CARD, lw=1.4, r=0.14, zorder=2)
    ax.text(2.30, 2.58, "Đầu vào & Hiệu chuẩn", color=CYAN, fontsize=10.6, fontweight="bold", ha="center")
    ax.text(2.30, 2.16, "Checkpoint FP16 (.pt)", color=WHITE, fontsize=9.4, fontweight="bold", ha="center")
    ax.text(2.30, 1.78, "+ 100 ảnh cân bằng lớp từ Train:", color=WHITE, fontsize=8.8, ha="center")
    ax.text(2.30, 1.44, "• 9/9 ảnh train (lớp hiếm #5)", color=MUTED, fontsize=8.5, ha="center")
    ax.text(2.30, 1.14, "• 60 ảnh rider / moto / bicycle", color=MUTED, fontsize=8.5, ha="center")
    ax.text(2.30, 0.80, "0% rò rỉ dữ liệu Val / Test", color=GOLD, fontsize=8.8, fontweight="bold", ha="center")

    _box(ax, 4.58, 1.82, 4.55, 1.08, GREEN, fill=CARD, lw=1.4, r=0.12, zorder=2)
    ax.text(6.85, 2.60, "Backbone & Neck  ->  Nén INT8 (8-bit)", color=GREEN, fontsize=10.2, fontweight="bold", ha="center")
    ax.text(6.85, 2.26, "NNCF MIXED: Weight INT8 đối xứng + Act UINT8 bất đối xứng", color=WHITE, fontsize=8.6, ha="center")
    ax.text(6.85, 1.98, "+ Fast Bias Correction bù sai số lượng tử hóa từng kênh Conv", color=MUTED, fontsize=8.3, ha="center")

    _box(ax, 4.58, 0.56, 4.55, 1.06, GOLD, fill=CARD, lw=1.4, r=0.12, zorder=2)
    ax.text(6.85, 1.32, "Detect Head (model.23)  ->  Giữ nguyên FP32", color=GOLD, fontsize=10.2, fontweight="bold", ha="center")
    ax.text(6.85, 0.98, "NNCF IgnoredScope (28 ops: DFL, Sigmoid, Reshape, Concat)", color=WHITE, fontsize=8.6, ha="center")
    ax.text(6.85, 0.72, "Bảo toàn độ nét tọa độ bounding box & lớp hiếm train", color=MUTED, fontsize=8.3, ha="center")

    _box(ax, 9.78, 0.56, 3.94, 2.34, CYAN, fill=CARD, lw=1.5, r=0.14, zorder=2)
    ax.text(11.75, 2.58, "OpenVINO IR (.xml + .bin)", color=CYAN, fontsize=10.8, fontweight="bold", ha="center")
    ax.text(11.75, 2.10, "1. V8_best INT8: 25.26 MB (-50.1%)", color=GOLD, fontsize=9.4, fontweight="bold", ha="center")
    ax.text(11.75, 1.76, "Test 0.6272 · train 0.7960 · 6.07 FPS CPU (×2.02)", color=WHITE, fontsize=8.5, ha="center")
    ax.text(11.75, 1.24, "2. V8_lite INT8: 10.11 MB (-48.0%)", color=GREEN, fontsize=9.4, fontweight="bold", ha="center")
    ax.text(11.75, 0.88, "Test 0.5385 · 10/10 lớp · 15.09 FPS CPU (×1.40)", color=WHITE, fontsize=8.5, ha="center")

    _arrow(ax, 3.96, 2.18, 4.54, 2.36, color=GREEN, lw=2.0)
    _arrow(ax, 3.96, 1.34, 4.54, 1.10, color=GOLD, lw=2.0)
    _arrow(ax, 9.16, 2.36, 9.75, 2.08, color=GREEN, lw=2.0)
    _arrow(ax, 9.16, 1.10, 9.75, 1.40, color=GOLD, lw=2.0)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"02_Model_Training_Compression_Flow.{ext}", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    draw_end_to_end()
    draw_training_compression()
    print("Generated 01_System_Architecture_EndToEnd & 02_Model_Training_Compression_Flow (PNG + SVG)")
