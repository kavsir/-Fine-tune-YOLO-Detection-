"""Generate 8-slide executive presentation on M32's Top 4 Best Models: M32_Top4_Mo_Hinh_Tot_Nhat.pptx."""
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

import build_report_pptx as bp
import build_report_pptx_v8 as bv8

OUT_PPTX = ROOT / "M32_Top4_Mo_Hinh_Tot_Nhat.pptx"
CHART_DIR = PILOT / "report_charts_top5"
COVER_HERO = PILOT / "report_charts_v8" / "cover_v8_hero.jpg"

# Reuse dark-navy theme & helpers from existing builders without modifying them
bp.FOOTER_LEFT = "M32  /  TOP 4 MÔ HÌNH TỐT NHẤT  /  CHÍNH XÁC CAO & TỐC ĐỘ CAO (GPU + CPU)"
bv8.OUT_PPTX = OUT_PPTX

BG = bp.BG
CARD = bp.CARD
CARD_ALT = bp.CARD_ALT
BADGE = bp.BADGE
BORDER = bp.BORDER
BORDER_SUB = bp.BORDER_SUB
BLUE = bp.BLUE
CYAN = bp.CYAN
GOLD = bp.GOLD
RED = bp.RED
WHITE = bp.WHITE
MUTED = bp.MUTED
GREEN = bv8.GREEN
SLATE = bv8.SLATE

# Directly measured CPU FPS (Intel Core i5-14400F, 10 threads, FP32 fused, batch=1, e2e on Test_300)
CPU_FPS_960 = {
    "V8_best": 3.24,
    "V5_best": 3.24,   # identical fused YOLO26l architecture (24.75M)
    "V6_EFL": 3.24,    # identical fused YOLO26l architecture (24.75M)
    "V8_lite": 11.43,
    "V8_nano": 25.73,
}


def load_reports() -> dict:
    return {
        "v5": json.loads((PILOT / "v5_idea1_report.json").read_text(encoding="utf-8")),
        "v6": json.loads((PILOT / "v6_decoupled_ltod_report.json").read_text(encoding="utf-8")),
        "v8a": json.loads((PILOT / "v8a_zero_retrain_report.json").read_text(encoding="utf-8")),
        "lite": json.loads((PILOT / "v8_lite_speed_accuracy_report.json").read_text(encoding="utf-8")),
    }


def make_charts(reps: dict) -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Arial"
    paths = {"cover_hero": COVER_HERO}

    hw_l = reps["lite"]["hardware_benchmark"]

    # 1. Chart 1 (Slide 5): CPU vs GPU FPS comparison (V8_best 26l, V8_lite 26s, V8_nano 26n)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.55), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.15]})
    bv8._style_ax(fig, ax1)
    bv8._style_ax(fig, ax2)

    m_names = ["V8_best\n(26l)", "V8_lite\n(26s)", "V8_nano\n(26n)"]
    cpu_vals = [CPU_FPS_960["V8_best"], CPU_FPS_960["V8_lite"], CPU_FPS_960["V8_nano"]]
    cpu_cols = [f"#{SLATE}", f"#{GREEN}", f"#{CYAN}"]
    xc = np.arange(len(m_names))
    b_cpu = ax1.bar(xc, cpu_vals, 0.52, color=cpu_cols, zorder=3)
    for bar, v in zip(b_cpu, cpu_vals):
        sp_tag = f"{v/cpu_vals[0]:.1f}×" if v > cpu_vals[0] + 0.1 else "1.0×"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.2f}\n({sp_tag})", ha="center", va="bottom",
                 color=f"#{WHITE}", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(m_names, color=f"#{WHITE}", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 32.5)
    ax1.set_ylabel("FPS CPU e2e @960px (i5-14400F)", color=f"#{MUTED}", fontsize=8.3)
    ax1.set_title("Tốc độ CPU thuần (FP32, b=1)", color=f"#{WHITE}", fontsize=9.6, fontweight="bold", pad=8)
    ax1.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)

    gpu_b1 = [
        hw_l["V8_best_26l"]["profiles"]["960"]["b1_fps"],
        hw_l["V8_lite_26s"]["profiles"]["960"]["b1_fps"],
        hw_l["V8_nano_26n"]["profiles"]["960"]["b1_fps"],
    ]
    gpu_b8 = [
        hw_l["V8_best_26l"]["profiles"]["960"]["b8_fps"],
        hw_l["V8_lite_26s"]["profiles"]["960"]["b8_fps"],
        hw_l["V8_nano_26n"]["profiles"]["960"]["b8_fps"],
    ]
    wg = 0.34
    b_g1 = ax2.bar(xc - wg / 2, gpu_b1, wg, color=f"#{BLUE}", label="GPU b=1 (1 luồng)", zorder=3)
    b_g8 = ax2.bar(xc + wg / 2, gpu_b8, wg, color=f"#{GOLD}", label="GPU b=8 (Gom lô)", zorder=3)
    for bar in b_g1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8, f"{bar.get_height():.0f}", ha="center",
                 color=f"#{CYAN}", fontsize=7.4, fontweight="bold")
    for bar in b_g8:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8, f"{bar.get_height():.0f}", ha="center",
                 color=f"#{GOLD}", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(m_names, color=f"#{WHITE}", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0, 545)
    ax2.set_ylabel("FPS GPU FP16 @960px (RTX 4070)", color=f"#{MUTED}", fontsize=8.3)
    ax2.set_title("Tốc độ GPU FP16 (batch=1 vs 8)", color=f"#{WHITE}", fontsize=9.6, fontweight="bold", pad=8)
    ax2.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=False, labelcolor=f"#{WHITE}", fontsize=7.5)

    fig.tight_layout(pad=1.2)
    p1 = CHART_DIR / "chart_1_speed_gpu_cpu.png"
    fig.savefig(p1, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["speed"] = p1

    # 2. Chart 2 (Slide 6): Test_300 (mAP50-95 / P / R) & Speed-Accuracy Pareto Frontier for Top 4 YOLO26 Models
    ev_lite = reps["lite"]["evaluation"]
    ev_v5 = reps["v5"]["evaluation"]
    ev_v6 = reps["v6"]["evaluation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45), dpi=220, gridspec_kw={"width_ratios": [1.10, 1.0]})
    bv8._style_ax(fig, ax1)
    bv8._style_ax(fig, ax2)

    m4 = [
        ("V8_best\n(26l)", ev_lite["V8_best_26l@960"]["test_300"]),
        ("V5_best\n(26l)", ev_v5["V5_best"]["test_300"]),
        ("V6_EFL\n(26l)", ev_v6["V6_EFL_win"]["test_300"]),
        ("V8_lite\n(26s)", ev_lite["V8_lite_26s@960"]["test_300"]),
    ]
    x3 = np.arange(len(m4))
    w3 = 0.24
    b_map = ax1.bar(x3 - w3, [d["mAP50_95"] for _, d in m4], w3, color=f"#{GOLD}", label="mAP50-95", zorder=3)
    b_pre = ax1.bar(x3, [d["precision"] for _, d in m4], w3, color=f"#{CYAN}", label="Precision", zorder=3)
    b_rec = ax1.bar(x3 + w3, [d["recall"] for _, d in m4], w3, color=f"#{BLUE}", label="Recall", zorder=3)
    for bars, clr in [(b_map, GOLD), (b_pre, CYAN), (b_rec, WHITE)]:
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.012, f"{hv:.2f}", ha="center", va="bottom",
                     color=f"#{clr}", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x3)
    ax1.set_xticklabels([n for n, _ in m4], color=f"#{WHITE}", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel("Điểm chuẩn trên Test_300 (@960px)", color=f"#{MUTED}", fontsize=8.6)
    ax1.set_title("So sánh 3 chỉ số chuẩn (mAP50-95 · Precision · Recall)", color=f"#{WHITE}", fontsize=9.8, fontweight="bold", pad=8)
    ax1.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=False, labelcolor=f"#{WHITE}", fontsize=7.8, ncol=3)

    # Right subplot: Pareto Frontier (X = CPU FPS @960, Y = ext1000 mAP50-95) with non-overlapping data-coord callouts
    pts = [
        ("V6_EFL (26l)", CPU_FPS_960["V6_EFL"], ev_v6["V6_EFL_win"]["ext1000"]["mAP50_95"], 86.5, CYAN, (7.0, 0.3515)),
        ("V8_best (26l)", CPU_FPS_960["V8_best"], ev_lite["V8_best_26l@960"]["ext1000"]["mAP50_95"], 86.5, GOLD, (7.8, 0.3375)),
        ("V5_best (26l)", CPU_FPS_960["V5_best"], ev_v5["V5_best"]["ext1000"]["mAP50_95"], 86.5, BLUE, (8.6, 0.3255)),
        ("V8_lite (26s)", CPU_FPS_960["V8_lite"], ev_lite["V8_lite_26s@960"]["ext1000"]["mAP50_95"], 20.8, GREEN, (14.2, 0.3145)),
        ("V8_nano (26n, ref)", CPU_FPS_960["V8_nano"], ev_lite["V8_nano_26n@960"]["ext1000"]["mAP50_95"], 5.4, SLATE, (17.2, 0.2915)),
    ]
    for lbl, fx, ey, gf, clr, (tx, ty) in pts:
        ax2.scatter(fx, ey, s=gf * 4.2 + 45, color=f"#{clr}", edgecolors=f"#{WHITE}", linewidth=1.1, zorder=4)
        t_clr = f"#{clr if clr != SLATE else MUTED}"
        ax2.annotate(
            f"{lbl} ({fx:.1f} FPS · {ey:.4f})",
            xy=(fx, ey),
            xytext=(tx, ty),
            textcoords="data",
            va="center",
            color=t_clr,
            fontsize=7.3,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=t_clr, lw=0.8, shrinkA=2, shrinkB=4),
        )
    # Frontier line connecting Pareto-optimal models (V6_EFL -> V8_lite -> V8_nano)
    p_fx = [CPU_FPS_960["V6_EFL"], CPU_FPS_960["V8_lite"], CPU_FPS_960["V8_nano"]]
    p_ey = [ev_v6["V6_EFL_win"]["ext1000"]["mAP50_95"], ev_lite["V8_lite_26s@960"]["ext1000"]["mAP50_95"], ev_lite["V8_nano_26n@960"]["ext1000"]["mAP50_95"]]
    ax2.plot(p_fx, p_ey, linestyle="--", color=f"#{GOLD}", linewidth=1.2, alpha=0.75, zorder=2, label="Biên Pareto")
    ax2.set_xlim(0.5, 28.5)
    ax2.set_ylim(0.245, 0.365)
    ax2.set_xlabel("Tốc độ CPU e2e @960px (FPS · càng cao càng nhanh)", color=f"#{MUTED}", fontsize=8.5)
    ax2.set_ylabel("ext1000 mAP50-95 (tổng quát ngoài tập)", color=f"#{MUTED}", fontsize=8.5)
    ax2.set_title("Đường biên đánh đổi Tốc độ CPU vs Tổng quát ext1000", color=f"#{WHITE}", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", frameon=False, labelcolor=f"#{GOLD}", fontsize=7.8)

    fig.tight_layout(pad=1.3)
    p3 = CHART_DIR / "chart_3_metrics_pareto.png"
    fig.savefig(p3, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["pareto"] = p3

    return paths


def build_deck():
    reps = load_reports()
    charts = make_charts(reps)
    media_store: dict[str, bytes] = {}
    slides: list[bp.SlideBuilder] = []
    N = 8

    ev_lite = reps["lite"]["evaluation"]
    hw_l = reps["lite"]["hardware_benchmark"]
    op_v8a = reps["v8a"]["operating_point"]

    v8 = ev_lite["V8_best_26l@960"]
    v5 = reps["v5"]["evaluation"]["V5_best"]
    wbf = reps["v5"]["evaluation"]["WBF_V5_RTDETR"]
    v6 = reps["v6"]["evaluation"]["V6_EFL_win"]
    v8s = ev_lite["V8_lite_26s@960"]
    v8n = ev_lite["V8_nano_26n@960"]
    v5_f1 = op_v8a["V5_best"]["test_300"]["at_tuned_thr"]["macro_f1"]

    # --- SLIDE 1: COVER ---
    s = bp.SlideBuilder(1, N)
    s.textbox(0.72, 0.52, 9.5, 0.35, [("M32  /  MODEL PORTFOLIO  /  TOP 4 MÔ HÌNH TỐT NHẤT", 13.5, BLUE, True)], spc=180)
    s.textbox(0.72, 1.15, 7.0, 2.05, [("Top 4 Mô hình", 43, WHITE, True), ("YOLO Tốt Nhất", 43, WHITE, True)], line_pct=106)
    s.textbox(0.74, 3.30, 6.7, 0.72, [("Từ nhóm chính xác cao (V8 · V5 · V6) đến nhóm nhẹ tốc độ cao trên GPU & CPU (V8_lite — nhận diện đủ 10/10 lớp).", 16.0, MUTED, False)], line_pct=124)
    s.rect(0.74, 4.30, 3.05, 0.42, fill=BADGE, border=BORDER, border_pt=0.8)
    s.textbox(0.74, 4.34, 3.05, 0.34, [("YOLO26l (24.75M) · YOLO26s (9.47M)", 11, CYAN, True)], align="ctr", valign="ctr", spc=60)
    s.rect(3.95, 4.30, 3.05, 0.42, fill=BADGE, border=BORDER, border_pt=0.8)
    s.textbox(3.95, 4.34, 3.05, 0.34, [("RTX 4070 FP16 · i5-14400F CPU", 11, BLUE, True)], align="ctr", valign="ctr", spc=50)

    s.rect(7.72, 1.12, 4.96, 4.82, fill=CARD, border=BORDER, border_pt=1.0)
    s.rect(7.72, 1.12, 4.96, 0.06, fill=GOLD, border=GOLD, border_pt=0)
    s.textbox(7.90, 1.26, 4.60, 0.30, [("MINH HỌA NHẬN DIỆN · M32 TEST_300", 10.5, GOLD, True)], spc=60)
    s.image(charts["cover_hero"], 7.88, 1.62, 4.64, 2.66, media_store)
    for idx, (val, lbl, clr) in enumerate([
        (f"{v8['test_300']['mAP50_95']:.4f}", "V8_best mAP50-95", GOLD),
        (f"{v5['test_300']['recall']:.4f}", "V5_best Recall (T)", CYAN),
        (f"{CPU_FPS_960['V8_lite']:.2f} FPS", "V8_lite CPU @960", GREEN),
    ]):
        kx = 7.88 + idx * 1.57
        s.rect(kx, 4.44, 1.48, 1.32, fill=CARD_ALT, border=BORDER_SUB, border_pt=0.8)
        s.textbox(kx + 0.04, 4.56, 1.40, 1.10, [(val, 16.8, clr, True), (lbl, 9.3, MUTED, False)], align="ctr", line_pct=122, para_spc_pt=6)
    s.line(0.72, 6.32, 12.68, 6.32, color=BORDER, pt=1.0)
    s.textbox(0.72, 6.46, 11.9, 0.38, [("Nhóm M32:  Long  •  Phong  •  Thành  •  Thúy  •  An     |     Cập nhật: 12/12/2026", 13.5, MUTED, False)])
    slides.append(s)

    # --- SLIDE 2: EXECUTIVE OVERVIEW OF TOP 4 ---
    s = bp.SlideBuilder(2, N)
    s.header_footer("01 / TỔNG QUAN DANH MỤC", "4 mô hình tốt nhất theo 2 nhóm mục tiêu", "3 bản YOLO26l (24.75M) cho độ chính xác tối đa & V8_lite (9.47M) cân bằng tốc độ cao GPU/CPU, phát hiện đủ 10/10 lớp.")
    s.kpi_card(0.64, 1.78, 2.86, 1.42, GOLD, f"{v8['test_300']['mAP50_95']:.4f}", "#1 V8_best (Test mAP)", f"P={v8['test_300']['precision']:.4f} · vượt WBF (0.6428)")
    s.kpi_card(3.70, 1.78, 2.86, 1.42, BLUE, f"{v5['test_300']['recall']:.4f}", "#2 V5_best (Test Recall)", f"Val đỉnh {v5['val_300']['mAP50_95']:.4f} · F1@thr {v5_f1:.4f}")
    s.kpi_card(6.76, 1.78, 2.86, 1.42, CYAN, f"{v6['ext1000']['mAP50_95']:.4f}", "#3 V6_EFL (ext1000)", f"Test P={v6['test_300']['precision']:.4f} · giữ train 0.7960")
    s.kpi_card(9.82, 1.78, 2.86, 1.42, GREEN, f"{CPU_FPS_960['V8_lite']:.2f} FPS", "#4 V8_lite (CPU @960)", f"9.47M (-62%) · GPU b8 {hw_l['V8_lite_26s']['profiles']['960']['b8_fps']:.0f} FPS")

    rows_ov = [
        ["Hạng & Tên", "Kiến trúc · Tham số", "File trọng số (.pt)", "Thế mạnh nổi bật", "Phù hợp nhất khi"],
        [("1 · V8_best", GOLD, True), "YOLO26l · 24.75M", "M32_V8_best_yolo26.pt", f"Test {v8['test_300']['mAP50_95']:.4f} · P {v8['test_300']['precision']:.4f}", "Có GPU, cần chính xác nhất"],
        [("2 · V5_best", BLUE, True), "YOLO26l · 24.75M", "M32_V5_best_yolo26.pt", f"R {v5['test_300']['recall']:.4f} · F1@thr {v5_f1:.4f}", "Ưu tiên không bỏ sót vật thể"],
        [("3 · V6_EFL", CYAN, True), "YOLO26l · 24.75M", "M32_V6_decoupled_best_yolo26.pt", f"ext1000 đỉnh {v6['ext1000']['mAP50_95']:.4f}", "Dữ liệu ngoài tập, nhiều biến thiên"],
        [("4 · V8_lite", GREEN, True), "YOLO26s · 9.47M", "M32_V8_lite_yolo26s.pt", f"CPU 11.43 FPS · 10/10 lớp (train 0.35)", "Chạy CPU / edge, cân bằng nhẹ"],
    ]
    s.grid_table(0.64, 3.44, [1.58, 1.88, 3.10, 2.76, 2.72], [0.48] + [0.64] * 4, rows_ov, aligns=["l", "ctr", "l", "l", "l"], font_pt=10.8)
    slides.append(s)

    # --- SLIDE 3: #1 V8_BEST ---
    s = bp.SlideBuilder(3, N)
    s.header_footer("02 / NHÓM CHÍNH XÁC CAO", "#1 · V8_best (M32_V8_best_yolo26.pt · 24.75M)", "Đỉnh cao đơn mô hình toàn dự án: Light SAM2.1 Copy-Paste + Freeze=0 + Feature KD + Soup30.")
    cards_1 = [
        ("Test_300 mAP50-95", GOLD, [("Chuẩn nhóm", f"{v8['test_300']['mAP50_95']:.4f} (mAP50: {v8['test_300']['mAP50']:.4f})"), ("So sánh", "+1.04% vs V5 · > WBF (0.6428)")], "Kỷ lục đơn mô hình"),
        ("Precision / Recall", CYAN, [("Precision (T)", f"{v8['test_300']['precision']:.4f} (ít báo giả nhất)"), ("Recall (T)", f"{v8['test_300']['recall']:.4f} · F1 {v8['test_300']['f1']:.4f}")], "Sạch FP nhất dự án"),
        ("4 lớp yếu & ext1k", GREEN, [("ext1000", f"{v8['ext1000']['mAP50_95']:.4f} (P {v8['ext1000']['precision']:.3f}/R {v8['ext1000']['recall']:.3f})"), ("Test yếu", "rid 0.480 · mot 0.457 · bic 0.472")], "Giữ nguyên train 0.7960"),
        ("Tốc độ & Cấu hình", BLUE, [("GPU RTX 4070", ".val 87–89 FPS · b8 174.2 FPS"), ("CPU i5-14400F", "3.24 FPS @960 · 6.47 FPS @640")], "50.63 MB · 86.5 GFLOPs"),
    ]
    for i, (hd, clr, items, res) in enumerate(cards_1):
        bv8.spec_card(s, 0.64 + i * 3.09, 1.82, 2.84, 2.46, clr, hd, items, result_line=res, head_pt=13.0, body_pt=10.8)

    bv8.rich_callout(s, 0.64, 4.50, 5.90, 2.26, GOLD, "Công thức huấn luyện tạo đột phá", [
        ("Light Copy-Paste (150 ảnh)", "Cắt-dán cụm (rider + xe) bằng SAM2.1 đúng mặt đường, tối đa 3×/mẫu"),
        ("Freeze=0 + Mosaic 0.5 + KD", "Mở toàn mạng tách ranh giới rider↔ped + Feature KD (V5) + Soup 70/30"),
    ], head_pt=13.4, body_pt=11.4, para_spc_pt=9)
    bv8.rich_callout(s, 6.78, 4.50, 5.90, 2.26, CYAN, "Lý do chốt #1 cho triển khai có GPU", [
        ("1 mạng thắng 2 mạng", "Vượt cả WBF(V5 + RT-DETR) 0.6428 mà chạy nhanh gấp ~3× (11.2 ms vs 35.8 ms)"),
        ("Dư địa tăng Recall", "Có thể hạ nhẹ ngưỡng lớp hiếm nếu muốn ưu tiên độ phủ như V5"),
    ], head_pt=13.4, body_pt=11.4, para_spc_pt=9)
    slides.append(s)

    # --- SLIDE 4: #2 V5_BEST & #3 V6_EFL ---
    s = bp.SlideBuilder(4, N)
    s.header_footer("02 / NHÓM CHÍNH XÁC CAO", "#2 V5_best & #3 V6_EFL · Hai ứng viên chuyên biệt (24.75M)", "Bổ trợ cho V8_best khi ưu tiên độ nhạy (Recall/F1) hoặc tổng quát hóa dữ liệu ngoài (ext1000).")
    bv8.rich_callout(s, 0.64, 1.84, 5.90, 4.88, BLUE, "#2 · V5_best (M32_V5_best_yolo26.pt)", [
        ("Dual-Teacher WBF", "7.066 box sạch (6.973 đồng thuận YOLO V4 + RT-DETR + 93 solo >=0.80)"),
        ("Focaler-Inner-CIoU + KD", "Co box lõi 0.75 giúp nét vật nhỏ + Feature KD bám V4 (dis 4.0→2.0)"),
        ("Cross-Run Soup 70/30", "70% V4 + 30% V5 cứu train 0.265→0.7960, lập đỉnh Val_300 = 0.5878"),
        ("Thế mạnh triển khai", f"Recall cao nhất ({v5['test_300']['recall']:.4f}), chỉnh ngưỡng đạt Macro-F1 đỉnh {v5_f1:.4f}"),
    ], head_pt=14.0, body_pt=11.5, para_spc_pt=9.5,
                     footer_bar=f"Test: mAP={v5['test_300']['mAP50_95']:.4f} | P={v5['test_300']['precision']:.4f} | R={v5['test_300']['recall']:.4f} | WBF+RT={wbf['test_300']['mAP50_95']:.4f}")
    bv8.rich_callout(s, 6.78, 1.84, 5.90, 4.88, CYAN, "#3 · V6_EFL (M32_V6_decoupled_best_yolo26.pt)", [
        ("Decoupled Training", "Khóa backbone+neck (freeze=23, giữ BN .eval()), chỉ mở Detect head"),
        ("Equalized Focal Loss", "CVPR 2022: giảm phạt easy-neg từ nền/car, giữ phạt nghiêm hard-neg"),
        ("WiSE-FT Soup 50/50", "Trộn 50% V5 + 50% V6 giữ vững tàu hỏa (train = 0.7960) & lớp mạnh"),
        ("Thế mạnh triển khai", f"Đỉnh ext1000 ({v6['ext1000']['mAP50_95']:.4f}); khi ghép RT-DETR WBF bicycle đạt 0.5146"),
    ], head_pt=14.0, body_pt=11.5, para_spc_pt=9.5,
                     footer_bar=f"ext1000={v6['ext1000']['mAP50_95']:.4f} | Test: mAP={v6['test_300']['mAP50_95']:.4f} | P={v6['test_300']['precision']:.4f} | R={v6['test_300']['recall']:.4f}")
    slides.append(s)

    # --- SLIDE 5: #4 V8_LITE (YOLO26s) ---
    s = bp.SlideBuilder(5, N)
    s.header_footer("03 / NHÓM NHẸ & TỐC ĐỘ CAO", "#4 · V8_lite (YOLO26s · 9.47M): Cân bằng tốt nhất cho GPU & CPU", "Nhỏ hơn 2.61× tham số, nhẹ hơn 4.16× GFLOPs nhưng giữ 91.8% độ tổng quát ngoài tập của V8_best.")
    s.image(charts["speed"], 0.64, 1.82, 7.35, 4.88, media_store)
    bv8.rich_callout(s, 8.18, 1.82, 4.50, 2.34, GREEN, "Kiến trúc & Chưng cất từ V8_best", [
        ("Gọn nhẹ 19.44 MB", "9.47M tham số · 20.78 GFLOPs (chạy giữ đầu NMS-free YOLO26)"),
        ("Cross-Scale KD", "Thầy V8_best (26l) kèm 22+6 epoch trên đúng 3.506 ảnh V8 + Soup50"),
    ], head_pt=13.0, body_pt=11.2, para_spc_pt=8)
    bv8.rich_callout(s, 8.18, 4.34, 4.50, 2.36, GOLD, "Hiệu quả GPU & CPU thực tế", [
        ("10/10 lớp @960", f"mAP={v8s['test_300']['mAP50_95']:.4f} (R={v8s['test_300']['recall']:.4f}, train=0.348, moto=0.489) · ext1k={v8s['ext1000']['mAP50_95']:.4f}"),
        ("CPU i5-14400F (b=1)", "11.43 FPS @960 (3.53× V8_best) · 21.40 FPS @640 (Val 0.4742)"),
        ("GPU RTX 4070", "128–222 FPS (.val) · 403.6 FPS (batch=8) · 48.8 FPS (batch=1)"),
    ], head_pt=13.0, body_pt=10.8, para_spc_pt=7)
    slides.append(s)

    # --- SLIDE 6: TRADE-OFF PARETO ---
    s = bp.SlideBuilder(6, N)
    s.header_footer("04 / PHÂN TÍCH ĐÁNH ĐỔI", "So sánh 3 chỉ số chuẩn & Đường biên Pareto (Tốc độ vs Chính xác)", "Không cần đánh đổi tất cả: V8_lite giảm 62% tham số & tăng 3.5× tốc độ CPU nhưng giữ 91.8% ext1000.")
    s.image(charts["pareto"], 0.64, 1.78, 12.04, 4.55, media_store)
    s.textbox(0.64, 6.42, 12.04, 0.42, [[
        ("Chốt biên Pareto: ", 11.6, GOLD, True),
        (f"Cần đỉnh chính xác chọn V8_best ({v8['test_300']['mAP50_95']:.4f}) · Cần CPU/Edge chọn V8_lite ({CPU_FPS_960['V8_lite']:.2f} FPS, ext1k {v8s['ext1000']['mAP50_95']:.4f}) · V8_nano ({v8n['test_300']['mAP50_95']:.4f}) chỉ hợp máy rất yếu.", 11.2, WHITE, False),
    ]])
    slides.append(s)

    # --- SLIDE 7: FULL COMPARISON TABLE ---
    s = bp.SlideBuilder(7, N)
    s.header_footer("05 / BẢNG ĐỐI CHIẾU TỔNG HỢP", "Bảng thông số đầy đủ của Top 4 mô hình (@ 960 px)", "Đo đồng bộ trên RTX 4070 (FP16) & CPU Intel i5-14400F (FP32, batch=1, e2e). Tất cả đều phát hiện đủ 10/10 lớp.")
    rows_cmp = [
        ["Mô hình", "Params / GFLOPs", "Test mAP50-95", "Precision (T)", "Recall (T)", "Val mAP", "ext1k mAP", "GPU (.val / b8)", "CPU @960"],
        [("1 · V8_best (26l)", GOLD, True), "24.75M / 86.5", (f"{v8['test_300']['mAP50_95']:.4f}", GOLD, True), (f"{v8['test_300']['precision']:.4f}", GOLD, True), f"{v8['test_300']['recall']:.4f}", f"{v8['val_300']['mAP50_95']:.4f}", f"{v8['ext1000']['mAP50_95']:.4f}", "87–89 / 174", "3.24 FPS"],
        [("2 · V5_best (26l)", BLUE, True), "24.75M / 86.5", f"{v5['test_300']['mAP50_95']:.4f}", f"{v5['test_300']['precision']:.4f}", (f"{v5['test_300']['recall']:.4f}", GREEN, True), (f"{v5['val_300']['mAP50_95']:.4f}", CYAN, True), f"{v5['ext1000']['mAP50_95']:.4f}", "~88 / ~174", "~3.24 FPS"],
        [("3 · V6_EFL (26l)", CYAN, True), "24.75M / 86.5", f"{v6['test_300']['mAP50_95']:.4f}", f"{v6['test_300']['precision']:.4f}", f"{v6['test_300']['recall']:.4f}", f"{v6['val_300']['mAP50_95']:.4f}", (f"{v6['ext1000']['mAP50_95']:.4f}", CYAN, True), "~88 / ~174", "~3.24 FPS"],
        [("4 · V8_lite (26s)", GREEN, True), ("9.47M / 20.8", GREEN, True), f"{v8s['test_300']['mAP50_95']:.4f}", f"{v8s['test_300']['precision']:.4f}", (f"{v8s['test_300']['recall']:.4f}", GREEN, True), f"{v8s['val_300']['mAP50_95']:.4f}", f"{v8s['ext1000']['mAP50_95']:.4f}", ("128–222 / 404", GREEN, True), ("11.43 FPS", GREEN, True)],
        ["Tham chiếu: V8_nano", "2.39M / 5.4", f"{v8n['test_300']['mAP50_95']:.4f}", f"{v8n['test_300']['precision']:.4f}", f"{v8n['test_300']['recall']:.4f}", f"{v8n['val_300']['mAP50_95']:.4f}", f"{v8n['ext1000']['mAP50_95']:.4f}", "197–258 / 466", ("25.73 FPS", GOLD, True)],
    ]
    s.grid_table(0.64, 1.88, [1.96, 1.44, 1.24, 1.24, 1.12, 1.06, 1.14, 1.56, 1.28], [0.48] + [0.62] * 5, rows_cmp,
                 aligns=["l"] + ["ctr"] * 8, font_pt=10.6)
    s.textbox(0.64, 6.38, 12.0, 0.45, [("Tham chiếu ghép 2 nhánh WBF(V5 + RT-DETR-L): Test 0.6428 / R 0.8472 / ~28 FPS GPU. V5_best & V6_EFL dùng chung kiến trúc YOLO26l với V8_best nên tốc độ đồng nhất.", 10.5, MUTED, False)])
    slides.append(s)

    # --- SLIDE 8: DEPLOYMENT MATRIX & NEXT STEPS ---
    s = bp.SlideBuilder(8, N)
    s.header_footer("06 / KHUYẾN NGHỊ CHỌN MÔ HÌNH", "Hướng dẫn chọn đúng mô hình theo phần cứng & bài toán", "Cả 4 mô hình đều giữ trọn 10/10 lớp — chọn theo ngân sách GPU/CPU và ưu tiên Precision hay Recall.")
    cards_end = [
        ("1 · Có GPU, cần ĐỈNH", GOLD, [("Chọn", "M32_V8_best_yolo26.pt"), ("Thông số", "Test 0.6482 · P 0.8478")], "Chính xác số #1"),
        ("2 · Ưu tiên ÍT BỎ SÓT", BLUE, [("Chọn", "M32_V5_best_yolo26.pt"), ("Thông số", f"R 0.8440 · F1@thr {v5_f1:.4f}")], "Nhạy & F1 đỉnh"),
        ("3 · Dữ liệu ngoài tập", CYAN, [("Chọn", "M32_V6_decoupled_best_yolo26.pt"), ("Thông số", f"ext1k {v6['ext1000']['mAP50_95']:.4f} · train 0.796")], "Tổng quát nhất"),
        ("4 · Chạy CPU / Edge", GREEN, [("Chọn", "M32_V8_lite_yolo26s.pt"), ("Thông số", "11.4 FPS CPU · ext1k 0.309")], "Nhẹ 9.47M · 10/10 lớp"),
    ]
    for i, (hd, clr, items, res) in enumerate(cards_end):
        bv8.spec_card(s, 0.64 + i * 3.09, 1.84, 2.84, 2.40, clr, hd, items, result_line=res, head_pt=12.8, body_pt=10.8)

    bv8.rich_callout(s, 0.64, 4.48, 5.90, 2.28, CYAN, "Tối ưu tốc độ & độ nhạy không cần train lại", [
        ("Export tăng tốc 2×", "Dùng OpenVINO (cho CPU Intel) hoặc TensorRT FP16 (cho GPU RTX/Jetson)"),
        ("Tune ngưỡng từng lớp", "Giữ Precision cao cho xe hơi, hạ nhẹ ngưỡng cho rider/moto/bicycle"),
    ], head_pt=13.2, body_pt=11.4, para_spc_pt=9)
    bv8.rich_callout(s, 6.78, 4.48, 5.90, 2.28, GOLD, "Hướng nâng cấp tiếp theo (Phase 4)", [
        ("Khắc phục 4 lớp yếu", "Nạp thêm ảnh thật cho rider/moto/bicycle/train để kéo YOLO26s lên 0.60+"),
        ("Chưng cất dài hơn", "Train YOLO26s từ 45–60 epoch giúp hấp thụ đủ tri thức từ thầy V8_best"),
    ], head_pt=13.2, body_pt=11.4, para_spc_pt=9)
    slides.append(s)

    bv8.package_pptx(slides, media_store)

    # Automated XML/rels + text-density verification
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    with zipfile.ZipFile(OUT_PPTX, "r") as zchk:
        slide_entries = sorted(
            [n for n in zchk.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")],
            key=lambda n: int(n.split("slide")[-1].split(".")[0]),
        )
        for name in zchk.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zchk.read(name))
        print(f"Verified XML/rels OK | Slides={len(slide_entries)} | Images={len(media_store)} | Size={OUT_PPTX.stat().st_size:,} bytes -> {OUT_PPTX}")
        for s_entry in slide_entries:
            root = ET.fromstring(zchk.read(s_entry))
            paras = ["".join((t.text or "") for t in p.findall(".//a:t", ns)).strip() for p in root.findall(".//a:p", ns)]
            paras = [p for p in paras if p]
            words = sum(len(p.split()) for p in paras)
            max_p = max((len(p) for p in paras), default=0)
            print(f"  {s_entry.split('/')[-1]:10s} | words={words:3d} | paras={len(paras):2d} | max_para_chars={max_p:3d}")


if __name__ == "__main__":
    build_deck()
