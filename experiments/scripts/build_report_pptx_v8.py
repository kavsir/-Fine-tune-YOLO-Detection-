"""Generate comprehensive M32 V0 -> V8 final report deck: M32_Bao_Cao_Tong_Ket_V8_YOLO.pptx (14 slides)."""
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

import build_report_pptx as bp

bp.FOOTER_LEFT = "M32  /  MODEL TRAINING  /  BÁO CÁO TỔNG KẾT FINE-TUNE YOLO (V0 → V8)"

TEMPLATE_PPTX = ROOT / "M32_YOLO_Human_in_the_Loop.pptx"
OUT_PPTX = ROOT / "M32_Bao_Cao_Tong_Ket_V8_YOLO.pptx"
CHART_DIR = PILOT / "report_charts_v8"
DEMO_V4_DIR = PILOT / "final_demo_v4_ensemble"
CP_SAMPLES = PILOT / "v7_copypaste_samples.jpg"

BG = bp.BG
CARD = bp.CARD
CARD_ALT = bp.CARD_ALT
CARD_HDR = bp.CARD_HDR
BADGE = bp.BADGE
BORDER = bp.BORDER
BORDER_SUB = bp.BORDER_SUB
BLUE = bp.BLUE
CYAN = bp.CYAN
GOLD = bp.GOLD
RED = bp.RED
WHITE = bp.WHITE
MUTED = bp.MUTED
GREEN = "4ADE80"
SLATE = "64748B"


def load_all_reports() -> dict:
    return {
        "v2": json.loads((PILOT / "v2_final_report.json").read_text(encoding="utf-8")),
        "v3": json.loads((PILOT / "v3_final_report.json").read_text(encoding="utf-8")),
        "v4": json.loads((PILOT / "v4_plan_a_report.json").read_text(encoding="utf-8")),
        "v5": json.loads((PILOT / "v5_idea1_report.json").read_text(encoding="utf-8")),
        "nor": json.loads((PILOT / "norcal_wbf_report.json").read_text(encoding="utf-8")),
        "v6": json.loads((PILOT / "v6_decoupled_ltod_report.json").read_text(encoding="utf-8")),
        "v7": json.loads((PILOT / "v7_copypaste_report.json").read_text(encoding="utf-8")),
        "v8a": json.loads((PILOT / "v8a_zero_retrain_report.json").read_text(encoding="utf-8")),
        "v8b": json.loads((PILOT / "v8b_training_report.json").read_text(encoding="utf-8")),
    }


def _style_ax(fig, ax):
    fig.patch.set_facecolor(f"#{CARD}")
    ax.set_facecolor(f"#{CARD}")
    ax.tick_params(colors=f"#{MUTED}", labelsize=8.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(f"#{BORDER}")
        ax.spines[sp].set_linewidth(0.8)


def make_charts(reps: dict) -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Arial"
    paths = {}

    # 0. Cover Hero crop (bottom-right WBF quadrant from Test_300 ensemble demo)
    with Image.open(DEMO_V4_DIR / "test_ensemble_b4ae70d9-a8099055.jpg") as im:
        iw, ih = im.size
        p_hero = CHART_DIR / "cover_v8_hero.jpg"
        im.crop((iw // 2, ih // 2 + 28, iw, ih)).save(p_hero, quality=94)
        paths["cover_hero"] = p_hero

    # 1. Chart 1: Long-Tail 10-class box counts on 3,155 pure GT train images
    gt_counts = reps["nor"]["train_gt_counts"]
    cls_sorted = sorted(gt_counts.keys(), key=lambda c: gt_counts[c], reverse=True)
    vals = [gt_counts[c] for c in cls_sorted]
    clrs = [f"#{RED}" if c == "train" else (f"#{GOLD}" if c in ("bicycle", "rider", "motorcycle") else f"#{BLUE}") for c in cls_sorted]

    fig, ax = plt.subplots(figsize=(7.6, 4.65), dpi=220)
    _style_ax(fig, ax)
    y = np.arange(len(cls_sorted))
    ax.barh(y, vals, 0.58, color=clrs, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1, 75000)
    for idx, (cname, v) in enumerate(zip(cls_sorted, vals)):
        tag = f"  ({v/vals[0]*100:.2f}%)" if v < 500 else ""
        t_clr = f"#{RED if cname == 'train' else (GOLD if v < 500 else WHITE)}"
        ax.text(v * 1.15, idx, f"{v:,}{tag}".replace(",", "."), va="center", color=t_clr, fontsize=8.6, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(cls_sorted, color=f"#{WHITE}", fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Số box GT trên 3.155 ảnh train (thang log)", color=f"#{MUTED}", fontsize=9)
    fig.suptitle("Phân bố Long-Tail 10 lớp (3.155 ảnh GT sạch · 28.614 box · Tỷ lệ 2.162:1)", x=0.04, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p1 = CHART_DIR / "chart_1_longtail_gt.png"
    fig.savefig(p1, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["longtail"] = p1

    # 2. Chart 2: Progression V0 -> V2 -> V3 -> V4 -> V5_best -> WBF_V5+RT -> V6_EFL -> V8_best
    ev_v2 = reps["v2"]["evaluation"]
    ev_v3 = reps["v3"]["evaluation"]
    ev_v4 = reps["v4"]["evaluation"]
    ev_v5 = reps["v5"]["evaluation"]
    ev_v6 = reps["v6"]["evaluation"]
    ev_v8 = reps["v8b"]["evaluation"]

    milestones = [
        ("V0\nCOCO", ev_v2["V0_y26l_960"]["test_300"]["mAP50_95_all10_effective"], ev_v2["V0_y26l_960"]["val_300"]["mAP50_95_all10_effective"], ev_v2["V0_y26l_960"]["ext1000"]["mAP50_95_all10_effective"]),
        ("V2\n495 GT", ev_v2["V2_y26l_960"]["test_300"]["mAP50_95"], ev_v2["V2_y26l_960"]["val_300"]["mAP50_95"], ev_v2["V2_y26l_960"]["ext1000"]["mAP50_95"]),
        ("V3\n3.155 GT", ev_v3["V3_y26l_960"]["test_300"]["mAP50_95"], ev_v3["V3_y26l_960"]["val_300"]["mAP50_95"], ev_v3["V3_y26l_960"]["ext1000"]["mAP50_95"]),
        ("V4\nSelf-Tr", ev_v4["V4_standalone"]["test_300"]["mAP50_95"], ev_v4["V4_standalone"]["val_300"]["mAP50_95"], ev_v4["V4_standalone"]["ext1000"]["mAP50_95"]),
        ("V5_best\nDual-KD", ev_v5["V5_best"]["test_300"]["mAP50_95"], ev_v5["V5_best"]["val_300"]["mAP50_95"], ev_v5["V5_best"]["ext1000"]["mAP50_95"]),
        ("WBF\nV5+RT", ev_v5["WBF_V5_RTDETR"]["test_300"]["mAP50_95"], ev_v5["WBF_V5_RTDETR"]["val_300"]["mAP50_95"], ev_v5["WBF_V5_RTDETR"]["ext1000"]["mAP50_95"]),
        ("V6_EFL\nDecoupl.", ev_v6["V6_EFL_win"]["test_300"]["mAP50_95"], ev_v6["V6_EFL_win"]["val_300"]["mAP50_95"], ev_v6["V6_EFL_win"]["ext1000"]["mAP50_95"]),
        ("V8_best\nLightCP", ev_v8["V8_LightCP_win"]["test_300"]["mAP50_95"], ev_v8["V8_LightCP_win"]["val_300"]["mAP50_95"], ev_v8["V8_LightCP_win"]["ext1000"]["mAP50_95"]),
    ]

    x = np.arange(len(milestones))
    test_v = [m[1] for m in milestones]
    val_v = [m[2] for m in milestones]
    ext_v = [m[3] for m in milestones]

    fig, ax = plt.subplots(figsize=(8.2, 4.7), dpi=220)
    _style_ax(fig, ax)
    w = 0.25
    b_t = ax.bar(x - w, test_v, w, color=[f"#{GOLD}" if i == len(x) - 1 else f"#{BLUE}" for i in range(len(x))], label="Test_300 (300 ảnh khóa)", zorder=3)
    b_v = ax.bar(x, val_v, w, color=f"#{CYAN}", alpha=0.82, label="Val_300 (300 ảnh nhóm)", zorder=3)
    b_e = ax.bar(x + w, ext_v, w, color=f"#{SLATE}", alpha=0.92, label="ext1000 (1.000 ảnh BDD ngoài)", zorder=3)

    for i, bar in enumerate(b_t):
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.010, f"{hv:.3f}", ha="center", va="bottom",
                color=f"#{GOLD if i == len(x) - 1 else WHITE}", fontsize=7.6, fontweight="bold")
    for i, bar in enumerate(b_e):
        hv = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.010, f"{hv:.3f}", ha="center", va="bottom",
                color=f"#{CYAN if i in (6, 7) else MUTED}", fontsize=7.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in milestones], color=f"#{WHITE}", fontsize=8.4, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("mAP50-95 (10 lớp)", color=f"#{MUTED}", fontsize=9.2)
    ax.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, labelcolor=f"#{WHITE}", fontsize=8.2, ncol=3)
    fig.suptitle("Tiến triển mAP50-95 qua 8 cột mốc: V0 → V8_best (Test_300 đạt đỉnh 0.6482)", x=0.04, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p2 = CHART_DIR / "chart_2_progression_v0_v8.png"
    fig.savefig(p2, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["progression"] = p2

    # 3. Chart 3: 2-panel Zero-Retrain Diagnostic (Left: Val_300 Weak Anatomy, Right: Per-class Threshold F1 lift)
    anat = reps["nor"]["part_a_weak_anatomy_val300"]["V5_best"]
    wk_names = ["rider\n(GT=10)", "bicycle\n(GT=22)", "motorcycle\n(GT=3)", "train\n(GT=1)"]
    wk_keys = ["rider", "bicycle", "motorcycle", "train"]
    tp_vals = [anat[k]["tp"] for k in wk_keys]
    mis_vals = [sum(anat[k]["misclassified_as"].values()) for k in wk_keys]
    bg_fn_vals = [anat[k]["missed_bg"] for k in wk_keys]
    fp_vals = [anat[k]["fp_total"] for k in wk_keys]

    op8a = reps["v8a"]["operating_point"]
    f1_models = [("V5_best", "V5_best"), ("V6_EFL", "V6_EFL"), ("WBF_V5_RT", "WBF(V5+RT)")]
    f1_025 = [op8a[k]["test_300"]["at_025"]["macro_f1"] for k, _ in f1_models]
    f1_thr = [op8a[k]["test_300"]["at_tuned_thr"]["macro_f1"] for k, _ in f1_models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.45), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
    _style_ax(fig, ax1)
    _style_ax(fig, ax2)

    xw = np.arange(len(wk_keys))
    ax1.bar(xw - 0.17, tp_vals, 0.32, color=f"#{CYAN}", label="TP (Đúng)", zorder=3)
    ax1.bar(xw - 0.17, mis_vals, 0.32, bottom=tp_vals, color=f"#{GOLD}", label="Nhầm lớp (ped/car)", zorder=3)
    bot2 = [a + b for a, b in zip(tp_vals, mis_vals)]
    ax1.bar(xw - 0.17, bg_fn_vals, 0.32, bottom=bot2, color=f"#{RED}", label="Sót nền (FN)", zorder=3)
    ax1.bar(xw + 0.17, fp_vals, 0.32, color="#94A3B8", label="Báo giả (FP)", zorder=3)
    for i in range(len(wk_keys)):
        tot_gt = tp_vals[i] + mis_vals[i] + bg_fn_vals[i]
        ax1.text(xw[i] - 0.17, tot_gt + 0.4, f"{tp_vals[i]}/{tot_gt}", ha="center", color=f"#{WHITE}", fontsize=7.8, fontweight="bold")
        ax1.text(xw[i] + 0.17, fp_vals[i] + 0.4, f"{fp_vals[i]}", ha="center", color=f"#{MUTED}", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(xw)
    ax1.set_xticklabels(wk_names, color=f"#{WHITE}", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 26)
    ax1.set_ylabel("Số lượng box (Val_300 @ 0.25)", color=f"#{MUTED}", fontsize=8.5)
    ax1.set_title("Giải phẫu lỗi 4 lớp yếu (V5_best)", color=f"#{WHITE}", fontsize=9.6, fontweight="bold", pad=8)
    ax1.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=False, labelcolor=f"#{WHITE}", fontsize=7.2)

    xf = np.arange(len(f1_models))
    wf = 0.32
    b1 = ax2.bar(xf - wf / 2, f1_025, wf, color=f"#{SLATE}", label="Ngưỡng mặc định 0.25", zorder=3)
    b2 = ax2.bar(xf + wf / 2, f1_thr, wf, color=f"#{GOLD}", label="Ngưỡng riêng từng lớp", zorder=3)
    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", color=f"#{MUTED}", fontsize=7.8, fontweight="bold")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", color=f"#{GOLD}", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(xf)
    ax2.set_xticklabels([lbl for _, lbl in f1_models], color=f"#{WHITE}", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.55, 0.90)
    ax2.set_ylabel("Macro-F1 trên Test_300", color=f"#{MUTED}", fontsize=8.5)
    ax2.set_title("Tối ưu ngưỡng từng lớp (không train lại)", color=f"#{WHITE}", fontsize=9.6, fontweight="bold", pad=8)
    ax2.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", frameon=False, labelcolor=f"#{WHITE}", fontsize=7.4)

    fig.tight_layout(pad=1.2)
    p3 = CHART_DIR / "chart_3_zero_retrain_f1.png"
    fig.savefig(p3, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["zero_retrain"] = p3

    # 4. Chart 4: Weak 4 classes on Test_300 across V4, V5_best, WBF_V5_RT, V6_EFL, V8_best
    models_c4 = [
        ("V4", ev_v4["V4_standalone"]["test_300"]["per_class"], SLATE),
        ("V5_best", ev_v5["V5_best"]["test_300"]["per_class"], BLUE),
        ("WBF(V5+RT)", ev_v5["WBF_V5_RTDETR"]["test_300"]["per_class"], CYAN),
        ("V6_EFL", ev_v6["V6_EFL_win"]["test_300"]["per_class"], "A78BFA"),
        ("V8_best", ev_v8["V8_LightCP_win"]["test_300"]["per_class"], GOLD),
    ]
    cls_c4 = ["rider", "motorcycle", "bicycle", "train"]
    x4 = np.arange(len(cls_c4))
    w4 = 0.16
    offs4 = [-2 * w4, -w4, 0.0, w4, 2 * w4]

    fig, ax = plt.subplots(figsize=(6.0, 4.55), dpi=220)
    _style_ax(fig, ax)
    for (m_lbl, pc_dict, clr), off in zip(models_c4, offs4):
        ys = [pc_dict.get(c, {}).get("mAP50_95", 0.0) for c in cls_c4]
        bars = ax.bar(x4 + off, ys, w4 * 0.90, color=f"#{clr}", label=m_lbl, zorder=3)
        if m_lbl in ("V5_best", "V8_best"):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{bar.get_height():.3f}",
                        ha="center", va="bottom", color=f"#{GOLD if m_lbl == 'V8_best' else WHITE}", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(["rider\n(8 box)", "motorcycle\n(6 box)", "bicycle\n(16 box)", "train\n(1 box)"], color=f"#{WHITE}", fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("mAP50-95 trên Test_300", color=f"#{MUTED}", fontsize=8.8)
    ax.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, labelcolor=f"#{WHITE}", fontsize=7.8, ncol=3)
    fig.suptitle("4 lớp yếu trên Test_300: V8_best bứt phá đồng loạt", x=0.04, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.3, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p4 = CHART_DIR / "chart_4_weak4_test300.png"
    fig.savefig(p4, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["weak4"] = p4

    # 5. Chart 5: Benchmark vs SysCV BDD100K Authors (70k images)
    v8_test = ev_v8["V8_LightCP_win"]["test_300"]["mAP50_95"] * 100.0
    v6_ext = ev_v6["V6_EFL_win"]["ext1000"]["mAP50_95"] * 100.0
    v8_ext = ev_v8["V8_LightCP_win"]["ext1000"]["mAP50_95"] * 100.0
    v2_ext = ev_v2["V2_y26l_960"]["ext1000"]["mAP50_95"] * 100.0

    b_labels = [
        "M32 V8_best · Test_300 (3.155 GT + 150 CP)",
        "SysCV · ConvNeXt-S Cascade (70k train)",
        "SysCV · Swin-T Cascade (70k train)",
        "M32 V6_EFL · ext1000 BDD ngoài (3.155 GT)",
        "M32 V8_best · ext1000 BDD ngoài (3.155 GT)",
        "SysCV · Faster R-CNN R50 3x (70k train)",
        "SysCV · Faster R-CNN R50 1x (70k train)",
        "SysCV · RetinaNet R50 3x (70k train)",
        "M32 V2 · ext1000 BDD ngoài (495 GT)",
        "SysCV · RetinaNet R50 1x (70k train)",
        "SysCV · FCOS R50 1x (70k train)",
    ]
    b_vals = [v8_test, 36.11, 35.95, v6_ext, v8_ext, 32.30, 31.04, 30.91, v2_ext, 28.58, 27.69]
    b_cols = [f"#{GOLD}", f"#{BLUE}", f"#{BLUE}", f"#{CYAN}", f"#{GREEN}", f"#{BLUE}", f"#{BLUE}", f"#{BLUE}", f"#{SLATE}", f"#{BLUE}", f"#{BLUE}"]

    fig, ax = plt.subplots(figsize=(6.2, 4.55), dpi=220)
    _style_ax(fig, ax)
    yb = np.arange(len(b_labels))
    bars = ax.barh(yb, b_vals, 0.58, color=b_cols, zorder=3)
    for b, v in zip(bars, b_vals):
        ax.text(v + 0.7, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", color=f"#{WHITE}", fontsize=8.0, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels(b_labels, color=f"#{WHITE}", fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlim(0, 75)
    ax.set_xlabel("Box AP / mAP50-95 (%) — 10 lớp", color=f"#{MUTED}", fontsize=8.8)
    ax.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Đối chiếu với Model Zoo tác giả BDD100K (SysCV · 70k ảnh)", x=0.04, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p5 = CHART_DIR / "chart_5_benchmark_syscv.png"
    fig.savefig(p5, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["benchmark"] = p5

    return paths


def package_pptx(slides: list, media_store: dict[str, bytes]):
    N = len(slides)
    with zipfile.ZipFile(TEMPLATE_PPTX, "r") as zin, zipfile.ZipFile(OUT_PPTX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        skip_prefixes = ("ppt/slides/", "ppt/media/", "ppt/notesSlides/")
        skip_exact = {"[Content_Types].xml", "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels"}
        for item in zin.infolist():
            fn = item.filename
            if fn in skip_exact or fn.startswith(skip_prefixes):
                continue
            zout.writestr(item, zin.read(fn))

        for idx, sb in enumerate(slides, 1):
            zout.writestr(f"ppt/slides/slide{idx}.xml", sb.to_xml().encode("utf-8"))
            zout.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", sb.to_rels_xml().encode("utf-8"))

        for mname, mbytes in media_store.items():
            zout.writestr(f"ppt/media/{mname}", mbytes)

        sld_id_xml = "".join(f'<p:sldId id="{256 + i}" r:id="rId{100 + i}"/>' for i in range(1, N + 1))
        pres_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            f'<p:sldIdLst>{sld_id_xml}</p:sldIdLst>'
            f'<p:sldSz cx="{bp.emu(bp.W_IN)}" cy="{bp.emu(bp.H_IN)}"/><p:notesSz cx="6858000" cy="9144000"/>'
            '<p:defaultTextStyle><a:defPPr><a:defRPr lang="vi-VN"/></a:defPPr></p:defaultTextStyle></p:presentation>'
        )
        zout.writestr("ppt/presentation.xml", pres_xml.encode("utf-8"))

        pres_rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
            '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
            '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
        ]
        for i in range(1, N + 1):
            pres_rels.append(f'<Relationship Id="rId{100 + i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>')
        zout.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rels) + "</Relationships>",
        )

        ct_overrides = [
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
            '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
        ]
        for item in zin.infolist():
            if item.filename.startswith("ppt/slideLayouts/slideLayout") and item.filename.endswith(".xml"):
                ct_overrides.append(
                    f'<Override PartName="/{item.filename}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
                )
        for i in range(1, N + 1):
            ct_overrides.append(
                f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
        ct_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="jpg" ContentType="image/jpeg"/>'
            '<Default Extension="jpeg" ContentType="image/jpeg"/>'
            + "".join(ct_overrides) + "</Types>"
        )
        zout.writestr("[Content_Types].xml", ct_xml.encode("utf-8"))


def rich_callout(s: bp.SlideBuilder, x: float, y: float, w: float, h: float, accent: str, heading: str,
                 items: list, head_pt: float = 13.6, body_pt: float = 11.6, para_spc_pt: float = 7.0,
                 footer_bar: str | None = None):
    """Card with left accent strip and scannable Bold-Key: detail bullets."""
    s.rect(x, y, w, h, fill=CARD, border=BORDER, border_pt=1.0)
    s.rect(x, y, 0.075, h, fill=accent, border=accent, border_pt=0)
    lines: list = [(heading, head_pt, accent, True)]
    for item in items:
        if len(item) == 3:
            lead, detail, l_clr = item
        else:
            lead, detail = item
            l_clr = WHITE
        if lead:
            prefix = "" if lead[0] in ("✓", "✗", "△") else "• "
            sep = " " if lead[0] in ("✓", "✗", "△") and not detail else ": "
            lines.append([
                (f"{prefix}{lead}{sep if detail else ''}", body_pt, l_clr, True),
                (detail, body_pt, MUTED, False),
            ])
        else:
            lines.append((detail, body_pt, MUTED, False))
    body_h = h - (0.64 if footer_bar else 0.22)
    s.textbox(x + 0.20, y + 0.13, w - 0.32, body_h, lines, line_pct=122, para_spc_pt=para_spc_pt)
    if footer_bar:
        s.rect(x + 0.20, y + h - 0.54, w - 0.34, 0.40, fill=CARD_ALT, border=BORDER_SUB, border_pt=0.8)
        s.textbox(x + 0.26, y + h - 0.52, w - 0.46, 0.36, [(footer_bar, 11.2, accent, True)],
                  align="ctr", valign="ctr", line_pct=105, para_spc_pt=0)


def spec_card(s: bp.SlideBuilder, x: float, y: float, w: float, h: float, accent: str, heading: str,
              items: list, result_line: str | None = None, head_pt: float = 13.4, body_pt: float = 11.2):
    """Top-accented card with concise bullets and an optional highlighted result bar."""
    s.rect(x, y, w, h, fill=CARD, border=BORDER, border_pt=1.0)
    s.rect(x, y, w, 0.06, fill=accent, border=accent, border_pt=0)
    lines: list = [(heading, head_pt, accent, True)]
    for item in items:
        if isinstance(item, tuple):
            lead, detail = item[0], item[1]
            l_clr = item[2] if len(item) == 3 else WHITE
            lines.append([
                (f"• {lead}: ", body_pt, l_clr, True),
                (detail, body_pt, MUTED, False),
            ])
        else:
            lines.append((f"• {item}", body_pt, MUTED, False))
    body_h = h - (0.66 if result_line else 0.24)
    s.textbox(x + 0.16, y + 0.14, w - 0.30, body_h, lines, line_pct=120, para_spc_pt=5.5)
    if result_line:
        s.rect(x + 0.14, y + h - 0.52, w - 0.28, 0.38, fill=CARD_ALT, border=BORDER_SUB, border_pt=0.8)
        s.textbox(x + 0.18, y + h - 0.50, w - 0.36, 0.34, [(result_line, 11.2, accent, True)],
                  align="ctr", valign="ctr", line_pct=105, para_spc_pt=0)


def build_deck():
    reps = load_all_reports()
    charts = make_charts(reps)
    media_store: dict[str, bytes] = {}
    slides: list[bp.SlideBuilder] = []
    N = 14

    ev_v2 = reps["v2"]["evaluation"]
    ev_v3 = reps["v3"]["evaluation"]
    ev_v4 = reps["v4"]["evaluation"]
    ev_v5 = reps["v5"]["evaluation"]
    ev_v6 = reps["v6"]["evaluation"]
    ev_v7 = reps["v7"]["evaluation"]
    op_v8a = reps["v8a"]["operating_point"]
    ev_v8b = reps["v8b"]["evaluation"]

    v8_t = ev_v8b["V8_LightCP_win"]["test_300"]
    v8_e = ev_v8b["V8_LightCP_win"]["ext1000"]
    v6_e = ev_v6["V6_EFL_win"]["ext1000"]
    v5_t_f1 = op_v8a["V5_best"]["test_300"]["at_tuned_thr"]["macro_f1"]

    # --- SLIDE 1: COVER ---
    s = bp.SlideBuilder(1, N)
    s.textbox(0.72, 0.52, 9.0, 0.35, [("M32  /  MODEL TRAINING  /  BÁO CÁO TỔNG KẾT (V0 → V8)", 13.5, BLUE, True)], spc=180)
    s.textbox(0.72, 1.15, 7.0, 2.05, [("Báo cáo Fine-tune", 43, WHITE, True), ("YOLO26 Detection", 43, WHITE, True)], line_pct=106)
    s.textbox(0.74, 3.30, 6.7, 0.72, [("Tiến hóa V0 → V8 trên 3.755 ảnh sạch BDD100K · Không dùng dữ liệu ngoài.", 16.5, MUTED, False)], line_pct=124)
    s.rect(0.74, 4.30, 2.85, 0.42, fill=BADGE, border=BORDER, border_pt=0.8)
    s.textbox(0.74, 4.34, 2.85, 0.34, [("YOLO26l  ·  RT-DETR-L", 11, CYAN, True)], align="ctr", valign="ctr", spc=80)
    s.rect(3.75, 4.30, 3.15, 0.42, fill=BADGE, border=BORDER, border_pt=0.8)
    s.textbox(3.75, 4.34, 3.15, 0.34, [("SAM2.1  ·  WiSE-FT  ·  EFL", 11, BLUE, True)], align="ctr", valign="ctr", spc=80)

    s.rect(7.72, 1.12, 4.96, 4.82, fill=CARD, border=BORDER, border_pt=1.0)
    s.rect(7.72, 1.12, 4.96, 0.06, fill=GOLD, border=GOLD, border_pt=0)
    s.textbox(7.90, 1.26, 4.60, 0.30, [("MINH HỌA NHẬN DIỆN · M32 TRÊN TEST_300", 10.5, GOLD, True)], spc=60)
    s.image(charts["cover_hero"], 7.88, 1.62, 4.64, 2.66, media_store)
    for idx, (val, lbl, clr) in enumerate([
        (f"{v8_t['mAP50_95']:.4f}", "mAP50-95 (V8 Test)", GOLD),
        (f"{v8_t['precision']:.4f}", "Precision (V8 Test)", CYAN),
        (f"{v8_t['recall']:.4f}", "Recall (V8 Test)", BLUE),
    ]):
        kx = 7.88 + idx * 1.57
        s.rect(kx, 4.44, 1.48, 1.32, fill=CARD_ALT, border=BORDER_SUB, border_pt=0.8)
        s.textbox(kx + 0.04, 4.56, 1.40, 1.10, [(val, 18.5, clr, True), (lbl, 9.5, MUTED, False)], align="ctr", line_pct=122, para_spc_pt=6)
    s.line(0.72, 6.32, 12.68, 6.32, color=BORDER, pt=1.0)
    s.textbox(0.72, 6.46, 11.9, 0.38, [("Nhóm M32:  Long  •  Phong  •  Thành  •  Thúy  •  An     |     Cập nhật: 10/12/2026", 13.5, MUTED, False)])
    slides.append(s)

    # --- SLIDE 2: EXECUTIVE SUMMARY ---
    s = bp.SlideBuilder(2, N)
    s.header_footer("01 / TỔNG QUAN", "Kết quả nổi bật toàn hành trình (V0 → V8)", "Tối ưu 3.155 ảnh GT sạch bằng chuỗi V4 → V8 — vượt cả ensemble 2 họ.")
    s.kpi_card(0.64, 1.80, 2.86, 1.54, GOLD, f"{v8_t['mAP50_95']:.4f}", "mAP50-95 · Test_300 (V8)", "+27.16% vs V0 · Vượt WBF (0.6428)")
    s.kpi_card(3.70, 1.80, 2.86, 1.54, CYAN, f"{v8_t['precision']:.4f}", "Precision · Test_300 (V8)", f"+9.91% vs V5 ({ev_v5['V5_best']['test_300']['precision']:.4f}) · WBF 0.7601")
    s.kpi_card(6.76, 1.80, 2.86, 1.54, GREEN, f"{ev_v5['WBF_V5_RTDETR']['test_300']['recall']:.4f}", "Recall · Test_300 (WBF)", f"V5: {ev_v5['V5_best']['test_300']['recall']:.4f} · V8: {v8_t['recall']:.4f}")
    s.kpi_card(9.82, 1.80, 2.86, 1.54, BLUE, f"{v6_e['mAP50_95']:.4f}", "mAP50-95 · ext1000 (V6)", f"V8: {v8_e['mAP50_95']:.4f} · 3.755 ảnh sạch (0 leak)")

    pillars = [
        ("01", BLUE, "V4 → V5 · Dữ liệu & Chưng cất", [
            ("Self-Train", "845 ảnh sạch + Dual-Teacher 7.066 box"),
            ("Loss & KD", "Focaler-Inner-CIoU + Feature KD từ V4"),
            ("Kết quả", "V4 Test 0.6419 · V5 Val đỉnh 0.5878"),
        ]),
        ("02", CYAN, "V6 · Khắc chế Long-Tail bằng Loss", [
            ("Decoupled", "Khóa backbone (freeze=23), mở Detect head"),
            ("Loss & Soup", "Equalized Focal Loss + WiSE-FT soup50"),
            ("Kết quả", "Giữ train 0.7960 · ext1k đỉnh 0.3365"),
        ]),
        ("03", GOLD, "V8 · Đột phá Light Copy-Paste", [
            ("SAM2.1 cụm", "150 ảnh (rider + xe), neo đúng mặt đường"),
            ("Mở toàn mạng", "freeze=0 + Mosaic 0.5 + Feature KD"),
            ("Kết quả", "Test_300 đỉnh 0.6482 · ext1k 0.3360"),
        ]),
    ]
    for i, (num, clr, hd, bullets) in enumerate(pillars):
        px = 0.64 + i * 4.08
        s.rect(px, 3.56, 3.88, 3.22, fill=CARD, border=BORDER, border_pt=1.0)
        s.textbox(px + 0.22, 3.64, 3.4, 0.66, [(num, 36, clr, True)])
        s.textbox(px + 0.22, 4.34, 3.44, 0.38, [(hd, 15.0, WHITE, True)])
        b_lines = [[(f"• {k}: ", 11.6, clr, True), (v, 11.6, MUTED, False)] for k, v in bullets]
        s.textbox(px + 0.20, 4.82, 3.48, 1.84, b_lines, line_pct=122, para_spc_pt=7)
    slides.append(s)

    # --- SLIDE 3: DATASET SCALE & LONG-TAIL ---
    s = bp.SlideBuilder(3, N)
    s.header_footer("02 / DỮ LIỆU & BÀI TOÁN", "Quy mô 3.755 ảnh & Thách thức Long-Tail (2.162 : 1)", "5 lớp lớn đã đạt 0.71–0.82, nhưng điểm mAP bị kéo bởi 4 lớp hiếm nhất.")
    s.image(charts["longtail"], 0.64, 1.82, 7.80, 4.92, media_store)
    rich_callout(s, 8.64, 1.82, 4.04, 2.38, GOLD, "4 lớp yếu (3.155 ảnh GT)", [
        ("bicycle", "239 box (tỷ lệ thấp)"),
        ("rider", "118 box · hay nhầm pedestrian"),
        ("motorcycle / train", "87 box (0.45%) · chỉ 9 box train"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=8)
    rich_callout(s, 8.64, 4.38, 4.04, 2.36, RED, "Thách thức kỹ thuật", [
        ("Áp đảo gradient", "hàng nghìn neg từ car/nền mỗi ảnh"),
        ("Rủi ro sập lớp hiếm", "V5 Standalone từng rớt train 0.796 → 0.265"),
        ("Mục tiêu V4→V8", "kéo 4 lớp yếu, giữ nguyên lớp mạnh"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=8)
    slides.append(s)

    # --- SLIDE 4: PROGRESSION V0 -> V8 ---
    s = bp.SlideBuilder(4, N)
    s.header_footer("03 / HÀNH TRÌNH TIẾN HÓA", "Tiến triển mAP50-95 qua 8 cột mốc (V0 → V8_best)", "Đo công bằng ở 960 px trên 3 bộ độc lập: Test_300, Val_300 và ext1000.")
    s.image(charts["progression"], 0.64, 1.82, 8.35, 4.92, media_store)
    rich_callout(s, 9.18, 1.82, 3.50, 2.38, GOLD, "2 bước nhảy chính", [
        ("V0 → V4 (+26.53%)", "0.3766 → 0.6419 nhờ 3.155 GT + 845 pseudo"),
        ("V5 → V8 (+1.04%)", "Light CP + freeze=0 + KD đạt đỉnh 0.6482"),
    ], head_pt=13.2, body_pt=11.5, para_spc_pt=10)
    rich_callout(s, 9.18, 4.38, 3.50, 2.36, CYAN, "Tổng quát hóa ext1000", [
        ("Tăng đều", "0.2478 → 0.3036 → 0.3340 → 0.3365"),
        ("Đơn mô hình thắng", "V6 (0.3365) & V8 (0.3360) > WBF (0.3315)"),
    ], head_pt=13.2, body_pt=11.5, para_spc_pt=10)
    slides.append(s)

    # --- SLIDE 5: V4 + PLAN B (RT-DETR-L & WBF) ---
    s = bp.SlideBuilder(5, N)
    s.header_footer("04 / Ý TƯỞNG MÔ HÌNH MỚI", "V4 (Clean Self-Training + MuSGD) & Plan B (RT-DETR-L + WBF)", "Tẩy nhãn bẩn bằng Self-Training sạch và bổ trợ kiến trúc CNN + Transformer.")
    rich_callout(s, 0.64, 1.84, 5.90, 4.88, BLUE, "V4 · Clean Self-Training + MuSGD", [
        ("Lọc sạch", "845 ảnh Phase 3 (0 SHA-256 leak) → 6.403 box (conf ≥ 0.70)"),
        ("Stage 1", "freeze=10, MuSGD, multi-scale 0.15 (4.191 ảnh GT + pseudo)"),
        ("Stage 2", "freeze=0, close_mosaic=8 chỉ trên 3.155 GT sạch"),
        ("Soup50", "50% S1 + 50% S2 giữ tổng quát & độ chuẩn box"),
    ], head_pt=14.2, body_pt=11.8, para_spc_pt=9.5,
                 footer_bar=f"V4 (Test_300):  mAP50-95 = {ev_v4['V4_standalone']['test_300']['mAP50_95']:.4f}  |  P = {ev_v4['V4_standalone']['test_300']['precision']:.4f}  |  R = {ev_v4['V4_standalone']['test_300']['recall']:.4f}")
    rich_callout(s, 6.78, 1.84, 5.90, 4.88, CYAN, "Plan B · RT-DETR-L (Transformer) + WBF", [
        ("Khác họ mạng", "RT-DETR-L (32M, 800 px) dùng Self-Attention toàn ảnh"),
        ("Bù điểm yếu", "Standalone 0.5702 nhưng bắt motorcycle 0.5141 (vs YOLO 0.4069)"),
        ("Hòa trộn WBF", "0.80 YOLO + 0.20 RT-DETR (IoU 0.65), trộn tọa độ có trọng số"),
        ("Giá trị kép", "Làm Dual-Teacher cho V5 & nâng ensemble lên đỉnh mAP50"),
    ], head_pt=14.2, body_pt=11.8, para_spc_pt=9.5,
                 footer_bar=f"WBF(V5+RT) Test:  mAP50-95 = {ev_v5['WBF_V5_RTDETR']['test_300']['mAP50_95']:.4f}  |  P = {ev_v5['WBF_V5_RTDETR']['test_300']['precision']:.4f}  |  R = {ev_v5['WBF_V5_RTDETR']['test_300']['recall']:.4f}")
    slides.append(s)

    # --- SLIDE 6: V5_BEST ---
    s = bp.SlideBuilder(6, N)
    s.header_footer("04 / Ý TƯỞNG MÔ HÌNH MỚI", "V5_best · Dual-Teacher + Feature KD + Focaler-Inner-CIoU", "4 nâng cấp đồng bộ: đồng thuận liên họ, loss định vị sắc nét, chưng cất đặc trưng & Cross-Soup.")
    v5_cards = [
        ("1 · Dual-Teacher WBF", CYAN, [("Nguồn", "YOLO V4 (0.8) + RT-DETR (0.2)"), ("Đồng thuận", "6.973 box chung + 93 solo")], "7.066 box sạch (837 ảnh)"),
        ("2 · Focaler-Inner-CIoU", BLUE, [("Inner-IoU", "ratio = 0.75 (co box phụ)"), ("Focaler", "ánh xạ [d=0.0, u=0.95]")], "Tăng độ nét vật thể nhỏ"),
        ("3 · Native Feature KD", GOLD, [("Teacher", "M32_V4_best (bám đặc trưng)"), ("Trọng số", "S1 dis=4.0 · S2 dis=2.0")], "Chống quên khi đổi loss"),
        ("4 · Cross-Run Soup", GREEN, [("Tỷ lệ", "70% V4 + 30% V5_standalone"), ("Cứu lớp hiếm", "train: 0.265 → 0.7960")], "Val đỉnh 0.5878 · ~93 FPS"),
    ]
    for i, (hd, clr, items, res) in enumerate(v5_cards):
        spec_card(s, 0.64 + i * 3.09, 1.84, 2.84, 2.46, clr, hd, items, result_line=res, head_pt=13.0, body_pt=10.8)

    rich_callout(s, 0.64, 4.52, 5.90, 2.24, GOLD, "Vì sao Cross-Soup 70/30 quyết định?", [
        ("Vấn đề", "V5 Standalone đổi loss làm train (9 box) rớt 0.796 → 0.2653"),
        ("Giải pháp", "Trộn 70% V4 + 30% V5 giữ độ nét box & hồi phục train 0.7960"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=8)
    rich_callout(s, 6.78, 4.52, 5.90, 2.24, CYAN, "Hiệu ứng WBF(V5_best + RT-DETR-L)", [
        ("Tổng thể", "Test_300: 0.6378 → 0.6428 · mAP50 0.8831 · Recall 0.8472"),
        ("Lớp yếu", "motorcycle 0.4069 → 0.4634 · bicycle 0.4470 → 0.4762"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=8)
    slides.append(s)

    # --- SLIDE 7: WEAK-CLASS DIAGNOSTICS & ZERO-RETRAIN SUITE ---
    s = bp.SlideBuilder(7, N)
    s.header_footer("05 / CHẨN ĐOÁN & ZERO-RETRAIN", "Giải phẫu 4 lớp yếu & Thử nghiệm hậu xử lý (không train lại)", "Kiểm chứng 4 kỹ thuật hậu xử lý không train lại trên Val_300 → Test_300.")
    s.image(charts["zero_retrain"], 0.64, 1.82, 8.20, 4.46, media_store)
    rich_callout(s, 9.02, 1.82, 3.66, 2.02, RED, "Lỗi gốc (Confusion Matrix)", [
        ("rider", "3/5 lỗi nhầm sang pedestrian"),
        ("train (Val=1)", "conf tụt 0.0013; RT-DETR +3 FP bus→train"),
    ], head_pt=12.8, body_pt=11.2, para_spc_pt=8)
    rich_callout(s, 9.02, 4.00, 3.66, 2.28, GOLD, "Kết quả Zero-Retrain", [
        ("✗ NorCal & τ-Norm", "đẩy FP > 0.25 → tụt F1", RED),
        ("△ Ghép V0 COCO", "ext1k moto +2.7%, giảm Test_300", GOLD),
        ("✓ Ngưỡng từng lớp", "Test Macro-F1 đỉnh 0.8216 (+2.25%)", GREEN),
    ], head_pt=12.8, body_pt=11.1, para_spc_pt=7)
    s.textbox(0.64, 6.42, 12.0, 0.42, [[
        ("Chốt: ", 11.5, GOLD, True),
        ("Nghẽn nằm ở đặc trưng (rider ↔ pedestrian) → cần can thiệp Loss (V6) & Copy-Paste (V8).", 11.5, WHITE, False),
    ]])
    slides.append(s)

    # --- SLIDE 8: V6 (DECOUPLED EQLv2/EFL) & V8_ACSL ---
    s = bp.SlideBuilder(8, N)
    s.header_footer("06 / TỐI ƯU LOSS LONG-TAIL", "V6 (Decoupled EQLv2 / EFL) & V8_ACSL: Trị mất cân bằng bằng Gradient", "Tinh chỉnh phân loại bằng các hàm loss chuyên trị dense detector mất cân bằng.")
    loss_cards = [
        ("EQLv2 · CVPR21 (V6)", BLUE, [
            ("Cơ chế", "giảm neg-grad theo EMA (sàn 0.25)"),
            ("Phạm vi", "freeze=23 (chỉ mở Detect head)"),
        ], "Val rider 0.446 · ext1k 0.3348"),
        ("EFL · CVPR22 (V6 Win)", GOLD, [
            ("Cơ chế", "γ_j ∈ [1.5, 4.0], dập mạnh easy-neg"),
            ("Phạm vi", "freeze=23 + WiSE-FT soup50"),
        ], "Đỉnh ext1000: 0.3365 · WBF bic 0.515"),
        ("ACSL · CVPR21 (V8_ACSL)", CYAN, [
            ("Cơ chế", "đè nền p<0.15 (0.05×), giữ p≥0.15"),
            ("Phạm vi", "freeze=11 (mở Neck + Head 6 ep)"),
        ], "Test bic 0.4721 · giữ train 0.7960"),
    ]
    for i, (hd, clr, items, res) in enumerate(loss_cards):
        spec_card(s, 0.64 + i * 4.08, 1.84, 3.88, 2.46, clr, hd, items, result_line=res, head_pt=13.6, body_pt=11.4)

    rich_callout(s, 0.64, 4.52, 5.90, 2.24, GREEN, "✓ Thành công: Chống sập lớp cực hiếm", [
        ("Freeze + BN eval", "khóa lớp 0..22 giữ vững đặc trưng nền tảng"),
        ("WiSE-FT soup50", "EQLv2, EFL và ACSL đều giữ nguyên train = 0.7960"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=8)
    rich_callout(s, 6.78, 4.52, 5.90, 2.24, RED, "✗ Giới hạn: Chạm trần nếu khóa backbone", [
        ("Đánh đổi FP", "tăng recall kéo nhẹ FP ranh giới rider ↔ pedestrian"),
        ("Hướng mở", "cần mở khóa toàn mạng + thêm ngữ cảnh mới ở V8"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=8)
    slides.append(s)

    # --- SLIDE 9: V8_BEST BREAKTHROUGH ---
    s = bp.SlideBuilder(9, N)
    s.header_footer("07 / ĐỘT PHÁ V8_BEST", "V8_best (V8_LightCP_soup30): Light SAM2.1 Copy-Paste + Freeze=0 + Mosaic", "Khắc phục quá tải V7 bằng công thức Light SAM2.1 Copy-Paste + Freeze=0 + Mosaic.")
    s.image(CP_SAMPLES, 0.64, 1.84, 6.20, 3.60, media_store)
    s.textbox(0.64, 5.56, 6.20, 1.10, [
        ("Kiểm chứng QA Copy-Paste (SAM2.1-base):", 11.8, CYAN, True),
        ("Cắt-dán nguyên cụm (rider + xe), khớp sáng và neo đúng mặt đường (0 lỗi bay/viền).", 11.2, MUTED, False),
    ], line_pct=122, para_spc_pt=4)

    rich_callout(s, 7.06, 1.84, 5.62, 2.18, RED, f"Bài học V7 · Heavy CP (Test {ev_v7['V7_best']['test_300']['mAP50_95']:.4f})", [
        ("Quá liều", "594 ảnh (~7–9×/mẫu, gồm bike_solo) + mosaic=0"),
        ("Hậu quả", "Neck học thuộc viền → bic FP 4→9, ext1k tụt 0.3236"),
    ], head_pt=13.2, body_pt=11.4, para_spc_pt=8)
    rich_callout(s, 7.06, 4.20, 5.62, 2.56, GOLD, f"Công thức V8_best · Đỉnh {v8_t['mAP50_95']:.4f}", [
        ("Light CP", "150 ảnh (1 cụm/ảnh, ≤3×/mẫu, bỏ bike_solo)"),
        ("Mở mạng", "freeze=0 + mosaic=0.5 tách ranh giới rider ↔ ped"),
        ("KD + Soup30", f"KD dis=2.5 (V5) + 70% V5 / 30% V8 → ext1k {v8_e['mAP50_95']:.4f}"),
    ], head_pt=13.2, body_pt=11.4, para_spc_pt=8)
    slides.append(s)

    # --- SLIDE 10: UNIFIED MASTER LEADERBOARD ---
    s = bp.SlideBuilder(10, N)
    s.header_footer("08 / BẢNG XẾP HẠNG TỔNG HỢP", "Đối chiếu 8 cột mốc mô hình chính (V0 → V8_best)", "Đủ 3 chỉ số chuẩn mAP50-95, Precision, Recall trên Test_300, Val_300 và ext1000.")
    v0_t = ev_v2["V0_y26l_960"]["test_300"]
    v2_t = ev_v2["V2_y26l_960"]["test_300"]
    v3_t = ev_v3["V3_y26l_960"]["test_300"]
    v4_t = ev_v4["V4_standalone"]["test_300"]
    v5_t = ev_v5["V5_best"]["test_300"]
    wbf_t = ev_v5["WBF_V5_RTDETR"]["test_300"]
    v6_t = ev_v6["V6_EFL_win"]["test_300"]
    rows_lb = [
        ["Mô hình / Phương pháp", "mAP50-95 (T)", "Precision (T)", "Recall (T)", "mAP50 (T)", "Val mAP50-95", "ext1k mAP50-95", "F1 (Test)"],
        ["V0 · Pretrained COCO (8→10 lớp)", f"{v0_t['mAP50_95_all10_effective']:.4f}", f"{v0_t['precision']:.4f}*", f"{v0_t['recall']:.4f}*", f"{v0_t['mAP50_all10_effective']:.4f}", f"{ev_v2['V0_y26l_960']['val_300']['mAP50_95_all10_effective']:.4f}", f"{ev_v2['V0_y26l_960']['ext1000']['mAP50_95_all10_effective']:.4f}", "0.661*"],
        ["V2 · Fine-tune (495 GT)", f"{v2_t['mAP50_95']:.4f}", f"{v2_t['precision']:.4f}", f"{v2_t['recall']:.4f}", f"{v2_t['mAP50']:.4f}", f"{ev_v2['V2_y26l_960']['val_300']['mAP50_95']:.4f}", f"{ev_v2['V2_y26l_960']['ext1000']['mAP50_95']:.4f}", "0.7416"],
        ["V3 · Soup70 (3.155 GT)", f"{v3_t['mAP50_95']:.4f}", f"{v3_t['precision']:.4f}", f"{v3_t['recall']:.4f}", f"{v3_t['mAP50']:.4f}", f"{ev_v3['V3_y26l_960']['val_300']['mAP50_95']:.4f}", f"{ev_v3['V3_y26l_960']['ext1000']['mAP50_95']:.4f}", "0.7429"],
        ["V4 · Clean Self-Train + MuSGD", f"{v4_t['mAP50_95']:.4f}", f"{v4_t['precision']:.4f}", f"{v4_t['recall']:.4f}", f"{v4_t['mAP50']:.4f}", f"{ev_v4['V4_standalone']['val_300']['mAP50_95']:.4f}", f"{ev_v4['V4_standalone']['ext1000']['mAP50_95']:.4f}", "0.7859"],
        ["V5_best · Dual-KD + Focaler-Inner", f"{v5_t['mAP50_95']:.4f}", f"{v5_t['precision']:.4f}", f"{v5_t['recall']:.4f}", f"{v5_t['mAP50']:.4f}", (f"{ev_v5['V5_best']['val_300']['mAP50_95']:.4f}", CYAN, True), f"{ev_v5['V5_best']['ext1000']['mAP50_95']:.4f}", (f"{v5_t_f1:.4f}†", CYAN, True)],
        ["WBF(V5_best + RT-DETR-L)", f"{wbf_t['mAP50_95']:.4f}", f"{wbf_t['precision']:.4f}", (f"{wbf_t['recall']:.4f}", GREEN, True), (f"{wbf_t['mAP50']:.4f}", CYAN, True), f"{ev_v5['WBF_V5_RTDETR']['val_300']['mAP50_95']:.4f}", f"{ev_v5['WBF_V5_RTDETR']['ext1000']['mAP50_95']:.4f}", "0.8012"],
        ["V6_EFL · Decoupled + WiSE-FT50", f"{v6_t['mAP50_95']:.4f}", f"{v6_t['precision']:.4f}", f"{v6_t['recall']:.4f}", f"{v6_t['mAP50']:.4f}", f"{ev_v6['V6_EFL_win']['val_300']['mAP50_95']:.4f}", (f"{v6_e['mAP50_95']:.4f}", CYAN, True), "0.8060†"],
        [("V8_best · LightCP + Freeze=0 + Soup30", GOLD, True), (f"{v8_t['mAP50_95']:.4f}", GOLD, True), (f"{v8_t['precision']:.4f}", GOLD, True), (f"{v8_t['recall']:.4f}", WHITE, True), (f"{v8_t['mAP50']:.4f}", WHITE, True), (f"{ev_v8b['V8_LightCP_win']['val_300']['mAP50_95']:.4f}", WHITE, True), (f"{v8_e['mAP50_95']:.4f}", GOLD, True), ("0.7711", WHITE, True)],
    ]
    s.grid_table(0.64, 1.84, [3.40, 1.24, 1.24, 1.16, 1.18, 1.24, 1.34, 1.24], [0.46] + [0.48] * 8, rows_lb,
                 aligns=["l"] + ["ctr"] * 7, font_pt=11.0)
    s.textbox(0.64, 6.40, 12.0, 0.42, [(f"*V0: 8 lớp COCO quy đổi 10 lớp · †F1 tối ưu ngưỡng từng lớp · Thử nghiệm phụ: V7 ({ev_v7['V7_best']['test_300']['mAP50_95']:.4f}, P {ev_v7['V7_best']['test_300']['precision']:.3f}/R {ev_v7['V7_best']['test_300']['recall']:.3f}), V8_ACSL ({ev_v8b['V8_ACSL_win']['test_300']['mAP50_95']:.4f}, P {ev_v8b['V8_ACSL_win']['test_300']['precision']:.3f}/R {ev_v8b['V8_ACSL_win']['test_300']['recall']:.3f}).", 10.5, MUTED, False)])
    slides.append(s)

    # --- SLIDE 11: WEAK-4 & SYSCV BENCHMARK ---
    s = bp.SlideBuilder(11, N)
    s.header_footer("09 / PHÂN TÍCH CHUYÊN SÂU", "Bứt phá 4 lớp yếu trên Test_300 & Đối chiếu SysCV BDD100K", "V8_best nâng đều 4 lớp yếu và vượt 4 baseline 70.000 ảnh của SysCV BDD100K.")
    s.image(charts["weak4"], 0.64, 1.82, 5.95, 4.46, media_store)
    s.image(charts["benchmark"], 6.74, 1.82, 5.95, 4.46, media_store)
    s.textbox(0.64, 6.40, 12.0, 0.44, [[
        ("Chốt: ", 11.6, GOLD, True),
        (f"V8 vs V5: rider +1.35% · moto +5.01% · bic +2.53%  |  ext1000: V6 ({v6_e['mAP50_95']*100:.2f}%) & V8 ({v8_e['mAP50_95']*100:.2f}%) > Faster R-CNN 3x (32.30%, 70k ảnh).", 11.3, WHITE, False),
    ]])
    slides.append(s)

    # --- SLIDE 12: SAME-FAMILY YOLO BENCHMARK (mAP50-95 · PRECISION · RECALL) ---
    s = bp.SlideBuilder(12, N)
    s.header_footer("10 / ĐỐI CHIẾU CÙNG HỆ YOLO", "So sánh cùng hệ YOLO trên BDD100K (mAP50-95 · Precision · Recall)", "M32 chỉ dùng 3.155 ảnh GT (ít hơn 19×) nhưng tiệm cận nhóm YOLO train trên 59.4k ảnh.")
    rows_yolo = [
        ["Mô hình (Hệ YOLO · 10 lớp BDD100K)", "Ảnh Train", "Tập đo", "mAP50-95", "Precision", "Recall", "mAP50"],
        ["YOLOv8s (DetectionBench · HF)", "59.4k", "BDD Test", "33.25%", "75.38%", "51.63%", "57.93%"],
        ["YOLO26s (DetectionBench · HF)", "59.4k", "BDD Test", "33.86%", "75.49%", "53.07%", "58.76%"],
        ["YOLO11m (DetectionBench · HF)", "59.4k", "BDD Test", "35.57%", "66.78%", "55.61%", "61.10%"],
        ["YOLO26m (DetectionBench · HF)", "59.4k", "BDD Test", "35.88%", "77.04%", "56.05%", "61.55%"],
        [("M32 V6_EFL (YOLO26l · Ngoài tập)", CYAN, True), ("3.155 GT", WHITE, True), "ext1000", (f"{v6_e['mAP50_95']*100:.2f}%", CYAN, True), (f"{v6_e['precision']*100:.2f}%", CYAN, True), (f"{v6_e['recall']*100:.2f}%", CYAN, True), f"{v6_e['mAP50']*100:.2f}%"],
        [("M32 V8_best (YOLO26l · Ngoài tập)", GREEN, True), ("3.155 GT", WHITE, True), "ext1000", (f"{v8_e['mAP50_95']*100:.2f}%", GREEN, True), f"{v8_e['precision']*100:.2f}%", (f"{v8_e['recall']*100:.2f}%", GREEN, True), f"{v8_e['mAP50']*100:.2f}%"],
        [("M32 V8_best (YOLO26l · Chuẩn nhóm)", GOLD, True), ("3.155 GT", WHITE, True), ("Test_300", GOLD, True), (f"{v8_t['mAP50_95']*100:.2f}%", GOLD, True), (f"{v8_t['precision']*100:.2f}%", GOLD, True), (f"{v8_t['recall']*100:.2f}%", WHITE, True), (f"{v8_t['mAP50']*100:.2f}%", GOLD, True)],
    ]
    s.grid_table(0.64, 1.80, [3.72, 1.18, 1.24, 1.48, 1.48, 1.46, 1.48], [0.42] + [0.40] * 7, rows_yolo,
                 aligns=["l"] + ["ctr"] * 6, font_pt=10.8)

    rich_callout(s, 0.64, 5.16, 5.90, 1.62, GOLD, "✓ Hiệu quả cao dù ít hơn 19× dữ liệu", [
        ("Trên ext1000 gốc", f"V6 ({v6_e['mAP50_95']*100:.2f}%) & V8 ({v8_e['mAP50_95']*100:.2f}%) vượt YOLOv8s (33.25%) và Recall YOLO26s"),
        ("Sát nhóm Medium 59.4k", f"V6 đạt P = {v6_e['precision']*100:.2f}% (> YOLO11m 66.78%), kém YOLO26m chỉ 2.2%"),
    ], head_pt=13.0, body_pt=11.2, para_spc_pt=7)
    rich_callout(s, 6.78, 5.16, 5.90, 1.62, CYAN, "Nguồn tham chiếu & Lưu ý công bằng", [
        ("ext1000 vs Test_300", "ext1000 dùng nhãn BDD100K gốc (nhiều vật <16 px) → đối chiếu trực tiếp với DetectionBench"),
        ("Tham chiếu bổ sung", f"DGSS-YOLOv8s (MDPI 2024, 70k): 23.3% mAP50-95 · M32 V5 Test_300: R = {v5_t['recall']*100:.2f}%"),
    ], head_pt=13.0, body_pt=11.2, para_spc_pt=7)
    slides.append(s)

    # --- SLIDE 13: VISUAL DEMO ON TEST_300 ---
    s = bp.SlideBuilder(13, N)
    s.header_footer("11 / MINH CHỨNG TRỰC QUAN", "So sánh trực quan trên ảnh Test_300 chưa từng thấy", "4 góc nhìn trên ảnh Test_300: Team GT | YOLO26l | RT-DETR-L | WBF Ensemble.")
    demos = [
        ("test_ensemble_b4ae70d9-a8099055.jpg", "Ca 1 · Chuẩn hóa xe van → car & bắt sắc nét traffic sign",
         "Đúng quy ước xe van thân liền → car; bắt sắc nét biển báo nhỏ lề đường.", GOLD),
        ("test_ensemble_c1d63428-737aac1d.jpg", "Ca 2 · Phân tách xe tải thùng (truck) & cụm đèn giao thông",
         "Tách rõ truck thùng khỏi bus giữa giao lộ; đủ cụm đèn & biển báo.", CYAN),
    ]
    for idx, (fname, hd, desc, clr) in enumerate(demos):
        dx = 0.64 + idx * 6.12
        s.rect(dx, 1.82, 5.92, 4.96, fill=CARD, border=BORDER, border_pt=1.0)
        s.rect(dx, 1.82, 5.92, 0.06, fill=clr, border=clr, border_pt=0)
        s.image(DEMO_V4_DIR / fname, dx + 0.14, 1.98, 5.64, 3.40, media_store)
        s.textbox(dx + 0.18, 5.50, 5.56, 1.15, [(hd, 13.0, clr, True), (desc, 11.4, MUTED, False)], line_pct=120, para_spc_pt=6)
    slides.append(s)

    # --- SLIDE 14: CONCLUSIONS & ROADMAP ---
    s = bp.SlideBuilder(14, N)
    s.header_footer("12 / KẾT LUẬN & ĐỊNH HƯỚNG", "Khuyến nghị chốt mô hình & Lộ trình nâng cấp Phase 4", "Chốt mô hình triển khai ngay và lộ trình nạp thêm dữ liệu lớp yếu ở Phase 4.")
    cards_end = [
        ("1 · V8_best (Chốt)", GOLD, [("Test P / R", f"{v8_t['precision']:.4f} / {v8_t['recall']:.4f} (~90 FPS)"), ("ext1000", f"mAP {v8_e['mAP50_95']:.4f} (P {v8_e['precision']:.3f}/R {v8_e['recall']:.3f})")], f"Test mAP50-95: {v8_t['mAP50_95']:.4f}"),
        ("2 · V6_EFL (Tổng quát)", CYAN, [("ext1k P / R", f"{v6_e['precision']:.4f} / {v6_e['recall']:.4f}"), ("Test P / R", f"{v6_t['precision']:.4f} / {v6_t['recall']:.4f} · mAP {v6_t['mAP50_95']:.4f}")], f"ext1000 mAP: {v6_e['mAP50_95']:.4f}"),
        ("3 · V5_best / WBF", BLUE, [("V5 Test", f"mAP {v5_t['mAP50_95']:.4f} · P {v5_t['precision']:.3f} / R {v5_t['recall']:.3f}"), ("WBF Test", f"mAP {wbf_t['mAP50_95']:.4f} · P {wbf_t['precision']:.3f} / R {wbf_t['recall']:.3f}")], f"Val {ev_v5['V5_best']['val_300']['mAP50_95']:.4f} · F1 {v5_t_f1:.4f}"),
        ("4 · Bàn giao tái lập", BLUE, [("Mã nguồn", "7 script V4→V8 + JSON"), ("Chất lượng", "Kiểm định 0 rò rỉ dữ liệu")], "Sẵn sàng Phase 4"),
    ]
    for i, (hd, clr, items, res) in enumerate(cards_end):
        spec_card(s, 0.64 + i * 3.09, 1.84, 2.84, 2.40, clr, hd, items, result_line=res, head_pt=13.0, body_pt=10.8)

    rich_callout(s, 0.64, 4.48, 5.90, 2.28, GOLD, "Triển khai ngay", [
        ("Mô hình chính", "M32_V8_best_yolo26.pt (~11 ms/ảnh, vượt cả ensemble)"),
        ("Hậu xử lý", "áp dụng ngưỡng từng lớp (Bundle A) tối đa hóa Macro-F1"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=9)
    rich_callout(s, 6.78, 4.48, 5.90, 2.28, CYAN, "Bước tiếp Phase 4 (thêm dữ liệu thật)", [
        ("Nút thắt còn lại", "thiếu góc nhìn thật ở 87 moto, 118 rider, 9 train"),
        ("Kế hoạch", "nạp 03_Data_BoSung_400_LopYeu + chạy lại công thức V8"),
    ], head_pt=13.4, body_pt=11.6, para_spc_pt=9)
    slides.append(s)

    package_pptx(slides, media_store)

    # Verify XML/rels and run automated text-density + font-size audit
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
        print("--- Slide Readability & Text-Density Audit ---")
        for s_entry in slide_entries:
            root = ET.fromstring(zchk.read(s_entry))
            para_texts = []
            font_sizes = []
            for p in root.findall(".//a:p", ns):
                txt = "".join((t.text or "") for t in p.findall(".//a:t", ns)).strip()
                if txt:
                    para_texts.append(txt)
                for rpr in p.findall(".//a:rPr", ns):
                    if "sz" in rpr.attrib:
                        font_sizes.append(int(rpr.attrib["sz"]) / 100.0)
            # Exclude eyebrow/footer chrome from body stats when reporting word counts
            words = sum(len(t.split()) for t in para_texts)
            max_p = max((len(t) for t in para_texts), default=0)
            min_pt = min(font_sizes) if font_sizes else 0.0
            print(f"  {s_entry.split('/')[-1]:10s} | words={words:3d} | paras={len(para_texts):2d} | max_para_chars={max_p:3d} | min_font={min_pt:.1f}pt")


if __name__ == "__main__":
    build_deck()
