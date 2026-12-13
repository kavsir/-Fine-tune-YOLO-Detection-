"""Generate 12-slide Dark Navy Executive presentation on M32's 6 handover models:
D:\\build phase1\\M32_Bao_Cao_Chi_Tiet_6_Mo_Hinh.pptx (with native Speaker Notes).
"""
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
HANDOVER = ROOT / "M32_BanGiao_Phong"
sys.path.insert(0, str(PILOT))

import build_report_pptx as bp
import build_report_pptx_v8 as bv8

OUT_PPTX = ROOT / "M32_Bao_Cao_Chi_Tiet_6_Mo_Hinh.pptx"
CHART_DIR = PILOT / "report_charts_6models"
COVER_HERO = PILOT / "report_charts_v8" / "cover_v8_hero.jpg"
FLOW_IMG = HANDOVER / "architecture" / "02_Model_Training_Compression_Flow.png"
TEMPLATE_PPTX = bv8.TEMPLATE_PPTX

bp.FOOTER_LEFT = "M32  /  CHI TIẾT 6 MÔ HÌNH BÀN GIAO  /  KIẾN TRÚC · PHƯƠNG PHÁP · OPENVINO INT8"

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
GREEN = bv8.GREEN
SLATE = bv8.SLATE


def load_reports() -> dict:
    return {
        "v5": json.loads((PILOT / "v5_idea1_report.json").read_text(encoding="utf-8")),
        "v6": json.loads((PILOT / "v6_decoupled_ltod_report.json").read_text(encoding="utf-8")),
        "v8a": json.loads((PILOT / "v8a_zero_retrain_report.json").read_text(encoding="utf-8")),
        "v8b": json.loads((PILOT / "v8b_training_report.json").read_text(encoding="utf-8")),
        "lite": json.loads((PILOT / "v8_lite_speed_accuracy_report.json").read_text(encoding="utf-8")),
        "int8": json.loads((PILOT / "v8_int8_compression_report.json").read_text(encoding="utf-8")),
    }


def make_charts(reps: dict) -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Arial"
    paths = {"cover_hero": COVER_HERO, "flow": FLOW_IMG}

    ev_v5 = reps["v5"]["evaluation"]
    ev_v6 = reps["v6"]["evaluation"]
    ev_v8 = reps["v8b"]["evaluation"]
    ev_li = reps["lite"]["evaluation"]
    m_i8 = reps["int8"]["models"]

    # ------------------------------------------------------------------
    # Chart 1 (Slide 9): Weak-4 Classes mAP50-95 on Test_300 across 6 models
    # ------------------------------------------------------------------
    weak_cls = ["rider", "motorcycle", "bicycle", "train"]
    weak_labels = ["rider\n(8 box Test)", "motorcycle\n(6 box Test)", "bicycle\n(16 box Test)", "train\n(1 box Test)"]

    def get_weak(d_test: dict, use_weak4_key: bool = False) -> list[float]:
        if use_weak4_key:
            w4 = d_test["weak4_mAP50_95"]
            return [w4[c] for c in weak_cls]
        pc = d_test["per_class"]
        return [pc[c]["mAP50_95"] for c in weak_cls]

    series_w4 = [
        ("V8_best (.pt)", GOLD, get_weak(ev_v8["V8_LightCP_win"]["test_300"])),
        ("V5_best (.pt)", CYAN, get_weak(ev_v5["V5_best"]["test_300"])),
        ("V6_EFL (.pt)", BLUE, get_weak(ev_v6["V6_EFL_win"]["test_300"])),
        ("V8_best INT8", WHITE, get_weak(m_i8["V8_best_26l"]["eval"]["ov_int8_test_300"], True)),
        ("V8_lite (.pt)", GREEN, get_weak(ev_li["V8_lite_26s@960"]["test_300"])),
        ("V8_lite INT8", "#A78BFA", get_weak(m_i8["V8_lite_26s"]["eval"]["ov_int8_test_300"], True)),
    ]

    fig, ax = plt.subplots(figsize=(7.7, 4.75), dpi=220)
    bv8._style_ax(fig, ax)
    x = np.arange(len(weak_cls))
    w = 0.13
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series_w4))
    for off, (lbl, clr, vals) in zip(offsets, series_w4):
        clr_hex = clr if clr.startswith("#") else f"#{clr}"
        bars = ax.bar(x + off, vals, w * 0.92, color=clr_hex, label=lbl, zorder=3)
        for idx_b, bar in enumerate(bars):
            hv = bar.get_height()
            # Annotate all bars vertically-staggered or small crisp font to prevent overlaps
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.014,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                color=clr_hex,
                fontsize=7.3,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(weak_labels, color=f"#{WHITE}", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 0.98)
    ax.set_ylabel("mAP50-95 trên Test_300", color=f"#{MUTED}", fontsize=9.0)
    ax.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, frameon=False, labelcolor=f"#{WHITE}", fontsize=8.0)
    fig.suptitle("4 lớp yếu trên Test_300 của 6 mô hình bàn giao", x=0.04, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = CHART_DIR / "chart_1_weak4_6models.png"
    fig.savefig(p1, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["weak4"] = p1

    # ------------------------------------------------------------------
    # Chart 2 (Slide 10): File Size (MB) & CPU e2e FPS (i5-14400F @960px)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 4.75), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.18]})
    bv8._style_ax(fig, ax1)
    bv8._style_ax(fig, ax2)

    sz_labels = ["V8_best / V5\n/ V6 (.pt)", "V8_best\nOV INT8", "V8_lite\n(.pt)", "V8_lite\nOV INT8", "V8_nano\n(Ref .pt)"]
    sz_vals = [
        m_i8["V8_best_26l"]["size_mb"]["pt_fp16"],
        m_i8["V8_best_26l"]["size_mb"]["ov_int8_total"],
        m_i8["V8_lite_26s"]["size_mb"]["pt_fp16"],
        m_i8["V8_lite_26s"]["size_mb"]["ov_int8_total"],
        5.26,
    ]
    sz_cols = [f"#{GOLD}", f"#{CYAN}", f"#{GREEN}", "#A78BFA", f"#{SLATE}"]
    y1 = np.arange(len(sz_labels))
    bars1 = ax1.barh(y1, sz_vals, 0.54, color=sz_cols, zorder=3)
    for bar, v in zip(bars1, sz_vals):
        ax1.text(v + 1.1, bar.get_y() + bar.get_height() / 2, f"{v:.1f} MB", va="center", color=f"#{WHITE}", fontsize=8.0, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(sz_labels, color=f"#{WHITE}", fontsize=8.1, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 66)
    ax1.set_xlabel("Dung lượng (MB)", color=f"#{MUTED}", fontsize=8.5)
    ax1.set_title("Kích thước trọng số (MB)", color=f"#{WHITE}", fontsize=9.6, fontweight="bold", pad=8)
    ax1.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", length=0)

    fps_labels = [
        "V8_best\nPT e2e",
        "V8_best\nORT INT8",
        "V8_best\nOV INT8",
        "V8_lite\nPT e2e",
        "V8_lite\nOV INT8",
        "V8_nano\n(Ref CPU)",
    ]
    fps_vals = [
        m_i8["V8_best_26l"]["cpu_benchmark"]["pt_fp32_e2e"]["e2e_fps"],
        m_i8["V8_best_26l"]["cpu_benchmark"]["ort_int8_e2e"]["e2e_fps"],
        m_i8["V8_best_26l"]["cpu_benchmark"]["ov_int8_e2e"]["e2e_fps"],
        m_i8["V8_lite_26s"]["cpu_benchmark"]["pt_fp32_e2e"]["e2e_fps"],
        m_i8["V8_lite_26s"]["cpu_benchmark"]["ov_int8_e2e"]["e2e_fps"],
        25.73,
    ]
    fps_cols = [f"#{GOLD}", f"#{RED}", f"#{CYAN}", f"#{GREEN}", "#A78BFA", f"#{SLATE}"]
    y2 = np.arange(len(fps_labels))
    bars2 = ax2.barh(y2, fps_vals, 0.54, color=fps_cols, zorder=3)
    for bar, v in zip(bars2, fps_vals):
        ax2.text(v + 0.55, bar.get_y() + bar.get_height() / 2, f"{v:.2f} FPS", va="center", color=f"#{WHITE}", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(fps_labels, color=f"#{WHITE}", fontsize=8.1, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 34)
    ax2.set_xlabel("CPU e2e FPS (i5-14400F, 960px, b=1)", color=f"#{MUTED}", fontsize=8.5)
    ax2.set_title("Tốc độ CPU End-to-End (FPS)", color=f"#{WHITE}", fontsize=9.6, fontweight="bold", pad=8)
    ax2.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", length=0)

    fig.suptitle("Nén OpenVINO INT8: Giảm ~50% dung lượng & tăng tốc CPU tới 2.02×", x=0.03, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p2 = CHART_DIR / "chart_2_size_speed_6models.png"
    fig.savefig(p2, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["size_speed"] = p2

    # ------------------------------------------------------------------
    # Chart 3 (Slide 11): Pareto Scatter (CPU e2e FPS vs Test_300 mAP50-95)
    # ------------------------------------------------------------------
    pts = [
        ("V8_best (.pt) (0.648)", 3.00, ev_v8["V8_LightCP_win"]["test_300"]["mAP50_95"], 50.63, GOLD, (4.3, 0.678)),
        ("V5_best (0.638) / V6_EFL (0.637)", 3.00, ev_v5["V5_best"]["test_300"]["mAP50_95"], 50.63, CYAN, (1.2, 0.565)),
        ("V8_best OV INT8 (0.627)", m_i8["V8_best_26l"]["cpu_benchmark"]["ov_int8_e2e"]["e2e_fps"], m_i8["V8_best_26l"]["eval"]["ov_int8_test_300"]["mAP50_95"], 25.26, WHITE, (8.3, 0.638)),
        ("V8_lite (.pt) (0.547)", m_i8["V8_lite_26s"]["cpu_benchmark"]["pt_fp32_e2e"]["e2e_fps"], ev_li["V8_lite_26s@960"]["test_300"]["mAP50_95"], 19.44, GREEN, (7.6, 0.500)),
        ("V8_lite OV INT8 (0.538)", m_i8["V8_lite_26s"]["cpu_benchmark"]["ov_int8_e2e"]["e2e_fps"], m_i8["V8_lite_26s"]["eval"]["ov_int8_test_300"]["mAP50_95"], 10.11, "#A78BFA", (15.4, 0.568)),
        ("V8_nano (Ref) (0.403)", 25.73, ev_li["V8_nano_26n@960"]["test_300"]["mAP50_95"], 5.26, SLATE, (19.6, 0.422)),
    ]

    fig, ax = plt.subplots(figsize=(5.45, 2.75), dpi=220)
    bv8._style_ax(fig, ax)
    frontier_x = [3.00, m_i8["V8_best_26l"]["cpu_benchmark"]["ov_int8_e2e"]["e2e_fps"], m_i8["V8_lite_26s"]["cpu_benchmark"]["pt_fp32_e2e"]["e2e_fps"], m_i8["V8_lite_26s"]["cpu_benchmark"]["ov_int8_e2e"]["e2e_fps"], 25.73]
    frontier_y = [ev_v8["V8_LightCP_win"]["test_300"]["mAP50_95"], m_i8["V8_best_26l"]["eval"]["ov_int8_test_300"]["mAP50_95"], ev_li["V8_lite_26s@960"]["test_300"]["mAP50_95"], m_i8["V8_lite_26s"]["eval"]["ov_int8_test_300"]["mAP50_95"], ev_li["V8_nano_26n@960"]["test_300"]["mAP50_95"]]
    ax.plot(frontier_x, frontier_y, linestyle="--", color=f"#{CYAN}", linewidth=1.2, alpha=0.75, zorder=2)

    # Extra ring for V6_EFL right behind V5_best
    ax.scatter([3.00], [ev_v6["V6_EFL_win"]["test_300"]["mAP50_95"]], s=50.64 * 4.5, color=f"#{BLUE}", edgecolors=f"#{BG}", linewidths=1.1, zorder=3)

    for label, fx, fy, mb, clr, (tx, ty) in pts:
        clr_hex = clr if clr.startswith("#") else f"#{clr}"
        ax.scatter([fx], [fy], s=mb * 4.5, color=clr_hex, edgecolors=f"#{BG}", linewidths=1.2, zorder=4)
        ha = "right" if tx < fx and abs(tx - fx) > 2 else "left"
        ax.annotate(
            label,
            xy=(fx, fy),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            color=clr_hex,
            fontsize=7.2,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=clr_hex, lw=0.75, alpha=0.8),
            zorder=5,
        )

    ax.set_xlim(0.2, 28.5)
    ax.set_ylim(0.37, 0.715)
    ax.set_xlabel("CPU e2e FPS (i5-14400F, 960px)", color=f"#{MUTED}", fontsize=8.0)
    ax.set_ylabel("Test_300 mAP50-95", color=f"#{MUTED}", fontsize=8.0)
    ax.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Biên Pareto: Độ chính xác vs Tốc độ CPU (kích thước điểm = MB)", color=f"#{WHITE}", fontsize=8.8, fontweight="bold", pad=6)
    fig.tight_layout()
    p3 = CHART_DIR / "chart_3_metrics_pareto_6models.png"
    fig.savefig(p3, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["pareto"] = p3

    return paths


def _notes_xml(slide_idx: int, note_text: str) -> str:
    paras = []
    for line in note_text.strip().splitlines():
        txt = line.strip()
        if not txt:
            paras.append('<a:p><a:endParaRPr lang="vi-VN"/></a:p>')
        else:
            paras.append(
                f'<a:p><a:r><a:rPr lang="vi-VN" dirty="0"/><a:t>{escape(txt)}</a:t></a:r>'
                f'<a:endParaRPr lang="vi-VN" dirty="0"/></a:p>'
            )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
        '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>'
        '<p:sp><p:nvSpPr><p:cNvPr id="4" name="Slide Number Placeholder 3"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldNum" sz="quarter" idx="10"/></p:nvPr></p:nvSpPr><p:spPr/>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:fld id="{{F7021451-1387-4CA6-816F-3879F97B5CBC}}" type="slidenum"><a:rPr lang="en-US"/><a:t>{slide_idx}</a:t></a:fld><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>'
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
    )


def package_pptx_with_notes(slides: list, notes_list: list[str], media_store: dict[str, bytes]):
    assert len(slides) == len(notes_list), "slides and notes_list must match length"
    N = len(slides)
    with zipfile.ZipFile(TEMPLATE_PPTX, "r") as zin, zipfile.ZipFile(OUT_PPTX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        skip_prefixes = ("ppt/slides/", "ppt/media/", "ppt/notesSlides/")
        skip_exact = {"[Content_Types].xml", "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels"}
        for item in zin.infolist():
            fn = item.filename
            if fn in skip_exact or fn.startswith(skip_prefixes):
                continue
            zout.writestr(item, zin.read(fn))

        for idx, (sb, note_txt) in enumerate(zip(slides, notes_list), 1):
            zout.writestr(f"ppt/slides/slide{idx}.xml", sb.to_xml().encode("utf-8"))
            slide_rels = sb.to_rels_xml().replace(
                "</Relationships>",
                f'<Relationship Id="rId999" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{idx}.xml"/></Relationships>',
            )
            zout.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", slide_rels.encode("utf-8"))
            zout.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", _notes_xml(idx, note_txt).encode("utf-8"))
            note_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{idx}.xml"/>'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
                '</Relationships>'
            )
            zout.writestr(f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels", note_rels.encode("utf-8"))

        for mname, mbytes in media_store.items():
            zout.writestr(f"ppt/media/{mname}", mbytes)

        sld_id_xml = "".join(f'<p:sldId id="{256 + i}" r:id="rId{100 + i}"/>' for i in range(1, N + 1))
        pres_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            '<p:notesMasterIdLst><p:notesMasterId r:id="rId6"/></p:notesMasterIdLst>'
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
            '<Relationship Id="rId6" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
        ]
        for i in range(1, N + 1):
            pres_rels.append(
                f'<Relationship Id="rId{100 + i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
        zout.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rels) + "</Relationships>",
        )

        ct_overrides = [
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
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
            ct_overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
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


def build_deck():
    reps = load_reports()
    charts = make_charts(reps)
    media_store: dict[str, bytes] = {}
    slides: list[bp.SlideBuilder] = []
    notes: list[str] = []
    N = 12

    ev_v5 = reps["v5"]["evaluation"]
    ev_v6 = reps["v6"]["evaluation"]
    ev_v8 = reps["v8b"]["evaluation"]
    ev_li = reps["lite"]["evaluation"]
    hw_li = reps["lite"]["hardware_benchmark"]
    m_i8 = reps["int8"]["models"]

    # Convenience extracts
    v8_t = ev_v8["V8_LightCP_win"]["test_300"]
    v8_v = ev_v8["V8_LightCP_win"]["val_300"]
    v8_e = ev_v8["V8_LightCP_win"]["ext1000"]

    v5_t = ev_v5["V5_best"]["test_300"]
    v5_v = ev_v5["V5_best"]["val_300"]
    v5_e = ev_v5["V5_best"]["ext1000"]
    v5_tta_t = ev_v5["V5_best_TTA"]["test_300"]
    v5_sta_t = ev_v5["V5_standalone"]["test_300"]
    wbf_t = ev_v5["WBF_V5_RTDETR"]["test_300"]

    v6_t = ev_v6["V6_EFL_win"]["test_300"]
    v6_v = ev_v6["V6_EFL_win"]["val_300"]
    v6_e = ev_v6["V6_EFL_win"]["ext1000"]

    li_t = ev_li["V8_lite_26s@960"]["test_300"]
    li_v = ev_li["V8_lite_26s@960"]["val_300"]
    li_e = ev_li["V8_lite_26s@960"]["ext1000"]

    na_t = ev_li["V8_nano_26n@960"]["test_300"]
    na_v = ev_li["V8_nano_26n@960"]["val_300"]
    na_e = ev_li["V8_nano_26n@960"]["ext1000"]

    i8b = m_i8["V8_best_26l"]
    i8l = m_i8["V8_lite_26s"]

    # ==================================================================
    # SLIDE 1: COVER
    # ==================================================================
    s = bp.SlideBuilder(1, N)
    s.textbox(0.64, 0.36, 7.2, 0.30, [("DỰ ÁN M32  /  BÁO CÁO KỸ THUẬT 6 MÔ HÌNH BÀN GIAO", 11.5, CYAN, True)], spc=150)
    s.textbox(0.64, 0.80, 6.9, 1.35, [("CHI TIẾT 6 MÔ HÌNH\nBÀN GIAO M32", 34, WHITE, True)], line_pct=112)
    s.textbox(0.64, 2.26, 6.8, 0.85, [(
        "Giải phẫu phương pháp bên trong từng mô hình, khác biệt kiến trúc so với YOLO26 gốc và kết quả nén OpenVINO INT8 chạy CPU thực tế.",
        14.2, MUTED, False,
    )], line_pct=128)
    s.rect(0.64, 3.28, 6.8, 1.00, fill=CARD, border=BORDER, border_pt=1.0)
    s.rect(0.64, 3.28, 0.08, 1.00, fill=GOLD, border=GOLD, border_pt=0)
    s.textbox(0.84, 3.38, 6.45, 0.80, [
        ("6 Bộ trọng số hoàn chỉnh (4 .pt FP16 + 2 OpenVINO INT8)", 12.6, GOLD, True),
        ("Đạt chuẩn 10/10 lớp BDD100K, đo chuẩn xác trên Test_300 / Val_300 / ext1000 (không rò rỉ dữ liệu).", 11.0, MUTED, False),
    ], line_pct=120, para_spc_pt=3)

    s.image(charts["cover_hero"], 7.72, 0.62, 4.96, 3.66, media_store)
    s.rect(7.72, 4.28, 4.96, 0.36, fill=CARD_ALT, border=BORDER_SUB, border_pt=0.8)
    s.textbox(7.80, 4.32, 4.80, 0.28, [("Ảnh minh họa dự đoán thực tế trên Test_300 @ 960px (10/10 lớp)", 10.2, MUTED, False)], align="ctr", valign="ctr")

    kpis_1 = [
        (GOLD, "6", "Bộ trọng số bàn giao", "4 file .pt + 2 gói OpenVINO INT8\n(gọn sạch tại M32_BanGiao_Phong/)"),
        (CYAN, f"{v8_t['mAP50_95']:.4f}", "Đỉnh Test_300 mAP50-95", f"V8_best · mAP50={v8_t['mAP50']:.4f}\nP={v8_t['precision']:.4f} · R={v8_t['recall']:.4f}"),
        (GREEN, f"{i8l['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS", "Tốc độ CPU e2e thực tế", "V8_lite OpenVINO INT8 (10.11 MB)\n5.0× nhanh hơn V8_best .pt CPU"),
        (BLUE, "10 / 10", "Đủ 10/10 lớp mục tiêu", "Khắc phục triệt để lớp yếu\n(rider, moto, bicycle, train)"),
    ]
    for i, (clr, val, lbl, sub) in enumerate(kpis_1):
        s.kpi_card(0.64 + i * 3.09, 4.88, 2.88, 1.88, clr, val, lbl, sub, val_pt=25)

    s.line(0.64, 7.02, 12.68, 7.02, color=BORDER, pt=1.0)
    s.textbox(0.64, 7.10, 10.2, 0.24, [(bp.FOOTER_LEFT, 9, MUTED, False)], spc=75)
    s.textbox(11.30, 7.09, 1.38, 0.24, [(f"01 / {N:02d}", 10, MUTED, False)], align="r")
    slides.append(s)
    notes.append(
        "Kính chào thầy/cô và các anh chị. Bài trình bày này tổng hợp chi tiết kỹ thuật của đúng 6 bộ trọng số M32 đã hoàn thiện và bàn giao: "
        "4 mô hình PyTorch (.pt FP16) gồm V8_best, V5_best, V6_EFL, V8_lite và 2 gói OpenVINO INT8 chạy CPU gồm V8_best INT8 và V8_lite INT8.\n"
        "Trọng tâm của báo cáo không chỉ nêu điểm số mà giải thích rõ từng phương pháp bên trong (Loss, KD, Copy-Paste, Freeze, Quantization) và điểm khác biệt kiến trúc so với YOLO26 gốc."
    )

    # ==================================================================
    # SLIDE 2: TỔNG QUAN 6 BỘ TRỌNG SỐ & LUỒNG HÌNH THÀNH
    # ==================================================================
    s = bp.SlideBuilder(2, N)
    s.header_footer("01 / TOÀN CẢNH BÀN GIAO", "Bản đồ 6 mô hình đề xuất & Vị trí trong pipeline M32", "Từ 2 backbone chuẩn YOLO26l (24.75M) & YOLO26s (9.47M), áp dụng chuỗi kỹ thuật chuyên biệt hóa thành 6 cấu hình bàn giao.")
    s.image(charts["flow"], 0.64, 1.84, 7.36, 3.88, media_store)
    bv8.rich_callout(s, 0.64, 5.84, 7.36, 1.02, BLUE, "Chuỗi tiến hóa có kiểm soát (Zero-bloat khi suy luận)", [
        ("Nguyên tắc cốt lõi", "Mọi kỹ thuật phức tạp (WBF + RT-DETR-L, Loss cân bằng, Feature KD 1×1, SAM2.1 Copy-Paste) chỉ chạy lúc offline/train; trọng số xuất ra giữ kiến trúc YOLO26 thuần."),
    ], head_pt=12.4, body_pt=10.6, para_spc_pt=3.0)

    bv8.spec_card(s, 8.20, 1.84, 4.48, 2.52, GOLD, "Nhóm A · 4 Mô hình PyTorch (.pt · GPU/Server)", [
        ("#1 V8_best (50.63 MB)", "Đỉnh Test_300 (0.6482), mạnh 4 lớp yếu", GOLD),
        ("#2 V5_best (50.63 MB)", "High-Recall (0.8440), Teacher WBF+RT", CYAN),
        ("#3 V6_EFL (50.64 MB)", "Đỉnh ext1000 (0.3365), Head Equalized FL", BLUE),
        ("#4 V8_lite (19.44 MB)", "26s Feature KD, 11.43 FPS CPU / 403.6 GPU", GREEN),
    ], head_pt=12.6, body_pt=10.6)

    bv8.spec_card(s, 8.20, 4.52, 4.48, 2.34, CYAN, "Nhóm B · 2 Gói OpenVINO INT8 + 2 Đối chứng", [
        ("#5 V8_best OV INT8 (25.26 MB)", "mAP 0.6272 · 6.07 FPS CPU (2.02× PT)", WHITE),
        ("#6 V8_lite OV INT8 (10.11 MB)", "mAP 0.5385 · 15.09 FPS CPU (1.40× PT)", WHITE),
        ("Ref · V8_nano (5.26 MB)", "25.73 FPS CPU nhưng mất train (0.4033)", MUTED),
        ("Ref · WBF(V5 + RT-DETR-L)", "Ensemble offline 0.6428 / mAP50 0.8831", MUTED),
    ], head_pt=12.6, body_pt=10.5)
    slides.append(s)
    notes.append(
        "Slide 2 trình bày toàn cảnh luồng hình thành 6 trọng số bàn giao.\n"
        "- Nhóm A (4 file .pt): V5_best (đào tạo bằng Teacher WBF V4+RT-DETR-L và Focaler-Inner-CIoU), V6_EFL (đóng băng 23 tầng dùng Equalized Focal Loss), "
        "V8_best (ghép nhẹ 150 ảnh SAM2.1 Copy-Paste + mở toàn mạng chưng cất từ V5_best), và V8_lite (thu nhỏ về YOLO26s qua Cross-Scale Feature KD).\n"
        "- Nhóm B (2 gói OpenVINO INT8): Nén hậu huấn luyện NNCF từ V8_best và V8_lite, giúp giảm gần 50% dung lượng và tăng tốc CPU thuần từ 1.40x tới 2.02x."
    )

    # ==================================================================
    # SLIDE 3: KHÁC BIỆT KIẾN TRÚC SO VỚI YOLO26 GỐC
    # ==================================================================
    s = bp.SlideBuilder(3, N)
    s.header_footer("02 / KIẾN TRÚC & SO SÁNH YOLO26 GỐC", "Khác gì so với YOLO26 gốc? Tối ưu lúc Train, nhẹ chuẩn lúc Chạy", "Tránh hiểu nhầm: M32 KHÔNG gắn Transformer nặng vào mô hình chạy thật — toàn bộ cải tiến nằm ở quy trình học, loss và nén.")
    rows_arch = [
        ["Thành phần", "YOLO26 gốc (Stock)", "M32 (#1 V8_best / #2 V5 / #3 V6_EFL)", "M32 (#4 V8_lite · #5–6 INT8)"],
        ["Backbone & Neck", "YOLO26l (24.75M, 86.5G)\nP3–P4–P5 + C2PSA", ("Giữ nguyên kiến trúc 26l (0 overhead khi infer)", WHITE, False), ("YOLO26s (9.47M, 20.8G)\nNhỏ hơn 2.6× params, 4.2× FLOPs", GREEN, True)],
        ["Head & Postprocess", "One-to-One NMS-free\n(End-to-end 300 queries)", ("Giữ nguyên One-to-One NMS-free\nV6 mở khóa chỉ 2.81M params Head", CYAN, True), ("#4 giữ Head 26s\n#5–6 giữ nguyên Head, lượng tử hóa INT8", WHITE, False)],
        ["Loss Hàm mục tiêu", "BCE + CIoU + ProgLoss/STAL\n(Mặc định Ultralytics)", ("V5: Focaler-Inner-CIoU (lõi 0.75)\nV6: Equalized Focal Loss (CVPR22)", GOLD, True), ("V8_lite: Focaler-Inner-CIoU + MSE Feature\n(Đẩy gradient tập trung lõi box)", WHITE, False)],
        ["Teacher / Kiến thức lai", "Không có Teacher\n(Tự học từ nhãn gốc)", ("V5 học từ WBF(V4 + RT-DETR-L)\nV8_best học tiếp KD dis=2.5 từ V5", GOLD, True), ("V8_lite gắn Conv 1×1 chiếu P3/P4/P5\nhọc từ V8_best → tháo bỏ trước export", GREEN, True)],
        ["Triển khai CPU", "FP32 / FP16 PyTorch gốc", ("V8_best .pt: 50.63 MB · 3.00 FPS CPU e2e", MUTED, False), ("OpenVINO IR + NNCF INT8 (28 ảnh calib)\n25.26 MB (6.07 FPS) · 10.11 MB (15.09 FPS)", CYAN, True)],
    ]
    s.grid_table(0.64, 1.82, [2.05, 2.80, 3.85, 3.34], [0.46, 0.74, 0.74, 0.78, 0.80, 0.78], rows_arch,
                 aligns=["l", "l", "l", "l"], font_pt=10.1)

    bv8.rich_callout(s, 0.64, 6.18, 12.04, 0.72, GOLD, "Vì sao không triển khai kiến trúc lai YOLO + Transformer trong sản phẩm?", [
        ("Thí nghiệm đối chứng thực tế", "RT-DETR-L chạy độc lập chỉ đạt 0.5701 và tốn 63.28 MB + độ trễ Transformer cao; đưa RT-DETR-L làm Teacher offline (WBF 0.65+0.35) giúp chưng cất tri thức toàn cục sang YOLO26 1 nhánh mà không hy sinh tốc độ."),
    ], head_pt=11.8, body_pt=10.2, para_spc_pt=2.0)
    slides.append(s)
    notes.append(
        "Slide 3 trả lời trực tiếp câu hỏi cốt lõi của hội đồng/nhóm: 6 mô hình M32 khác gì YOLO26 gốc?\n"
        "- Thứ nhất: Kiến trúc đồ thị chạy thật (Backbone C2PSA, Neck P3-P5, Head One-to-One NMS-free) được GIỮ NGUYÊN hoàn toàn ở cả 26l và 26s. Tức độ trễ khi suy luận không bị phình.\n"
        "- Thứ hai: Toàn bộ sự khác biệt nằm ở quá trình train: V5 thay CIoU bằng Focaler-Inner-CIoU và nhận nhãn đồng thuận từ WBF(V4 + RT-DETR-L); "
        "V6 đóng băng 23 tầng Backbone+Neck và thay BCE bằng Equalized Focal Loss; V8_lite gắn tạm lớp chiếu 1x1 trên 3 tầng P3/P4/P5 để bắt chước feature của V8_best rồi tháo sạch khi xuất model.\n"
        "- Thứ ba: Khi đóng gói CPU, OpenVINO IR + NNCF INT8 lượng tử hóa trọng số và activation về 8-bit giúp nhanh gấp 2 lần."
    )

    # ==================================================================
    # SLIDE 4: MODEL #1 — V8_best (50.63 MB · YOLO26l)
    # ==================================================================
    s = bp.SlideBuilder(4, N)
    s.header_footer("03 / PHƯƠNG PHÁP TỪNG MÔ HÌNH (#1/6)", "V8_best (.pt) — Mô hình chính xác cao nhất toàn dự án", "Vai trò: Mô hình chủ lực cho GPU/Server. Kết hợp tăng cường nhãn hiếm SAM2.1 siêu nhẹ + Unfrozen Mosaic KD từ V5_best.")

    kpis_4 = [
        (GOLD, f"{v8_t['mAP50_95']:.4f}", "Test_300 mAP50-95", f"mAP50 = {v8_t['mAP50']:.4f} (Top 1)"),
        (CYAN, f"{v8_t['precision']:.4f}", "Precision (Độ chính xác)", f"Recall = {v8_t['recall']:.4f} (cân bằng)"),
        (GREEN, f"{v8_e['mAP50_95']:.4f}", "ext1000 ngoài miền", f"Val_300 = {v8_v['mAP50_95']:.4f}"),
        (BLUE, "50.63 MB", "24.75M · 86.5 GFLOPs", "GPU b8: 174.2 FPS · CPU: 3.24 FPS"),
    ]
    for i, (clr, val, lbl, sub) in enumerate(kpis_4):
        s.kpi_card(0.64 + i * 3.09, 1.82, 2.88, 1.38, clr, val, lbl, sub, val_pt=23)

    bv8.spec_card(s, 0.64, 3.38, 3.86, 3.44, GOLD, "1 · Light SAM2.1 Copy-Paste (150 ảnh)", [
        ("Vấn đề trước đó (V7)", "Ghép 600 ảnh gây lệch nền → Precision tụt.", WHITE),
        ("Giải pháp V8_best", "Giới hạn đúng 150 ảnh tăng cường (max_reuse=3).", GOLD),
        ("Chống giả ảnh", "Gain ánh sáng 0.78–1.22, IoU chèn ≤ 0.05 (cấm đè).", CYAN),
        ("Sản lượng thêm", "+109 rider, +79 motorcycle, +71 bicycle (3.506 train).", GREEN),
    ], result_line="Bổ sung đúng 3 lớp yếu, không làm nhiễu nền", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 4.73, 3.38, 3.86, 3.44, CYAN, "2 · Unfrozen Mosaic KD (8 epoch)", [
        ("Mở khóa toàn mạng", "freeze=0, AdamW lr0=0.0001 (học tinh rất nhỏ).", WHITE),
        ("Điều tiết Mosaic", "mosaic=0.50 + close_mosaic=3 epoch cuối để ổn định box.", CYAN),
        ("Chưng cất từ V5_best", "Dis=2.5 truyền kiến thức cân bằng từ Teacher V5.", GOLD),
        ("Tránh quên lớp hiếm", "Tốc độ học nhỏ giữ vững lớp train ít mẫu.", GREEN),
    ], result_line="Hội tụ mượt chỉ trong 8 epoch fine-tune", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 8.82, 3.38, 3.86, 3.44, GREEN, "3 · Model Soup & Kết quả 4 lớp yếu", [
        ("V8_LightCP_soup30", "Trộn trọng số với tỷ lệ α=0.30 tăng khái quát hóa.", WHITE),
        ("4 lớp yếu Test_300", "rider 0.4796 · moto 0.4570 · bic 0.4723 · train 0.7960.", GOLD),
        ("Đỉnh ngoài miền", "ext1000 đạt 0.3360 (giữ chất lượng trên ảnh lạ).", CYAN),
        ("Điểm đánh đổi", "Nặng 50.63 MB, CPU e2e chỉ 3.00 FPS → cần nén INT8.", RED),
    ], result_line="Top 1 toàn dự án: Test mAP50-95 = 0.6482", head_pt=12.6, body_pt=10.5)
    slides.append(s)
    notes.append(
        "Slide 4 đi sâu vào Mô hình #1 V8_best — mô hình đạt đỉnh 0.6482 mAP50-95.\n"
        "- Bước 1 (Light SAM2.1 Copy-Paste): Ở thử nghiệm V7 trước đó, ghép 600 ảnh làm quá nhiều vật thể giả khiến Precision giảm. Sang V8, nhóm tiết chế còn đúng 150 ảnh, tái sử dụng vật thể tối đa 3 lần, cân sáng 0.78–1.22 và bắt buộc IoU <= 0.05 để không đè lên xe khác — thu được +109 rider, +79 motorcycle và +71 bicycle.\n"
        "- Bước 2 (Unfrozen Mosaic KD): Mở khóa toàn bộ 24.75M tham số (freeze=0) với AdamW lr0=1e-4, mosaic 0.5 tắt ở 3 epoch cuối, đồng thời nhận chưng cất (dis=2.5) từ Teacher V5_best.\n"
        "- Bước 3: Áp dụng Model Soup 30% giúp cả 4 lớp yếu đều bứt phá đồng loạt (rider 0.4796, moto 0.4570, bicycle 0.4723, train 0.7960)."
    )

    # ==================================================================
    # SLIDE 5: MODEL #2 — V5_best (50.63 MB · YOLO26l)
    # ==================================================================
    s = bp.SlideBuilder(5, N)
    s.header_footer("03 / PHƯƠNG PHÁP TỪNG MÔ HÌNH (#2/6)", "V5_best (.pt) — Mô hình Recall cao nhất & Teacher của V8", "Vai trò: Cân bằng nhạy-bắt cao nhất (Recall 0.8440), kết hợp tri thức lai YOLO + RT-DETR-L qua WBF offline.")

    kpis_5 = [
        (CYAN, f"{v5_t['mAP50_95']:.4f}", "Test_300 mAP50-95", f"+TTA đạt {v5_tta_t['mAP50_95']:.4f}"),
        (GOLD, f"{v5_t['recall']:.4f}", "Recall cao nhất (.pt)", f"Precision = {v5_t['precision']:.4f}"),
        (GREEN, f"{v5_v['mAP50_95']:.4f}", "Val_300 dẫn đầu (.pt)", f"ext1000 = {v5_e['mAP50_95']:.4f}"),
        (BLUE, "0.6428", "WBF(V5 + RT-DETR-L)", f"WBF mAP50 = {wbf_t['mAP50']:.4f}"),
    ]
    for i, (clr, val, lbl, sub) in enumerate(kpis_5):
        s.kpi_card(0.64 + i * 3.09, 1.82, 2.88, 1.38, clr, val, lbl, sub, val_pt=23)

    bv8.spec_card(s, 0.64, 3.38, 3.86, 3.44, CYAN, "1 · WBF Consensus (YOLO V4 + RT-DETR-L)", [
        ("Trọng số kết hợp", "0.65 YOLO26l V4 (TTA) + 0.35 RT-DETR-L@800.", WHITE),
        ("Ngưỡng ghép hộp", "Weighted Boxes Fusion với IoU threshold = 0.60.", CYAN),
        ("Ý nghĩa trực giác", "YOLO nhạy vật nhỏ/biển báo; RT-DETR-L giỏi ngữ cảnh.", GOLD),
        ("Tác dụng", "Sinh pseudo-labels sạch để dạy lại 1 nhánh YOLO26l.", GREEN),
    ], result_line="Học tinh hoa Transformer mà 0 tốn RAM khi infer", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 4.73, 3.38, 3.86, 3.44, GOLD, "2 · Focaler-Inner-CIoU Loss", [
        ("Inner-CIoU (ratio=0.75)", "Thu nhỏ box tính IoU về 75% lõi trung tâm.", WHITE),
        ("Ý nghĩa thực tế", "Giảm nhiễu gán nhãn viền ở xe nhỏ, người khuất.", CYAN),
        ("Focaler (d=0.0, u=0.95)", "Điều chỉnh trọng số nhấn mạnh mẫu khó trung bình.", GOLD),
        ("Lợi ích", "Box khít hơn, nâng ổn định Recall lên 0.8440.", GREEN),
    ], result_line="Cải thiện định vị hộp đặc biệt với vật thể nhỏ", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 8.82, 3.38, 3.86, 3.44, BLUE, "3 · MuSGD 2 chặng & Bằng chứng Soup", [
        ("Stage 1 (12 ep)", "freeze=10, MuSGD, KD dis=4.0 nắn đầu Head.", WHITE),
        ("Stage 2 (18 ep)", "freeze=0, KD dis=2.0 tinh chỉnh cả Backbone.", CYAN),
        ("v4_v5_soup30", "Trộn 30% trọng số với V4 gốc để giữ neo cực hiếm.", GOLD),
        ("Đối chứng sập train", f"V5_standalone (không soup V4) sập train → {v5_sta_t['per_class']['train']['mAP50_95']:.4f}!", RED),
    ], result_line="Soup V4 giúp giữ train=0.7960 (thay vì 0.2653)", head_pt=12.6, body_pt=10.5)
    slides.append(s)
    notes.append(
        "Slide 5 giải thích chi tiết Mô hình #2 V5_best — nền tảng sinh ra V8_best và là mô hình Recall cao nhất trong nhóm .pt (0.8440).\n"
        "- Điểm nhấn 1: WBF Consensus offline gộp 0.65 YOLO V4 (bật TTA) và 0.35 RT-DETR-L@800 (iou_thr=0.60). Nhờ vậy mô hình 1 nhánh YOLO được thừa hưởng khả năng hiểu ngữ cảnh toàn cục của Transformer mà không mang theo chi phí tính toán.\n"
        "- Điểm nhấn 2: Loss Focaler-Inner-CIoU (ratio=0.75, d=0.0, u=0.95) tập trung 75% lõi box để định vị sắc nét hơn.\n"
        "- Điểm nhấn 3: Huấn luyện 2 chặng MuSGD (12ep freeze=10 dis=4.0 + 18ep freeze=0 dis=2.0) rồi Soup 30% với V4. Thực nghiệm đối chứng cho thấy nếu chạy V5_standalone không trộn V4, lớp train (chỉ vài box) sập ngay từ 0.7960 xuống 0.2653!"
    )

    # ==================================================================
    # SLIDE 6: MODEL #3 — V6_EFL (50.64 MB · YOLO26l)
    # ==================================================================
    s = bp.SlideBuilder(6, N)
    s.header_footer("03 / PHƯƠNG PHÁP TỪNG MÔ HÌNH (#3/6)", "V6_EFL (.pt) — Bảo toàn tri thức ngoài miền với Decoupled Head", "Vai trò: Mô hình ổn định nhất trên 1.000 ảnh BDD100K độc lập (ext1000 = 0.3365), chống quên lớp hiếm khi fine-tune.")

    kpis_6 = [
        (BLUE, f"{v6_t['mAP50_95']:.4f}", "Test_300 mAP50-95", f"mAP50 = {v6_t['mAP50']:.4f}"),
        (GOLD, f"{v6_e['mAP50_95']:.4f}", "ext1000 CAO NHẤT", "Mạnh nhất trên 1.000 ảnh ngoài miền"),
        (CYAN, f"{v6_t['precision']:.4f}", "Precision / Recall", f"R = {v6_t['recall']:.4f} · Val = {v6_v['mAP50_95']:.4f}"),
        (GREEN, "2.81M / 24.75M", "Chỉ mở khóa Detect Head", "freeze=23 + freeze_backbone_bn"),
    ]
    for i, (clr, val, lbl, sub) in enumerate(kpis_6):
        s.kpi_card(0.64 + i * 3.09, 1.82, 2.88, 1.38, clr, val, lbl, sub, val_pt=23)

    bv8.spec_card(s, 0.64, 3.38, 3.86, 3.44, BLUE, "1 · Decoupled Head-Only (freeze=23)", [
        ("Khóa cứng Backbone+Neck", "23 tầng đầu (21.94M params) giữ nguyên 100%.", WHITE),
        ("Khóa thống kê BatchNorm", "freeze_backbone_bn() đưa tầng BN về chế độ eval().", CYAN),
        ("Chỉ train 2.814.036 params", "Tập trung toàn bộ gradient vào đầu phân loại Detect.", GOLD),
        ("Tác dụng", "Không làm méo bộ trích xuất đặc trưng ngoài miền.", GREEN),
    ], result_line="Tổng quát hóa mạnh nhất: ext1000 = 0.3365", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 4.73, 3.38, 3.86, 3.44, GOLD, "2 · Equalized Focal Loss (CVPR 2022)", [
        ("Vấn đề BCE thông thường", "Lớp car áp đảo khiến gradient lớp hiếm bị nuốt mất.", WHITE),
        ("Cơ chế EFL tích lũy", "Theo dõi tỷ lệ gradient pos/neg từng lớp độc lập.", CYAN),
        ("Cân bằng động", "Tự nâng trọng số lớp hiếm, giảm bớt lớp dễ/nhiều.", GOLD),
        ("So sánh nội bộ V6", "V6_EFL (0.6374) vượt V6_EQLv2 (0.6350) toàn diện.", GREEN),
    ], result_line="Lớp hiếm nhận tín hiệu học công bằng hơn", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 8.82, 3.38, 3.86, 3.44, CYAN, "3 · AdamW tinh chỉnh & V6_EFL_soup50", [
        ("Siêu tham số nhẹ", "AdamW lr0=0.0002, chỉ 8 epoch (chạy cực nhanh).", WHITE),
        ("V6_EFL_soup50", "Trộn 50% trọng số sau chuẩn hóa đầu Detect.", CYAN),
        ("Bảo toàn lớp train", "Giữ nguyên train = 0.7960 trên Test_300.", GOLD),
        ("Hạn chế đánh đổi", "Vì khóa Backbone nên moto = 0.3910 (thấp hơn V8).", MUTED),
    ], result_line="Ưu tiên chọn khi camera môi trường biến động", head_pt=12.6, body_pt=10.5)
    slides.append(s)
    notes.append(
        "Slide 6 trình bày Mô hình #3 V6_EFL — bài học chuẩn mực về Long-Tail Object Detection.\n"
        "- Khi fine-tune toàn mạng với dữ liệu lệch lớp, các lớp lớn (car, pedestrian) dễ kéo lệch bộ lọc ở Backbone. V6 chọn cách Decoupled Training: khóa cứng 23 tầng Backbone+Neck và khóa cả BatchNorm thống kê (freeze_backbone_bn), chỉ mở khóa 2.814.036 tham số ở đầu Detect.\n"
        "- Thay hàm mất mát phân loại BCE bằng Equalized Focal Loss (CVPR 2022) giúp tích lũy và cân bằng gradient dương/âm cho từng lớp riêng biệt.\n"
        "- Kết quả: chỉ train 8 epoch bằng AdamW (lr0=2e-4) + Soup 50%, V6_EFL đạt điểm ext1000 cao nhất toàn đội hình (0.3365), giữ train=0.7960 và Precision=0.8086."
    )

    # ==================================================================
    # SLIDE 7: MODEL #4 — V8_lite (19.44 MB · YOLO26s)
    # ==================================================================
    s = bp.SlideBuilder(7, N)
    s.header_footer("03 / PHƯƠNG PHÁP TỪNG MÔ HÌNH (#4/6)", "V8_lite (.pt) — Mô hình nhẹ 9.47M với Cross-Scale Feature KD", "Vai trò: Cân bằng tốc độ/chất lượng cho Edge GPU & CPU tầm trung. Ép kiến thức YOLO26l xuống YOLO26s với 0 overhead.")

    kpis_7 = [
        (GREEN, f"{li_t['mAP50_95']:.4f}", "Test_300 mAP50-95", f"Vượt V8_nano ({na_t['mAP50_95']:.4f}) +0.1434!"),
        (CYAN, f"{li_t['recall']:.4f}", "Recall rất nhạy", f"mAP50 = {li_t['mAP50']:.4f} · Val = {li_v['mAP50_95']:.4f}"),
        (GOLD, "19.44 MB", "9.47M · 20.8 GFLOPs", "Nhỏ 2.6× params · Ít 4.2× FLOPs vs 26l"),
        (BLUE, f"{hw_li['V8_lite_26s']['profiles']['960']['b8_fps']:.1f} FPS", "GPU b8 (b1: 48.8 FPS)", f"CPU e2e: {i8l['cpu_benchmark']['pt_fp32_e2e']['e2e_fps']:.2f} FPS (Val={li_v['mAP50_95']:.4f})"),
    ]
    for i, (clr, val, lbl, sub) in enumerate(kpis_7):
        s.kpi_card(0.64 + i * 3.09, 1.82, 2.88, 1.38, clr, val, lbl, sub, val_pt=23)

    bv8.spec_card(s, 0.64, 3.38, 3.86, 3.44, GREEN, "1 · Cross-Scale Feature KD (P3/P4/P5)", [
        ("Teacher V8_best (26l)", "Truyền bản đồ đặc trưng giàu ngữ cảnh ở 3 tầng P3–P5.", WHITE),
        ("Lớp chiếu tạm 1×1 Conv", "Căn khớp số kênh giữa Student 26s và Teacher 26l.", CYAN),
        ("Zero-cost lúc triển khai", "Tháo sạch Projector trước khi lưu weight bàn giao.", GOLD),
        ("Tác dụng", "Student 26s học cách 'nhìn' vật nhỏ giống thầy 26l.", GREEN),
    ], result_line="Kiến trúc chạy thật 100% là YOLO26s gọn nhẹ", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 4.73, 3.38, 3.86, 3.44, CYAN, "2 · Huấn luyện 2 chặng & Soup50", [
        ("Stage 1 (22 ep · MuSGD)", "lr0=0.004, mosaic=0.65, KD dis=1.5 ép học nhanh.", WHITE),
        ("Stage 2 (6 ep · AdamW)", "lr0=0.00015, mosaic=0.0, KD dis=0.8 tinh chỉnh sạch.", CYAN),
        ("Loss Focaler-Inner-CIoU", "Kết hợp MSE Feature Loss ở cả 3 tầng đa tỷ lệ.", GOLD),
        ("V8_lite_26s_soup50", "Trộn 50% trọng số giữ ổn định Recall (0.8201).", GREEN),
    ], result_line="Val@800px đạt 0.5729 · ext1000 đạt 0.3086", head_pt=12.6, body_pt=10.5)

    bv8.spec_card(s, 8.82, 3.38, 3.86, 3.44, GOLD, "3 · So sánh với V8_nano (26n)", [
        ("Đủ 10/10 lớp mục tiêu", "V8_lite train=0.3483, moto=0.4889 (vượt V8_best!).", WHITE),
        ("Vì sao bỏ qua V8_nano?", "V8_nano (2.39M) rớt lớp train về 0.0410 (tụt -14.3% mAP).", RED),
        ("Sức mạnh GPU & CPU", "Đạt 128–222 FPS (.val) trên GPU, 11.43 FPS CPU FP32.", CYAN),
        ("Đích nén tiếp theo", "Là đầu vào hoàn hảo để nén xuống 10.11 MB INT8.", GREEN),
    ], result_line="Sweet-spot tốt nhất giữa 24.75M (nặng) và 2.39M (yếu)", head_pt=12.6, body_pt=10.5)
    slides.append(s)
    notes.append(
        "Slide 7 giới thiệu Mô hình #4 V8_lite (19.44 MB, 9.47M tham số) — cầu nối giữa độ chính xác và tốc độ.\n"
        "- Nếu chỉ train YOLO26s thông thường trên bộ dữ liệu dài đuôi, lớp hiếm rất dễ rớt (như V8_nano 2.39M rớt lớp train xuống 0.0410).\n"
        "- Nhóm áp dụng Cross-Scale Feature KD: lấy V8_best (26l) làm thầy, gắn tạm bộ chiếu 1x1 Conv trên 3 tầng P3, P4, P5 để ép Student 26s mô phỏng feature map của Teacher kết hợp Focaler-Inner-CIoU. Sau khi train xong 2 chặng (22 ep MuSGD + 6 ep AdamW tắt mosaic) và Soup 50%, toàn bộ projector được tháo bỏ.\n"
        "- Kết quả: V8_lite giữ đủ 10/10 lớp (thậm chí motorcycle đạt 0.4889 cao hơn V8_best), nhẹ 2.6x và chạy tới 403.6 FPS ở batch=8 GPU hoặc 11.43 FPS CPU."
    )

    # ==================================================================
    # SLIDE 8: MODELS #5 & #6 — OPENVINO INT8 COMPRESSION
    # ==================================================================
    s = bp.SlideBuilder(8, N)
    s.header_footer("04 / NÉN MÔ HÌNH OPENVINO INT8 (#5 & #6)", "NNCF Post-Training Quantization: Giảm 50% size, Tăng 2× tốc độ CPU", "Chuỗi nén chuẩn công nghiệp: PyTorch (.pt FP16) → ONNX opset=17 → OpenVINO IR + NNCF INT8 (OpenVINO 2026.5.1 · NNCF 3.5.0).")

    bv8.rich_callout(s, 0.64, 1.82, 12.04, 1.32, CYAN, "Cơ chế Nén An toàn cho Long-Tail (Không làm mất lớp hiếm khi về 8-bit)", [
        ("Calibration 28 ảnh chọn lọc", "40% số ảnh hiệu chỉnh chứa 4 lớp yếu (rider, motorcycle, bicycle, train) giúp biên lượng tử hóa activation giữ nguyên dải động cho vật nhỏ/hiếm."),
        ("FastBiasCorrection & Bảo toàn cấu trúc", "Hiệu chỉnh sai số kỳ vọng tuyến tính ở từng tầng Conv; chạy cùng 1 pipeline ONNX→OV IR không cần retrain hay đổi nhãn."),
    ], head_pt=12.5, body_pt=10.6, para_spc_pt=3.5)

    bv8.spec_card(s, 0.64, 3.30, 5.90, 3.54, CYAN, "#5 · V8_best OpenVINO INT8 (Bản CPU Chính Xác Cao)", [
        ("Dung lượng (.xml + .bin)", f"{i8b['size_mb']['pt_fp16']:.2f} MB → {i8b['size_mb']['ov_int8_total']:.2f} MB (-{i8b['size_mb']['reduction_vs_pt_pct']:.1f}%, .bin={i8b['size_mb']['ov_int8_bin']:.2f} MB)", CYAN),
        ("Test_300 (OV FP16 → INT8)", f"{i8b['eval']['ov_fp16_test_300']['mAP50_95']:.4f} → {i8b['eval']['ov_int8_test_300']['mAP50_95']:.4f} (chỉ lệch {i8b['eval']['delta_test_map_vs_ov_fp16']:+.4f} · 10/10 lớp!)", GOLD),
        ("Dịch chuyển P / R", f"mAP50={i8b['eval']['ov_int8_test_300']['mAP50']:.4f} · P={i8b['eval']['ov_int8_test_300']['precision']:.4f} · R={i8b['eval']['ov_int8_test_300']['recall']:.4f} (tăng Recall!)", WHITE),
        ("Val_300 & ext1000", f"Val={i8b['eval']['ov_int8_val_300']['mAP50_95']:.4f} · ext1000={i8b['eval']['ov_int8_ext1000']['mAP50_95']:.4f}", MUTED),
        ("Tốc độ CPU e2e (i5-14400F)", f"{i8b['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS ({i8b['cpu_benchmark']['ov_int8_e2e']['e2e_ms']:.1f} ms) — 2.02× PT ({i8b['cpu_benchmark']['pt_fp32_e2e']['e2e_fps']:.2f}) & 2.33× ORT INT8 ({i8b['cpu_benchmark']['ort_int8_e2e']['e2e_fps']:.2f})", GREEN),
    ], result_line="Giữ mAP50-95 > 0.627 ngay trên CPU thuần không GPU", head_pt=12.8, body_pt=10.5)

    bv8.spec_card(s, 6.78, 3.30, 5.90, 3.54, GREEN, "#6 · V8_lite OpenVINO INT8 (Bản CPU Tốc Độ Cao 15 FPS)", [
        ("Dung lượng (.xml + .bin)", f"{i8l['size_mb']['pt_fp16']:.2f} MB → {i8l['size_mb']['ov_int8_total']:.2f} MB (-{i8l['size_mb']['reduction_vs_pt_pct']:.1f}%, gọn 5.0× vs V8_best.pt)", GREEN),
        ("Test_300 (OV FP16 → INT8)", f"{i8l['eval']['ov_fp16_test_300']['mAP50_95']:.4f} → {i8l['eval']['ov_int8_test_300']['mAP50_95']:.4f} ({i8l['eval']['delta_test_map_vs_ov_fp16']:+.4f} nhỉnh hơn cả FP16!)", GOLD),
        ("Đủ 10/10 lớp chuẩn", f"mAP50={i8l['eval']['ov_int8_test_300']['mAP50']:.4f} · P={i8l['eval']['ov_int8_test_300']['precision']:.4f} · R={i8l['eval']['ov_int8_test_300']['recall']:.4f}", WHITE),
        ("Val_300 & ext1000", f"Val={i8l['eval']['ov_int8_val_300']['mAP50_95']:.4f} · ext1000={i8l['eval']['ov_int8_ext1000']['mAP50_95']:.4f}", MUTED),
        ("Tốc độ CPU e2e (i5-14400F)", f"{i8l['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS ({i8l['cpu_benchmark']['ov_int8_e2e']['e2e_ms']:.2f} ms) — 1.40× PT ({i8l['cpu_benchmark']['pt_fp32_e2e']['e2e_fps']:.2f}) & 5.0× V8_best PT", CYAN),
    ], result_line="10.11 MB · 15.09 FPS CPU — sẵn sàng cho máy tính phổ thông / Edge", head_pt=12.8, body_pt=10.5)
    slides.append(s)
    notes.append(
        "Slide 8 trình bày chi tiết Mô hình #5 và #6: Hai gói OpenVINO INT8 chạy trên CPU không cần GPU.\n"
        "- Điểm mấu chốt của quy trình nén NNCF 3.5.0 là bộ Calibration 28 ảnh được thiết kế có chủ đích (40% chứa 4 lớp yếu) kết hợp FastBiasCorrection. Nếu calib ngẫu nhiên không có ảnh hiếm, dải động 8-bit sẽ bóp méo lớp yếu.\n"
        "- Với V8_best INT8 (#5): dung lượng giảm 50.1% còn 25.26 MB, tốc độ CPU end-to-end tăng gấp đôi từ 3.00 lên 6.07 FPS (nhanh hơn gấp 2.3x so với ONNX Runtime INT8 2.60 FPS), độ chính xác vẫn giữ 0.6272.\n"
        "- Với V8_lite INT8 (#6): dung lượng còn đúng 10.11 MB (nhỏ gấp 5 lần V8_best.pt), điểm Test_300 đạt 0.5385 (thậm chí nhỉnh hơn +0.0027 so với OpenVINO FP16), đạt 15.09 FPS trên CPU Intel i5-14400F."
    )

    # ==================================================================
    # SLIDE 9: CHART 1 — 4 LỚP YẾU ACROSS 6 MODELS
    # ==================================================================
    s = bp.SlideBuilder(9, N)
    s.header_footer("05 / PHÂN TÍCH ĐỊNH LƯỢNG (BIỂU ĐỒ 1/3)", "Hiệu quả khắc phục 4 lớp yếu trên Test_300 qua 6 mô hình", "So sánh chi tiết mAP50-95 của rider (8 box), motorcycle (6 box), bicycle (16 box) và lớp cực hiếm train (1 box).")
    s.image(charts["weak4"], 0.64, 1.84, 7.90, 4.90, media_store)

    bv8.rich_callout(s, 8.74, 1.84, 3.94, 1.56, GOLD, "V8_best dẫn đầu 4/4 lớp yếu", [
        ("Đồng đều nhất", "rider 0.480 · moto 0.457 · bicycle 0.472 · train 0.796 — giải quyết điểm nghẽn long-tail mà không đánh đổi lớp lớn."),
    ], head_pt=12.4, body_pt=10.3, para_spc_pt=3.0)

    bv8.rich_callout(s, 8.74, 3.54, 3.94, 1.56, CYAN, "INT8 giữ nguyên lớp train (0.796)", [
        ("V8_best INT8", "Giữ train = 0.7960 và moto = 0.4356, chứng minh bộ calib 28 ảnh có lớp hiếm hoạt động hiệu quả ở độ chính xác 8-bit."),
    ], head_pt=12.4, body_pt=10.3, para_spc_pt=3.0)

    bv8.rich_callout(s, 8.74, 5.24, 3.94, 1.50, GREEN, "Điểm sáng bất ngờ ở V8_lite", [
        ("motorcycle 0.489", "V8_lite (26s) vượt cả các model 26l ở lớp motorcycle và đạt đủ 10/10 lớp (hơn hẳn V8_nano chỉ 0.041 ở lớp train)."),
    ], head_pt=12.4, body_pt=10.3, para_spc_pt=3.0)
    slides.append(s)
    notes.append(
        "Slide 9 xem xét trực diện thước đo khó nhất của bài toán: 4 lớp yếu trên Test_300.\n"
        "- Nhờ Light SAM2.1 Copy-Paste + Unfrozen Mosaic KD, V8_best giữ ngôi đầu cân bằng cả 4 lớp (rider 0.48, motorcycle 0.46, bicycle 0.47, train 0.80).\n"
        "- Điều đáng ghi nhận là sau khi lượng tử hóa INT8, V8_best INT8 vẫn bảo toàn tuyệt đối lớp train (0.796) và giữ rider 0.455.\n"
        "- Ở nhóm gọn nhẹ 26s, V8_lite thậm chí vươn lên mức 0.489 ở lớp motorcycle và giữ 10/10 lớp — làm nền tảng rất tốt cho V8_lite INT8."
    )

    # ==================================================================
    # SLIDE 10: CHART 2 — DUNG LƯỢNG MB & TỐC ĐỘ CPU E2E
    # ==================================================================
    s = bp.SlideBuilder(10, N)
    s.header_footer("05 / PHÂN TÍCH PHẦN CỨNG (BIỂU ĐỒ 2/3)", "Dung lượng & Tốc độ CPU End-to-End (Intel i5-14400F @ 960px)", "Đo end-to-end gồm tiền xử lý + suy luận + hậu xử lý trên 10 luồng CPU (batch=1) — không dùng GPU.")
    s.image(charts["size_speed"], 0.64, 1.84, 7.90, 4.90, media_store)

    bv8.rich_callout(s, 8.74, 1.84, 3.94, 1.56, CYAN, "Vì sao OpenVINO thắng ORT INT8?", [
        ("Gấp 2.33× ORT INT8", "Trên cùng CPU i5-14400F, V8_best OV INT8 đạt 6.07 FPS trong khi ONNX Runtime INT8 chỉ đạt 2.60 FPS (còn chậm hơn PyTorch FP32 3.00 FPS)."),
    ], head_pt=12.4, body_pt=10.2, para_spc_pt=3.0)

    bv8.rich_callout(s, 8.74, 3.54, 3.94, 1.56, GREEN, "Đòn bẩy kép: Kiến trúc + INT8", [
        ("50.6 → 10.1 MB (5.0×)", "Chuyển 26l→26s tăng CPU e2e từ 3.00→10.76 FPS; nén tiếp OV INT8 đẩy lên 15.09 FPS (66.25 ms/ảnh)."),
    ], head_pt=12.4, body_pt=10.2, para_spc_pt=3.0)

    bv8.rich_callout(s, 8.74, 5.24, 3.94, 1.50, BLUE, "Tốc độ GPU khi triển khai Server", [
        ("GPU @ 960px", "Nhóm 26l (V8_best/V5/V6) đạt 87–89 FPS (.val) / 174.2 FPS (b8). V8_lite 26s đạt 128–222 FPS (.val) / 403.6 FPS (b8)."),
    ], head_pt=12.4, body_pt=10.2, para_spc_pt=3.0)
    slides.append(s)
    notes.append(
        "Slide 10 trả lời hai thắc mắc thực tế: dung lượng lưu trữ và tốc độ chạy trên CPU thuần (không có card rời).\n"
        "- Toàn bộ số đo CPU đều là End-to-End thực tế (bao gồm resize/chuẩn hóa ảnh, suy luận và xuất hộp) trên Intel Core i5-14400F ở độ phân giải cao 960px.\n"
        "- Một phát hiện kỹ thuật quan trọng: ONNX Runtime INT8 mặc định trên CPU này chỉ đạt 2.60 FPS (chậm hơn cả PyTorch 3.00 FPS), trong khi OpenVINO INT8 tối ưu tập lệnh AVX/VNNI đạt 6.07 FPS cho bản Large và 15.09 FPS cho bản Lite (chỉ nặng 10.11 MB)."
    )

    # ==================================================================
    # SLIDE 11: BẢNG SO SÁNH TỔNG HỢP 6 MÔ HÌNH + PARETO
    # ==================================================================
    s = bp.SlideBuilder(11, N)
    s.header_footer("05 / BẢNG ĐỐI CHIẾU TỔNG HỢP (3/3)", "Bảng tổng hợp 6 mô hình bàn giao + 2 cấu hình đối chứng", "Đầy đủ chỉ số Test_300 (mAP50-95, mAP50, Precision, Recall), Val_300, ext1000, kích thước MB và tốc độ.")

    rows_cmp = [
        ["Mô hình", "Loại / Size", "Params", "Test mAP50-95", "Test mAP50", "P / R (Test)", "Val / ext1000", "CPU e2e / GPU b8"],
        ["#1 V8_best", ("PT · 50.63 MB", GOLD, True), "24.75M", (f"{v8_t['mAP50_95']:.4f}", GOLD, True), f"{v8_t['mAP50']:.4f}", f"{v8_t['precision']:.3f} / {v8_t['recall']:.3f}", f"{v8_v['mAP50_95']:.3f} / {v8_e['mAP50_95']:.3f}", "3.00 / 174.2 FPS"],
        ["#2 V5_best", ("PT · 50.63 MB", CYAN, True), "24.75M", f"{v5_t['mAP50_95']:.4f}", f"{v5_t['mAP50']:.4f}", (f"{v5_t['precision']:.3f} / {v5_t['recall']:.3f}", CYAN, True), f"{v5_v['mAP50_95']:.3f} / {v5_e['mAP50_95']:.3f}", "3.00 / 174.2 FPS"],
        ["#3 V6_EFL", ("PT · 50.64 MB", BLUE, True), "24.75M", f"{v6_t['mAP50_95']:.4f}", f"{v6_t['mAP50']:.4f}", f"{v6_t['precision']:.3f} / {v6_t['recall']:.3f}", (f"{v6_v['mAP50_95']:.3f} / {v6_e['mAP50_95']:.4f}", BLUE, True), "3.00 / 174.2 FPS"],
        ["#4 V8_lite", ("PT · 19.44 MB", GREEN, True), "9.47M", f"{li_t['mAP50_95']:.4f}", f"{li_t['mAP50']:.4f}", f"{li_t['precision']:.3f} / {li_t['recall']:.3f}", f"{li_v['mAP50_95']:.3f} / {li_e['mAP50_95']:.3f}", ("10.76 / 403.6 FPS", GREEN, True)],
        ["#5 V8_best INT8", ("OV · 25.26 MB", WHITE, True), "24.75M", f"{i8b['eval']['ov_int8_test_300']['mAP50_95']:.4f}", f"{i8b['eval']['ov_int8_test_300']['mAP50']:.4f}", f"{i8b['eval']['ov_int8_test_300']['precision']:.3f} / {i8b['eval']['ov_int8_test_300']['recall']:.3f}", f"{i8b['eval']['ov_int8_val_300']['mAP50_95']:.3f} / {i8b['eval']['ov_int8_ext1000']['mAP50_95']:.3f}", ("6.07 FPS (CPU)", CYAN, True)],
        ["#6 V8_lite INT8", ("OV · 10.11 MB", "#A78BFA", True), "9.47M", f"{i8l['eval']['ov_int8_test_300']['mAP50_95']:.4f}", f"{i8l['eval']['ov_int8_test_300']['mAP50']:.4f}", f"{i8l['eval']['ov_int8_test_300']['precision']:.3f} / {i8l['eval']['ov_int8_test_300']['recall']:.3f}", f"{i8l['eval']['ov_int8_val_300']['mAP50_95']:.3f} / {i8l['eval']['ov_int8_ext1000']['mAP50_95']:.3f}", ("15.09 FPS (CPU)", GREEN, True)],
        ["Ref · V8_nano", ("PT · 5.26 MB", MUTED, False), "2.39M", f"{na_t['mAP50_95']:.4f}", f"{na_t['mAP50']:.4f}", f"{na_t['precision']:.3f} / {na_t['recall']:.3f}", f"{na_v['mAP50_95']:.3f} / {na_e['mAP50_95']:.3f}", "25.73 / 465.7 FPS"],
        ["Ref · WBF(V5+RT)", ("Off · 113.9 MB", MUTED, False), "66.8M", f"{wbf_t['mAP50_95']:.4f}", (f"{wbf_t['mAP50']:.4f}", GOLD, True), f"{wbf_t['precision']:.3f} / {wbf_t['recall']:.3f}", "— / —", "Offline Ensemble"],
    ]
    s.grid_table(0.64, 1.76, [1.72, 1.42, 0.85, 1.30, 1.15, 1.56, 1.84, 2.20], [0.34] + [0.30] * 8, rows_cmp,
                 aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"], font_pt=9.1)

    s.image(charts["pareto"], 0.64, 4.62, 5.45, 2.28, media_store)
    bv8.rich_callout(s, 6.26, 4.62, 6.42, 2.28, GOLD, "Đọc nhanh biên Pareto Accuracy – Speed (4 điểm tối ưu nhất)", [
        ("Biên tối ưu (Pareto Frontier)", "Chỉ cần 4 cấu hình (#1 V8_best.pt → #5 V8_best INT8 → #4 V8_lite.pt → #6 V8_lite INT8) phủ trọn đường cong hiệu năng từ 3.00 FPS (0.6482 mAP) đến 15.09 FPS (0.5385 mAP)."),
        ("Vai trò chuyên biệt của #2 V5_best & #3 V6_EFL", "Đáp ứng yêu cầu đặc thù không trùng lặp: #2 cho Recall tối đa / chạy TTA (0.6418) hoặc làm Teacher, #3 cho độ ổn định ngoài miền ext1000 cao nhất (0.3365)."),
        ("Hạn chế của V8_nano", "Dù đạt 25.73 FPS nhưng rớt xuống 0.4033 (mất lớp train) — không đủ chuẩn bàn giao."),
    ], head_pt=12.0, body_pt=9.9, para_spc_pt=3.5)
    slides.append(s)
    notes.append(
        "Slide 11 đặt tất cả 6 mô hình bàn giao và 2 cấu hình đối chứng vào cùng một bảng và đường biên Pareto.\n"
        "- Trên biểu đồ Pareto phía dưới trái: 4 mô hình nằm trên biên tối ưu gồm V8_best .pt (0.6482 @ 3 FPS CPU), V8_best OV INT8 (0.6272 @ 6.07 FPS), V8_lite .pt (0.5467 @ 10.76 FPS) và V8_lite OV INT8 (0.5385 @ 15.09 FPS).\n"
        "- Hai mô hình .pt còn lại giải quyết bài toán ngách quan trọng: V5_best ưu tiên Recall (0.8440) và cộng hưởng TTA tốt; V6_EFL đứng đầu trên 1.000 ảnh BDD100K ngoài miền (0.3365)."
    )

    # ==================================================================
    # SLIDE 12: MA TRẬN LỰA CHỌN & Q&A BẢO VỆ
    # ==================================================================
    s = bp.SlideBuilder(12, N)
    s.header_footer("06 / KHUYẾN NGHỊ TRIỂN KHAI & Q&A", "Hướng dẫn chọn nhanh trong 6 kịch bản & Giải đáp bảo vệ", "Toàn bộ trọng số (.pt + OpenVINO INT8), script verify và tài liệu đã đồng bộ lên Google Drive & GitHub.")

    rows_pick = [
        ["Kịch bản triển khai", "Chọn mô hình", "Lý do kỹ thuật cốt lõi"],
        ["Server GPU · Chính xác nhất", ("#1 V8_best (.pt)", GOLD, True), "Đỉnh Test_300 (0.6482), cân bằng 4 lớp yếu, 174 FPS (b8)."],
        ["Bắt không sót vật (High-Recall)", ("#2 V5_best (.pt)", CYAN, True), "Recall 0.8440 (+TTA 0.6418); kết hợp tốt với RT-DETR-L."],
        ["Môi trường ảnh lạ / ngoài miền", ("#3 V6_EFL (.pt)", BLUE, True), "ext1000 cao nhất (0.3365), khóa Backbone giữ chuẩn ngữ cảnh."],
        ["Edge GPU / Cân bằng tốc độ", ("#4 V8_lite (.pt)", GREEN, True), "19.44 MB, 403.6 FPS GPU (b8), giữ đủ 10/10 lớp."],
        ["CPU tầm trung · Cần mAP > 0.62", ("#5 V8_best OV INT8", WHITE, True), "25.26 MB, 6.07 FPS CPU e2e (2.02× PT), Test=0.6272."],
        ["CPU phổ thông · Real-time 15 FPS", ("#6 V8_lite OV INT8", "#A78BFA", True), "10.11 MB, 15.09 FPS CPU e2e, đủ 10/10 lớp (Test=0.5385)."],
    ]
    s.grid_table(0.64, 1.82, [2.42, 1.88, 2.94], [0.44] + [0.68] * 6, rows_pick,
                 aligns=["l", "ctr", "l"], font_pt=9.7)

    bv8.rich_callout(s, 8.06, 1.82, 4.62, 5.00, CYAN, "3 Câu hỏi bảo vệ trọng tâm (Q&A)", [
        ("Q1: Vì sao 6 mô hình nhưng chỉ dùng 2 backbone 26l/26s?",
         "Tách biệt 'năng lực suy luận' và 'phương pháp học': dùng chung kiến trúc chuẩn YOLO26 giúp hệ thống tích hợp đơn giản 1 pipeline, trong khi vẫn thử nghiệm được đủ chiến lược Loss/KD/Quantization."),
        ("Q2: Vì sao V8_best INT8 giảm P (0.848→0.742) nhưng tăng R (0.707→0.837)?",
         "Lượng tử hóa 8-bit làm nhẹ phân phối confidence quanh ngưỡng tối ưu; mô hình trở nên nhạy hơn (bắt thêm hộp đúng nên Recall tăng mạnh) nhưng tổng mAP50-95 vẫn giữ 0.6272."),
        ("Q3: Tải trọng số và kiểm chứng 1 lệnh ở đâu?",
         "Tại thư mục M32_BanGiao_Phong/ (Drive & GitHub) kèm WEIGHTS_MANIFEST.md (SHA-256) và infer_demo.py / verify_deliverables.py."),
    ], head_pt=12.8, body_pt=10.3, para_spc_pt=6.0,
    footer_bar="KẾT LUẬN: ĐỦ 6 TRỌNG SỐ SẴN SÀNG PRODUCTION (GPU & CPU)")
    slides.append(s)
    notes.append(
        "Slide 12 tổng kết hướng dẫn chọn nhanh mô hình cho 6 kịch bản triển khai thực tế từ Server GPU tới máy CPU không có card rời, kèm 3 câu hỏi Q&A bảo vệ hay gặp.\n"
        "- Điểm cần nhấn mạnh cuối buổi: mọi trọng số đều đã kiểm băm SHA-256, đo kiểm trên tập Test_300/Val_300/ext1000 độc lập, và đóng gói đầy đủ tại M32_BanGiao_Phong trên Drive và GitHub.\n"
        "Cảm ơn thầy/cô và các thành viên đã lắng nghe."
    )

    package_pptx_with_notes(slides, notes, media_store)
    print(f"Built 12-slide PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes, {len(slides)} slides, {len(notes)} notes, {len(media_store)} images)")
    audit_pptx(OUT_PPTX, expected_slides=N)


def audit_pptx(pptx_path: Path, expected_slides: int):
    ns_a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    forbidden = ("v8_hybrid", "yolo12", "12s")
    with zipfile.ZipFile(pptx_path, "r") as z:
        names = set(z.namelist())
        slide_files = sorted(f for f in names if f.startswith("ppt/slides/slide") and f.endswith(".xml"))
        note_files = sorted(f for f in names if f.startswith("ppt/notesSlides/notesSlide") and f.endswith(".xml"))
        assert len(slide_files) == expected_slides, f"Expected {expected_slides} slides, got {len(slide_files)}"
        assert len(note_files) == expected_slides, f"Expected {expected_slides} notesSlides, got {len(note_files)}"
        assert "ppt/notesMasters/notesMaster1.xml" in names, "Missing notesMaster1.xml"

        # Parse all XML files and verify rel targets resolve
        for fn in names:
            if fn.endswith(".xml") or fn.endswith(".rels"):
                ET.fromstring(z.read(fn))

        for i in range(1, expected_slides + 1):
            s_fn = f"ppt/slides/slide{i}.xml"
            s_rels = f"ppt/slides/_rels/slide{i}.xml.rels"
            n_fn = f"ppt/notesSlides/notesSlide{i}.xml"
            n_rels = f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels"
            assert s_fn in names and s_rels in names and n_fn in names and n_rels in names

            # Check slide rels point to existing targets (including media and notesSlide)
            rel_root = ET.fromstring(z.read(s_rels))
            has_note_rel = False
            for rel in rel_root:
                tgt = rel.attrib["Target"]
                if "notesSlide" in tgt:
                    has_note_rel = True
                if tgt.startswith("../"):
                    resolved = "ppt/" + tgt[3:]
                    assert resolved in names, f"Broken rel target in {s_rels}: {tgt} -> {resolved}"
            assert has_note_rel, f"Slide {i} missing notesSlide relationship"

            # Word count & anti-hallucination check
            s_root = ET.fromstring(z.read(s_fn))
            s_txt = " ".join(t.text for t in s_root.iter(f"{{{ns_a}}}t") if t.text)
            n_root = ET.fromstring(z.read(n_fn))
            n_txt = " ".join(t.text for t in n_root.iter(f"{{{ns_a}}}t") if t.text)
            assert len(n_txt.strip()) > 30, f"Note for slide {i} unexpectedly short"
            for bad in forbidden:
                assert bad not in s_txt.lower(), f"Forbidden token {bad} on slide {i}"
                assert bad not in n_txt.lower(), f"Forbidden token {bad} in note {i}"
            print(f"  Audit Slide {i:02d}: words={len(s_txt.split()):3d}, note_chars={len(n_txt):3d} -> OK")
    print("PPTX XML + Rels + Notes + Terminology Audit PASSED!")


if __name__ == "__main__":
    build_deck()
