"""Generate final V0 -> V1 -> V2 report deck M32_Bao_Cao_Ket_Qua_FineTune_YOLO.pptx matching the exact dark-navy style of M32_YOLO_Human_in_the_Loop.pptx."""
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(r"D:\build phase1")
TEMPLATE_PPTX = ROOT / "M32_YOLO_Human_in_the_Loop.pptx"
OUT_PPTX = ROOT / "M32_Bao_Cao_Tong_Ket_V2_YOLO.pptx"
CHART_DIR = ROOT / "yolo_pilot" / "report_charts_v2"
DEMO_V2_DIR = ROOT / "yolo_pilot" / "final_demo_v2"
V2_JSON = ROOT / "yolo_pilot" / "v2_final_report.json"

EMU = 914400
W_IN, H_IN = 13.333333, 7.5

# Exact palette extracted from M32_YOLO_Human_in_the_Loop.pptx
BG = "101827"
CARD = "19263B"
CARD_ALT = "141F33"
CARD_HDR = "1E2E47"
BADGE = "22324B"
BORDER = "34465F"
BORDER_SUB = "25374C"
BLUE = "60A5FA"
CYAN = "38D9D0"
GOLD = "F8C66A"
RED = "F87171"
WHITE = "F4F7FB"
MUTED = "A7B9CF"
DIM = "7D93AE"

FOOTER_LEFT = "M32  /  MODEL TRAINING  /  BÁO CÁO TỔNG KẾT FINE-TUNE YOLO (V0 → V1 → V2)"


def emu(inches: float) -> int:
    return int(round(inches * EMU))


def make_charts(rep: dict) -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["axes.edgecolor"] = f"#{BORDER}"
    plt.rcParams["axes.linewidth"] = 0.8
    ev = rep["evaluation"]
    paths = {}

    # 0. Crop bottom-right quadrant (V2 Fine-tuned 16:9) from test_compare_b4ae70d9 for crisp Cover Hero
    with Image.open(DEMO_V2_DIR / "test_compare_b4ae70d9-a8099055.jpg") as im:
        iw, ih = im.size
        p_hero = CHART_DIR / "cover_v2_hero.jpg"
        im.crop((iw // 2, ih // 2 + 28, iw, ih)).save(p_hero, quality=94)
        paths["cover_hero"] = p_hero

    # 1. Chart 1 (Slide 5): Progression V0 -> V1 -> V2 -> V2+TTA across Test_300, Val_300, ext1000
    fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=220)
    fig.patch.set_facecolor(f"#{CARD}")
    ax.set_facecolor(f"#{CARD}")
    groups = ["Test_300\n(300 ảnh khóa kín)", "Val_300\n(300 ảnh nhóm)", "ext1000\n(1.000 ảnh BDD ngoài)"]
    x = np.arange(len(groups))
    w = 0.19
    v0_vals = [ev["V0_y26l_960"]["test_300"]["mAP50_95_all10_effective"], ev["V0_y26l_960"]["val_300"]["mAP50_95_all10_effective"], ev["V0_y26l_960"]["ext1000"]["mAP50_95_all10_effective"]]
    v1m_vals = [ev["V1_y26m_960"]["test_300"]["mAP50_95"], ev["V1_y26m_960"]["val_300"]["mAP50_95"], ev["V1_y26m_960"]["ext1000"]["mAP50_95"]]
    v1l_vals = [ev["V1_y26l_960"]["test_300"]["mAP50_95"], ev["V1_y26l_960"]["val_300"]["mAP50_95"], ev["V1_y26l_960"]["ext1000"]["mAP50_95"]]
    v2_vals = [ev["V2_y26l_960"]["test_300"]["mAP50_95"], ev["V2_y26l_960"]["val_300"]["mAP50_95"], ev["V2_y26l_960"]["ext1000"]["mAP50_95"]]

    b0 = ax.bar(x - 1.5 * w, v0_vals, w, color="#64748B", label="V0 Pretrained (COCO)")
    b1 = ax.bar(x - 0.5 * w, v1m_vals, w, color=f"#{BLUE}", alpha=0.80, label="V1 Độc lập (26m · 96 ảnh)")
    b2 = ax.bar(x + 0.5 * w, v1l_vals, w, color=f"#{CYAN}", alpha=0.72, label="V1 Pre-labeler* (26l · 96 ảnh)")
    b3 = ax.bar(x + 1.5 * w, v2_vals, w, color=f"#{GOLD}", label="V2 CHỐT (26l · 495 ảnh)")

    for bars, clr in [(b0, MUTED), (b1, WHITE), (b2, WHITE), (b3, GOLD)]:
        for bar in bars:
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v + 0.012, f"{h_v:.3f}", ha="center", va="bottom", color=f"#{clr}", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, color=f"#{WHITE}", fontsize=9.5)
    ax.set_ylim(0, 0.76)
    ax.set_ylabel("mAP50-95 (đủ 10 lớp)", color=f"#{MUTED}", fontsize=9.2)
    ax.yaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors=f"#{MUTED}", labelsize=9)
    ax.tick_params(axis="x", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False, labelcolor=f"#{WHITE}", fontsize=8.0)
    fig.suptitle("Tiến triển mAP50-95 (10 lớp): V0 → V1 → V2 trên 3 bộ đánh giá", x=0.04, y=0.98, ha="left", color=f"#{WHITE}", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p1 = CHART_DIR / "chart_v0_v1_v2.png"
    fig.savefig(p1, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["progression"] = p1

    # 2. Chart 2 (Slide 7): Per-class mAP50-95 on UNBIASED ext1000 (V0 vs V1 vs V2 — 9/9 classes improved!)
    classes = ["car", "bus", "traffic sign", "pedestrian", "truck", "traffic light", "motorcycle", "bicycle", "rider", "train"]
    v0_e = [ev["V0_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]
    v1_e = [ev["V1_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]
    v2_e = [ev["V2_y26l_960"]["ext1000"]["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in classes]

    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    fig.patch.set_facecolor(f"#{CARD}")
    ax.set_facecolor(f"#{CARD}")
    y = np.arange(len(classes))
    h = 0.26
    ax.barh(y - h, v0_e, h, color="#64748B", label="V0 Pretrained (YOLO26l · 8 lớp COCO)")
    ax.barh(y, v1_e, h, color=f"#{CYAN}", label="V1 Fine-tune (96 ảnh)")
    ax.barh(y + h, v2_e, h, color=f"#{GOLD}", label="V2 CHỐT (495 ảnh)")
    for idx, (a, b, c_v) in enumerate(zip(v0_e, v1_e, v2_e)):
        diff = c_v - b
        tag = f"  (+{diff*100:.1f}%)" if diff > 0.001 else ""
        ax.text(max(a, b, c_v) + 0.012, idx, f"{c_v:.3f}{tag}", va="center", color=f"#{GOLD if diff > 0.03 else WHITE}", fontsize=8.3, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([c + (" (+)" if c in ("traffic sign", "rider") else "") for c in classes], color=f"#{WHITE}", fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.72)
    ax.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=f"#{MUTED}", labelsize=9)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False, labelcolor=f"#{WHITE}", fontsize=8.0)
    fig.suptitle("mAP50-95 từng lớp trên 1.000 ảnh BDD100K ngoài (độc lập 100%) — 9/9 lớp tăng", x=0.03, y=0.98, ha="left", color=f"#{WHITE}", fontsize=10.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p2 = CHART_DIR / "chart_perclass_ext1000.png"
    fig.savefig(p2, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["perclass"] = p2

    # 3. Chart 3 (Slide 9): Benchmark comparison vs BDD100K Authors (SysCV/bdd100k-models)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=220)
    fig.patch.set_facecolor(f"#{CARD}")
    ax.set_facecolor(f"#{CARD}")
    b_labels = [
        "M32 V2 · Test_300 chuẩn nhóm (495 train)",
        "Tác giả · ConvNeXt-S Cascade (70k train)",
        "Tác giả · Swin-T Cascade (70k train)",
        "Tác giả · Faster R-CNN R50 3x (70k train)",
        "Tác giả · Faster R-CNN R50 1x (70k train)",
        "Tác giả · RetinaNet R50 3x (70k train)",
        "M32 V2 · 1.000 ảnh BDD ngoài (495 train)",
        "Tác giả · RetinaNet R50 1x (70k train)",
        "Tác giả · FCOS R50 1x (70k train)",
        "M32 V1 · 1.000 ảnh BDD ngoài (96 train)",
    ]
    b_vals = [59.24, 36.11, 35.95, 32.30, 31.04, 30.91, 30.36, 28.58, 27.69, 25.23]
    b_cols = [f"#{GOLD}"] + [f"#{BLUE}"] * 5 + [f"#{CYAN}"] + [f"#{BLUE}"] * 2 + ["#64748B"]
    y = np.arange(len(b_labels))
    bars = ax.barh(y, b_vals, 0.60, color=b_cols)
    for b, v in zip(bars, b_vals):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", color=f"#{WHITE}", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(b_labels, color=f"#{WHITE}", fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 69)
    ax.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=f"#{MUTED}", labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Box AP / mAP50-95 (%) — 10 lớp", color=f"#{MUTED}", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle("Đối chiếu mAP50-95 (%) với Model Zoo tác giả BDD100K (SysCV)", x=0.04, y=0.97, ha="left", color=f"#{WHITE}", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = CHART_DIR / "chart_benchmark_v2.png"
    fig.savefig(p3, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["benchmark"] = p3

    # 4. Chart 4 (Slide 11): Final Dataset 10-class breakdown (Train 495 + Val 300 + Test 300 = 1,095 imgs / 10,217 boxes)
    ds = rep["dataset"]
    c_ord = ["car", "traffic sign", "pedestrian", "traffic light", "truck", "bus", "bicycle", "rider", "motorcycle", "train"]
    tr_c = [ds["train"]["classes"][c] for c in c_ord]
    va_c = [ds["val"]["classes"][c] for c in c_ord]
    te_c = [ds["test"]["classes"][c] for c in c_ord]
    tot_c = [a + b + c for a, b, c in zip(tr_c, va_c, te_c)]

    fig, ax = plt.subplots(figsize=(7.5, 4.55), dpi=220)
    fig.patch.set_facecolor(f"#{CARD}")
    ax.set_facecolor(f"#{CARD}")
    y = np.arange(len(c_ord))
    ax.barh(y, tr_c, 0.56, color=f"#{BLUE}", label="Train V2 (495 ảnh · 5.074 box)")
    ax.barh(y, va_c, 0.56, left=tr_c, color=f"#{CYAN}", label="Val_300 (300 ảnh · 2.634 box)")
    ax.barh(y, te_c, 0.56, left=[a + b for a, b in zip(tr_c, va_c)], color=f"#{GOLD}", label="Test_300 (300 ảnh · 2.509 box)")
    ax.set_xscale("log")
    ax.set_xlim(1, 22000)
    for idx, (tr_v, tot_v) in enumerate(zip(tr_c, tot_c)):
        ax.text(tot_v * 1.13, idx, f"{tot_v:,} (tr:{tr_v})".replace(",", "."), va="center", color=f"#{WHITE}", fontsize=8.3, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(c_ord, color=f"#{WHITE}", fontsize=9.3)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=f"#{BORDER_SUB}", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=f"#{MUTED}", labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Số lượng box theo 10 lớp (thang log)", color=f"#{MUTED}", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False, labelcolor=f"#{WHITE}", fontsize=7.8)
    fig.suptitle("Phân bố 10 lớp toàn bộ 1.095 ảnh đội gán (10.217 box · 0 rò rỉ)", x=0.04, y=0.98, ha="left", color=f"#{WHITE}", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p4 = CHART_DIR / "chart_dataset_v2.png"
    fig.savefig(p4, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths["dataset"] = p4

    return paths


class SlideBuilder:
    """Minimal OOXML slide builder reproducing the exact styling of M32_YOLO_Human_in_the_Loop.pptx."""

    def __init__(self, slide_no: int, total_slides: int):
        self.slide_no = slide_no
        self.total_slides = total_slides
        self.shapes: list[str] = []
        self.rels: list[tuple[str, str, str]] = []
        self._id = 2
        self._rid = 2
        self.rect(0.0, 0.0, W_IN, 0.075, fill=BLUE, border=BLUE, border_pt=0)

    def _next_id(self) -> int:
        v = self._id
        self._id += 1
        return v

    def header_footer(self, eyebrow: str, title: str, subtitle: str):
        self.textbox(0.62, 0.25, 11.2, 0.28, [(eyebrow, 11, BLUE, True)], spc=150)
        self.textbox(0.62, 0.58, 12.1, 0.62, [(title, 28.5, WHITE, True)])
        self.textbox(0.64, 1.24, 12.0, 0.42, [(subtitle, 13.8, MUTED, False)])
        self.line(0.64, 7.02, 12.68, 7.02, color=BORDER, pt=1.0)
        self.textbox(0.64, 7.10, 10.2, 0.24, [(FOOTER_LEFT, 9, MUTED, False)], spc=75)
        self.textbox(11.30, 7.09, 1.38, 0.24, [(f"{self.slide_no:02d} / {self.total_slides:02d}", 10, MUTED, False)], align="r")

    def rect(self, x, y, w, h, fill=CARD, border=BORDER, border_pt=1.0):
        sid = self._next_id()
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        if border and border_pt > 0:
            ln_xml = f'<a:ln w="{int(border_pt * 12700)}"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Rect {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}{ln_xml}</p:spPr></p:sp>'
        )

    def line(self, x1, y1, x2, y2, color=BORDER, pt=1.0, arrow_end=False):
        sid = self._next_id()
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        tail = '<a:tailEnd type="triangle" w="med" len="med"/>' if arrow_end else ""
        self.shapes.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{int(pt * 12700)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{tail}</a:ln></p:spPr></p:cxnSp>'
        )

    def textbox(self, x, y, w, h, lines, align="l", valign="t", spc=0, line_pct=118, para_spc_pt=3, pad=(0.04, 0.04, 0.02, 0.02)):
        sid = self._next_id()
        l_ins, r_ins, t_ins, b_ins = [emu(v) for v in pad]
        ps = []
        for item in lines:
            runs = item if isinstance(item, list) else [item]
            r_xml = []
            for text, sz, clr, bold in runs:
                b_attr = ' b="1"' if bold else ' b="0"'
                s_attr = f' spc="{spc}"' if spc else ""
                r_xml.append(
                    f'<a:r><a:rPr lang="vi-VN" sz="{int(sz * 100)}"{b_attr}{s_attr} dirty="0">'
                    f'<a:solidFill><a:srgbClr val="{clr}"/></a:solidFill>'
                    f'<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/>'
                    f'</a:rPr><a:t>{escape(str(text))}</a:t></a:r>'
                )
            p_pr = f'<a:pPr algn="{align}"><a:lnSpc><a:spcPct val="{int(line_pct * 1000)}"/></a:lnSpc><a:spcAft><a:spcPts val="{int(para_spc_pt * 100)}"/></a:spcAft></a:pPr>'
            ps.append(f"<a:p>{p_pr}{''.join(r_xml)}</a:p>")
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Text {sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{l_ins}" rIns="{r_ins}" tIns="{t_ins}" bIns="{b_ins}" anchor="{valign}"/>'
            f'<a:lstStyle/>{"".join(ps)}</p:txBody></p:sp>'
        )

    def top_card(self, x, y, w, h, accent, heading, body_lines, head_pt=14, body_pt=11.5):
        self.rect(x, y, w, h, fill=CARD, border=BORDER, border_pt=1.0)
        self.rect(x, y, w, 0.06, fill=accent, border=accent, border_pt=0)
        lines = [(heading, head_pt, accent, True)] + [(t, body_pt, MUTED, False) for t in body_lines]
        self.textbox(x + 0.14, y + 0.15, w - 0.28, h - 0.22, lines, align="ctr", line_pct=122, para_spc_pt=5)

    def left_callout(self, x, y, w, h, accent, heading, body_lines, head_pt=13.2, body_pt=10.8):
        self.rect(x, y, w, h, fill=CARD, border=BORDER, border_pt=1.0)
        self.rect(x, y, 0.075, h, fill=accent, border=accent, border_pt=0)
        lines = [(heading, head_pt, accent, True)] + [
            (t, body_pt, WHITE if i == 0 and len(body_lines) == 1 else MUTED, False)
            for i, t in enumerate(body_lines)
        ]
        self.textbox(x + 0.20, y + 0.12, w - 0.30, h - 0.20, lines, line_pct=118, para_spc_pt=4)

    def kpi_card(self, x, y, w, h, accent, value, label, sub, val_pt=25):
        self.rect(x, y, w, h, fill=CARD, border=BORDER, border_pt=1.0)
        self.rect(x, y, w, 0.06, fill=accent, border=accent, border_pt=0)
        lines = [(value, val_pt, accent, True), (label, 12, WHITE, True), (sub, 10.2, MUTED, False)]
        self.textbox(x + 0.15, y + 0.13, w - 0.28, h - 0.20, lines, line_pct=115, para_spc_pt=3)

    def grid_table(self, x, y, col_ws, row_hs, rows, aligns=None, highlight_cols=None, font_pt=10.8):
        highlight_cols = highlight_cols or {}
        aligns = aligns or ["l"] + ["ctr"] * (len(col_ws) - 1)
        cy = y
        for r_idx, row in enumerate(rows):
            rh = row_hs[r_idx] if isinstance(row_hs, list) else row_hs
            cx = x
            is_hdr = r_idx == 0
            for c_idx, cell in enumerate(row):
                cw = col_ws[c_idx]
                bg = CARD_HDR if is_hdr else (CARD_ALT if r_idx % 2 == 1 else BG)
                self.rect(cx, cy, cw, rh, fill=bg, border=BORDER_SUB, border_pt=0.9)
                if isinstance(cell, tuple):
                    txt, clr, bld = cell
                else:
                    txt = str(cell)
                    if is_hdr:
                        clr = highlight_cols.get(c_idx, WHITE)
                        bld = True
                    elif c_idx == 0:
                        clr = WHITE
                        bld = True
                    else:
                        clr = highlight_cols.get(c_idx, MUTED)
                        bld = c_idx in highlight_cols
                self.textbox(
                    cx + 0.07, cy + 0.04, cw - 0.14, rh - 0.08,
                    [(txt, font_pt if not is_hdr else font_pt + 0.4, clr, bld)],
                    align=aligns[c_idx], valign="ctr", line_pct=110, para_spc_pt=0, pad=(0.02, 0.02, 0.02, 0.02),
                )
                cx += cw
            cy += rh

    def image(self, img_path: Path, x, y, max_w, max_h, media_store: dict, border=BORDER):
        with Image.open(img_path) as im:
            iw, ih = im.size
        scale = min(max_w / iw, max_h / ih)
        w, h = iw * scale, ih * scale
        ox = x + (max_w - w) / 2
        oy = y + (max_h - h) / 2
        ext = img_path.suffix.lower().lstrip(".")
        if ext == "jpeg":
            ext = "jpg"
        media_name = f"media_s{self.slide_no}_{len(media_store) + 1}.{ext}"
        media_store[media_name] = img_path.read_bytes()
        rid = f"rId{self._rid}"
        self._rid += 1
        self.rels.append((rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"../media/{media_name}"))
        sid = self._next_id()
        ln_xml = f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>' if border else "<a:ln><a:noFill/></a:ln>"
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{media_name}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{emu(ox)}" y="{emu(oy)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{ln_xml}</p:spPr></p:pic>'
        )

    def to_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{BG}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(self.shapes)}</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
        )

    def to_rels_xml(self) -> str:
        items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ]
        for rid, rtype, tgt in self.rels:
            items.append(f'<Relationship Id="{rid}" Type="{rtype}" Target="{tgt}"/>')
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(items)}</Relationships>'
        )


def build_deck():
    rep = json.loads(V2_JSON.read_text(encoding="utf-8"))
    ev = rep["evaluation"]
    charts = make_charts(rep)
    media_store: dict[str, bytes] = {}
    slides: list[SlideBuilder] = []
    N = 12

    # --- SLIDE 1: COVER ---
    s = SlideBuilder(1, N)
    s.textbox(0.72, 0.52, 8.5, 0.35, [("M32  /  MODEL TRAINING  /  BÁO CÁO TỔNG KẾT", 13.5, BLUE, True)], spc=180)
    s.textbox(0.72, 1.12, 7.2, 2.05, [("Báo cáo Fine-tune", 43, WHITE, True), ("YOLO26 Detection", 43, WHITE, True)], line_pct=106)
    s.textbox(0.74, 3.22, 6.7, 0.90, [("Kết quả hoàn chỉnh V0 → V1 → V2 trên 1.095 ảnh BDD100K do nhóm gán nhãn & kiểm duyệt (Test_300 + ext1000)", 17, MUTED, False)], line_pct=125)
    s.rect(0.74, 4.38, 2.95, 0.42, fill=BADGE, border=BORDER, border_pt=0.8)
    s.textbox(0.74, 4.42, 2.95, 0.34, [("HUMAN-IN-THE-LOOP", 11, CYAN, True)], align="ctr", valign="ctr", spc=100)
    s.rect(3.85, 4.38, 2.75, 0.42, fill=BADGE, border=BORDER, border_pt=0.8)
    s.textbox(3.85, 4.42, 2.75, 0.34, [("YOLO26l  ·  CVAT 1.1", 11, BLUE, True)], align="ctr", valign="ctr", spc=100)
    # Right Hero Card with real V2 Test_300 detection
    s.rect(7.72, 1.12, 4.96, 4.82, fill=CARD, border=BORDER, border_pt=1.0)
    s.rect(7.72, 1.12, 4.96, 0.06, fill=GOLD, border=GOLD, border_pt=0)
    s.textbox(7.90, 1.26, 4.60, 0.30, [("KẾT QUẢ NHẬN DIỆN THỰC TẾ · V2 TRÊN TEST_300", 10, GOLD, True)], spc=60)
    s.image(charts["cover_hero"], 7.88, 1.62, 4.64, 2.66, media_store)
    for idx, (val, lbl, clr) in enumerate([("0.5924", "Test_300 mAP50-95", GOLD), ("0.7989", "Test_300 mAP50", CYAN), ("0.3036", "1.000 ảnh BDD ngoài", BLUE)]):
        kx = 7.88 + idx * 1.57
        s.rect(kx, 4.44, 1.48, 1.32, fill=CARD_ALT, border=BORDER_SUB, border_pt=0.8)
        s.textbox(kx + 0.04, 4.56, 1.40, 1.10, [(val, 18.5, clr, True), (lbl, 9.2, MUTED, False)], align="ctr", line_pct=125, para_spc_pt=6)
    s.line(0.72, 6.32, 12.68, 6.32, color=BORDER, pt=1.0)
    s.textbox(0.72, 6.46, 11.9, 0.38, [("Nhóm M32:  Long  •  Phong  •  Thành  •  Thúy  •  An     |     Cập nhật: 07/12/2026", 13.5, MUTED, False)])
    slides.append(s)

    # --- SLIDE 2: EXECUTIVE SUMMARY ---
    s = SlideBuilder(2, N)
    s.header_footer("01 / TỔNG QUAN", "Kết quả tổng kết nổi bật (V0 → V1 → V2)", "Hoàn tất huấn luyện V2 trên 495 ảnh sạch và đánh giá khóa kín trên Test_300 (300 ảnh) + ext1000 (1.000 ảnh).")
    s.kpi_card(0.64, 1.80, 2.86, 1.62, BLUE, "1.095 ảnh", "Dữ liệu sạch 0 rò rỉ", "495 Train (5.074 box) · 300 Val (2.634) · 300 Test (2.509) · 10.217 box.")
    s.kpi_card(3.70, 1.80, 2.86, 1.62, GOLD, "0.5924", "Test_300 mAP50-95 (V2)", "Vượt V0 (+21.58%) và V1 độc lập (+12.77%) · bật TTA đạt 0.5974.")
    s.kpi_card(6.76, 1.80, 2.86, 1.62, CYAN, "0.7989", "Test_300 mAP50 (V2)", "P = 0.725 · R = 0.759 cân bằng · bật TTA vượt mốc 0.8027.")
    s.kpi_card(9.82, 1.80, 2.86, 1.62, CYAN, "0.3036", "1.000 ảnh BDD ngoài", "Tăng +5.58% vs V0 & +5.13% vs V1; 9/9 lớp có mặt đều tăng · ~78 FPS.")
    pillars = [
        ("01", BLUE, "Dữ liệu sạch & Chống rò rỉ", "Kiểm toán Phase 1 về 0 lỗi rule; gộp 11/12 gói Phase 2 từ Drive (0 box auto sót, 0 trùng chéo lớp, 0 trùng SHA-256 giữa Train/Val/Test)."),
        ("02", CYAN, "Đột phá toàn diện ở V2", "V2 (495 ảnh train) khôi phục sức mạnh 8 lớp chung về ngang COCO 118k ảnh (0.308 vs 0.310), đồng thời dẫn xa ở traffic sign, rider & traffic light."),
        ("03", GOLD, "Vượt chuẩn baseline tác giả", "Chỉ với 495 ảnh (ít hơn 141× so với 70k ảnh của tác giả BDD100K), V2 đạt 30.36% trên ext1000 — vượt FCOS (27.7%) & RetinaNet 1x (28.6%)."),
    ]
    for i, (num, clr, hd, desc) in enumerate(pillars):
        px = 0.64 + i * 4.08
        s.rect(px, 3.66, 3.88, 3.10, fill=CARD, border=BORDER, border_pt=1.0)
        s.textbox(px + 0.22, 3.76, 3.4, 0.72, [(num, 38, clr, True)])
        s.textbox(px + 0.22, 4.54, 3.44, 0.42, [(hd, 16.5, WHITE, True)])
        s.textbox(px + 0.22, 5.02, 3.44, 1.62, [(desc, 12.2, MUTED, False)], line_pct=124)
    slides.append(s)

    # --- SLIDE 3: DATA AUDIT & PREPARATION ---
    s = SlideBuilder(3, N)
    s.header_footer("02 / DỮ LIỆU & KIỂM TOÁN", "Kiểm toán nhãn Phase 1 & Chuẩn hóa tập V2 (1.095 ảnh)", "Tuyệt đối không trộn nhãn gốc BDD100K vào train; mọi gói đều qua guideline_checks.py và kiểm tra chống rò rỉ.")
    rows_audit = [
        ["Tập dữ liệu", "Nguồn thành viên", "Ảnh", "Box", "Lỗi rule", "Kiểm chứng QA"],
        ["Phase 1 sạch", "An, Long, Thành, Thúy (4×30)", "120", "1.293", ("0", CYAN, True), "Đã xoá 104 <20px, 5 trùng/capo, 2 lớp"],
        ["Phase 2 · Train", "Long, Thành, Thúy (3×125)", "375", "3.781", ("0", CYAN, True), "0 auto sót · 0 trùng chéo · 43.9% occ"],
        [("Gộp Train V2", GOLD, True), ("Phase 1 + Phase 2 (3 TV)", WHITE, True), ("495", GOLD, True), ("5.074", GOLD, True), ("0", CYAN, True), ("Oversample train×5, rider/moto×2 → 554", GOLD, True)],
        ["Val_300 (chuẩn)", "An, Long, Thành, Thúy (4×75)", "300", "2.634", "1*", "1 đèn xanh 19.95×27.57px (thiếu 0.05px)"],
        ["Test_300 (khóa)", "An, Long, Thành, Thúy (4×75)", "300", "2.509", ("0", CYAN, True), "Khóa kín hoàn toàn tới bước chấm cuối"],
    ]
    s.grid_table(0.64, 1.84, [1.80, 2.65, 0.72, 0.90, 0.85, 3.12], [0.46] + [0.58] * 5, rows_audit,
                 aligns=["l", "l", "ctr", "ctr", "ctr", "l"], highlight_cols={3: CYAN}, font_pt=10.5)
    s.left_callout(10.88, 1.84, 1.80, 3.36, CYAN, "Xác minh trực quan",
                   ["Đã soi ảnh 3 box car sát đáy (nghi capo): cả 3 đều là xe thật.", "Gỡ nhầm tên file QC trên Drive (Val_01_Thuy → Val_04)."], head_pt=12.5, body_pt=10.3)
    s.left_callout(0.64, 5.44, 5.90, 1.36, BLUE, "Chống rò rỉ 2 lớp (Filename & SHA-256)",
                   ["• Kiểm định tự động xác nhận 0 ảnh trùng tên và 0 ảnh trùng mã băm SHA-256 giữa Train (495), Val_300 (300) và Test_300 (300)."], head_pt=13, body_pt=10.8)
    s.left_callout(6.78, 5.44, 5.90, 1.36, GOLD, "Tác động trực tiếp của làm sạch nhãn",
                   ["• Ngay ở Phase 1, riêng bước lọc <20 px đã tăng +4.19% mAP50-95; sang Phase 2 chất lượng sạch giúp V2 học ổn định ngay từ Epoch 4."], head_pt=13, body_pt=10.8)
    slides.append(s)

    # --- SLIDE 4: TRAINING METHODOLOGY V1 -> V2 ---
    s = SlideBuilder(4, N)
    s.header_footer("03 / PHƯƠNG PHÁP HUẤN LUYỆN", "Quy trình Fine-tune 2 giai đoạn tối ưu trên YOLO26l@960", "Kế thừa toàn bộ phát hiện kỹ thuật từ Phase 1 và mở rộng huấn luyện trên 495 ảnh sạch (RTX 4070).")
    stages = [
        ("B1 · Remap 8/10", BLUE, ["Nạp tên tạm 'person'", "Giữ 8/10 hàng cls head", "Đổi về 'pedestrian'", "Giảm quên lớp gốc"]),
        ("B2 · Cân bằng mẫu", BLUE, ["train ×5 (4→20 lượt)", "rider & motorcycle ×2", "554 mẫu/epoch", "MixUp + RandomErase"]),
        ("B3 · Stage 1 (Freeze)", CYAN, ["YOLO26l @ 960 px", "freeze=10 · batch=8", "AdamW lr0=5e-4 cos_lr", "Val_300: 0.4960 (Ep 4)"]),
        ("B4 · Stage 2 (Unfreeze)", GOLD, ["freeze=6 · batch=6", "lr0=1e-4 · warmup=0.0", "workers=4 (tăng tốc 3×)", "Chốt: 0.5228 Val / 0.5924 Test"]),
    ]
    for i, (hd, clr, lines) in enumerate(stages):
        cx = 0.64 + i * 3.09
        s.top_card(cx, 1.92, 2.78, 2.18, clr, hd, lines, head_pt=13.5, body_pt=11.2)
        if i < 3:
            s.line(cx + 2.80, 3.00, cx + 3.06, 3.00, color=BLUE, pt=1.8, arrow_end=True)

    s.left_callout(0.64, 4.40, 5.88, 2.36, CYAN, "Vì sao Stage 2 đạt bước nhảy mượt (0.496 → 0.523 Val)?",
                   ["• Thiết lập warmup_epochs=0.0 & warmup_bias_lr=1e-4 loại bỏ hoàn toàn cú sốc bias ở epoch 1 (Ep 1 giữ ngay 0.492, không bị tụt xuống 0.17 như mặc định).",
                    "• Mở khóa sâu tới freeze=6 trên 495 ảnh (gấp 5× Phase 1) giúp mạng tinh chỉnh đặc trưng phân biệt van=car vs truck/bus.",
                    "• Hội tụ êm và đạt đỉnh tại Epoch 12 (val/cls_loss giảm đều từ 0.695 → 0.608)."], head_pt=13.2, body_pt=10.8)
    s.left_callout(6.80, 4.40, 5.88, 2.36, GOLD, "Tối ưu tốc độ & hiệu năng GPU (RTX 4070 · 12 GB)",
                   ["• Tái sử dụng checkpoint Stage 1 đã hội tụ kết hợp workers=4 + cache='ram' + batch=6 rút ngắn thời gian chạy Stage 2 còn ~9 phút (27s/epoch).",
                    "• Độ phân giải 960 px giữ chi tiết đèn/biển >=20 px trên ảnh gốc 1280×720 tốt hơn 640 px và tổng quát hơn 1280 px.",
                    "• Trọng số cuối M32_V2_best_yolo26.pt đạt tốc độ ~78 FPS (12.8 ms/ảnh) ở chế độ chuẩn."], head_pt=13.2, body_pt=10.8)
    slides.append(s)

    # --- SLIDE 5: PROGRESSION CHART V0 -> V1 -> V2 ---
    s = SlideBuilder(5, N)
    s.header_footer("04 / KẾT QUẢ THỰC NGHIỆM", "Biểu đồ tiến triển V0 → V1 → V2 trên cả 3 tập đo", "V2 tăng trưởng rõ rệt trên cả Test_300 khóa kín lẫn 1.000 ảnh BDD100K độc lập bên ngoài.")
    s.image(charts["progression"], 0.64, 1.82, 7.80, 4.92, media_store)
    s.left_callout(8.66, 1.82, 4.02, 1.54, GOLD, "Thắng tuyệt đối trên Test_300",
                   ["V2 đạt 0.5924 mAP50-95 (mAP50 0.7989), vượt V0 (+21.58%), V1 độc lập (+12.77%) và vượt luôn cả V1 pre-labeler (0.5791)."], head_pt=13.2, body_pt=10.8)
    s.left_callout(8.66, 3.52, 4.02, 1.54, CYAN, "Nhảy vọt trên 1.000 ảnh ngoài",
                   ["Trên ext1000 (0 dính nhãn nhóm), V2 đạt 0.3036 (+5.13% vs V1, +5.58% vs V0), mAP50 tăng mạnh từ 0.393 → 0.451 → 0.523."], head_pt=13.2, body_pt=10.8)
    s.left_callout(8.66, 5.22, 4.02, 1.52, BLUE, "Giải mã điểm Val_300 của V1*",
                   ["V1_26l cao cục bộ trên Val_300 (0.643*) do hiệu ứng Pre-label Anchoring Bias (chính nó tạo box gợi ý cho Val_300); V2 (0.523) là điểm độc lập hoàn toàn."], head_pt=13.2, body_pt=10.6)
    slides.append(s)

    # --- SLIDE 6: FULL COMPARISON TABLE (LOCKED TEST_300 + VAL_300 + EXT1000) ---
    s = SlideBuilder(6, N)
    s.header_footer("04 / KẾT QUẢ THỰC NGHIỆM", "Bảng tổng hợp kết quả chốt: V0 → V1 → V2", "Toàn bộ mô hình đo trên cùng ảnh 960 px và cùng ngưỡng đánh giá COCO chuẩn (10 lớp M32).")
    def row_m(label, key, highlight=None, is_v0=False):
        t = ev[key]["test_300"]
        v = ev[key]["val_300"]
        e = ev[key].get("ext1000")
        t95 = t["mAP50_95_all10_effective"] if is_v0 else t["mAP50_95"]
        t50 = t["mAP50_all10_effective"] if is_v0 else t["mAP50"]
        v95 = v["mAP50_95_all10_effective"] if is_v0 else v["mAP50_95"]
        if e:
            e95 = e["mAP50_95_all10_effective"] if is_v0 else e["mAP50_95"]
            e50 = e["mAP50_all10_effective"] if is_v0 else e["mAP50"]
            e_str = f"{e95:.4f} / {e50:.3f}"
        else:
            e_str = "—"
        fps = int(round(1000.0 / t["speed_ms"]))
        c_lbl = (label, highlight, True) if highlight else label
        c_t95 = (f"{t95:.4f}", highlight, True) if highlight else f"{t95:.4f}"
        c_t50 = (f"{t50:.4f}", highlight, True) if highlight else f"{t50:.4f}"
        c_e = (e_str, CYAN if highlight else MUTED, bool(highlight))
        return [c_lbl, c_t95, c_t50, f"{t['precision']:.3f} / {t['recall']:.3f}", f"{v95:.4f}", c_e, f"{t['speed_ms']:.1f} ms (~{fps} FPS)"]

    rows_eval = [
        ["Mô hình (960 px)", "Test_300\nmAP50-95", "Test_300\nmAP50", "Test_300\nP / R", "Val_300\nmAP50-95", "ext1000 (10 lớp)\nmAP50-95 / mAP50", "Tốc độ\n(RTX 4070)"],
        row_m("V0 · YOLO26l Pretrained (COCO)", "V0_y26l_960", is_v0=True),
        row_m("V1 · YOLO26m Độc lập (96 ảnh)", "V1_y26m_960"),
        row_m("V1 · YOLO26l Soup* (96 ảnh)", "V1_y26l_960"),
        row_m("V2 · YOLO26l CHỐT (495 ảnh)", "V2_y26l_960", highlight=GOLD),
        row_m("V2 · YOLO26l CHỐT + TTA", "V2_y26l_960_TTA", highlight=CYAN),
    ]
    s.grid_table(0.64, 1.82, [2.75, 1.25, 1.25, 1.48, 1.22, 2.25, 1.84], [0.54] + [0.54] * 5, rows_eval,
                 aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"], highlight_cols={1: GOLD, 2: CYAN}, font_pt=10.3)

    s.left_callout(0.64, 5.18, 5.90, 1.62, GOLD, "Tăng trưởng cân bằng trên cả 4 thước đo (Test_300)",
                   ["• V2 tăng mạnh Precision (0.567 → 0.725) đồng thời giữ Recall rất cao (0.759), giúp F1 tăng từ 0.661 (V0) lên 0.742 (V2).",
                    "• 8 lớp chung trên Test_300 đạt 0.6131 (so với V0 0.4707, +14.24%); bật TTA đẩy mAP50 vượt mốc 80% (0.8027)."], head_pt=13.2, body_pt=10.8)
    s.left_callout(6.78, 5.18, 5.90, 1.62, CYAN, "Kiểm chứng tổng quát hóa thật trên 1.000 ảnh ngoài (ext1000)",
                   ["• Trên 1.000 ảnh BDD100K hoàn toàn độc lập, V2 khôi phục 8 lớp COCO từ 0.2553 (V1) về ngang bằng V0 pretrained 118k ảnh (0.3078 vs 0.3098).",
                    "• Tính đủ cả 10 lớp, V2 vượt hẳn V0 (+5.58% mAP50-95, +13.06% mAP50) chứng minh không bị overfit vào dữ liệu nhóm."], head_pt=13.2, body_pt=10.8)
    slides.append(s)

    # --- SLIDE 7: PER-CLASS ANALYSIS ---
    s = SlideBuilder(7, N)
    s.header_footer("04 / KẾT QUẢ THỰC NGHIỆM", "Phân tích từng lớp: 9/9 lớp tăng trưởng đồng loạt ở V2", "So sánh độc lập hoàn toàn trên 1.000 ảnh BDD100K ngoài (ext1000) và đối chiếu trên Test_300.")
    s.image(charts["perclass"], 0.64, 1.82, 7.80, 4.94, media_store)
    s.left_callout(8.64, 1.82, 4.04, 2.38, GOLD, "Nhảy vọt lớn nhất từ V1 → V2 (ext1000)",
                   ["• bus: 0.329 → 0.481 (+15.2%) · truck: 0.288 → 0.387 (+9.9%, vượt V0 0.369).",
                    "• traffic sign: 0.359 → 0.424 (+6.5%, Test_300 đạt 0.706!).",
                    "• bicycle (+4.7%), traffic light (+4.4%, vượt V0 +11.2%), pedestrian (+3.7%), car (+3.4%, vượt V0 0.519)."], head_pt=13, body_pt=10.5)
    s.left_callout(8.64, 4.38, 4.04, 2.38, CYAN, "Điểm từng lớp trên Test_300 & Điểm còn hạn chế",
                   ["• Dẫn đầu Test_300: car (0.818), train (0.796), pedestrian (0.722), traffic sign (0.706), bus (0.619), traffic light (0.587), truck (0.570).",
                    "• 2 lớp vẫn cần thêm mẫu ở V3: train (chỉ 4 box train → 0.00 trên ext1000) và motorcycle (0.207 ext1000 / 0.298 Test_300)."], head_pt=13, body_pt=10.5)
    slides.append(s)

    # --- SLIDE 8: VISUAL DEMO ON UNSEEN TEST_300 ---
    s = SlideBuilder(8, N)
    s.header_footer("04 / KẾT QUẢ THỰC NGHIỆM", "Minh chứng trực quan trên ảnh Test_300 chưa từng thấy", "So sánh lưới 4 góc nhìn (Team GT | V0 Pretrained | V1 96 ảnh | V2 495 ảnh) trên cùng ngưỡng conf=0.25.")
    demos = [
        ("test_compare_b4ae70d9-a8099055.jpg", "Ca 1 · Chuẩn hóa van → car & tăng độ tự tin biển báo",
         "V0 gọi nhầm xe van đen bên phải là truck (0.63) và bỏ sót traffic sign; V1 gọi nhầm thành bus (0.31). V2 (góc dưới phải) nhận chuẩn xác car (0.92) theo guideline M32 và nâng traffic sign lên 0.93.", GOLD),
        ("test_compare_c1d63428-737aac1d.jpg", "Ca 2 · Sửa lỗi bus → truck & bắt sắc nét đèn/biển",
         "V0 sót toàn bộ biển đỏ trái; V1 nhận nhầm xe tải thùng trắng giữa đường là bus (0.55). V2 sửa chuẩn thành truck (0.64), bắt rõ biển trái (0.96), biển giữa (0.50) và đủ 3 đèn giao thông.", CYAN),
    ]
    for idx, (fname, hd, desc, clr) in enumerate(demos):
        dx = 0.64 + idx * 6.12
        s.rect(dx, 1.82, 5.92, 4.96, fill=CARD, border=BORDER, border_pt=1.0)
        s.rect(dx, 1.82, 5.92, 0.06, fill=clr, border=clr, border_pt=0)
        s.image(DEMO_V2_DIR / fname, dx + 0.14, 1.98, 5.64, 3.22, media_store)
        s.textbox(dx + 0.16, 5.28, 5.60, 1.42, [(hd, 12.8, clr, True), (desc, 10.6, MUTED, False)], line_pct=118, para_spc_pt=4)
    slides.append(s)

    # --- SLIDE 9: BENCHMARK VS BDD100K AUTHORS ---
    s = SlideBuilder(9, N)
    s.header_footer("05 / ĐỐI CHIẾU BENCHMARK", "Đặt M32 V2 cạnh kết quả tác giả BDD100K (SysCV)", "So sánh với 64 mô hình chính thức trong SysCV/bdd100k-models (train trên 70.000 ảnh bằng 8 GPU).")
    s.image(charts["benchmark"], 0.64, 1.82, 7.68, 4.92, media_store)
    s.left_callout(8.52, 1.82, 4.16, 1.66, GOLD, "Ít hơn 141× ảnh · Vượt 2 baseline tác giả",
                   ["• Trên ext1000 (1.000 ảnh BDD ngoài), V2 tăng từ 25.23% (V1) lên 30.36% — vượt FCOS (27.69%) & RetinaNet 1x (28.58%), chỉ kém Faster R-CNN R50 1x (31.04%) đúng 0.68%!",
                    "• Tốc độ chạy ~78 FPS trên 1 GPU RTX 4070."], head_pt=12.5, body_pt=10.3)
    s.left_callout(8.52, 3.62, 4.16, 1.62, CYAN, "3 khác biệt hệ quy chiếu (không so 1:1)",
                   ["1. Luật M32 lọc vật <20 px; bảng tác giả chấm cả 5–15 px.",
                    "2. Nhãn gốc Berkeley gán xe van là truck/bus (khác M32).",
                    "3. Lớp train đang 0.00% trên ext1000 kéo tụt ~2–3% AP."], head_pt=12.5, body_pt=10.4)
    s.left_callout(8.52, 5.38, 4.16, 1.38, BLUE, "Giá trị thực tiễn của quy trình HITL",
                   ["Chứng minh chỉ cần ~500 ảnh được pre-label + QC chặt đã đủ đưa detector vượt baseline 70k ảnh cổ điển cho bài toán chuyên biệt."], head_pt=12.6, body_pt=10.5)
    slides.append(s)

    # --- SLIDE 10: TEAM PROGRESS & CONTRIBUTION ---
    s = SlideBuilder(10, N)
    s.header_footer("06 / TỔ CHỨC & ĐÓNG GÓP NHÓM", "Tổng hợp tiến độ gán nhãn & đóng góp 5 thành viên", "Thu về 11/12 gói Phase 2 từ Drive T008 (975 ảnh) + 120 ảnh Phase 1 = 1.095 ảnh đưa vào huấn luyện & kiểm thử V2.")
    rows_p2 = [
        ["Thành viên", "Phase 1 (30)", "Val_300 (75)", "Test_300 (75)", "Train V2 (125)", "Vai trò & QC chéo"],
        ["Thành", ("30 · 0 lỗi", CYAN, True), ("75 · 710 box", CYAN, True), ("75 · 652 box", CYAN, True), ("125 · 1.299 box", CYAN, True), ("Hoàn thành 100% + QC 100% bài Long", CYAN, True)],
        ["Long", ("30 · 0 lỗi", CYAN, True), ("75 · 682 box*", CYAN, True), ("75 · 745 box*", CYAN, True), ("125 · 1.302 box*", CYAN, True), "Xong 3 gói (Thành QC) · quản lý CVAT"],
        ["Thúy", ("30 · 0 lỗi", CYAN, True), ("75 · 597 box*", CYAN, True), ("75 · 550 box*", CYAN, True), ("125 · 1.180 box", CYAN, True), "Xong 3 gói (An QC Val/Test) · gom data"],
        ["An", ("30 (đã audit)", MUTED, False), ("75 · 645 box", CYAN, True), ("75 · 562 box", CYAN, True), ("Chưa nộp (để V3)", GOLD, True), "Xong Val/Test + QC Đợt 1 bài Thúy"],
        ["Phong", ("Kiểm toán", BLUE, True), ("Pre-label", BLUE, True), ("Pre-label", BLUE, True), ("Gộp & Train", BLUE, True), ("Guideline, QA tự động, Train V1/V2 & Báo cáo", BLUE, True)],
    ]
    s.grid_table(0.64, 1.82, [1.30, 1.35, 1.50, 1.50, 1.75, 4.64], [0.46] + [0.54] * 5, rows_p2,
                 aligns=["l", "ctr", "ctr", "ctr", "ctr", "l"], font_pt=10.3)

    s.left_callout(0.64, 5.18, 5.90, 1.62, CYAN, "Chất lượng nhãn vượt bậc ở Phase 2 (so với Phase 1)",
                   ["• Phase 1 ban đầu có 104 lỗi <20 px và 5 box trùng/capo; sang Phase 2 cả 11 gói (975 ảnh) chỉ còn đúng 1 box 19.95 px (thiếu 0.05 px).",
                    "• 100% box trong 825 ảnh của Thành, Long, Thúy đều là source=manual với tỷ lệ Occluded đồng đều 42.3–43.9%."], head_pt=13, body_pt=10.8)
    s.left_callout(6.78, 5.18, 5.90, 1.62, GOLD, "Quyết định gộp V2 đúng tiến độ",
                   ["• Thay vì chờ 1 gói TrainV2_01 còn lại, nhóm chốt gộp 120 + 375 = 495 ảnh train và đủ 300 Val / 300 Test để hoàn tất V2 đúng hạn.",
                    "• Gói 125 ảnh còn lại của An có thể nạp thêm vào vòng V3 mà không thay đổi bộ chuẩn Val_300 / Test_300."], head_pt=13, body_pt=10.8)
    slides.append(s)

    # --- SLIDE 11: FINAL DATASET SCALE & CLASS DISTRIBUTION ---
    s = SlideBuilder(11, N)
    s.header_footer("06 / DỮ LIỆU CHỐT V2", "Quy mô & phân bố 10 lớp toàn bộ tập dữ liệu V2", "Tổng cộng 1.095 ảnh (10.217 box) hoàn toàn do nhóm gán/duyệt nhãn, đủ 10/10 lớp ở cả 3 tập Train / Val / Test.")
    s.image(charts["dataset"], 0.64, 1.82, 7.78, 4.92, media_store)
    s.kpi_card(8.62, 1.82, 1.94, 1.50, BLUE, "495", "Ảnh Train V2", "5.074 box (gấp 5.0×\ntập train 96 ảnh V1).", val_pt=25)
    s.kpi_card(10.74, 1.82, 1.94, 1.50, CYAN, "600", "300 Val + 300 Test", "2.634 box Val_300\n2.509 box Test_300.", val_pt=25)
    s.left_callout(8.62, 3.50, 4.06, 1.56, CYAN, "Tăng trưởng lớp hiếm giúp V2 bứt phá",
                   ["• bus: 17 → 95 box (×5.6) · truck: 55 → 275 (×5.0)",
                    "• traffic sign: 164 → 617 (×3.8) · bicycle: 25 → 72 (×2.9)",
                    "• rider: 17 → 36 (×2.1) · motorcycle: 17 → 34 (×2.0)."], head_pt=13.2, body_pt=10.8)
    s.left_callout(8.62, 5.24, 4.06, 1.50, RED, "Giới hạn khách quan: Lớp train cực hiếm",
                   ["Trong 495 ảnh train chỉ có 4 box train (Val 1, Test 1). Dù đạt 0.796 trên 1 mẫu Test_300, lớp này cần thu thập chủ đích thêm nếu lên V3."], head_pt=13.2, body_pt=10.6)
    slides.append(s)

    # --- SLIDE 12: CONCLUSIONS, DELIVERABLES & V3 OUTLOOK ---
    s = SlideBuilder(12, N)
    s.header_footer("07 / KẾT LUẬN & BÀN GIAO", "Tổng kết sản phẩm bàn giao & Hướng phát triển V3", "Hoàn thành mục tiêu đề tài M32 bằng quy trình Human-in-the-Loop khép kín, có thể tái lập và kiểm chứng 100%.")
    cards = [
        ("1 · Mô hình V2 chốt", GOLD, ["M32_V2_best_yolo26.pt", "YOLO26l @ 960 px", "Test_300: 0.5924 / 0.7989", "ext1000: 0.3036 (~78 FPS)"]),
        ("2 · Bộ dữ liệu sạch", CYAN, ["1.095 ảnh · 10.217 box", "495 Train / 300 Val / 300 Test", "100% team label (0 rò rỉ)", "CVAT 1.1 + YOLO format"]),
        ("3 · Công cụ & Demo", BLUE, ["M32 Reviewer HTML Tool", "guideline_checks.py QA", "infer_demo.py chạy ảnh/video", "6 ảnh đối chứng Test_300"]),
        ("4 · Báo cáo tái lập", BLUE, ["Slide báo cáo 12 trang", "Báo cáo kỹ thuật V1 & V2 (.md)", "JSON số liệu gốc đầy đủ", "Script chạy lại 1 lệnh"]),
    ]
    for i, (hd, clr, lines) in enumerate(cards):
        cx = 0.64 + i * 3.09
        s.top_card(cx, 1.92, 2.78, 2.18, clr, hd, lines, head_pt=13.5, body_pt=11.0)

    s.left_callout(0.64, 4.42, 5.90, 2.34, GOLD, "Kết luận chính của đề tài M32",
                   ["• Quy trình HITL (Pre-label → Review → QC → Train) giúp mở rộng dữ liệu nhanh từ 120 lên 1.095 ảnh với chất lượng gần như tuyệt đối (0 box auto sót).",
                    "• Mô hình V2 đạt mAP50 = 79.89% (80.27% với TTA), mAP50-95 = 59.24% trên Test_300 độc lập, vượt V0 (+21.58%) và đạt 30.36% trên 1.000 ảnh BDD100K ngoài.",
                    "• Học chuẩn xác 2 lớp COCO không có (traffic sign, rider) và quy ước riêng của nhóm (van thân liền = car)."], head_pt=13.5, body_pt=10.8)
    s.left_callout(6.78, 4.42, 5.90, 2.34, CYAN, "Hướng phát triển tiếp theo (V3)",
                   ["• Nạp bổ sung 125 ảnh TrainV2_01 của An (nâng train lên 620 ảnh) và dùng chính V2 để pre-label đợt mở rộng 1.500–2.400 ảnh.",
                    "• Khai thác thêm ảnh chứa lớp cực hiếm (train, motorcycle, rider) và thử nghiệm export ONNX / TensorRT FP16 để đẩy tốc độ suy luận lên >150 FPS.",
                    "• Lệnh demo nhanh: py -3 yolo_pilot\\infer_demo.py <anh_hoac_video> --weights yolo_pilot\\M32_V2_best_yolo26.pt"], head_pt=13.5, body_pt=10.8)
    slides.append(s)

    # Package final PPTX reusing master/layout/theme/props from template PPTX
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
            f'<p:sldSz cx="{emu(W_IN)}" cy="{emu(H_IN)}"/><p:notesSz cx="6858000" cy="9144000"/>'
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

    print(f"Built FINAL V2 {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes, {N} slides, {len(media_store)} images)")


if __name__ == "__main__":
    build_deck()
