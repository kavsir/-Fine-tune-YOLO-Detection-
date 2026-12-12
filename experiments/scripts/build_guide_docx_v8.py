"""Generate a thorough, beginner-friendly Word guide (.docx) for non-AI M32 team members.

Output: D:/build phase1/M32_Tai_Lieu_Giai_Thich_Chi_Tiet_V0_V8_Cho_Nguoi_Moi.docx
Uses pure Python stdlib (zipfile + ElementTree + escape) + PIL.Image (no python-docx required).
"""
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

from PIL import Image

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
CHARTS = PILOT / "report_charts_v8"
OUT_DOCX = ROOT / "M32_Tai_Lieu_Giai_Thich_Chi_Tiet_V0_V8_Cho_Nguoi_Moi.docx"

EMU_PER_IN = 914400

# Palette (professional print-friendly slate/navy + clean accents on white paper)
NAVY = "0F294A"
BLUE = "1D4ED8"
TEAL = "0F766E"
GOLD_DARK = "B45309"
RED_DARK = "B91C1C"
GREEN_DARK = "15803D"
TEXT = "1F2941"
MUTED = "475569"
BORDER = "CBD5E1"
ZEBRA = "F8FAFC"
BG_BLUE = "EFF6FF"
BG_GOLD = "FEFCE8"
BG_GREEN = "F0FDF4"
BG_RED = "FEF2F2"
BG_TEAL = "F0FDFA"
HL_ROW = "FEF9C3"
WHITE = "FFFFFF"


def load_all_reports() -> dict:
    files = {
        "v2": "v2_final_report.json",
        "v3": "v3_final_report.json",
        "v4": "v4_plan_a_report.json",
        "v5": "v5_idea1_report.json",
        "nor": "norcal_wbf_report.json",
        "v6": "v6_decoupled_ltod_report.json",
        "v7": "v7_copypaste_report.json",
        "v8a": "v8a_zero_retrain_report.json",
        "v8b": "v8b_training_report.json",
    }
    return {k: json.loads((PILOT / fn).read_text(encoding="utf-8")) for k, fn in files.items()}


class DocxBuilder:
    """Minimal OOXML Word document builder using stdlib XML."""

    def __init__(self):
        self.blocks: list[str] = []
        self.rels: list[tuple[str, str, str]] = [
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles", "styles.xml"),
            ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings", "settings.xml"),
            ("rId3", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer", "footer1.xml"),
        ]
        self.media: dict[str, bytes] = {}
        self._next_rid = 4
        self._next_docpr = 1

    @staticmethod
    def _run(text: str, sz_pt: float = 11.0, bold: bool = False, italic: bool = False, color: str = TEXT) -> str:
        sz = int(round(sz_pt * 2))
        b_xml = "<w:b/>" if bold else ""
        i_xml = "<w:i/>" if italic else ""
        return (
            f'<w:r><w:rPr>'
            f'<w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/>'
            f'{b_xml}{i_xml}'
            f'<w:color w:val="{color}"/>'
            f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
            f'</w:rPr><w:t xml:space="preserve">{escape(str(text))}</w:t></w:r>'
        )

    def _p(
        self,
        runs,
        *,
        sz_pt: float = 11.0,
        color: str = TEXT,
        align: str = "left",
        space_before: int = 0,
        space_after: int = 120,
        line_twips: int = 290,
        left_indent: int = 0,
        hanging: int = 0,
        keep_next: bool = False,
        bottom_border_hex: str | None = None,
        shd_hex: str | None = None,
    ) -> str:
        if isinstance(runs, str):
            r_xml = self._run(runs, sz_pt=sz_pt, color=color)
        else:
            pieces = []
            for r in runs:
                if isinstance(r, str):
                    pieces.append(self._run(r, sz_pt=sz_pt, color=color))
                else:
                    txt = r[0]
                    b = r[1] if len(r) > 1 else False
                    it = r[2] if len(r) > 2 else False
                    clr = r[3] if len(r) > 3 else color
                    s = r[4] if len(r) > 4 else sz_pt
                    pieces.append(self._run(txt, sz_pt=s, bold=b, italic=it, color=clr))
            r_xml = "".join(pieces)

        kn_xml = "<w:keepNext/>" if keep_next else ""
        bdr_xml = (
            f'<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="4" w:color="{bottom_border_hex}"/></w:pBdr>'
            if bottom_border_hex
            else ""
        )
        shd_xml = f'<w:shd w:val="clear" w:color="auto" w:fill="{shd_hex}"/>' if shd_hex else ""
        spc_xml = f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line_twips}" w:lineRule="auto"/>'
        ind_xml = ""
        if left_indent or hanging:
            h_attr = f' w:hanging="{hanging}"' if hanging else ""
            ind_xml = f'<w:ind w:left="{left_indent}"{h_attr}/>'
        jc_xml = f'<w:jc w:val="{align}"/>' if align != "left" else ""
        return f"<w:p><w:pPr>{kn_xml}{bdr_xml}{shd_xml}{spc_xml}{ind_xml}{jc_xml}</w:pPr>{r_xml}</w:p>"

    def title_banner(self, eyebrow: str, title: str, subtitle: str, meta: str):
        cell_paras = (
            self._p([(eyebrow, True, False, "93C5FD", 10.0)], space_before=60, space_after=80, line_twips=240)
            + self._p([(title, True, False, WHITE, 20.0)], space_before=0, space_after=100, line_twips=300)
            + self._p([(subtitle, False, False, "E2E8F0", 11.5)], space_before=0, space_after=100, line_twips=270)
            + self._p([(meta, False, True, "FDE68A", 10.0)], space_before=0, space_after=60, line_twips=240)
        )
        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="9638" w:type="dxa"/>'
            f'<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/>'
            f'<w:bottom w:val="single" w:sz="24" w:space="0" w:color="D97706"/>'
            f'<w:right w:val="none"/></w:tblBorders>'
            f'<w:tblCellMar><w:top w:w="180" w:type="dxa"/><w:left w:w="240" w:type="dxa"/>'
            f'<w:bottom w:w="180" w:type="dxa"/><w:right w:w="240" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="9638"/></w:tblGrid>'
            f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="9638" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{NAVY}"/></w:tcPr>{cell_paras}</w:tc></w:tr></w:tbl>'
            + self._p("", space_after=80, line_twips=240)
        )

    def h1(self, text: str):
        self.blocks.append(
            self._p(
                [(text, True, False, NAVY, 15.5)],
                space_before=260,
                space_after=110,
                line_twips=280,
                keep_next=True,
                bottom_border_hex=BLUE,
            )
        )

    def h2(self, text: str):
        self.blocks.append(
            self._p([(text, True, False, BLUE, 12.8)], space_before=200, space_after=80, line_twips=270, keep_next=True)
        )

    def h3(self, text: str):
        self.blocks.append(
            self._p([(text, True, False, TEAL, 11.4)], space_before=140, space_after=60, line_twips=260, keep_next=True)
        )

    def para(self, runs_or_text, space_after: int = 110):
        self.blocks.append(self._p(runs_or_text, space_after=space_after))

    def bullet(self, lead_bold: str, detail: str | list, lead_color: str = NAVY):
        runs: list = [("•  " + lead_bold + (": " if detail else ""), True, False, lead_color)]
        if isinstance(detail, str):
            if detail:
                runs.append((detail, False, False, TEXT))
        else:
            runs.extend(detail)
        self.blocks.append(self._p(runs, space_after=75, left_indent=380, hanging=200))

    def numbered(self, idx: int, lead_bold: str, detail: str | list, lead_color: str = BLUE):
        runs: list = [(f"{idx}.  " + lead_bold + (": " if detail else ""), True, False, lead_color)]
        if isinstance(detail, str):
            if detail:
                runs.append((detail, False, False, TEXT))
        else:
            runs.extend(detail)
        self.blocks.append(self._p(runs, space_after=75, left_indent=380, hanging=240))

    def callout(self, title: str, items: list, accent: str = BLUE, bg: str = BG_BLUE):
        inner = self._p([(title, True, False, accent, 11.2)], space_before=20, space_after=70, line_twips=260)
        for item in items:
            if isinstance(item, str):
                inner += self._p([(item, False, False, TEXT, 10.5)], space_after=55, line_twips=265)
            else:
                inner += self._p(item, sz_pt=10.5, space_after=55, line_twips=265)
        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="9638" w:type="dxa"/>'
            f'<w:tblBorders>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"/>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"/>'
            f'</w:tblBorders>'
            f'<w:tblCellMar><w:top w:w="120" w:type="dxa"/><w:left w:w="180" w:type="dxa"/>'
            f'<w:bottom w:w="110" w:type="dxa"/><w:right w:w="160" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="9638"/></w:tblGrid>'
            f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="9638" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/></w:tcPr>{inner}</w:tc></w:tr></w:tbl>'
            + self._p("", space_after=90, line_twips=220)
        )

    def table(
        self,
        headers: list[str],
        rows: list[list],
        col_widths: list[int],
        aligns: list[str] | None = None,
        highlight_rows: set[int] | None = None,
        font_pt: float = 9.8,
    ):
        aligns = aligns or ["left"] + ["center"] * (len(headers) - 1)
        highlight_rows = highlight_rows or set()
        total_w = sum(col_widths)
        grid_cols = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)

        def cell_xml(txt, w_twips: int, align: str, bg: str, bold: bool, clr: str, pt: float) -> str:
            if isinstance(txt, tuple):
                t_str, c_clr, c_bld = txt
            else:
                t_str, c_clr, c_bld = str(txt), clr, bold
            p = self._p([(t_str, c_bld, False, c_clr, pt)], align=align, space_before=0, space_after=0, line_twips=240)
            return (
                f'<w:tc><w:tcPr><w:tcW w:w="{w_twips}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/>'
                f'<w:vAlign w:val="center"/></w:tcPr>{p}</w:tc>'
            )

        trs = []
        hdr_cells = "".join(cell_xml(h, col_widths[i], aligns[i], NAVY, True, WHITE, font_pt) for i, h in enumerate(headers))
        trs.append(f"<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>{hdr_cells}</w:tr>")

        for r_idx, row in enumerate(rows):
            is_hl = r_idx in highlight_rows
            bg = HL_ROW if is_hl else (ZEBRA if r_idx % 2 == 1 else WHITE)
            c_xml = []
            for c_idx, val in enumerate(row):
                c_xml.append(
                    cell_xml(
                        val,
                        col_widths[c_idx],
                        aligns[c_idx],
                        bg,
                        bold=(c_idx == 0 or is_hl),
                        clr=(NAVY if (c_idx == 0 or is_hl) else TEXT),
                        pt=font_pt,
                    )
                )
            trs.append(f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{''.join(c_xml)}</w:tr>")

        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{total_w}" w:type="dxa"/>'
            f'<w:tblBorders>'
            f'<w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
            f'<w:left w:val="none"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
            f'<w:right w:val="none"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"/>'
            f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"/>'
            f'</w:tblBorders>'
            f'<w:tblCellMar><w:top w:w="75" w:type="dxa"/><w:left w:w="95" w:type="dxa"/>'
            f'<w:bottom w:w="75" w:type="dxa"/><w:right w:w="95" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid_cols}</w:tblGrid>{"".join(trs)}</w:tbl>'
            + self._p("", space_after=90, line_twips=220)
        )

    def image(self, path: Path, caption: str, max_w_in: float = 6.2):
        with Image.open(path) as im:
            iw, ih = im.size
        w_in = max_w_in
        h_in = w_in * (ih / iw)
        if h_in > 4.2:
            h_in = 4.2
            w_in = h_in * (iw / ih)
        cx, cy = int(round(w_in * EMU_PER_IN)), int(round(h_in * EMU_PER_IN))

        ext = path.suffix.lower().lstrip(".")
        if ext == "jpeg":
            ext = "jpg"
        mname = f"img_{len(self.media) + 1}.{ext}"
        self.media[mname] = path.read_bytes()
        rid = f"rId{self._next_rid}"
        self._next_rid += 1
        self.rels.append((rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"media/{mname}"))

        docpr_id = self._next_docpr
        self._next_docpr += 1
        drawing_xml = (
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="80" w:after="40"/><w:jc w:val="center"/></w:pPr>'
            f'<w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0" '
            f'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="{escape(path.name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        cap_xml = self._p([(caption, False, True, MUTED, 9.6)], align="center", space_before=0, space_after=120, line_twips=240)
        self.blocks.append(drawing_xml + cap_xml)

    def page_break(self):
        self.blocks.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def write(self, out_path: Path):
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<w:body>{"".join(self.blocks)}'
            '<w:sectPr>'
            '<w:footerReference w:type="default" r:id="rId3"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="567" w:footer="567" w:gutter="0"/>'
            '</w:sectPr></w:body></w:document>'
        )

        footer_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:p><w:pPr><w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/></w:pBdr>'
            '<w:tabs><w:tab w:val="right" w:pos="9638"/></w:tabs></w:pPr>'
            '<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:color w:val="64748B"/><w:sz w:val="18"/></w:rPr>'
            '<w:t xml:space="preserve">Nhóm M32  ·  Tài liệu giải thích Fine-tune YOLO (V0 → V8)</w:t></w:r>'
            '<w:r><w:tab/></w:r>'
            '<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:color w:val="64748B"/><w:sz w:val="18"/></w:rPr>'
            '<w:t xml:space="preserve">Trang </w:t></w:r>'
            '<w:fldSimple w:instr="PAGE"><w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:color w:val="64748B"/><w:sz w:val="18"/></w:rPr><w:t>1</w:t></w:r></w:fldSimple>'
            '<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:color w:val="64748B"/><w:sz w:val="18"/></w:rPr>'
            '<w:t xml:space="preserve"> / </w:t></w:r>'
            '<w:fldSimple w:instr="NUMPAGES"><w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:color w:val="64748B"/><w:sz w:val="18"/></w:rPr><w:t>1</w:t></w:r></w:fldSimple>'
            '</w:p></w:ftr>'
        )

        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:docDefaults><w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/>'
            '<w:color w:val="1F2941"/><w:sz w:val="22"/><w:szCs w:val="22"/>'
            '<w:lang w:val="vi-VN"/>'
            '</w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
            '</w:styles>'
        )

        settings_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:updateFields w:val="true"/>'
            '</w:settings>'
        )

        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )

        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="{rid}" Type="{rtype}" Target="{tgt}"/>' for rid, rtype, tgt in self.rels)
            + "</Relationships>"
        )

        ct_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="jpg" ContentType="image/jpeg"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '</Types>'
        )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml.encode("utf-8"))
            zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
            zf.writestr("word/_rels/document.xml.rels", doc_rels.encode("utf-8"))
            zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
            zf.writestr("word/styles.xml", styles_xml.encode("utf-8"))
            zf.writestr("word/settings.xml", settings_xml.encode("utf-8"))
            zf.writestr("word/footer1.xml", footer_xml.encode("utf-8"))
            for mname, mbytes in self.media.items():
                zf.writestr(f"word/media/{mname}", mbytes)


def build_document():
    reps = load_all_reports()
    ev_v2 = reps["v2"]["evaluation"]
    ev_v3 = reps["v3"]["evaluation"]
    ev_v4 = reps["v4"]["evaluation"]
    ev_v5 = reps["v5"]["evaluation"]
    ds_v5 = reps["v5"]["dataset"]
    gt_cnt = reps["nor"]["train_gt_counts"]
    anat = reps["nor"]["part_a_weak_anatomy_val300"]["V5_best"]
    ev_v6 = reps["v6"]["evaluation"]
    ev_v7 = reps["v7"]["evaluation"]
    op_v8a = reps["v8a"]["operating_point"]
    ev_v8b = reps["v8b"]["evaluation"]

    v0_t = ev_v2["V0_y26l_960"]["test_300"]
    v2_t = ev_v2["V2_y26l_960"]["test_300"]
    v3_t = ev_v3["V3_y26l_960"]["test_300"]
    v4_t = ev_v4["V4_standalone"]["test_300"]
    v5_t = ev_v5["V5_best"]["test_300"]
    wbf_t = ev_v5["WBF_V5_RTDETR"]["test_300"]
    v6_t = ev_v6["V6_EFL_win"]["test_300"]
    v6_e = ev_v6["V6_EFL_win"]["ext1000"]
    v7_t = ev_v7["V7_best"]["test_300"]
    v8a_t = ev_v8b["V8_ACSL_win"]["test_300"]
    v8_t = ev_v8b["V8_LightCP_win"]["test_300"]
    v8_e = ev_v8b["V8_LightCP_win"]["ext1000"]
    v5_f1 = op_v8a["V5_best"]["test_300"]["at_tuned_thr"]["macro_f1"]

    d = DocxBuilder()

    # =========================================================================
    # COVER BANNER & INTRO
    # =========================================================================
    d.title_banner(
        "NHÓM M32  ·  TÀI LIỆU ĐÀO TẠO NỘI BỘ (PHIÊN BẢN DÀNH CHO NGƯỜI KHÔNG CHUYÊN AI)",
        "Giải thích chi tiết toàn bộ báo cáo Fine-tune YOLO (V0 → V8)",
        "Đọc hiểu toàn bộ bài toán, các chỉ số đo lường, ý tưởng từng phiên bản V4 → V8 và cách trả lời phản biện — không cần kiến thức lập trình hay toán AI.",
        "Áp dụng kèm bộ Slide M32_Bao_Cao_Tong_Ket_V8_YOLO.pptx (14 trang)  ·  Cập nhật: 10/12/2026",
    )

    d.callout(
        "Tóm tắt bức tranh toàn dự án trong 30 giây",
        [
            [
                ("Nhiệm vụ của nhóm M32: ", True, False, NAVY),
                ("Huấn luyện một trí tuệ nhân tạo (mô hình YOLO26l) biết nhìn ảnh camera đường phố và khoanh vùng đúng 10 loại đối tượng giao thông (ô tô, người đi bộ, người đi xe, xe tải, xe buýt, tàu hỏa, xe máy, xe đạp, đèn giao thông, biển báo).", False, False, TEXT),
            ],
            [
                ("Điều kiện khó: ", True, False, RED_DARK),
                ("Nhóm chỉ có 3.155 ảnh gán nhãn chuẩn (ít hơn gần 20 lần so với các nghiên cứu lớn dùng 60.000–70.000 ảnh) và dữ liệu bị lệch cực nặng (xe hơi gần 20.000 chiếc nhưng tàu hỏa chỉ có 9 chiếc, xe máy chỉ có 87 chiếc).", False, False, TEXT),
            ],
            [
                ("Thành quả đạt được: ", True, False, GREEN_DARK),
                (f"Từ điểm gốc V0 chỉ đạt mAP50-95 = {v0_t['mAP50_95_all10_effective']:.4f} (37.66%), nhóm thiết kế chuỗi nâng cấp V2 → V8 giúp mô hình V8_best đạt {v8_t['mAP50_95']:.4f} (64.82%) trên Test_300, Precision = {v8_t['precision']:.4f} (84.78%) — thắng luôn cả việc ghép 2 mô hình lại với nhau.", False, False, TEXT),
            ],
        ],
        accent=NAVY,
        bg=BG_BLUE,
    )

    # =========================================================================
    # CHƯƠNG 1: NHẬP MÔN AI NHẬN DIỆN ẢNH
    # =========================================================================
    d.h1("Chương 1 · Nhập môn AI nhận diện ảnh (Không cần biết code)")
    d.para("Trước khi đọc các chữ viết tắt như V4, WBF, KD, mAP50-95 hay Precision/Recall trong slide, bạn chỉ cần nắm 3 khái niệm cốt lõi dưới đây.")

    d.h2("1.1 · Mô hình nhận diện vật thể (Object Detection) làm việc gì?")
    d.para("Khi đưa một tấm ảnh chụp ngã tư vào AI, mô hình sẽ trả về danh sách các vật thể nó nhìn thấy. Mỗi phát hiện gồm đúng 3 thông tin:")
    d.numbered(1, "Vẽ khung chữ nhật (Bounding Box)", "Khoanh sát xung quanh chiếc xe hoặc người đi bộ.")
    d.numbered(2, "Gọi tên lớp (Class)", "Gán cho khung đó 1 trong 10 nhãn, ví dụ: car, pedestrian, rider...")
    d.numbered(3, "Chấm điểm tự tin (Confidence Score)", "Một con số từ 0% đến 100% (hay 0.00 đến 1.00) thể hiện độ chắc chắn của AI. Ví dụ: 'Tôi chắc 92% đây là xe hơi'.")

    d.h2("1.2 · Pretrained (V0) và Fine-tune (V2 → V8) khác nhau chỗ nào?")
    d.bullet("V0 (Pretrained COCO — Sinh viên mới ra trường)", "Là mô hình YOLO26l gốc do tác giả phát hành, đã học sẵn trên bộ dữ liệu phổ thông COCO (80 vật dụng đời thường như chó, mèo, ghế, bát đĩa...). Nó chưa biết 'rider' (người đang ngồi trên xe) là gì, chưa biết 'traffic sign' theo quy ước đường phố Việt Nam/BDD, và chỉ mới đạt 0.3766.")
    d.bullet("V2 → V8 (Fine-tune — Đào tạo chuyên ngành tài xế)", "Giữ lại đôi mắt đã biết nhìn vật thể của V0, rồi dạy bổ sung sâu vào đúng 10 lớp giao thông trên bộ ảnh camera hành trình của nhóm M32.")

    d.h2("1.3 · Giải thích các chỉ số đo kết quả (Ví dụ 10 chiếc xe trên đường)")
    d.para("Giả sử trên một bức ảnh thật có đúng 10 chiếc xe (gọi là Ground Truth — GT). Mô hình AI chạy xong và vẽ ra 8 khung xe. Để chấm điểm AI giỏi hay dở, người ta không đếm đại mà dùng 5 thước đo chuẩn quốc tế sau:")

    d.table(
        ["Chỉ số", "Tên dễ hiểu", "Ví dụ thực tế & Ý nghĩa", "Cao là tốt?"],
        [
            ["IoU", "Độ khớp khung vẽ", "Khung AI vẽ chồng lên khung thật khớp được bao nhiêu %? Nếu khung thật và khung AI vẽ đè lên nhau >= 50% (IoU >= 0.50), tạm tính là bắt trúng vị trí.", "Càng cao càng khít"],
            ["TP / FP / FN", "Đúng / Báo giả / Bỏ sót", "TP (True Positive): AI vẽ đúng chiếc xe.\nFP (False Positive): Không có xe (ví dụ lùm cây/thùng rác) mà AI báo nhầm là xe → Báo giả.\nFN (False Negative): Có xe thật trên đường nhưng AI không nhìn thấy → Bỏ sót.", "TP cao; FP & FN thấp"],
            ["Precision (P)", "Độ chính xác ('Nói là trúng')", "Trong 8 khung AI tự tin vẽ ra, có 7 khung là xe thật và 1 khung là thùng rác → Precision = 7 / 8 = 87.5%. Precision cao nghĩa là AI rất ít khi báo động giả.", "Càng cao càng ít báo nhầm"],
            ["Recall (R)", "Độ nhạy / Độ phủ ('Ít bỏ sót')", "Ngoài đường có 10 chiếc xe thật, AI chỉ bắt được 7 chiếc (bỏ sót 3 chiếc) → Recall = 7 / 10 = 70.0%. Recall cao nghĩa là AI mắt tinh, không để lọt vật thể.", "Càng cao càng ít sót"],
            ["Macro-F1", "Điểm cân bằng P và R", "Nếu AI cứ đoán bừa khắp nơi thì Recall cao nhưng Precision tụt; nếu AI nhát quá chỉ đoán xe cực rõ thì Precision cao nhưng Recall thấp. F1 là trung bình điều hòa chấm cả 2 yếu tố tại một ngưỡng tự tin cụ thể.", "Càng cao càng cân bằng"],
            ["mAP50", "Điểm trung bình dễ (khớp 50%)", "Chỉ đòi khung AI vẽ chồng khớp >= 50% với khung thật trên toàn bộ 10 lớp xe.", "Càng gần 1.0 càng tốt"],
            ["mAP50-95", "Điểm trung bình KHẮT KHE NHẤT", "Chấm đi chấm lại ở 10 mức độ khắt khe từ khớp >= 50% cho đến khớp gần như tuyệt đối >= 95%, rồi lấy trung bình cộng trên cả 10 lớp. Đây là thước đo uy tín nhất thế giới.", "Thước đo chính xếp hạng V0 → V8"],
        ],
        [1300, 1750, 5138, 1450],
        ["left", "left", "left", "center"],
        highlight_rows={2, 3, 6},
        font_pt=9.6,
    )

    d.callout(
        "Mẹo nhớ cực nhanh Precision vs Recall khi đi bảo vệ",
        [
            "• Precision giống như 'chất lượng lời nói': Nói 10 câu trúng 9 câu → Precision = 90% (ít nói bậy / ít báo giả).",
            "• Recall giống như 'mức độ bao quát': Ngoài đường có 10 vật mà nhìn thấy được 8 vật → Recall = 80% (ít bỏ sót).",
            "• Hai chỉ số này thường đánh đổi nhẹ với nhau tùy vào ngưỡng tự tin (Threshold) mà ta đặt: V8_best đang chọn thế mạnh Precision rất cao (84.78% — cực kỳ sạch, ít báo giả), còn V5_best chọn thế mạnh Recall cao (84.40% — bắt rất nhạy).",
        ],
        accent=TEAL,
        bg=BG_TEAL,
    )

    d.page_break()

    # =========================================================================
    # CHƯƠNG 2: DỮ LIỆU & BÀI TOÁN GỐC TRƯỚC KHI VÀO V4
    # =========================================================================
    d.h1("Chương 2 · Dữ liệu của nhóm M32 & Bài toán gốc trước khi vào V4")

    d.h2("2.1 · Nhóm đang có những tập dữ liệu nào? ('0% rò rỉ' là gì?)")
    d.para("Để chấm điểm công bằng giống như đi thi thật, nhóm chia toàn bộ ảnh thành các tập riêng biệt và dùng mã vân tay file (SHA-256) để kiểm tra chắc chắn không có bất kỳ bức ảnh nào trong đề thi bị lọt vào sách ôn tập:")

    d.table(
        ["Tên tập dữ liệu", "Số lượng ảnh", "Vai trò (Ẩn dụ đi học)", "Ghi chú quan trọng"],
        [
            ["Train (GT sạch)", "3.155 ảnh (28.614 khung)", "Sách giáo khoa chính thức", "Do nhóm gán & soát nhãn chuẩn hóa, đủ 10 lớp."],
            ["Train Pseudo (Phase 3)", "845 ảnh (chưa sạch)", "Bài tập tham khảo bổ sung", "Ảnh mới chưa soát hết lỗi nhãn → V4 & V5 phải lọc lại nhãn sạch trước khi cho AI học."],
            ["Val_300", "300 ảnh (2.634 khung)", "Đề thi thử trong lúc ôn", "Dùng để so sánh các phiên bản và chọn cấu hình tốt nhất khi đang thử nghiệm."],
            ["Test_300", "300 ảnh (2.509 khung)", "Đề thi thật KHÓA KÍN", "AI tuyệt đối không được nhìn thấy lúc học. Chỉ dùng 1 lần để chấm điểm công bằng từ V0 → V8."],
            ["ext1000", "1.000 ảnh BDD100K gốc", "Đề thi chuẩn bên ngoài", "Ảnh lấy ngẫu nhiên ngoài tập của nhóm, giữ nguyên nhãn gốc BDD100K để kiểm tra AI có học vẹt không."],
        ],
        [1900, 1850, 2100, 3788],
        ["left", "center", "left", "left"],
        highlight_rows={3, 4},
        font_pt=9.6,
    )

    d.callout(
        "Câu hỏi hay bị vặn: Tại sao điểm Test_300 (~64.8%) cao gần gấp đôi ext1000 (~33.6%)?",
        [
            "1. Khác nhau do bộ nhãn, KHÔNG phải do AI học vẹt: Tập Test_300 dùng nhãn đã được nhóm chuẩn hóa cẩn thận (ví dụ quy ước rõ xe van thân liền tính là car, bỏ bớt các vật quá mờ không thể nhận diện). Ngược lại, bộ nhãn gốc BDD100K của ext1000 gán cả những đèn tín hiệu hay người đi bộ xa tít tắp chỉ bé bằng đầu ngón tay út (dưới 16 pixel).",
            "2. Bằng chứng: Ngay cả các mô hình của chính tác giả bộ BDD100K (SysCV) và YOLO26m được học trên 60.000 – 70.000 ảnh cũng chỉ đạt 32% – 36% trên nhãn gốc BDD100K này. Việc M32 đạt 33.65% trên ext1000 với chỉ 3.155 ảnh chứng minh mô hình tổng quát hóa rất thật!",
        ],
        accent=GOLD_DARK,
        bg=BG_GOLD,
    )

    d.h2("2.2 · Bối cảnh bài toán gốc trước khi vào V4 (Thách thức Long-Tail)")
    d.para(
        f"Đến hết V3 (sau khi mở rộng tập train từ 495 lên 3.155 ảnh chuẩn), mô hình đã giống một học sinh nắm chắc phần lớn kiến thức: 5 lớp phổ biến đạt điểm rất cao (như car 0.819, pedestrian 0.741, traffic sign 0.721, bus 0.712). Tuy nhiên, điểm trung bình cả 10 lớp bị kéo tụt mạnh vì bộ dữ liệu mắc căn bệnh kinh điển tên là Long-Tail (đuôi dài) với độ chênh lệch lên tới 2.162 : 1."
    )
    d.bullet("car (xe hơi)", f"{gt_cnt['car']:,} khung trên tập train — xuất hiện dày đặc ở mọi bức ảnh.".replace(",", "."))
    d.bullet("4 lớp yếu ít mẫu nhất", f"bicycle ({gt_cnt['bicycle']} khung), rider ({gt_cnt['rider']} khung), motorcycle ({gt_cnt['motorcycle']} khung — chỉ bằng 0.45% xe hơi), và cực đoan nhất là train / tàu hỏa (chỉ có đúng {gt_cnt['train']} khung train, {anat['train']['tp'] + anat['train']['missed_bg'] + sum(anat['train']['misclassified_as'].values())} khung ở Val_300 và 1 khung ở Test_300!).")
    d.bullet("Hệ quả kỹ thuật", "Mỗi bức ảnh đường phố tạo ra hàng nghìn tín hiệu học từ xe hơi và nền đường, đè bẹp hoàn toàn tín hiệu ít ỏi của 4 lớp hiếm. Nếu chỉ đổi công thức học mạnh tay để bênh lớp hiếm thì lại rất dễ làm 'sập' lớp tàu hỏa (như ở V5 Standalone từng rớt từ 0.796 xuống 0.265). Do đó, mục tiêu từ V4 đến V8 là: kéo 4 lớp yếu lên cao nhất có thể mà không cần đi xin thêm data ngoài và không làm hỏng 6 lớp mạnh.")

    d.image(CHARTS / "chart_1_longtail_gt.png", "Hình 1: Phân bố 28.614 khung vật thể trên 3.155 ảnh train (thang log) — độ lệch 2.162 : 1 giữa car (19.461) và train (9).")

    d.page_break()

    # =========================================================================
    # CHƯƠNG 3: BỨC TRANH V0 -> V3 VÀ TIẾN TRÌNH TỔNG THỂ
    # =========================================================================
    d.h1("Chương 3 · Tổng quan hành trình tiến hóa (V0 → V8)")
    d.para("Trước khi đi sâu vào từng phiên bản V4 → V8, hãy xem toàn bộ đường đi của nhóm qua 8 cột mốc lớn. Nhóm chia thành 2 giai đoạn rõ rệt:")
    d.bullet("Giai đoạn 1 (V0 → V3 · Tăng lượng dữ liệu sạch)", f"Từ mô hình gốc chưa học chuyên sâu V0 (Test mAP50-95 = {v0_t['mAP50_95_all10_effective']:.4f}), nhóm gán nhãn đợt đầu 495 ảnh tạo V2 ({v2_t['mAP50_95']:.4f}), rồi mở rộng lên 3.155 ảnh chuẩn tạo V3 ({v3_t['mAP50_95']:.4f}).")
    d.bullet("Giai đoạn 2 (V4 → V8 · Tối ưu thuật toán khi không có data ngoài)", f"Từ điểm trần V3 (0.6226), nhóm áp dụng 5 tầng kỹ thuật mới từ các bài báo khoa học CVPR/ICCV để nâng tiếp lên kỷ lục đơn mô hình V8_best ({v8_t['mAP50_95']:.4f}) và đỉnh ngoài tập V6_EFL ({v6_e['mAP50_95']:.4f}).")

    d.image(CHARTS / "chart_2_progression_v0_v8.png", "Hình 2: Biểu đồ tiến triển mAP50-95 trên cả 3 tập đánh giá độc lập (Test_300, Val_300, ext1000) từ V0 đến V8_best.")

    # =========================================================================
    # CHƯƠNG 4: GIẢI THÍCH CHI TIẾT TỪNG MÔ HÌNH V4 -> V8
    # =========================================================================
    d.h1("Chương 4 · Giải thích chi tiết từng kỹ thuật V4 → V8 (Bằng ngôn ngữ đời thường)")

    # --- 4.1 V4 ---
    d.h2(f"4.1 · V4 — Tự tạo nhãn sạch & Học 2 vòng + Trộn não (Test mAP50-95 = {v4_t['mAP50_95']:.4f})")
    d.para([("Vấn đề gặp phải: ", True, False, RED_DARK), ("Nhóm còn 845 ảnh từ Phase 3, nhưng nhãn có sẵn trên đó bị gán ẩu và lẫn nhiều sai sót (nhãn bẩn). Nếu đưa thẳng vào dạy AI, mô hình sẽ học theo cái sai.", False, False, TEXT)])
    d.para([("Cách giải của nhóm (3 bước):", True, False, NAVY)])
    d.numbered(1, "Lọc ảnh sạch & tự chấm nhãn lại (Clean Self-Training)", "Xóa toàn bộ nhãn bẩn cũ của 845 ảnh. Chạy kiểm tra mã băm SHA-256 để đảm bảo 0 ảnh nào trùng với Val_300/Test_300. Sau đó lấy mô hình V3 tự vẽ khung lên 845 ảnh này, nhưng chỉ giữ lại các khung cực kỳ chắc chắn (độ tự tin >= 70% và cạnh >= 20 pixel) → thu được 6.403 khung nhãn giả sạch (Pseudo-label).")
    d.numbered(2, "Chiến lược học 2 vòng (Two-Stage MuSGD)", "Vòng 1 (freeze=10): Khóa 10 tầng đầu của mạng (giữ phần mắt cơ bản), cho học chung cả 3.155 ảnh thật + 845 ảnh nhãn giả cùng lúc với thuật toán tối ưu MuSGD để AI học được thêm nhiều góc chụp. Vòng 2 (freeze=0): Mở khóa toàn bộ mạng, cất hết nhãn giả đi, chỉ cho ôn lại trên đúng 3.155 ảnh thật chuẩn 100% để 'tẩy sạch' mọi sai sót nhỏ còn sót lại.")
    d.numbered(3, "Trộn 2 bộ não thành 1 (Within-Run Model Soup — v4_soup50)", "Vòng 1 nhìn rộng nhưng đôi lúc vẽ khung hơi thô; Vòng 2 vẽ rất sắc nhưng dễ quên nét tổng quát. Nhóm lấy trung bình cộng trọng số 50% của Vòng 1 + 50% của Vòng 2. Kết quả là 1 file mô hình duy nhất (không hề chậm đi khi chạy) nhưng gom đủ ưu điểm của cả hai.")
    d.callout(
        "Kết quả đạt được của V4",
        [f"Test_300 mAP50-95 tăng vọt từ 0.6226 (V3) lên {v4_t['mAP50_95']:.4f} | Precision = {v4_t['precision']:.4f} | Recall = {v4_t['recall']:.4f} | ext1000 = {ev_v4['V4_standalone']['ext1000']['mAP50_95']:.4f}."],
        accent=BLUE,
        bg=BG_BLUE,
    )

    # --- 4.2 Plan B ---
    d.h2(f"4.2 · Plan B — Ghép 2 kiểu 'mắt' khác nhau: RT-DETR-L + WBF (Test = {wbf_t['mAP50_95']:.4f})")
    d.para([("Ý tưởng cốt lõi: ", True, False, NAVY), ("YOLO thuộc họ mạng CNN — giống một người thợ soi kính lúp nhìn chi tiết từng vùng nhỏ trên ảnh, nên bắt vật nhỏ rất giỏi và cực nhanh. Ngược lại, RT-DETR-L thuộc họ Transformer — dùng cơ chế tự chú ý (Self-Attention) để nhìn bao quát toàn bộ bức ảnh cùng một lúc.", False, False, TEXT)])
    d.bullet("Điểm bù trừ thú vị", "Khi đứng một mình, RT-DETR-L chỉ đạt Test_300 = 0.5702 (thua YOLO), nhưng riêng lớp xe máy (motorcycle) thì nó lại bắt tốt vượt trội (0.5141 so với 0.4069 của YOLO V5).")
    d.bullet("Cách ghép khung thông minh WBF (Weighted Boxes Fusion)", "Thông thường khi 2 AI cùng khoanh vào 1 chiếc xe, cách cổ điển (NMS) sẽ giữ khung điểm cao và vứt bỏ khung còn lại. Thuật toán WBF thông minh hơn: nó lấy trung bình tọa độ của cả 2 khung theo tỷ lệ 80% ý kiến YOLO + 20% ý kiến RT-DETR, giúp chiếc khung cuối cùng ôm sát xe chuẩn hơn.")
    d.callout(
        "Giá trị kép của Plan B",
        [f"Khi ghép WBF(V5_best + RT-DETR-L), Test_300 đạt {wbf_t['mAP50_95']:.4f}, mAP50 lên đỉnh {wbf_t['mAP50']:.4f}, Recall đạt {wbf_t['recall']:.4f} (xe máy tăng vọt 0.4069 → 0.4634). Quan trọng hơn, RT-DETR-L đóng vai trò 'người thầy thứ 2' để tạo ra V5."],
        accent=TEAL,
        bg=BG_TEAL,
    )

    # --- 4.3 V5_best ---
    d.h2(f"4.3 · V5_best — Hai thầy đồng thuận + Thước đo lõi + Thầy kèm trò (Val đỉnh {ev_v5['V5_best']['val_300']['mAP50_95']:.4f})")
    d.para("Ở V5, nhóm ghép 4 cải tiến kỹ thuật cùng lúc để nâng chất lượng nhãn tự học và độ sắc nét của khung vẽ:")
    d.numbered(1, "Dual-Teacher Consensus (Hai thầy giáo cùng chấm bài — 6.973 + 93)", f"Thay vì chỉ để 1 mình YOLO V4 tự chấm 845 ảnh Phase 3, nhóm cho cả thầy YOLO V4 và thầy RT-DETR-L cùng chấm rồi lọc bằng WBF. Kết quả thu được {ds_v5['consensus_total_boxes']:,} khung sạch trên {ds_v5['pseudo_nonempty_imgs']}/845 ảnh: gồm {ds_v5['dual_consensus_boxes']:,} khung đồng thuận (cả 2 thầy cùng nhìn thấy một vật giống nhau, khớp vị trí và điểm gộp >= 0.50), cộng thêm đúng {ds_v5['solo_highconf_boxes']} khung 'solo' (chỉ mình YOLO nhìn thấy, nhưng bắt buộc YOLO phải cực kỳ tự tin >= 80% và kích thước >= 20 px thì mới nhận).".replace(",", "."))
    d.numbered(2, "Focaler-Inner-CIoU (Thước đo khung mới)", "Thước đo mặc định CIoU chấm khung theo toàn bộ diện tích. Nhóm nâng cấp bằng Inner-IoU (co khung lại còn 75% ở phần lõi trung tâm để ép AI canh tâm vật thể thật chuẩn) kết hợp Focaler (tập trung sửa các ca khó vẽ lệch thay vì phí công cho ca dễ).")
    d.numbered(3, "Native Feature KD (Chưng cất tri thức — 'Thầy kèm trò')", "Khi đổi thước đo khung mới, mô hình mới (trò) dễ quên cách nhìn ảnh chuẩn mà mô hình V4 (thầy) đã học. Feature KD bắt 'bản đồ nhận thức ở tầng giữa' của V5 phải bám sát thầy V4 (cường độ dis=4.0 ở vòng 1 và 2.0 ở vòng 2) để không bị học lệch.")
    d.numbered(4, "Cross-Run Soup (Trộn trọng số V4 + V5 cứu lớp tàu hỏa)", "Khi chạy V5 đứng riêng (V5 Standalone), do lớp train (tàu hỏa) chỉ có 9 mẫu nên đổi thước đo mới làm tàu hỏa bị sập từ 0.7960 xuống còn 0.2653! Nhóm lấy 70% bộ não V4 + 30% bộ não V5 gộp lại → lập tức giữ nguyên tàu hỏa 0.7960 và giữ được độ nét khung của V5.")
    d.callout(
        "Điểm nổi bật nhất của V5_best",
        [f"V5_best đạt kỷ lục Val_300 = {ev_v5['V5_best']['val_300']['mAP50_95']:.4f}, Test_300 = {v5_t['mAP50_95']:.4f}, đặc biệt có Recall cao nhất trong các mô hình đơn ({v5_t['recall']:.4f}) và tốc độ ~93 FPS."],
        accent=GREEN_DARK,
        bg=BG_GREEN,
    )

    d.page_break()

    # --- 4.4 Zero-Retrain ---
    d.h2(f"4.4 · Chẩn đoán 4 lớp yếu & Thử nghiệm Zero-Retrain (Macro-F1 đỉnh {v5_f1:.4f})")
    d.para("Trước khi tốn công huấn luyện thêm mô hình mới, nhóm soi kỹ bảng nhầm lẫn (Confusion Matrix) trên Val_300 để tìm đúng gốc rễ bệnh của 4 lớp yếu, sau đó thử 4 mẹo chỉnh đầu ra KHÔNG cần train lại:")
    d.bullet("Khám bệnh thấy gì?", f"Với lớp rider (người đi xe), có tới 3/5 trường hợp sai không phải vì AI không thấy, mà vì AI khoanh nhầm họ thành pedestrian (người đi bộ) do người và xe dính sát nhau. Còn tàu hỏa thì điểm tự tin bị tụt quá thấp (0.0013) nên không vượt nổi ngưỡng mặc định.")
    d.bullet("✗ NorCal & τ-Norm (Thất bại)", "Đây là 2 công thức toán học ép điểm số của lớp hiếm tăng lên sau khi dự đoán. Thực nghiệm cho thấy chúng đẩy luôn cả các khung đoán nhầm (báo giả FP) vượt qua ngưỡng 0.25, làm điểm F1 tụt xuống.")
    d.bullet("△ Ghép V0 COCO (Chỉ có ích một phần)", "Mượn mô hình gốc V0 để cứu lớp xe máy giúp ext1000 tăng nhẹ, nhưng làm giảm độ chính xác trên Test_300.")
    d.bullet("✓ Tối ưu ngưỡng riêng từng lớp (Per-Class Thresholds — Thành công lớn)", f"Thay vì ép cả 10 lớp đều phải tự tin >= 25% mới được hiển thị, nhóm dò ngưỡng tối ưu riêng trên Val_300 (lớp dễ đặt ngưỡng cao cho sạch báo giả, lớp hiếm hạ ngưỡng hợp lý). Kết quả kéo Macro-F1 trên Test_300 lên đỉnh lịch sử {v5_f1:.4f} mà không mất 1 giây train lại nào!")

    d.image(CHARTS / "chart_3_zero_retrain_f1.png", "Hình 3: (Trái) Giải phẫu lỗi 4 lớp yếu của V5_best trên Val_300; (Phải) Mức tăng Macro-F1 rõ rệt khi áp dụng ngưỡng riêng từng lớp.")

    # --- 4.5 V6 & ACSL ---
    d.h2(f"4.5 · V6 (EQLv2 / EFL) & V8_ACSL — Đổi 'luật phạt' cho 4 lớp hiếm (ext1000 đỉnh {v6_e['mAP50_95']:.4f})")
    d.para([("Nguyên nhân gốc ở lúc học: ", True, False, NAVY), ("Một bức ảnh có hàng nghìn vùng trống và xe hơi, nhưng chỉ có 0–1 cái xe máy. Khi AI lỡ đoán nhầm vùng trống thành xe máy, hàm phạt mặc định trừ điểm nó hàng nghìn lần liên tiếp → khiến AI 'nhát tay', thà bỏ sót chứ không dám đoán các lớp hiếm.", False, False, TEXT)])
    d.bullet("Chiến lược Decoupled Training (freeze=23)", "Khóa cứng toàn bộ phần mắt nhìn (23 tầng đầu gồm Backbone + Neck) để AI không bị mất trí nhớ về xe hơi và tàu hỏa, chỉ mở khóa duy nhất phần đầu đọc tên lớp (Detect Head) ra dạy lại bằng 3 luật phạt từ các hội nghị AI hàng đầu CVPR:")
    d.numbered(1, "EQLv2 (CVPR 2021)", "Tự động theo dõi lớp nào bị phạt oan nhiều quá thì giảm lực phạt xuống (có sàn an toàn 0.25).")
    d.numbered(2, "EFL — Equalized Focal Loss (CVPR 2022 · Thắng cuộc V6)", "Giảm phạt cực mạnh đối với các vùng nền dễ đoán sai (easy-negative), chỉ giữ phạt nghiêm với các vùng khó dễ nhầm lẫn (hard-negative).")
    d.numbered(3, "ACSL (CVPR 2021 · V8_ACSL)", "Bỏ qua gần như hoàn toàn (chỉ phạt 5%) các điểm nền mà AI đã chắc dưới 15%, chỉ tập trung uốn nắn các điểm mà AI đang phân vân >= 15%.")
    d.callout(
        "Thành công & Giới hạn của V6_EFL",
        [
            f"✓ Thành công: Khi kết hợp trộn trọng số WiSE-FT 50/50 với V5, cả EQLv2, EFL và ACSL đều giữ nguyên tàu hỏa 0.7960. Riêng V6_EFL lập kỷ lục ngoài tập ext1000 = {v6_e['mAP50_95']:.4f} (Precision = {v6_e['precision']:.4f}), và Test_300 Precision = {v6_t['precision']:.4f}.",
            "✗ Giới hạn: Vì khóa cứng phần 'mắt nhìn' (Backbone), phần đầu không tự tạo thêm đặc trưng mới để tách hẳn người đi bộ (pedestrian) với người đi xe (rider). Muốn vượt nữa phải tác động vào cả phần mắt nhìn và dữ liệu ngữ cảnh (V8).",
        ],
        accent=BLUE,
        bg=BG_BLUE,
    )

    # --- 4.6 V7 -> V8_best ---
    d.h2(f"4.6 · Từ bài học V7 ({v7_t['mAP50_95']:.4f}) đến Đột phá V8_best ({v8_t['mAP50_95']:.4f})")
    d.para("Để dạy 'mắt nhìn' của AI phân biệt rành mạch đâu là người đi xe (rider) với người đi bộ (pedestrian) mà vẫn không dùng ảnh ngoài, nhóm dùng mô hình tách nền SAM2.1 thực hiện kỹ thuật Copy-Paste (cắt dán thông minh theo cụm):")
    d.bullet("Cắt-dán đúng ngữ cảnh", "Không cắt rời từng cái xe hay từng con người (sẽ làm hỏng ngữ cảnh), mà cắt nguyên cụm (rider + xe đạp/xe máy) sạch viền nền, tự cân chỉnh độ sáng tiệp với ảnh mới và neo đặt đúng vào dải mặt đường của ảnh đích (tuyệt đối không có cảnh xe bay lơ lửng trên trời).")

    d.image(PILOT / "v7_copypaste_samples.jpg", "Hình 4: Ảnh kiểm tra chất lượng cắt-dán theo cụm bằng SAM2.1 — các cụm (rider + xe) được cân sáng và đặt đúng mặt đường thực tế.")

    d.bullet("Tại sao V7 bị tụt điểm (Test = 0.6227)?", "Ở V7, nhóm dán quá liều lượng (594 ảnh, mỗi mẫu xe gốc bị dán lặp tới 7–9 lần), lại tắt kỹ thuật xáo trộn ghép 4 ảnh (Mosaic=0) và khóa 11 tầng đầu (freeze=11). Kết quả là AI học thuộc lòng vết cắt ghép → ra ảnh thật bị ngợp và đoán sai (Precision giảm, báo giả tăng).")
    d.bullet("3 chỉnh sửa tạo nên công thức vàng V8_best", f"(1) Giảm liều lượng xuống Light Copy-Paste chỉ 150 ảnh (tối đa 1 cụm/ảnh, mỗi mẫu gốc dùng <= 3 lần); (2) Mở khóa toàn bộ mạng freeze=0 và bật lại Mosaic=0.5 để xóa hoàn toàn vết ghép, giúp mắt nhìn học lại ranh giới rider ↔ pedestrian; (3) Dùng Feature KD từ V5 và trộn não WiSE-FT 70% V5 + 30% V8 → lập đỉnh đơn mô hình mọi thời đại Test_300 = {v8_t['mAP50_95']:.4f}, Precision = {v8_t['precision']:.4f}, ext1000 = {v8_e['mAP50_95']:.4f}, kéo tăng đồng loạt rider, motorcycle và bicycle!")

    d.image(CHARTS / "chart_4_weak4_test300.png", "Hình 5: V8_best (vàng) nâng đồng loạt điểm số của 4 lớp yếu trên tập khóa kín Test_300.")

    d.page_break()

    # =========================================================================
    # CHƯƠNG 5: BẢNG KẾT QUẢ & SO SÁNH VỚI TÁC GIẢ BÀI BÁO
    # =========================================================================
    d.h1("Chương 5 · Bảng tổng hợp kết quả & Đối chiếu với cùng hệ YOLO")

    d.h2("5.1 · Bảng xếp hạng 8 cột mốc chính của nhóm M32 (Test_300 · Val_300 · ext1000)")
    d.table(
        ["Mô hình / Phiên bản", "mAP50-95 (T)", "Precision (T)", "Recall (T)", "mAP50 (T)", "Val mAP", "ext1k mAP", "F1 (Test)"],
        [
            ["V0 · Gốc COCO (8→10 lớp)", f"{v0_t['mAP50_95_all10_effective']:.4f}", f"{v0_t['precision']:.4f}*", f"{v0_t['recall']:.4f}*", f"{v0_t['mAP50_all10_effective']:.4f}", f"{ev_v2['V0_y26l_960']['val_300']['mAP50_95_all10_effective']:.4f}", f"{ev_v2['V0_y26l_960']['ext1000']['mAP50_95_all10_effective']:.4f}", "0.661*"],
            ["V2 · Fine-tune đầu (495 GT)", f"{v2_t['mAP50_95']:.4f}", f"{v2_t['precision']:.4f}", f"{v2_t['recall']:.4f}", f"{v2_t['mAP50']:.4f}", f"{ev_v2['V2_y26l_960']['val_300']['mAP50_95']:.4f}", f"{ev_v2['V2_y26l_960']['ext1000']['mAP50_95']:.4f}", "0.7416"],
            ["V3 · Soup70 (3.155 GT)", f"{v3_t['mAP50_95']:.4f}", f"{v3_t['precision']:.4f}", f"{v3_t['recall']:.4f}", f"{v3_t['mAP50']:.4f}", f"{ev_v3['V3_y26l_960']['val_300']['mAP50_95']:.4f}", f"{ev_v3['V3_y26l_960']['ext1000']['mAP50_95']:.4f}", "0.7429"],
            ["V4 · Self-Train sạch + MuSGD", f"{v4_t['mAP50_95']:.4f}", f"{v4_t['precision']:.4f}", f"{v4_t['recall']:.4f}", f"{v4_t['mAP50']:.4f}", f"{ev_v4['V4_standalone']['val_300']['mAP50_95']:.4f}", f"{ev_v4['V4_standalone']['ext1000']['mAP50_95']:.4f}", "0.7859"],
            ["V5_best · Dual-KD + Focaler-Inner", f"{v5_t['mAP50_95']:.4f}", f"{v5_t['precision']:.4f}", (f"{v5_t['recall']:.4f}", TEAL, True), f"{v5_t['mAP50']:.4f}", (f"{ev_v5['V5_best']['val_300']['mAP50_95']:.4f}", BLUE, True), f"{ev_v5['V5_best']['ext1000']['mAP50_95']:.4f}", (f"{v5_f1:.4f}†", BLUE, True)],
            ["WBF(V5_best + RT-DETR-L)", f"{wbf_t['mAP50_95']:.4f}", f"{wbf_t['precision']:.4f}", (f"{wbf_t['recall']:.4f}", GREEN_DARK, True), (f"{wbf_t['mAP50']:.4f}", BLUE, True), f"{ev_v5['WBF_V5_RTDETR']['val_300']['mAP50_95']:.4f}", f"{ev_v5['WBF_V5_RTDETR']['ext1000']['mAP50_95']:.4f}", "0.8012"],
            ["V6_EFL · Decoupled + WiSE-FT50", f"{v6_t['mAP50_95']:.4f}", f"{v6_t['precision']:.4f}", f"{v6_t['recall']:.4f}", f"{v6_t['mAP50']:.4f}", f"{ev_v6['V6_EFL_win']['val_300']['mAP50_95']:.4f}", (f"{v6_e['mAP50_95']:.4f}", BLUE, True), "0.8060†"],
            ["V8_best · LightCP + Freeze=0 + Soup30", (f"{v8_t['mAP50_95']:.4f}", GOLD_DARK, True), (f"{v8_t['precision']:.4f}", GOLD_DARK, True), f"{v8_t['recall']:.4f}", f"{v8_t['mAP50']:.4f}", f"{ev_v8b['V8_LightCP_win']['val_300']['mAP50_95']:.4f}", (f"{v8_e['mAP50_95']:.4f}", GOLD_DARK, True), "0.7711"],
        ],
        [2788, 980, 1020, 960, 960, 960, 1020, 950],
        highlight_rows={7},
        font_pt=8.9,
    )
    d.para([("*Ghi chú: ", True, True, MUTED, 9.5), (f"Thử nghiệm trung gian V7 HeavyCP đạt Test {v7_t['mAP50_95']:.4f} (P {v7_t['precision']:.3f}/R {v7_t['recall']:.3f}); V8_ACSL đạt {v8a_t['mAP50_95']:.4f} (P {v8a_t['precision']:.3f}/R {v8a_t['recall']:.3f}). Ký hiệu † là F1 đo sau khi chỉnh ngưỡng riêng từng lớp.", False, True, MUTED, 9.5)], space_after=140)

    d.h2("5.2 · Đối chiếu với mô hình cùng hệ YOLO công bố trên thế giới (BDD100K 10 lớp)")
    d.para("Để chứng minh mô hình của nhóm đạt chuẩn so với các nghiên cứu cùng họ YOLO (YOLOv8, YOLO11, YOLO26), bảng dưới đối chiếu trực tiếp với benchmark DetectionBench trên cùng 10 lớp BDD100K (train trên 59.400 ảnh — nhiều hơn gấp 19 lần dữ liệu của nhóm M32):")
    d.table(
        ["Mô hình (Cùng hệ YOLO · 10 lớp)", "Ảnh Train", "Tập đo", "mAP50-95", "Precision", "Recall", "mAP50"],
        [
            ["YOLOv8s (DetectionBench · HF)", "59.400", "BDD Test", "33.25%", "75.38%", "51.63%", "57.93%"],
            ["YOLO26s (DetectionBench · HF)", "59.400", "BDD Test", "33.86%", "75.49%", "53.07%", "58.76%"],
            ["YOLO11m (DetectionBench · HF)", "59.400", "BDD Test", "35.57%", "66.78%", "55.61%", "61.10%"],
            ["YOLO26m (DetectionBench · HF)", "59.400", "BDD Test", "35.88%", "77.04%", "56.05%", "61.55%"],
            ["DGSS-YOLOv8s (MDPI 2024 · Tham khảo)", "70.000", "BDD Val", "23.30%", "—", "—", "50.20%"],
            ["M32 V6_EFL (YOLO26l · Ngoài tập)", "3.155 GT", "ext1000", (f"{v6_e['mAP50_95']*100:.2f}%", BLUE, True), (f"{v6_e['precision']*100:.2f}%", BLUE, True), (f"{v6_e['recall']*100:.2f}%", BLUE, True), f"{v6_e['mAP50']*100:.2f}%"],
            ["M32 V8_best (YOLO26l · Ngoài tập)", "3.155 GT", "ext1000", (f"{v8_e['mAP50_95']*100:.2f}%", GREEN_DARK, True), f"{v8_e['precision']*100:.2f}%", (f"{v8_e['recall']*100:.2f}%", GREEN_DARK, True), f"{v8_e['mAP50']*100:.2f}%"],
            ["M32 V8_best (YOLO26l · Chuẩn nhóm)", "3.155 GT", "Test_300", (f"{v8_t['mAP50_95']*100:.2f}%", GOLD_DARK, True), (f"{v8_t['precision']*100:.2f}%", GOLD_DARK, True), (f"{v8_t['recall']*100:.2f}%", GOLD_DARK, True), (f"{v8_t['mAP50']*100:.2f}%", GOLD_DARK, True)],
        ],
        [3058, 1020, 1020, 1140, 1140, 1130, 1130],
        highlight_rows={5, 6, 7},
        font_pt=9.1,
    )

    d.callout(
        "Chốt 2 mô hình tốt nhất của nhóm là mô hình nào?",
        [
            [("1. Số 1 Toàn diện — V8_best (M32_V8_best_yolo26.pt): ", True, False, GOLD_DARK), (f"Đạt mAP50-95 cao nhất ({v8_t['mAP50_95']:.4f}), Precision cao nhất ({v8_t['precision']:.4f}), ít báo giả nhất và kéo tăng đều 4 lớp yếu, chạy nhanh ~90 FPS.", False, False, TEXT)],
            [("2. Số 2 Nhạy nhất — V5_best (M32_V5_best_yolo26.pt): ", True, False, TEAL), (f"Đạt đỉnh Val_300 ({ev_v5['V5_best']['val_300']['mAP50_95']:.4f}), Recall rất cao ({v5_t['recall']:.4f}), Macro-F1 đỉnh ({v5_f1:.4f} khi tinh chỉnh ngưỡng), phù hợp nếu bài toán ưu tiên không bỏ sót vật thể. (Phụ trợ: V6_EFL nhỉnh nhẹ trên tập ngoài ext1000 = {v6_e['mAP50_95']:.4f}).", False, False, TEXT)],
        ],
        accent=NAVY,
        bg=BG_BLUE,
    )

    d.page_break()

    # =========================================================================
    # CHƯƠNG 6: TỪ ĐIỂN THUẬT NGỮ A-Z
    # =========================================================================
    d.h1("Chương 6 · Từ điển 20 thuật ngữ trên Slide (Dịch dễ hiểu)")
    d.table(
        ["Thuật ngữ trên Slide", "Dịch nghĩa dễ hiểu (1 câu)", "Vai trò cụ thể trong bài M32"],
        [
            ["Long-Tail (2.162 : 1)", "Dữ liệu lệch đuôi dài: lớp nhiều gấp hơn 2.000 lần lớp hiếm.", "car có 19.461 box nhưng train chỉ có 9 box, motorcycle chỉ có 87 box."],
            ["0 SHA-256 leak (0 rò rỉ)", "Kiểm tra dấu vân tay file ảnh để ảnh thi không trùng ảnh học.", "Đảm bảo 845 ảnh tự học & 3.155 ảnh train hoàn toàn tách biệt với Val/Test."],
            ["Self-Training / Pseudo-label", "Dùng AI cũ tự vẽ nhãn sạch cho ảnh mới rồi học lại.", "Tạo 6.403 box (V4) và 7.066 box (V5) trên 845 ảnh Phase 3."],
            ["Dual-Teacher Consensus", "Hai thầy giáo khác trường phái cùng chấm bài để chọn đáp án chung.", "YOLO V4 + RT-DETR đồng thuận 6.973 box chung (+ 93 box solo >= 80%)."],
            ["Backbone / Neck / Head", "3 phần của mạng AI: Mắt nhìn → Bộ gộp chi tiết → Đầu đọc tên & vẽ khung.", "freeze=23 nghĩa là khóa Mắt & Bộ gộp, chỉ dạy lại Đầu đọc tên."],
            ["Two-Stage (S1 / S2)", "Học 2 vòng: vòng 1 học rộng (có nhãn giả), vòng 2 chỉ ôn nhãn thật.", "Giúp mở rộng kiến thức ở S1 và tẩy sạch nhiễu giả ở S2."],
            ["MuSGD", "Thuật toán điều chỉnh bước học kết hợp giúp hội tụ mượt hơn.", "Dùng ở V4 và V5 thay cho SGD mặc định."],
            ["Model Soup / WiSE-FT", "Trộn trung bình trọng số của 2 mô hình thành 1 mô hình duy nhất.", "Giữ điểm mạnh cả hai mà tốc độ chạy vẫn nhanh như 1 mô hình (~90 FPS)."],
            ["RT-DETR-L (Transformer)", "Kiến trúc AI dùng cơ chế Self-Attention nhìn toàn cảnh bức ảnh.", "Đứng riêng 0.5702 nhưng bắt xe máy cực giỏi (0.5141), hỗ trợ YOLO."],
            ["WBF (Weighted Boxes Fusion)", "Trộn tọa độ các khung dự đoán bằng trung bình có trọng số.", "Ghép 80% YOLO + 20% RT-DETR giúp Test_300 V5 lên 0.6428 / mAP50 0.8831."],
            ["Focaler-Inner-CIoU", "Thước đo độ khớp khung nâng cấp, tập trung phần lõi & ca khó.", "Co khung về 75% lõi giúp định vị biển báo, xe nhỏ sắc nét hơn."],
            ["Feature KD", "'Thầy kèm trò': ép tầng nhìn ảnh của mô hình mới bám theo mô hình thầy.", "Ngăn mô hình mới quên kiến thức cũ khi đổi hàm loss hay thêm Copy-Paste."],
            ["Confusion Matrix", "Bảng thống kê xem mô hình hay đoán nhầm lớp nào sang lớp nào.", "Phát hiện rider có 3/5 lỗi là bị đoán nhầm thành pedestrian."],
            ["Zero-Retrain", "Các kỹ thuật cải thiện kết quả mà không cần train lại mô hình.", "Thử NorCal, τ-Norm, V0 COCO và tối ưu ngưỡng từng lớp."],
            ["Per-Class Threshold", "Đặt ngưỡng tự tin riêng cho từng loại xe thay vì dùng chung 0.25.", "Đẩy Macro-F1 của V5_best lên đỉnh 0.8216 không tốn thời gian train."],
            ["EQLv2 / EFL / ACSL", "3 hàm loss từ CVPR giảm phạt oan cho 4 lớp hiếm khi train.", "Giúp V6 giữ vững tàu hỏa 0.7960 và đạt đỉnh ext1000 = 0.3365."],
            ["SAM2.1 Copy-Paste", "Dùng AI tách nền SAM2.1 cắt cụm (người + xe) dán sang ảnh khác.", "Tạo thêm ngữ cảnh thật cho lớp hiếm mà không cần thêm ảnh ngoài."],
            ["Mosaic (0.5)", "Kỹ thuật ghép ngẫu nhiên 4 ảnh thành 1 khi học để AI không học vẹt.", "Ở V8, bật Mosaic giúp xóa hẳn vết viền cắt-dán từng làm V7 thất bại."],
        ],
        [2400, 3400, 3838],
        ["left", "left", "left"],
        font_pt=9.2,
    )

    # =========================================================================
    # CHƯƠNG 7: BẢN ĐỒ 14 SLIDE & 8 CÂU HỎI PHẢN BIỆN
    # =========================================================================
    d.h1("Chương 7 · Bản đồ 14 Slide báo cáo & 8 Câu hỏi phản biện hay gặp")

    d.h2("7.1 · Tóm tắt nhanh nhiệm vụ từng Slide trong bộ PowerPoint (14 trang)")
    d.table(
        ["Slide", "Tên phần", "Thông điệp cốt lõi cần nói trong 20–30 giây"],
        [
            ["Slide 1", "Trang bìa", "Giới thiệu đề tài Fine-tune YOLO26 V0→V8 và 3 con số chốt của V8_best (0.6482 / P 0.8478 / R 0.7071)."],
            ["Slide 2", "01 / Tổng quan", "Tóm tắt quy mô 3.755 ảnh sạch 0 rò rỉ và 3 trụ cột V4→V5, V6, V8."],
            ["Slide 3", "02 / Dữ liệu & Long-Tail", "Nêu rõ bối cảnh bài toán gốc trước V4: lệch 2.162:1 và 4 lớp hiếm kéo tụt mAP."],
            ["Slide 4", "03 / Tiến hóa V0→V8", "Chỉ ra 2 bước nhảy lớn (+26.53% từ dữ liệu; +1.04% từ Light Copy-Paste V8)."],
            ["Slide 5", "04 / V4 & Plan B", "Giải thích Self-Training sạch 845 ảnh (V4) và ghép CNN + Transformer (WBF)."],
            ["Slide 6", "04 / V5_best", "4 mảnh ghép: 2 thầy (6.973 + 93 box), Inner-CIoU, KD, Cross-Soup cứu tàu hỏa."],
            ["Slide 7", "05 / Zero-Retrain", "Khám bệnh Confusion Matrix (rider ↔ ped) và mẹo ngưỡng riêng từng lớp đạt F1 0.8216."],
            ["Slide 8", "06 / Loss Long-Tail", "Dùng EQLv2/EFL/ACSL giữ tàu hỏa 0.7960 và V6_EFL lập đỉnh ext1000 = 0.3365."],
            ["Slide 9", "07 / Đột phá V8_best", "Sửa sai V7 (594 ảnh → 150 ảnh, mở freeze=0 + Mosaic) để lập đỉnh Test 0.6482."],
            ["Slide 10", "08 / Bảng xếp hạng", "Đối chiếu đủ mAP50-95, Precision, Recall qua 8 cột mốc: chốt V8 & V5 mạnh nhất."],
            ["Slide 11", "09 / Lớp yếu & SysCV", "V8 kéo tăng đều 4 lớp yếu; V6 & V8 vượt 4 baseline 70k ảnh của tác giả BDD100K."],
            ["Slide 12", "10 / Đối chiếu cùng YOLO", "So cùng hệ YOLO 10 lớp (DetectionBench 59.4k): M32 ít hơn 19× ảnh nhưng vượt YOLOv8s."],
            ["Slide 13", "11 / Minh chứng ảnh thật", "Cho xem 2 ảnh Test_300 thật: phân tách chuẩn van→car, truck vs bus, đèn & biển báo."],
            ["Slide 14", "12 / Kết luận & Phase 4", "Chốt V8_best triển khai (~90 FPS) + kế hoạch nạp gói 400 ảnh lớp yếu ở Phase 4."],
        ],
        [980, 2350, 6308],
        ["center", "left", "left"],
        font_pt=9.2,
    )

    d.h2("7.2 · 8 Câu hỏi phản biện hay gặp nhất (Kèm câu trả lời mẫu)")
    qas = [
        ("1. Sao Test_300 được ~64.8% mà ext1000 chỉ ~33.6%, có phải bị học thuộc (overfit) không?",
         "Không phải overfit. Tập ext1000 dùng nhãn gốc BDD100K gán cả những biển báo, đèn tín hiệu siêu nhỏ (< 16 px) rất xa, nên ngay cả YOLO26m và mô hình của tác giả BDD100K học trên 60.000–70.000 ảnh cũng chỉ đạt 32%–36% trên bộ này. M32 đạt 33.65% với chỉ 3.155 ảnh chứng minh mô hình tổng quát hóa rất tốt."),
        ("2. Sao V8_best mAP50-95 cao nhất (0.6482) nhưng Recall (0.7071) lại thấp hơn V5_best (0.8440)?",
         "Vì ở ngưỡng cắt mặc định, V8_best thiên về độ chính xác cực cao (Precision = 84.78%, hầu như không báo giả), còn V5_best thiên về độ nhạy cao (ít bỏ sót). Khi triển khai thực tế, chỉ cần tinh chỉnh ngưỡng tự tin riêng từng lớp là V8 có thể nâng Recall lên ngay mà không cần train lại."),
        ("3. Tại sao không dùng luôn bộ ghép WBF(V5 + RT-DETR) mà lại chốt V8_best?",
         "Vì WBF phải chạy song song 2 mô hình cùng lúc nên tốn gấp đôi tài nguyên và chậm hơn. Trong khi đó V8_best chỉ là 1 mô hình duy nhất (~90 FPS, ~11 ms/ảnh) nhưng đạt mAP50-95 = 0.6482, cao hơn cả bộ ghép 2 mô hình WBF (0.6428)."),
        ("4. Tại sao V7 cắt-dán 594 ảnh (nhiều hơn V8) mà điểm lại thấp hơn V8 (0.6227 vs 0.6482)?",
         "Vì V7 bị 'quá liều' — mỗi mẫu gốc bị dán lặp lại 7–9 lần và tắt Mosaic, làm mô hình học thuộc vết cắt ghép và hay báo giả (bicycle FP tăng từ 4 lên 9). V8 giảm xuống 150 ảnh và bật lại Mosaic nên vừa đủ đa dạng mà không bị học vẹt vết cắt."),
        ("5. Số 6.973 box chung + 93 solo trên Slide 6 có ý nghĩa gì?",
         "Đó là 7.066 nhãn giả sạch tạo cho 845 ảnh Phase 3: 6.973 khung là do cả 2 thầy YOLO V4 và RT-DETR cùng đồng thuận nhìn thấy (rất đáng tin); còn 93 khung solo chỉ giữ khi một mình YOLO cực kỳ chắc chắn >= 80%."),
        ("6. Làm sao chắc chắn tập ôn tập không bị lẫn ảnh của tập thi Test_300?",
         "Nhóm dùng thuật toán mã băm SHA-256 (tạo mã duy nhất cho từng file ảnh) để quét đối chiếu toàn bộ Train, 845 ảnh Phase 3, Val_300 và Test_300, kiểm chứng 0 ảnh trùng lặp (0% leak)."),
        ("7. Model Soup / WiSE-FT trộn 2 mô hình có làm nặng file hay chậm tốc độ chạy không?",
         "Hoàn toàn không! Hai mô hình cùng cấu trúc kiến trúc nên khi lấy trung bình cộng các con số trọng số, ta vẫn thu được đúng 1 file .pt dung lượng y hệt và tốc độ chạy ~90 FPS không đổi."),
        ("8. Nếu muốn kéo điểm tiếp ở Phase 4 thì nhóm làm gì tiếp theo?",
         "Nút thắt cuối cùng của 3.155 ảnh hiện tại là thiếu sự đa dạng góc nhìn thật ở 87 xe máy, 118 rider và 9 tàu hỏa. Ở Phase 4, nhóm sẽ nạp gói bổ sung ~400 ảnh thật cho các lớp yếu rồi chạy lại đúng công thức tối ưu V8 (Light Copy-Paste + freeze=0 + Mosaic + KD + WiSE-FT)."),
    ]
    for q, a in qas:
        d.callout(q, [a], accent=TEAL, bg=BG_TEAL)

    d.write(OUT_DOCX)

    # Automated verification: parse all XML & check all relationships and media
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main", "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    with zipfile.ZipFile(OUT_DOCX, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zf.read(name))
        doc_root = ET.fromstring(zf.read("word/document.xml"))
        rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
        rel_ids = {el.attrib["Id"]: el.attrib["Target"] for el in rels_root}
        blips = doc_root.findall(".//a:blip", ns)
        for bl in blips:
            rid = bl.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"]
            assert rid in rel_ids, f"Missing rel {rid}"
            assert f"word/{rel_ids[rid]}" in zf.namelist(), f"Missing media {rel_ids[rid]}"

        paras = doc_root.findall(".//w:p", ns)
        tbls = doc_root.findall(".//w:tbl", ns)
        words = sum(len((t.text or "").split()) for t in doc_root.findall(".//w:t", ns))
        print(
            f"Verified DOCX XML/rels OK | Paras={len(paras)} | Tables={len(tbls)} | Images={len(blips)} | "
            f"Words={words} | Size={OUT_DOCX.stat().st_size:,} bytes -> {OUT_DOCX}"
        )


if __name__ == "__main__":
    build_document()
