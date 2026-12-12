"""Safely update M32_YOLO_Human_in_the_Loop.pptx text runs in place (creating a backup first)."""
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
PPTX = ROOT / "M32_YOLO_Human_in_the_Loop.pptx"
BACKUP = ROOT / "M32_YOLO_Human_in_the_Loop_v0_backup.pptx"

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_TAG = f"{{{A_NS}}}p"
R_TAG = f"{{{A_NS}}}r"
T_TAG = f"{{{A_NS}}}t"

# Register standard OOXML namespaces so ET preserves prefixes cleanly
NS_MAP = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
    "a14": "http://schemas.microsoft.com/office/drawing/2010/main",
}
for pref, uri in NS_MAP.items():
    ET.register_namespace(pref, uri)


def set_paragraph_text(p_el, new_text):
    """Put new_text into the first <a:t> run of paragraph p_el and clear extra runs' text to preserve formatting."""
    t_nodes = list(p_el.iter(T_TAG))
    if not t_nodes:
        return False
    t_nodes[0].text = new_text
    for extra in t_nodes[1:]:
        extra.text = ""
    return True


def update_slide_xml(xml_bytes, replacements_by_index):
    root = ET.fromstring(xml_bytes)
    paragraphs = list(root.iter(P_TAG))
    for pi, new_text in replacements_by_index.items():
        assert pi < len(paragraphs), f"Paragraph index {pi} out of range ({len(paragraphs)})"
        assert set_paragraph_text(paragraphs[pi], new_text), f"No text run in p{pi}"
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def main():
    if not BACKUP.exists():
        shutil.copy2(PPTX, BACKUP)
        print("Created backup:", BACKUP.name)

    # Exact paragraph updates verified from slide XML inspection
    edits = {
        "ppt/slides/slide1.xml": {
            10: "Nhóm: Long • Phong • Thành • Thúy • An    •    Người hướng dẫn: [Bổ sung]",
        },
        "ppt/slides/slide2.xml": {4: "02 / 17"},
        "ppt/slides/slide3.xml": {4: "03 / 17"},
        "ppt/slides/slide4.xml": {
            4: "04 / 17",
            2: "Pool nguồn 5.000 ảnh BDD100K (chọn 3.000 ảnh triển khai); không dùng nhãn gốc thay nhãn team.",
        },
        "ppt/slides/slide5.xml": {
            4: "05 / 17",
            18: "Đã chốt 10 lớp + Occluded, outside_frame, light_state, sign_type, guide_detail + tag timeofday, weather.",
            19: "Schema CVAT (M32_CVAT_Labels_Phase1.json) & class ID 0–9 đã khóa trước khi gán nhãn.",
        },
        "ppt/slides/slide6.xml": {
            4: "06 / 17",
            8: "Box ôm sát >= 20 px mỗi cạnh (ảnh gốc); xử lý Occluded, outside_frame; xoá box trùng & nắp capo xe ego.",
        },
        "ppt/slides/slide7.xml": {
            4: "07 / 17",
            8: "An",
            9: "review_01 (30 ảnh)",
            11: "Long",
            12: "review_02 • CVAT & QC • Demo",
            14: "Thành",
            15: "review_03 • Đánh giá & lỗi",
            17: "Thúy",
            18: "review_04 • Pipeline dữ liệu",
            20: "Phong",
            21: "YOLO & train • Guideline",
            22: "SAM 3 pre-label 120 ảnh (4 × 30) → Review team → Audit 0 lỗi rule (1.297 box sạch)",
        },
        "ppt/slides/slide8.xml": {
            4: "08 / 17",
            2: "120 ảnh chuẩn (audit 0 lỗi rule, 1.297 box) là đầu vào huấn luyện mô hình V1 đầu tiên.",
            5: "120 ảnh",
            9: "SAM 3 + Team review",
            10: "4 × 30 ảnh (An/Long/Thành/Thúy)",
            15: "120 ảnh chuẩn",
            16: "96 train / 24 val cho V1",
            20: "Không dùng 120 ảnh Phase 1 này làm tập Test 300 ảnh độc lập.",
        },
        "ppt/slides/slide9.xml": {4: "09 / 17"},
        "ppt/slides/slide10.xml": {
            4: "10 / 17",
            11: "120 ảnh",
            12: "Pre-label 500 Train V2 + 600 Val/Test",
            15: "~620 ảnh",
            16: "Pre-label phần Train còn lại → Review/QC",
            21: "Đã chạy V1 (YOLO26l@960 Soup) đạt mAP50-95 = 0.482 trên 24 ảnh Val → đủ tốt để pre-label V2.",
        },
        "ppt/slides/slide11.xml": {4: "11 / 17"},
        "ppt/slides/slide12.xml": {4: "12 / 17"},
        "ppt/slides/slide13.xml": {
            4: "13 / 17",
            6: "Thử nghiệm YOLO26m & YOLO26l / COCO weights",
        },
        "ppt/slides/slide16.xml": {
            2: "Đã cập nhật kết quả thực nghiệm V0 & V1 (Phase 1); V2/V3 điền sau khi hoàn thành.",
            4: "16 / 17",
            7: "V1 · 120",
            # mAP50-95 (V0 8-common vs V1 10-class on 24 audited team val)
            11: "0.582*",
            12: "0.482",
            # Precision
            16: "0.611*",
            17: "0.579",
            # Recall
            21: "0.717*",
            22: "0.723",
            # mAP50
            26: "0.720*",
            27: "0.719",
            # F1-score (2*P*R/(P+R))
            31: "0.660*",
            32: "0.643",
            39: "*V0 (YOLO26l@960) đo 8 lớp trùng COCO; V1 (Soup) đo đủ 10 lớp trên 24 Val (TTA: 0.503). Chờ khóa Test 300 ảnh cho V2/V3.",
        },
        "ppt/slides/slide17.xml": {
            4: "17 / 17",
            24: "Tài liệu: github.com/bdd100k/bdd100k  •  docs.cvat.ai  •  docs.ultralytics.com/models/yolo26",
        },
    }

    tmp_pptx = PPTX.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(BACKUP, "r") as zin, zipfile.ZipFile(tmp_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in edits:
                data = update_slide_xml(data, edits[item.filename])
            zout.writestr(item, data)

    # Verify every slide XML in tmp_pptx parses cleanly before replacing PPTX
    with zipfile.ZipFile(tmp_pptx, "r") as zchk:
        for name in zchk.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zchk.read(name))
        print(f"Verified all XML/rels in {tmp_pptx.name} ({len(zchk.namelist())} entries)")

    tmp_pptx.replace(PPTX)
    print("Updated:", PPTX.name)


if __name__ == "__main__":
    main()
