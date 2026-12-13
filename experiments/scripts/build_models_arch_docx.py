"""Generate detailed Word report on M32's 6 trained models, 2 INT8 OpenVINO models & architectural differences.

Output: D:/build phase1/M32_Chi_Tiet_6_Mo_Hinh_Va_Kien_Truc_Khac_Biet.docx
"""
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
PKG = ROOT / "M32_BanGiao_Phong"
JDIR = PKG / "benchmarks" / "reports_json"
ARCH_DIR = PKG / "architecture"
OUT_DOCX = ROOT / "M32_Chi_Tiet_6_Mo_Hinh_Va_Kien_Truc_Khac_Biet.docx"

sys.path.insert(0, str(PILOT))
import build_guide_docx_v8 as g


def load_reports() -> dict:
    names = {
        "rtd": "plan_b_rtdetr_wbf_report.json",
        "v5": "v5_idea1_report.json",
        "v6": "v6_decoupled_ltod_report.json",
        "v8b": "v8b_training_report.json",
        "lite": "v8_lite_speed_accuracy_report.json",
        "ov": "v8_int8_compression_report.json",
    }
    return {k: json.loads((JDIR / fn).read_text(encoding="utf-8")) for k, fn in names.items()}


def fmt_wk(eval_dict: dict) -> str:
    pc = eval_dict.get("per_class", {})
    vals = [pc.get(c, {}).get("mAP50_95", 0.0) for c in ("rider", "motorcycle", "bicycle", "train")]
    return " / ".join(f"{v:.3f}" for v in vals)


def patch_footer(docx_path: Path, footer_title: str):
    """Replace footer1.xml label without modifying build_guide_docx_v8.py."""
    with zipfile.ZipFile(docx_path, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}
    old_txt = "Nhóm M32  ·  Tài liệu giải thích Fine-tune YOLO (V0 → V8)".encode("utf-8")
    items["word/footer1.xml"] = items["word/footer1.xml"].replace(old_txt, escape(footer_title).encode("utf-8"))
    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            zout.writestr(name, data)


def build_document():
    reps = load_reports()
    v5_ev = reps["v5"]["evaluation"]
    v6_ev = reps["v6"]["evaluation"]
    v8b_ev = reps["v8b"]["evaluation"]
    lite_ev = reps["lite"]["evaluation"]
    hw_l = reps["lite"]["hardware_benchmark"]
    ov_m = reps["ov"]["models"]
    rtd_ev = reps["rtd"]["evaluation"]

    v8_b = lite_ev["V8_best_26l@960"]
    v5_b = v5_ev["V5_best"]
    v5_sa = v5_ev["V5_standalone"]
    v5_tta = v5_ev["V5_best_TTA"]
    wbf_v5 = v5_ev["WBF_V5_RTDETR"]
    v6_b = v6_ev["V6_EFL_win"]
    wbf_v6 = v6_ev["WBF_V6_RTDETR"]
    wbf_v8 = v8b_ev["WBF_V8_RTDETR"]
    v8s = lite_ev["V8_lite_26s@960"]
    v8n = lite_ev["V8_nano_26n@960"]
    rtd = rtd_ev["RTDETR_l"]
    ov_best = ov_m["V8_best_26l"]
    ov_lite = ov_m["V8_lite_26s"]

    d = g.DocxBuilder()

    # --- TITLE BANNER ---
    d.title_banner(
        "DỰ ÁN M32  ·  NHẬN DIỆN ĐỐI TƯỢNG GIAO THÔNG (BDD100K 10 LỚP)",
        "Chi tiết 6 Mô hình Đã Train, 2 Bản Nén INT8 & Kiến trúc Hệ thống",
        "Tổng hợp kỹ thuật đầy đủ: thông số đối chứng @960px, ma trận chọn trọng số và 5 điểm khác biệt kiến trúc so với YOLO26 gốc.",
        "Nhóm M32: Long  ·  Phong  ·  Thành  ·  Thúy  ·  An     |     Bản bàn giao: 13/12/2026",
    )

    d.callout(
        "Tóm tắt 30 giây cho toàn nhóm",
        [
            [
                ("• 6 model PyTorch (.pt) đã train: ", True, False, g.NAVY),
                ("Top 4 chủ lực (V8_best, V5_best, V6_EFL, V8_lite) kèm 1 bản siêu nhẹ tham chiếu (V8_nano) và 1 nhánh Transformer bổ trợ (RT-DETR-L).", False, False, g.TEXT),
            ],
            [
                ("• 2 bản nén OpenVINO INT8 (~2× nhỏ hơn, ~1.4–2.0× nhanh hơn trên CPU): ", True, False, g.GREEN_DARK),
                (f"V8_best INT8 ({ov_best['size_mb']['ov_int8_total']:.2f} MB · {ov_best['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS CPU) và V8_lite INT8 ({ov_lite['size_mb']['ov_int8_total']:.2f} MB · {ov_lite['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS CPU), giữ trọn 10/10 lớp.", False, False, g.TEXT),
            ],
            [
                ("• Điểm cốt lõi phản biện: ", True, False, g.GOLD_DARK),
                ("V5 và V8 KHÔNG phải chỉ chỉnh siêu tham số — nhóm giữ nguyên xương sống YOLO26 để đối chứng công bằng nhưng cải tiến cả Dữ liệu (WBF, SAM2.1), Loss (Focaler-Inner-CIoU, EFL), Feature/Cross-Scale KD, Model Soup và Mixed-Precision INT8.", False, False, g.TEXT),
            ],
        ],
        accent=g.BLUE,
        bg=g.BG_BLUE,
    )

    # --- SECTION 1: MASTER COMPARISON TABLE ---
    d.h1("1 · Bảng Đối chiếu Tổng hợp 6 Mô hình Đã Train & 2 Bản Nén INT8")
    d.para(
        "Toàn bộ số liệu dưới đây được trích nguyên trạng từ bộ log đối chứng trong benchmarks/reports_json/ (đo đồng bộ ở imgsz=960, batch=1, khóa kín Val_300 & Test_300 trong suốt quá trình huấn luyện). "
        "Các cột lớp yếu thể hiện mAP50-95 trên Test_300 theo thứ tự: rider / motorcycle / bicycle / train."
    )

    # Widths must sum to 9638 twips
    w_tbl1 = [1800, 1220, 820, 820, 1020, 1738, 740, 740, 740]
    headers1 = ["Mô hình", "Kiến trúc", "Size", "Test mAP", "P / R (T)", "rid/mot/bic/trn", "Val", "ext1k", "CPU FPS"]
    rows1 = [
        [
            "1. V8_best (.pt)",
            "YOLO26l (24.75M)",
            "50.63 MB",
            (f"{v8_b['test_300']['mAP50_95']:.4f}", g.GOLD_DARK, True),
            f"{v8_b['test_300']['precision']:.3f}/{v8_b['test_300']['recall']:.3f}",
            fmt_wk(v8_b["test_300"]),
            f"{v8_b['val_300']['mAP50_95']:.4f}",
            f"{v8_b['ext1000']['mAP50_95']:.4f}",
            "3.24",
        ],
        [
            "2. V5_best (.pt)",
            "YOLO26l (24.75M)",
            "50.63 MB",
            f"{v5_b['test_300']['mAP50_95']:.4f}",
            f"{v5_b['test_300']['precision']:.3f}/{v5_b['test_300']['recall']:.3f}",
            fmt_wk(v5_b["test_300"]),
            (f"{v5_b['val_300']['mAP50_95']:.4f}", g.BLUE, True),
            f"{v5_b['ext1000']['mAP50_95']:.4f}",
            "~3.24",
        ],
        [
            "3. V6_EFL (.pt)",
            "YOLO26l (24.75M)",
            "50.64 MB",
            f"{v6_b['test_300']['mAP50_95']:.4f}",
            f"{v6_b['test_300']['precision']:.3f}/{v6_b['test_300']['recall']:.3f}",
            fmt_wk(v6_b["test_300"]),
            f"{v6_b['val_300']['mAP50_95']:.4f}",
            (f"{v6_b['ext1000']['mAP50_95']:.4f}", g.TEAL, True),
            "~3.24",
        ],
        [
            "4. V8_lite (.pt)",
            "YOLO26s (9.47M)",
            "19.44 MB",
            f"{v8s['test_300']['mAP50_95']:.4f}",
            f"{v8s['test_300']['precision']:.3f}/{v8s['test_300']['recall']:.3f}",
            fmt_wk(v8s["test_300"]),
            f"{v8s['val_300']['mAP50_95']:.4f}",
            f"{v8s['ext1000']['mAP50_95']:.4f}",
            "11.43",
        ],
        [
            "5. V8_nano (.pt, ref)",
            "YOLO26n (2.39M)",
            "5.26 MB",
            f"{v8n['test_300']['mAP50_95']:.4f}",
            f"{v8n['test_300']['precision']:.3f}/{v8n['test_300']['recall']:.3f}",
            fmt_wk(v8n["test_300"]),
            f"{v8n['val_300']['mAP50_95']:.4f}",
            f"{v8n['ext1000']['mAP50_95']:.4f}",
            ("25.73", g.BLUE, True),
        ],
        [
            "6. RT-DETR-L (.pt, WBF)",
            "Transformer",
            "63.28 MB",
            f"{rtd['test_300']['mAP50_95']:.4f}",
            f"{rtd['test_300']['precision']:.3f}/{rtd['test_300']['recall']:.3f}",
            fmt_wk(rtd["test_300"]),
            f"{rtd['val_300']['mAP50_95']:.4f}",
            f"{rtd['ext1000']['mAP50_95']:.4f}",
            "<2.0*",
        ],
        [
            "Nén: V8_best OV INT8",
            "YOLO26l INT8",
            (f"{ov_best['size_mb']['ov_int8_total']:.2f} MB", g.GREEN_DARK, True),
            f"{ov_best['eval']['ov_int8_test_300']['mAP50_95']:.4f}",
            f"{ov_best['eval']['ov_int8_test_300']['precision']:.3f}/{ov_best['eval']['ov_int8_test_300']['recall']:.3f}",
            fmt_wk(ov_best["eval"]["ov_int8_test_300"]),
            f"{ov_best['eval']['ov_int8_val_300']['mAP50_95']:.4f}",
            f"{ov_best['eval']['ov_int8_ext1000']['mAP50_95']:.4f}",
            (f"{ov_best['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f}", g.GREEN_DARK, True),
        ],
        [
            "Nén: V8_lite OV INT8",
            "YOLO26s INT8",
            (f"{ov_lite['size_mb']['ov_int8_total']:.2f} MB", g.GREEN_DARK, True),
            f"{ov_lite['eval']['ov_int8_test_300']['mAP50_95']:.4f}",
            f"{ov_lite['eval']['ov_int8_test_300']['precision']:.3f}/{ov_lite['eval']['ov_int8_test_300']['recall']:.3f}",
            fmt_wk(ov_lite["eval"]["ov_int8_test_300"]),
            f"{ov_lite['eval']['ov_int8_val_300']['mAP50_95']:.4f}",
            f"{ov_lite['eval']['ov_int8_ext1000']['mAP50_95']:.4f}",
            (f"{ov_lite['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f}", g.GREEN_DARK, True),
        ],
    ]
    d.table(headers1, rows1, w_tbl1, highlight_rows={0, 7}, font_pt=8.8)
    d.para(
        [("*Ghi chú: ", True, True, g.MUTED, 9.5), ("GPU RTX 4070 FP16 (.val / b8): YOLO26l = 87–89 / 174 FPS; YOLO26s = 128–222 / 404 FPS; YOLO26n = 197–258 / 466 FPS. RT-DETR-L không benchmark CPU độc lập vì chỉ dùng làm thầy WBF & ghép ensemble (~28 FPS GPU khi ghép WBF).", False, True, g.MUTED, 9.5)],
        space_after=140,
    )

    # --- SECTION 2: DETAILED BREAKDOWN OF 6 TRAINED MODELS ---
    d.h1("2 · Phân tích Chi tiết 6 Mô hình Đã Huấn luyện (.pt)")

    models_detail = [
        (
            "2.1 · M32_V8_best_yolo26.pt — Số #1 Đỉnh chính xác (Chốt bàn giao)",
            g.GOLD_DARK,
            [
                ("Kiến trúc & Quy mô", f"YOLO26l (24.75M tham số, 86.5 GFLOPs, 50.63 MB, đầu Detect NMS-free @960px)."),
                ("Công thức huấn luyện", "Kế thừa toàn bộ tập sạch V5 + bổ sung 150 ảnh Light SAM2.1 Copy-Paste (cắt-dán chuẩn cụm rider + xe máy/xe đạp theo mặt đường, tối đa 3×/mẫu -> 3.506 ảnh train). Mở toàn mạng (freeze=0, mosaic=0.5) kết hợp Feature KD bám V5 và trộn trọng số WiSE-FT Soup 70/30."),
                ("Hiệu năng đo kiểm", f"Test mAP50-95 = {v8_b['test_300']['mAP50_95']:.4f} (mAP50 = {v8_b['test_300']['mAP50']:.4f}), Precision = {v8_b['test_300']['precision']:.4f} (ít báo giả nhất), Recall = {v8_b['test_300']['recall']:.4f}. Giữ nguyên train = {v8_b['test_300']['per_class']['train']['mAP50_95']:.4f}, kéo đều rider = 0.4796, motorcycle = 0.4570, bicycle = 0.4723."),
                ("Điểm vượt trội & vai trò", f"1 mạng đơn lẻ (87–89 FPS GPU) nhưng thắng cả bộ ghép 2 mạng WBF(V5 + RT-DETR) = {wbf_v5['test_300']['mAP50_95']:.4f} và WBF(V8 + RT-DETR) = {wbf_v8['test_300']['mAP50_95']:.4f}. Là trọng số mặc định #1 cho triển khai có GPU."),
                ("Giới hạn", "File 50.63 MB và chạy PyTorch CPU thuần chỉ đạt 3.24 FPS (được khắc phục bằng bản nén OpenVINO INT8 xuống 25.26 MB & 6.07 FPS)."),
            ],
        ),
        (
            "2.2 · M32_V5_best_yolo26.pt — Số #2 Độ nhạy Recall & Đỉnh Val_300 (Chốt bàn giao)",
            g.BLUE,
            [
                ("Kiến trúc & Quy mô", "YOLO26l (24.75M tham số, 50.63 MB)."),
                ("Công thức huấn luyện", "Dual-Teacher WBF từ YOLO V4 + RT-DETR-L tạo 7.066 box sạch (6.973 đồng thuận + 93 solo >= 0.80) trên 845 ảnh Phase 3. Thay loss gốc bằng Focaler-Inner-CIoU (co lõi 0.75) + Feature KD bám V4 (dis 4.0 -> 2.0) + Cross-Run Soup 70/30 (70% V4 + 30% V5)."),
                ("Hiệu năng đo kiểm", f"Test mAP50-95 = {v5_b['test_300']['mAP50_95']:.4f}, Recall = {v5_b['test_300']['recall']:.4f} (cao nhất trong các bản .pt đơn lẻ), đỉnh Val_300 = {v5_b['val_300']['mAP50_95']:.4f}, ext1000 = {v5_b['ext1000']['mAP50_95']:.4f}. Soup 70/30 cứu lớp train từ {v5_sa['test_300']['per_class']['train']['mAP50_95']:.4f} (V5_standalone) lên {v5_b['test_300']['per_class']['train']['mAP50_95']:.4f}. Bật TTA đạt Val = {v5_tta['val_300']['mAP50_95']:.4f}, ext1000 = {v5_tta['ext1000']['mAP50_95']:.4f}."),
                ("Vai trò & giới hạn", "Phù hợp kịch bản ưu tiên an toàn, hạn chế bỏ sót người đi bộ/xe máy; Precision (0.7487) thấp hơn V8_best nên hơi dư box ở ngưỡng mặc định."),
            ],
        ),
        (
            "2.3 · M32_V6_decoupled_best_yolo26.pt — Số #3 Tổng quát hóa ngoài tập ext1000 (Chốt bàn giao)",
            g.TEAL,
            [
                ("Kiến trúc & Quy mô", "YOLO26l (24.75M tham số, 50.64 MB)."),
                ("Công thức huấn luyện", "Decoupled Training: đóng băng toàn bộ Backbone + Neck (freeze=23, giữ BatchNorm ở trạng thái .eval()), chỉ mở Detect head với Equalized Focal Loss (CVPR 2022) để giảm phạt easy-negative từ car/nền lên lớp hiếm, rồi trộn WiSE-FT Soup 50/50 với V5_best."),
                ("Hiệu năng đo kiểm", f"Lập kỷ lục tổng quát ngoài tập ext1000 = {v6_b['ext1000']['mAP50_95']:.4f} (P = {v6_b['ext1000']['precision']:.4f}, R = {v6_b['ext1000']['recall']:.4f}), Test = {v6_b['test_300']['mAP50_95']:.4f}, P = {v6_b['test_300']['precision']:.4f}, Val = {v6_b['val_300']['mAP50_95']:.4f}, giữ nguyên train = {v6_b['test_300']['per_class']['train']['mAP50_95']:.4f}. Khi ghép WBF với RT-DETR đẩy bicycle lên {wbf_v6['test_300']['per_class']['bicycle']['mAP50_95']:.4f} và Recall lên {wbf_v6['test_300']['recall']:.4f}."),
                ("Vai trò & giới hạn", "Lựa chọn tối ưu khi ảnh thực tế có nhiều biến thiên ánh sáng/góc quay lạ; do khóa backbone nên tách ranh giới rider/pedestrian kém hơn V8_best."),
            ],
        ),
        (
            "2.4 · M32_V8_lite_yolo26s.pt — Số #4 Nhẹ & Cân bằng nhất GPU/CPU (Chốt bàn giao)",
            g.GREEN_DARK,
            [
                ("Kiến trúc & Quy mô", f"YOLO26s (9.47M tham số — giảm 62% và nhỏ hơn 2.61×, 20.8 GFLOPs — nhẹ hơn 4.16× so với YOLO26l; file chỉ 19.44 MB)."),
                ("Công thức huấn luyện", "Chưng cất Cross-Scale Feature KD từ thầy V8_best (26l) sang học sinh YOLO26s bằng 3 bộ chiếu 1×1 Conv ở tầng P3/P4/P5 trên đúng 3.506 ảnh V8 (22+6 epoch) + Focaler-Inner-CIoU + WiSE-FT Soup50."),
                ("Hiệu năng đo kiểm", f"Test = {v8s['test_300']['mAP50_95']:.4f} (P = {v8s['test_300']['precision']:.4f}, R = {v8s['test_300']['recall']:.4f}), giữ đủ 10/10 lớp với train = {v8s['test_300']['per_class']['train']['mAP50_95']:.4f}, kéo motorcycle đạt {v8s['test_300']['per_class']['motorcycle']['mAP50_95']:.4f} (vượt cả V8_best 0.4570). ext1000 = {v8s['ext1000']['mAP50_95']:.4f} (giữ 91.8% tổng quát của V8_best)."),
                ("Tốc độ thực tế", f"GPU RTX 4070 đạt 128–222 FPS (.val), {hw_l['V8_lite_26s']['profiles']['960']['b8_fps']:.1f} FPS (batch=8), {hw_l['V8_lite_26s']['profiles']['960']['b1_fps']:.1f} FPS (batch=1). CPU i5-14400F đạt 11.43 FPS @960 và 21.40 FPS @640."),
            ],
        ),
        (
            "2.5 · M32_V8_nano_yolo26n.pt — Mốc tham chiếu siêu nhẹ tốc độ cực hạn",
            g.MUTED,
            [
                ("Kiến trúc & Quy mô", "YOLO26n (2.39M tham số — nhỏ hơn 10.3×, 5.4 GFLOPs, chỉ 5.26 MB)."),
                ("Công thức huấn luyện", "Chưng cất Cross-Scale KD từ V8_best trên cùng tập dữ liệu V8 giống V8_lite."),
                ("Hiệu năng & Lý do chỉ tham chiếu", f"Tốc độ cực nhanh: GPU b8 đạt {hw_l['V8_nano_26n']['profiles']['960']['b8_fps']:.1f} FPS, CPU @960 đạt 25.73 FPS (~8× V8_best). Tuy nhiên sức chứa mạng quá nhỏ khiến Test tụt còn {v8n['test_300']['mAP50_95']:.4f} (R = {v8n['test_300']['recall']:.4f}, motorcycle = {v8n['test_300']['per_class']['motorcycle']['mAP50_95']:.4f}, train = {v8n['test_300']['per_class']['train']['mAP50_95']:.4f}) -> chỉ giữ ở yolo_pilot/ làm đường biên dưới về tốc độ, không đưa vào gói chính."),
            ],
        ),
        (
            "2.6 · M32_RTDETR_l_best.pt — Mô hình Vision Transformer bổ trợ (WBF & Lọc nhãn)",
            g.MUTED,
            [
                ("Kiến trúc & Quy mô", "RT-DETR-L (Real-Time Detection Transformer, 63.28 MB) — họ Transformer dùng cơ chế Global Self-Attention khác hoàn toàn CNN YOLO."),
                ("Hiệu năng đo kiểm", f"Đơn lẻ đạt Test = {rtd['test_300']['mAP50_95']:.4f} (P = {rtd['test_300']['precision']:.4f}, R = {rtd['test_300']['recall']:.4f}), Val = {rtd['val_300']['mAP50_95']:.4f}, ext1000 = {rtd['ext1000']['mAP50_95']:.4f}. Điểm sáng lớn nhất là motorcycle = {rtd['test_300']['per_class']['motorcycle']['mAP50_95']:.4f} (cao nhất mọi đơn mô hình) và train = {rtd['test_300']['per_class']['train']['mAP50_95']:.4f}."),
                ("Vai trò trong dự án", "Đóng 2 vai trò sống còn: (1) Thầy đối chiếu giúp YOLO V4 lọc 7.066 nhãn sạch tạo V5_best; (2) Ghép WBF kéo V5/V6/V8 lên ở các vòng trước. Sau khi V8_best đơn lẻ (0.6482) vượt cả WBF, RT-DETR-L được giữ làm mô hình đối chứng kiến trúc thay vì deploy trực tiếp (do chạy 2 mạng tốn ~2× tài nguyên)."),
            ],
        ),
    ]

    for title, clr, bullets in models_detail:
        d.h2(title)
        for lead, desc in bullets:
            d.bullet(lead, desc, lead_color=clr)

    d.page_break()

    # --- SECTION 3: 2 COMPRESSED MODELS & 6 HANDOVER WEIGHTS ---
    d.h1("3 · Hai Bản Nén OpenVINO INT8 & Bộ 6 Trọng số Bàn giao (weights/)")
    d.para(
        "Để triển khai nhẹ trên máy chỉ có CPU (hoặc Web MVP của Thành) mà không đánh đổi lớp hiếm train, nhóm đã nén 2 mô hình chủ lực (V8_best và V8_lite) sang định dạng "
        "OpenVINO IR Mixed-Precision INT8 bằng NNCF (hiệu chuẩn với 100 ảnh cân bằng lớp lấy hoàn toàn từ train, giữ nguyên 28 ops ở Detect head model.23 tại FP32):"
    )

    d.bullet(
        "M32_V8_best_yolo26_int8_openvino_model/ (25.26 MB · giảm 50.1% so với .pt)",
        f"Test mAP50-95 = {ov_best['eval']['ov_int8_test_300']['mAP50_95']:.4f} (chỉ giảm {ov_best['eval']['delta_test_map_vs_ov_fp16']:+.4f} so với OpenVINO FP16), Recall = {ov_best['eval']['ov_int8_test_300']['recall']:.4f}, giữ trọn train = {ov_best['eval']['ov_int8_test_300']['weak4_mAP50_95']['train']:.4f} (10/10 lớp). Tốc độ CPU i5-14400F tăng từ {ov_best['cpu_benchmark']['pt_fp32_e2e']['e2e_fps']:.2f} -> {ov_best['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS (nhanh gấp 2.02×).",
        lead_color=g.GOLD_DARK,
    )
    d.bullet(
        "M32_V8_lite_yolo26s_int8_openvino_model/ (10.11 MB · giảm 48.0% so với V8_lite.pt, nhỏ hơn 5.0× V8_best.pt)",
        f"Test mAP50-95 = {ov_lite['eval']['ov_int8_test_300']['mAP50_95']:.4f} (tăng nhẹ {ov_lite['eval']['delta_test_map_vs_ov_fp16']:+.4f} so với OV FP16), giữ đủ 10/10 lớp (train = {ov_lite['eval']['ov_int8_test_300']['weak4_mAP50_95']['train']:.4f}, rider tăng lên {ov_lite['eval']['ov_int8_test_300']['weak4_mAP50_95']['rider']:.4f}), Val = {ov_lite['eval']['ov_int8_val_300']['mAP50_95']:.4f}, ext1000 = {ov_lite['eval']['ov_int8_ext1000']['mAP50_95']:.4f}. Tốc độ CPU i5-14400F đạt {ov_lite['cpu_benchmark']['ov_int8_e2e']['e2e_fps']:.2f} FPS (~66.25 ms/ảnh).",
        lead_color=g.GREEN_DARK,
    )

    d.h2("3.1 · Ma trận chọn nhanh 6 bộ trọng số trong thư mục bàn giao weights/")
    w_tbl2 = [3100, 1200, 2238, 3100]
    headers2 = ["Tên file / Thư mục trong weights/", "Dung lượng", "Chỉ số nổi bật", "Kịch bản khuyên dùng"]
    rows2 = [
        ["M32_V8_best_yolo26.pt", "50.63 MB", "Test 0.6482 · P 0.8478", "Có GPU, cần chính xác nhất"],
        ["M32_V5_best_yolo26.pt", "50.63 MB", "R 0.8440 · Val 0.5878", "Có GPU, ưu tiên ít bỏ sót vật thể"],
        ["M32_V6_decoupled_best_yolo26.pt", "50.64 MB", "ext1k 0.3365 · train 0.796", "Có GPU, chạy ảnh/video ngoài tập"],
        ["M32_V8_lite_yolo26s.pt", "19.44 MB", "9.47M · GPU b8 404 FPS", "GPU nhẹ / nhiều luồng camera"],
        ["M32_V8_best_yolo26_int8_openvino_model/", "25.26 MB", "CPU 6.07 FPS · train 0.796", "Chỉ có CPU, ưu tiên độ chính xác"],
        ["M32_V8_lite_yolo26s_int8_openvino_model/", "10.11 MB", "CPU 15.09 FPS · 10/10 lớp", "MVP Web / CPU nhẹ & phản hồi nhanh"],
    ]
    d.table(headers2, rows2, w_tbl2, aligns=["left", "center", "center", "left"], highlight_rows={0, 5}, font_pt=9.3)

    # --- SECTION 4: ARCHITECTURAL DIFFERENCES VS STOCK YOLO26 ---
    d.h1("4 · Kiến trúc M32 Khác gì YOLO26 gốc? Thay đổi gì & Kết hợp gì?")
    d.para(
        "Điểm quan trọng khi trả lời phản biện: Nhóm KHÔNG sửa cấu trúc Conv lõi bên trong Backbone và Neck của YOLO26l/YOLO26s "
        "(chỉ thay lớp đầu ra 80 lớp COCO -> 10 lớp BDD100K chuẩn 0..9) để bảo toàn trọng số pretrained, giữ nguyên đầu NMS-free tốc độ cao và đảm bảo đối chứng công bằng. "
        "Thay vào đó, hệ thống M32 tạo ra đột phá nhờ 5 tầng kiến trúc bao bọc và cải tiến xung quanh YOLO26 gốc:"
    )

    d.numbered(
        1,
        "Kết hợp Đa mô hình ở Tầng Dữ liệu (RT-DETR-L + SAM2.1)",
        "YOLO gốc chỉ dùng augmentation ngẫu nhiên (Mosaic, lật ảnh). M32 kết hợp Transformer (RT-DETR-L) đối chiếu với YOLO qua Dual-Teacher WBF lọc 7.066 box sạch (V5), và kết hợp mô hình phân đoạn SAM2.1 để cắt-dán đúng ngữ nghĩa cụm (rider + xe) đặt đúng mặt đường (+150 ảnh ở V8).",
    )
    d.numbered(
        2,
        "Thay đổi Cơ chế Học thành 2 nhánh Teacher–Student (Feature & Cross-Scale KD)",
        "Bọc thêm DistillationModel trong lúc train: ép feature map P3/P4/P5 của Student bám theo Teacher (dùng thêm 3 lớp chiếu 1×1 Conv Projectors khi chưng cất từ YOLO26l xuống YOLO26s). Sau khi train xong thì gỡ bỏ nhánh Teacher và Projectors nên không tốn thêm dù chỉ 1 tham số hay 1 ms khi chạy thật.",
    )
    d.numbered(
        3,
        "Thay đổi Lõi Hàm Loss & Đóng băng Tách lớp (Decoupled Head)",
        "Thay CIoU/BCE mặc định bằng Focaler-Inner-CIoU (co lõi box 0.75 giúp bắt nét vật nhỏ như rider/xe đạp) ở V5/V8/V8_lite; hoặc khóa cứng Backbone+Neck (freeze=23, BN .eval()) chỉ mở đầu Detect dùng Equalized Focal Loss (CVPR 2022) ở V6 để chống lớp đông (19.461 box car) đè bẹp lớp hiếm.",
    )
    d.numbered(
        4,
        "Kết hợp Trọng số Không gian Tham số (WiSE-FT / Cross-Run Model Soup)",
        "Thay vì chỉ lấy 1 checkpoint best.pt đơn lẻ, nhóm nội suy tuyến tính 2 bộ trọng số cùng kiến trúc (tỷ lệ 70/30 ở V5 & V8, 50/50 ở V6 & V8_lite). Kỹ thuật này giúp vừa giữ nguyên lớp hiếm train = 0.7960 vừa đạt điểm Test cao hơn cả ensemble 2 mô hình, mà chi phí chạy vẫn đúng bằng 1 mạng.",
    )
    d.numbered(
        5,
        "Tái cấu trúc Đồ thị Suy luận thành Lai Độ Chính Xác (OpenVINO Mixed-Precision INT8)",
        "Thay vì chạy FP16/FP32 đồng nhất, nhóm tách đồ thị thực thi: Backbone + Neck lượng tử hóa xuống 8-bit INT8 bằng NNCF + Fast Bias Correction, còn Detect Head (model.23 — 28 phép toán DFL/Sigmoid/Reshape/Concat) giữ nguyên FP32 trong IgnoredScope. Kết quả: giảm 48–50% dung lượng và tăng tốc 1.4–2.0× trên CPU Intel mà không mất lớp train.",
    )

    d.h2("4.1 · So sánh trực diện: YOLO26 gốc vs Hệ thống M32")
    w_tbl3 = [2200, 3400, 4038]
    headers3 = ["Thành phần", "YOLO26 gốc (Mặc định)", "Hệ thống M32 (Cải tiến & Kết hợp)"]
    rows3 = [
        ["Backbone & Neck", "YOLO26l / YOLO26s chuẩn", "Giữ nguyên chuẩn (chỉ đổi đầu ra 80 -> 10 lớp 0..9)"],
        ["Dữ liệu & Nhãn", "Augmentation cơ bản (Mosaic/MixUp)", "Kết hợp RT-DETR-L (WBF 7.066 box) + SAM2.1 (Copy-Paste 150 ảnh)"],
        ["Kiến trúc học", "1 nhánh đơn lẻ từ nhãn GT", "2 nhánh Teacher–Student (Feature KD + 1×1 Conv Projectors 26l->26s)"],
        ["Hàm Loss", "CIoU + BCE mặc định", "Focaler-Inner-CIoU (co lõi 0.75) & Equalized Focal Loss"],
        ["Chiến lược chọn weight", "1 file best.pt duy nhất", "WiSE-FT / Cross-Run Model Soup (70/30 & 50/50)"],
        ["Triển khai CPU", "PyTorch FP32 đồng nhất (50.6 MB, 3.0 FPS)", "OpenVINO Mixed-Precision (Backbone INT8 + Head FP32: 10.1–25.3 MB, 6.1–15.1 FPS)"],
    ]
    d.table(headers3, rows3, w_tbl3, aligns=["left", "left", "left"], font_pt=9.4)

    d.callout(
        "Câu trả lời mẫu khi hội đồng hỏi: 'Ở V5 và V8 có phải chỉ đổi siêu tham số không?'",
        [
            [
                ("Không. ", True, False, g.RED_DARK),
                ("Nhóm cố ý giữ nguyên backbone YOLO26l để đối chứng công bằng giữa các vòng thực nghiệm, nhưng cải tiến đồng thời cả 4 tầng kỹ thuật cốt lõi: Dữ liệu (WBF + SAM2.1 Copy-Paste), Hàm Loss (Focaler-Inner-CIoU / EFL), Chưng cất đặc trưng đa tầng (Feature KD + Cross-Scale Projectors) và Model Soup. Các siêu tham số như freeze=0 hay mosaic=0.5 chỉ đóng vai trò kích hoạt phối hợp với những thay đổi đó.", False, False, g.TEXT),
            ],
        ],
        accent=g.GOLD_DARK,
        bg=g.BG_GOLD,
    )

    d.h2("4.2 · Sơ đồ Kiến trúc Hệ thống End-to-End & Chưng cất / Nén INT8")
    d.image(
        ARCH_DIR / "01_System_Architecture_EndToEnd.png",
        "Hình 1: Kiến trúc hệ thống End-to-End của M32 từ Data HITL -> YOLO26l -> Cross-Scale KD & OpenVINO INT8 -> Inference & QA.",
        max_w_in=6.5,
    )
    d.image(
        ARCH_DIR / "02_Model_Training_Compression_Flow.png",
        "Hình 2: Kiến trúc chi tiết 2 tầng nén: (A) Chưng cất Cross-Scale KD (26l -> 26s) và (B) OpenVINO + NNCF Mixed-Precision INT8 bảo toàn Detect Head FP32.",
        max_w_in=6.5,
    )

    d.write(OUT_DOCX)
    patch_footer(OUT_DOCX, "Nhóm M32  ·  Chi tiết 6 Mô hình Đã Train, 2 Bản Nén INT8 & Kiến trúc Hệ thống")

    # OOXML integrity verification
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
            f"Verified DOCX OK | Paras={len(paras)} | Tables={len(tbls)} | Images={len(blips)} | "
            f"Words={words} | Size={OUT_DOCX.stat().st_size:,} bytes -> {OUT_DOCX}"
        )


if __name__ == "__main__":
    build_document()
