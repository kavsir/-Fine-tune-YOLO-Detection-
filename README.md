# M32 — Traffic Object Detection (YOLO26 + OpenVINO INT8)

Gói bàn giao hoàn chỉnh mảng **Mô hình YOLO, Huấn luyện, Nén INT8, Source Code (`main`) & Sơ đồ Kiến trúc** (nhóm M32: Long, Phong, Thành, Thúy, An).

## 1. Mục tiêu & Tổng quan Kết quả
Bài toán nhận diện **10 lớp đối tượng giao thông** theo chuẩn ánh xạ BDD100K (`0..9`): `pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign`.

- **Đỉnh chính xác đơn mô hình (GPU)**: `M32_V8_best_yolo26.pt` đạt **`0.6482` Test `mAP50-95`** (`Precision = 0.8478`, `Recall = 0.7071`, giữ lớp hiếm `train = 0.7960`), vượt cả mô hình ghép 2 nhánh `WBF(V5 + RT-DETR-L)` (`0.6428`) mà chạy nhanh hơn ~3x.
- **Nhẹ & Tốc độ cao trên CPU/Edge**: `M32_V8_lite_yolo26s_int8_openvino_model` chỉ nặng **`10.11 MB`** (nhỏ hơn **5.0x** so với `V8_best.pt`), giữ đủ **10/10 lớp** (`Test mAP50-95 = 0.5385`, `train = 0.2985`) và đạt **`15.09 FPS`** end-to-end trên CPU **Intel Core i5-14400F (`@960px`, `batch=1`)**.
- **Bản nén giữ độ chính xác cao trên CPU**: `M32_V8_best_yolo26_int8_openvino_model` giảm **50.1%** dung lượng (`50.63 MB -> 25.26 MB`), tăng tốc **2.02x** CPU (`3.00 -> 6.07 FPS`) với `Test mAP50-95 = 0.6272` và `train = 0.7960`.

Chi tiết đầy đủ xem tại [benchmarks/MODEL_BENCHMARK_SUMMARY.md](benchmarks/MODEL_BENCHMARK_SUMMARY.md) và [weights/WEIGHTS_MANIFEST.md](weights/WEIGHTS_MANIFEST.md).

## 2. Cấu trúc Thư mục Bàn giao (`main`)

```text
M32_BanGiao_Phong/
├── README.md                              # Tổng quan dự án, Quickstart & bàn giao thành viên
├── RUNBOOK.md                             # Hướng dẫn cài đặt môi trường & vận hành chi tiết
├── requirements.txt                       # Phiên bản thư viện đã kiểm chứng (ultralytics, openvino, nncf...)
├── configs/
│   └── m32_classes.yaml                   # Schema 10 lớp chuẩn 0..9 khớp eval_bdd100k.py
├── src/
│   ├── __init__.py
│   ├── infer.py                           # CLI suy luận ảnh/thư mục/video (GPU .pt & CPU OpenVINO INT8)
│   └── eval.py                            # CLI chấm mAP50-95/P/R/10 lớp & đo FPS/ms/MB
├── architecture/
│   ├── generate_architecture_diagrams.py  # Script sinh 2 sơ đồ chuẩn HD PNG + SVG
│   ├── architecture_diagrams.md           # Mã nguồn Mermaid & thuyết minh kiến trúc cho README/slide
│   ├── 01_System_Architecture_EndToEnd.png / .svg
│   └── 02_Model_Training_Compression_Flow.png / .svg
├── benchmarks/
│   ├── MODEL_BENCHMARK_SUMMARY.md         # Bảng đối chiếu tổng hợp Top 4 + OpenVINO INT8
│   ├── model_benchmark_summary.csv        # Dữ liệu CSV sạch để nhúng báo cáo
│   └── reports_json/                      # Toàn bộ log JSON thực nghiệm V1 -> V9 & OpenVINO INT8
├── experiments/
│   └── scripts/                           # Toàn bộ script train/ablation V1 -> V8 & nén INT8 để tái lập
├── weights/                               # Trọng số Top 4 (.pt) + 2 bản nén OpenVINO INT8 (~207 MB, giữ trên Drive)
└── docs/reports/                          # Slide Top 4, Slide Tổng kết V8, Tài liệu V0-V8 & Guideline
```

## 3. Quickstart (3 lệnh chạy ngay)

### Bước 1 — Cài đặt môi trường
```bash
# Tạo virtualenv (Python 3.10 - 3.12)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

# Nếu chạy CPU với OpenVINO INT8 (không cần GPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# (Hoặc nếu có GPU NVIDIA CUDA 12.8 — xem thêm RUNBOOK.md)
```

### Bước 2 — Chạy suy luận nhanh (`src/infer.py`)
```bash
# Chạy siêu nhẹ trên CPU bằng OpenVINO INT8 (10.11 MB, 15.09 FPS @960):
python src/infer.py --weights weights/M32_V8_lite_yolo26s_int8_openvino_model --source <anh_hoac_thu_muc> --save-txt --save-json

# Chạy đỉnh cao chính xác trên GPU với V8_best (.pt):
python src/infer.py --weights weights/M32_V8_best_yolo26.pt --source <anh_hoac_thu_muc> --device 0 --save-txt --save-json
```

### Bước 3 — Chấm kiểm chứng & đo tốc độ (`src/eval.py`)
```bash
# Đo lại độ chính xác trên tập val/test chuẩn (cập nhật `path` trong configs/m32_classes.yaml):
python src/eval.py --weights weights/M32_V8_best_yolo26.pt --data configs/m32_classes.yaml --split test

# Đo nhanh FPS thực tế trên CPU không cần nhãn:
python src/eval.py --weights weights/M32_V8_lite_yolo26s_int8_openvino_model --bench-source <thu_muc_anh> --benchmark-only
```

### Tải Trọng số, Báo cáo & Tập `Test_300` (Google Drive)
Do giới hạn dung lượng tệp nhị phân của Git, toàn bộ file trọng số (`.pt`, OpenVINO `.bin`), báo cáo (`.pptx`, `.docx`) và tập `Test_300` được lưu đồng bộ trên Google Drive của nhóm:
- **Toàn bộ gói bàn giao (Drive)**: https://drive.google.com/drive/folders/1fHg4qAEQXLL2PuDhX9BuqGO0dk4hlhJW
- **Thư mục Trọng số (`weights/` — 6 bộ trọng số chủ lực)**: https://drive.google.com/drive/folders/1jeNfmne_AaTzcEqRzfYqkxShzzxYrmvD
- **Tập `Test_300` (`M32_Test_300.zip`, 300 ảnh + 300 nhãn chuẩn)**: https://drive.google.com/file/d/1G5tsFYIASpP1DZrB7LTyH3CnRKGkepoI/view
- **Tài liệu Báo cáo & Slide (`docs/reports/`)**: https://drive.google.com/drive/folders/1sEOtfcnLcLvpMeDP4fcIYv0HSfR5ayzE

## 4. Ghi chú Bàn giao cho Thành viên Nhóm M32
- **Thành (MVP & Kiểm thử đánh giá)**:
  - Trọng số khuyên dùng cho **MVP CPU/Web**: `weights/M32_V8_lite_yolo26s_int8_openvino_model` (`10.11 MB`, `15.09 FPS` @960px, đủ `10/10` lớp) hoặc `weights/M32_V8_best_yolo26_int8_openvino_model` (`25.26 MB`, `6.07 FPS`, ưu tiên chính xác cao). Nếu deploy có GPU dùng `weights/M32_V8_best_yolo26.pt`.
  - Lệnh `python src/infer.py --save-txt` xuất sẵn file `.txt` 6 cột (`class_id x_center y_center width height conf`) đúng thứ tự lớp `0..9` trong `M32_COCO_BDD100K_Mapping.md`, tương thích trực tiếp với `eval_bdd100k.py`.
- **An (Đối chiếu số liệu công bố)**: Toàn bộ bảng chuẩn hóa nằm tại [benchmarks/MODEL_BENCHMARK_SUMMARY.md](benchmarks/MODEL_BENCHMARK_SUMMARY.md), kèm file đối chiếu gốc trong `benchmarks/reports_json/` và checksum SHA-256 trong `weights/WEIGHTS_MANIFEST.md`.
- **Long (Slides thuyết trình)**: Dùng [docs/reports/M32_Top4_Mo_Hinh_Tot_Nhat.pptx](docs/reports/M32_Top4_Mo_Hinh_Tot_Nhat.pptx), [docs/reports/M32_Bao_Cao_Tong_Ket_V8_YOLO.pptx](docs/reports/M32_Bao_Cao_Tong_Ket_V8_YOLO.pptx) và 2 sơ đồ PNG/SVG HD trong `architecture/`.
- **Thúy (README & Đặc tả hệ thống)**: Có thể gắn trực tiếp `architecture/architecture_diagrams.md` (Mermaid) và bảng từ `benchmarks/MODEL_BENCHMARK_SUMMARY.md` vào tài liệu đặc tả tổng thể.
