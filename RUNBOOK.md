# M32 Runbook — Hướng dẫn Cài đặt Môi trường, Trọng số & Vận hành

Tài liệu chi tiết phục vụ tái lập môi trường, chạy suy luận (`infer.py`), đánh giá kiểm chứng (`eval.py`), và tái xuất bản nén `OpenVINO INT8`.

## 1. Yêu cầu Hệ thống
- **Hệ điều hành**: Windows 10/11 hoặc Linux (x86_64).
- **Python**: `3.10` – `3.12` (môi trường đo chuẩn của nhóm dùng **Python 3.12.6**).
- **Phần cứng tham chiếu**:
  - **GPU mode**: NVIDIA RTX 4070 (`CUDA 12.8`, `torch==2.11.0+cu128`).
  - **CPU/Edge mode**: Intel Core i5-14400F (10 threads), chạy qua `OpenVINO 2026.5.1` (không yêu cầu GPU).

## 2. Cài đặt Môi trường Chuẩn

### Cách A — Có GPU NVIDIA (khuyến nghị khi dùng `M32_V8_best_yolo26.pt`)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Cách B — Chỉ có CPU (khuyến nghị dùng `*_int8_openvino_model`)
```bash
python -m venv .venv
# Activate venv tương tự trên
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Kiểm tra nhanh môi trường sau khi cài:
```bash
python -c "import torch, ultralytics, openvino; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'ultralytics:', ultralytics.__version__, 'ov:', openvino.__version__)"
```

## 3. Hướng dẫn Chọn Trọng số (`weights/`)

1. **`M32_V8_best_yolo26.pt` (`50.63 MB`)**: Dùng khi có **GPU**, cần độ chính xác cao nhất (`Test mAP50-95 = 0.6482`, `P = 0.8478`, `87–89 FPS` ở `.val`, `174 FPS` ở `b=8`).
2. **`M32_V5_best_yolo26.pt` (`50.63 MB`)**: Dùng khi ưu tiên **ít bỏ sót vật thể** (`Recall = 0.8440`, `Val_300 = 0.5878`).
3. **`M32_V6_decoupled_best_yolo26.pt` (`50.64 MB`)**: Dùng khi chạy trên dữ liệu ngoài tập / nhiều biến thiên thời tiết (`ext1000 = 0.3365`, `train = 0.7960`).
4. **`M32_V8_lite_yolo26s.pt` (`19.44 MB`)**: Bản nhẹ `9.47M` trên GPU (`404 FPS` ở `b=8`), cân bằng tốt và phát hiện đủ `10/10` lớp.
5. **`M32_V8_best_yolo26_int8_openvino_model/` (`25.26 MB`)**: Nén INT8 giảm **50.1%** dung lượng, giữ nguyên `train = 0.7960`, chạy CPU `i5-14400F` đạt **`6.07 FPS`** (nhanh gấp **2.02x** PyTorch CPU).
6. **`M32_V8_lite_yolo26s_int8_openvino_model/` (`10.11 MB`)**: Siêu gọn (**5.0x nhỏ hơn `V8_best`**), chạy CPU đạt **`15.09 FPS` (`@960px`)**, không mất độ chính xác so với FP16 (`Test 0.5385`).

## 4. Các Lệnh Chạy Thực tế

### 4.1. Suy luận Ảnh / Thư mục / Video (`src/infer.py`)
```bash
# 1) Thư mục ảnh trên CPU bằng V8_lite OpenVINO INT8, xuất ảnh + nhãn YOLO + JSON:
python src/infer.py ^
  --weights weights/M32_V8_lite_yolo26s_int8_openvino_model ^
  --source path/to/images ^
  --imgsz 960 --conf 0.25 --output outputs/infer_cpu --save-txt --save-json

# 2) Video MP4 trên GPU bằng V8_best .pt:
python src/infer.py ^
  --weights weights/M32_V8_best_yolo26.pt ^
  --source path/to/road.mp4 ^
  --device 0 --imgsz 960 --output outputs/infer_video
```
- **Lưu ý tích hợp MVP (`Thành`)**: Mặc định `--save-txt` tạo thư mục `outputs/.../labels/*.txt` gồm 6 cột `cls xc yc w h conf` theo đúng ID `0..9` trong `configs/m32_classes.yaml`; `--save-json` tạo `predictions.json` chứa thời gian từng ảnh (`latency_ms`) và tọa độ `xyxy`.

### 4.2. Chấm kiểm chứng & Benchmark (`src/eval.py`)
1. Cập nhật trường `path:` trong `configs/m32_classes.yaml` trỏ tới thư mục dataset có `images/val`, `images/test`, `labels/val`, `labels/test`.
2. Chạy đánh giá:
```bash
# Chấm Test_300:
python src/eval.py --weights weights/M32_V8_best_yolo26.pt --data configs/m32_classes.yaml --split test --out-json outputs/eval_v8_test.json

# Chỉ benchmark FPS trên CPU với OpenVINO INT8:
python src/eval.py --weights weights/M32_V8_lite_yolo26s_int8_openvino_model --bench-source path/to/images --bench-iters 15 --benchmark-only
```

## 5. Tái lập Thực nghiệm Train & Nén INT8 (`experiments/scripts/`)
Các script gốc trong quá trình nghiên cứu được lưu tại `experiments/scripts/`:
- `run_v5_idea1.py`, `run_v6_decoupled_ltod.py`, `run_v8b_lightcp_acsl.py`, `run_v8_lite_fast.py`: Pipeline huấn luyện V5, V6, V8 và chưng cất nhẹ `V8_lite`.
- `run_v8_int8_compress.py`: Script lượng tử hóa **OpenVINO + NNCF Mixed-Precision INT8** (giữ đầu Detect ở FP32, hiệu chuẩn bằng 100 ảnh train cân bằng lớp).
- *(Lưu ý: các script thử nghiệm lịch sử trong `experiments/scripts/` tham chiếu tới cấu trúc thư mục `yolo_pilot/` lúc train ban đầu; chỉnh lại biến đường dẫn đầu file trước khi tái huấn luyện từ đầu.)*

## 6. Xử lý Lỗi Thường gặp
- **`TypeError: ... is not a supported model format` khi chạy OpenVINO**: Đảm bảo tên thư mục OpenVINO IR luôn kết thúc bằng `_openvino_model` (ví dụ `M32_V8_lite_yolo26s_int8_openvino_model/`).
- **Lỗi thiếu `openvino` trên máy mới**: Cài bổ sung `pip install openvino==2026.5.1 nncf==3.5.0`.
- **Chạy OpenVINO báo lỗi CUDA device**: Luôn truyền `--device cpu` (hoặc để mặc định `--device auto`, `src/infer.py` và `src/eval.py` tự động chọn `cpu` cho thư mục `*_openvino_model`).
