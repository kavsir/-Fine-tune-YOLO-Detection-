# M32 Weights Manifest & SHA-256 Checksums

> **Download link (Google Drive)**: Toàn bộ các file trọng số `.pt` và thư mục OpenVINO INT8 (`.bin`/`.xml`) được lưu tại https://drive.google.com/drive/folders/1jeNfmne_AaTzcEqRzfYqkxShzzxYrmvD (không commit trực tiếp file nhị phân lớn lên Git).

| Asset | Format | Size (MB) | SHA-256 (Key File) | Recommended Use Case |
| :--- | :---: | :---: | :--- | :--- |
| `M32_V5_best_yolo26.pt` | PyTorch FP16 | 50.63 | `1156a9e42c3f926a167570cd3d9fb5d3ae3cb7943d61ff31fe555136a04b4bbe` | Safety-critical Recall (#2 R=0.8440, Val=0.5878) |
| `M32_V6_decoupled_best_yolo26.pt` | PyTorch FP16 | 50.64 | `21bd5679125304303b37d2f65275a2e6f500510495e09904bf21230a42543b7d` | Domain shift / unseen weather (#3 ext1000=0.3365) |
| `M32_V8_best_yolo26.pt` | PyTorch FP16 | 50.63 | `7eb853acdb8513fd8fb3ba8ec5292dedd930c2722e493c32abe66d6810f7379b` | GPU production (#1 Test 0.6482, P=0.8478) |
| `M32_V8_best_yolo26_int8_openvino_model/` | OpenVINO IR INT8 | 25.26 | `.bin`: `4b46e14e80890a9608ec03cdb0a1465c9d0509dd3d79dba161117f610eaa6eee` | High-accuracy CPU serving (25.26 MB, 6.07 FPS CPU) |
| `M32_V8_lite_yolo26s.pt` | PyTorch FP16 | 19.44 | `65844354405cbbc95a641e50bc95e4d1343872bf550d1db996cfdf70918dcefc` | Lightweight GPU / balanced edge (9.47M, 404 FPS b8) |
| `M32_V8_lite_yolo26s_int8_openvino_model/` | OpenVINO IR INT8 | 10.11 | `.bin`: `6280406fc8921cb96dd0137f6b9f84713f6e491c7c2e83d42d1ce9405bcf54c1` | Ultra-compact CPU/Edge MVP (10.11 MB, 15.09 FPS CPU) |
