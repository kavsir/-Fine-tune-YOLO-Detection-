# M32 — Sơ đồ Kiến trúc Hệ thống (Architecture Diagrams)

Thư mục này chứa 2 sơ đồ kiến trúc chuẩn của nhóm M32 ở cả 3 định dạng: **PNG độ phân giải cao**, **SVG vector**, và **Mermaid** (dưới đây) để Long nhúng vào slide thuyết trình và Thúy đưa vào README/Tài liệu đặc tả.

---

## 1. Kiến trúc Hệ thống Tổng thể End-to-End (`01_System_Architecture_EndToEnd.png` / `.svg`)

```mermaid
flowchart LR
    subgraph S1["1. Dữ liệu & HITL Pipeline"]
        D1["BDD100K 5.000 ảnh\n10 lớp chuẩn 0..9"] --> D2["V0–V4 Audit & CVAT\nVal_300 & Test_300 khóa kín"]
        D2 --> D3["V5 Dual-Teacher WBF\n7.066 box (V4 + RT-DETR-L)"]
        D3 --> D4["V8 SAM2.1 Copy-Paste\n+150 ảnh -> 3.506 train"]
    end

    subgraph S2["2. Huấn luyện & Tối ưu (YOLO26l)"]
        T1["YOLO26l 24.75M\nHead NMS-free · Freeze=0"] --> T2["Focaler-Inner-CIoU\n+ Feature KD (V5)"]
        T2 --> T3["WiSE-FT Model Soup\n70/30 giữ train=0.7960"]
        T3 --> T4["Top 3 Chính xác cao (.pt)\n#1 V8_best 0.6482\n#2 V5 R=0.844 | #3 V6 ext1k"]
    end

    subgraph S3["3. Nén nhẹ & Tăng tốc CPU/Edge"]
        C1["Cross-Scale KD -> YOLO26s\nV8_lite 9.47M (19.44 MB)"] --> C2["NNCF MIXED INT8\n100 ảnh train + Fast Bias Corr."]
        C2 --> C3["Giữ Detect Head FP32\n(model.23 IgnoredScope)"]
        C3 --> C4["OpenVINO IR (.xml + .bin)\nV8_best 25.3MB (6.07 FPS)\nV8_lite 10.1MB (15.09 FPS)"]
    end

    subgraph S4["4. Suy luận, MVP & Kiểm chứng"]
        I1["src/infer.py\nTự chọn GPU .pt / CPU OV"] --> I2["Đầu ra chuẩn hóa\nẢnh · YOLO TXT+Conf · JSON"]
        I2 --> I3["src/eval.py & eval_bdd100k\nVal_300 / Test_300 / ext1000"]
        I3 --> I4["Hiệu năng đo thực tế\nGPU 87–404 FPS\nCPU INT8 6.07–15.09 FPS"]
    end

    S1 --> S2 --> S3 --> S4
```

---

## 2. Kiến trúc Chưng cất Cross-Scale KD & Nén OpenVINO Mixed-Precision INT8 (`02_Model_Training_Compression_Flow.png` / `.svg`)

```mermaid
flowchart TB
    subgraph KD["A. Chưng cất Tri thức Cross-Scale (V8_best -> V8_lite)"]
        direction LR
        TE["Teacher: V8_best (YOLO26l)\n24.75M · 86.5 GFLOPs · 50.63 MB\nTest=0.6482 · train=0.7960 (Frozen)"] -->|"Feature Maps P3, P4, P5\n(1x1 Conv Projectors)"| AL["Cross-Scale Feature Align\n+ Focaler-Inner-CIoU\n+ Detection Task Loss"]
        AL -->|"22+6 epochs + WiSE-FT Soup50"| ST["Student: V8_lite (YOLO26s)\n9.47M · 20.8 GFLOPs · 19.44 MB\nTest=0.5467 · 10/10 lớp · GPU 404 FPS (b8)"]
    end

    subgraph OV["B. Lượng tử hóa OpenVINO + NNCF Mixed-Precision INT8 (i5-14400F CPU)"]
        direction LR
        IN["Checkpoint FP16 (.pt)\n+ 100 ảnh train cân bằng\n(9/9 train + lớp yếu)"] --> BN["Backbone & Neck -> INT8\nNNCF MIXED (W8 sym + A8 asym)\n+ Fast Bias Correction"]
        IN --> HD["Detect Head (model.23) -> FP32\nIgnoredScope (28 ops: DFL/Sigmoid/Reshape)\nBảo toàn tọa độ & lớp hiếm"]
        BN --> IR["OpenVINO IR (.xml + .bin)\nV8_best INT8: 25.26 MB (-50.1%), 6.07 FPS\nV8_lite INT8: 10.11 MB (-48.0%), 15.09 FPS"]
        HD --> IR
    end

    KD --> OV
```
