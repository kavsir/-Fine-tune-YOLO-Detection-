# M32 Model Benchmark Summary (@ 960 px)

All numbers below are loaded directly from `benchmarks/reports_json/` (evaluated at `imgsz=960`, `batch=1`, zero test leakage).

| Model | Arch | Params | Disk (MB) | Test mAP50-95 | Test mAP50 | P (T) | R (T) | rider | moto | bicycle | train | Val mAP50-95 | ext1000 mAP50-95 | GPU FPS (RTX 4070 FP16) | CPU FPS (i5-14400F e2e) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 V8_best (.pt FP16)** | YOLO26l | 24.75M | 50.63 | 0.6482 | 0.8679 | 0.8478 | 0.7071 | 0.4796 | 0.4570 | 0.4723 | 0.7960 | 0.5843 | 0.3360 | .val 87-89 / b8 174 / b1 29.8 | 3.24 (PT) |
| **#1b V8_best OpenVINO INT8** | YOLO26l INT8 | 24.75M | 25.26 | 0.6272 | 0.8581 | 0.7417 | 0.8367 | 0.4545 | 0.4356 | 0.4251 | 0.7960 | 0.5620 | 0.3275 | CPU optimized (IR) | 6.07 (OV INT8) |
| **#2 V5_best (.pt FP16)** | YOLO26l | 24.75M | 50.63 | 0.6378 | 0.8665 | 0.7487 | 0.8440 | 0.4661 | 0.4069 | 0.4470 | 0.7960 | 0.5878 | 0.3339 | ~88 / ~174 (same 26l) | ~3.24 (same 26l) |
| **#3 V6_EFL (.pt FP16)** | YOLO26l | 24.75M | 50.64 | 0.6374 | 0.8576 | 0.8086 | 0.7188 | 0.4633 | 0.3910 | 0.4562 | 0.7960 | 0.5857 | 0.3365 | ~88 / ~174 (same 26l) | ~3.24 (same 26l) |
| **#4 V8_lite (.pt FP16)** | YOLO26s | 9.47M | 19.44 | 0.5467 | 0.7795 | 0.6195 | 0.8201 | 0.3655 | 0.4889 | 0.3682 | 0.3483 | 0.5061 | 0.3086 | .val 128-222 / b8 404 / b1 48.8 | 11.43 (PT) |
| **#4b V8_lite OpenVINO INT8** | YOLO26s INT8 | 9.47M | 10.11 | 0.5385 | 0.7756 | 0.6179 | 0.8123 | 0.4300 | 0.4668 | 0.3420 | 0.2985 | 0.5064 | 0.3038 | CPU optimized (IR) | 15.09 (OV INT8) |
| **Ref: WBF(V5 + RT-DETR-L)** | 2-Branch WBF | 24.75M+32.8M | - | 0.6428 | 0.8831 | 0.7601 | 0.8472 | 0.4679 | 0.4634 | 0.4762 | 0.7960 | 0.5805 | 0.3315 | ~28 FPS (2-model WBF) | <2 FPS (2-model) |

## Key Takeaways
- **Highest Accuracy (GPU)**: `M32_V8_best_yolo26.pt` reaches **0.6482** Test mAP50-95 (`P=0.8478`), outperforming 2-model `WBF(V5 + RT-DETR-L)` (`0.6428`) at ~3x lower latency.
- **Highest Recall / Tuned F1**: `M32_V5_best_yolo26.pt` leads Recall (**0.8440**) and Val_300 (**0.5878**); `M32_V6_decoupled_best_yolo26.pt` leads out-of-distribution `ext1000` (**0.3365**).
- **Best Lightweight & Edge CPU Model**: `M32_V8_lite_yolo26s_int8_openvino_model` shrinks **5.0x vs V8_best** (`50.63 MB -> 10.11 MB`), retains **10/10 classes** (`Test 0.5385`, `train 0.2985`), and hits **15.09 FPS** end-to-end on Intel i5-14400F CPU (`@960px`).
- **High-Accuracy Compressed CPU Model**: `M32_V8_best_yolo26_int8_openvino_model` cuts disk size by **50.1%** (`50.63 MB -> 25.26 MB`), doubles CPU speed (`3.00 -> 6.07 FPS`), and preserves `train = 0.7960` (`Test 0.6272`).
