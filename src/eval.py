"""Portable evaluation & latency/size benchmark CLI for M32 models."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

CLASSES = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]
WEAK_CLASSES = ["rider", "train", "motorcycle", "bicycle"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def weight_size_mb(weights_path: Path) -> float:
    if weights_path.is_file():
        return round(weights_path.stat().st_size / (1024 * 1024), 2)
    total = sum(p.stat().st_size for p in weights_path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def resolve_device(weights_path: Path, device_arg: str) -> str:
    if weights_path.is_dir() and weights_path.name.endswith("_openvino_model"):
        return "cpu"
    if device_arg == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device_arg


def run_accuracy_eval(weights_path: Path, data_yaml: Path, split: str, imgsz: int, batch: int, device: str) -> dict:
    tmp_proj = Path("_tmp_m32_eval")
    try:
        res = YOLO(str(weights_path), task="detect").val(
            data=str(data_yaml),
            split=split,
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=0,
            plots=False,
            save=False,
            verbose=False,
            project=str(tmp_proj),
            exist_ok=True,
        )
    finally:
        if tmp_proj.exists():
            shutil.rmtree(tmp_proj, ignore_errors=True)

    per_cls = {}
    for pos, cid in enumerate(res.box.ap_class_index.tolist()):
        if 0 <= cid < len(CLASSES):
            per_cls[CLASSES[cid]] = {
                "mAP50_95": round(float(res.box.maps[cid]), 4),
                "mAP50": round(float(res.box.ap50[pos]), 4),
                "precision": round(float(res.box.p[pos]), 4),
                "recall": round(float(res.box.r[pos]), 4),
            }
    p, r = float(res.box.mp), float(res.box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "split": split,
        "mAP50_95": round(float(res.box.map), 4),
        "mAP50": round(float(res.box.map50), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "val_inference_ms": round(float(res.speed["inference"]), 2),
        "weak4_mAP50_95": {c: per_cls.get(c, {}).get("mAP50_95", 0.0) for c in WEAK_CLASSES},
        "per_class": per_cls,
    }


def run_latency_bench(weights_path: Path, bench_dir: Path, imgsz: int, device: str, iters: int, warmup: int) -> dict:
    imgs = sorted(p for p in bench_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise FileNotFoundError(f"No images found in benchmark directory: {bench_dir}")
    sample_imgs = [imgs[i % len(imgs)] for i in range(max(1, iters))]
    model = YOLO(str(weights_path), task="detect")

    for p in sample_imgs[: min(warmup, len(sample_imgs))]:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for p in sample_imgs:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / len(sample_imgs)) * 1000.0
    return {
        "bench_images": len(sample_imgs),
        "e2e_ms": round(avg_ms, 2),
        "e2e_fps": round(1000.0 / avg_ms, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="M32 Evaluation & Latency Benchmark CLI")
    parser.add_argument("--weights", type=str, required=True, help="Path to .pt or *_openvino_model directory")
    parser.add_argument("--data", type=str, default="configs/m32_classes.yaml", help="Dataset YAML path")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split")
    parser.add_argument("--imgsz", type=int, default=960, help="Evaluation resolution (default: 960)")
    parser.add_argument("--batch", type=int, default=1, help="Batch size for val (default: 1)")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | 0")
    parser.add_argument("--threads", type=int, default=10, help="CPU threads (default: 10)")
    parser.add_argument("--benchmark-only", action="store_true", help="Skip .val() and run latency benchmark only")
    parser.add_argument("--bench-source", type=str, default=None, help="Directory of images for e2e FPS benchmark")
    parser.add_argument("--bench-iters", type=int, default=15, help="Timed images for benchmark (default: 15)")
    parser.add_argument("--bench-warmup", type=int, default=3, help="Warmup iterations (default: 3)")
    parser.add_argument("--out-json", type=str, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    device = resolve_device(weights_path, args.device)

    payload = {
        "weights": str(weights_path),
        "size_mb": weight_size_mb(weights_path),
        "device": device,
        "imgsz": args.imgsz,
    }

    if not args.benchmark_only:
        data_yaml = Path(args.data)
        if not data_yaml.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
        acc = run_accuracy_eval(weights_path, data_yaml, args.split, args.imgsz, args.batch, device)
        payload["accuracy"] = acc
        print(
            f"[EVAL] {weights_path.name} ({payload['size_mb']} MB) | split={args.split} | device={device}\n"
            f"  mAP50-95={acc['mAP50_95']:.4f} | mAP50={acc['mAP50']:.4f} "
            f"| P={acc['precision']:.4f} | R={acc['recall']:.4f} | F1={acc['f1']:.4f}\n"
            f"  Weak4: {acc['weak4_mAP50_95']}"
        )

    if args.bench_source:
        bench = run_latency_bench(
            weights_path, Path(args.bench_source), args.imgsz, device, args.bench_iters, args.bench_warmup
        )
        payload["latency"] = bench
        print(
            f"[BENCH] {weights_path.name} ({payload['size_mb']} MB) | device={device} "
            f"| e2e={bench['e2e_ms']} ms/img ({bench['e2e_fps']} FPS)"
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
