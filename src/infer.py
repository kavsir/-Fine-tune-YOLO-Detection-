"""Portable CLI inference for M32 YOLO26 (.pt GPU/CPU and OpenVINO INT8 CPU models)."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CPU_WEIGHTS = REPO_ROOT / "weights" / "M32_V8_lite_yolo26s_int8_openvino_model"
DEFAULT_GPU_WEIGHTS = REPO_ROOT / "weights" / "M32_V8_best_yolo26.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"}


def resolve_defaults(weights_arg: str | None, device_arg: str) -> tuple[Path, str]:
    """Select sensible weights and target device when auto-detected."""
    has_cuda = torch.cuda.is_available()
    if weights_arg:
        weights_path = Path(weights_arg)
    else:
        weights_path = DEFAULT_GPU_WEIGHTS if (has_cuda and device_arg != "cpu") else DEFAULT_CPU_WEIGHTS

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    is_openvino = weights_path.is_dir() and weights_path.name.endswith("_openvino_model")
    if is_openvino:
        device = "cpu"
    elif device_arg == "auto":
        device = "0" if has_cuda else "cpu"
    else:
        device = device_arg
    return weights_path, device


def collect_sources(source_path: Path, max_images: int | None) -> tuple[list[Path] | Path, bool]:
    """Return either a list of image paths or a single video path."""
    if not source_path.exists():
        raise FileNotFoundError(f"Source not found: {source_path}")
    if source_path.is_file():
        if source_path.suffix.lower() in VIDEO_EXTS:
            return source_path, True
        return [source_path], False
    imgs = sorted(p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise FileNotFoundError(f"No images found in directory: {source_path}")
    if max_images is not None and max_images > 0:
        imgs = imgs[:max_images]
    return imgs, False


def main():
    parser = argparse.ArgumentParser(description="M32 Traffic Object Detection Inference CLI")
    parser.add_argument("--weights", type=str, default=None, help="Path to .pt file or *_openvino_model directory")
    parser.add_argument("--source", type=str, required=True, help="Image file, image directory, or video file")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference resolution (default: 960)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS/matching IoU threshold (default: 0.45)")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | 0 (GPU index)")
    parser.add_argument("--threads", type=int, default=10, help="CPU threads for PyTorch/OpenVINO (default: 10)")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap when source is an image directory")
    parser.add_argument("--output", type=str, default="outputs/infer", help="Output directory")
    parser.add_argument("--save-vis", action=argparse.BooleanOptionalAction, default=True, help="Save annotated visuals")
    parser.add_argument("--save-txt", action="store_true", help="Save YOLO labels (cls xc yc w h conf) for eval_bdd100k.py")
    parser.add_argument("--save-json", action="store_true", help="Save structured predictions.json summary")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))

    weights_path, device = resolve_defaults(args.weights, args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = out_dir / "labels"
    if args.save_txt:
        labels_dir.mkdir(parents=True, exist_ok=True)

    source_items, is_video = collect_sources(Path(args.source), args.max_images)
    model = YOLO(str(weights_path), task="detect")

    print(f"[M32 INFER] weights={weights_path} | device={device} | imgsz={args.imgsz} | conf={args.conf}")
    if is_video:
        t0 = time.perf_counter()
        results = model.predict(
            source=str(source_items),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=device,
            save=args.save_vis,
            save_txt=args.save_txt,
            save_conf=args.save_txt,
            project=str(out_dir),
            name="video_vis",
            exist_ok=True,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0
        n_frames = len(results)
        fps = n_frames / elapsed if elapsed > 0 else 0.0
        print(f"[DONE] Processed video ({n_frames} frames) in {elapsed:.2f}s ({fps:.2f} FPS) -> {out_dir}")
        return

    records = []
    t_start = time.perf_counter()
    for img_path in source_items:
        t1 = time.perf_counter()
        res = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=device,
            save=False,
            verbose=False,
        )[0]
        dt_ms = (time.perf_counter() - t1) * 1000.0

        if args.save_vis:
            res.save(filename=str(out_dir / img_path.name))

        dets = []
        txt_lines = []
        if res.boxes is not None and len(res.boxes) > 0:
            cls_ids = res.boxes.cls.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            xyxy = res.boxes.xyxy.cpu().tolist()
            xywhn = res.boxes.xywhn.cpu().tolist()
            names = res.names
            for cid, cf, b_xyxy, b_norm in zip(cls_ids, confs, xyxy, xywhn):
                cid_i = int(cid)
                cname = names[cid_i] if isinstance(names, dict) else str(cid_i)
                dets.append({
                    "class_id": cid_i,
                    "class_name": cname,
                    "confidence": round(float(cf), 4),
                    "xyxy": [round(float(v), 2) for v in b_xyxy],
                })
                txt_lines.append(
                    f"{cid_i} {b_norm[0]:.6f} {b_norm[1]:.6f} {b_norm[2]:.6f} {b_norm[3]:.6f} {cf:.6f}"
                )

        if args.save_txt:
            (labels_dir / f"{img_path.stem}.txt").write_text(
                "\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8"
            )

        records.append({
            "image": img_path.name,
            "latency_ms": round(dt_ms, 2),
            "num_detections": len(dets),
            "detections": dets,
        })

    total_s = time.perf_counter() - t_start
    avg_ms = (total_s / len(source_items)) * 1000.0
    fps = len(source_items) / total_s if total_s > 0 else 0.0

    summary = {
        "weights": str(weights_path),
        "device": device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "num_images": len(source_items),
        "avg_e2e_ms": round(avg_ms, 2),
        "avg_e2e_fps": round(fps, 2),
        "results": records,
    }
    if args.save_json:
        json_path = out_dir / "predictions.json"
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[JSON] Saved {json_path}")

    print(
        f"[DONE] {len(source_items)} images | avg={avg_ms:.2f} ms/img ({fps:.2f} FPS) "
        f"| total detections={sum(r['num_detections'] for r in records)} -> {out_dir}"
    )


if __name__ == "__main__":
    main()
