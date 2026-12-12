"""Standalone M32 YOLO26 inference demo (supports image, folder, or video)."""
import argparse
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="M32 Fine-tuned YOLO26 Inference Demo")
    p.add_argument("source", help="Path to image, folder of images, or video")
    p.add_argument("--weights", default=str(HERE / "M32_best_yolo26.pt"), help="Path to .pt weights (default: M32_best_yolo26.pt)")
    p.add_argument("--imgsz", type=int, default=960, help="Inference image size (default: 960)")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    p.add_argument("--tta", action="store_true", help="Enable test-time augmentation (slower, higher mAP)")
    p.add_argument("--out", default=str(HERE / "runs" / "demo_cli"), help="Output folder")
    args = p.parse_args()

    model = YOLO(args.weights)
    out_dir = Path(args.out).resolve()
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        augment=args.tta,
        save=True,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
    )
    for r in results:
        counts = {}
        for c in r.boxes.cls.tolist():
            name = model.names[int(c)]
            counts[name] = counts.get(name, 0) + 1
        print(f"{Path(r.path).name}: {len(r.boxes)} boxes -> {counts}")
    print("Saved output to:", out_dir)


if __name__ == "__main__":
    main()
