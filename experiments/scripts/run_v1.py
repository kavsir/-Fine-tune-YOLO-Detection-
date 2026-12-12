"""Prepare 120-image M32 team dataset, evaluate V0 YOLO26m baseline, fine-tune V1, and run demo inference."""
import json
import random
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
DATA_DIR = OUT / "dataset"
V0_DIR = OUT / "v0_coco_val"
RUNS_DIR = OUT / "runs"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
# COCO class IDs corresponding to the 8 overlapping M32 classes (rider & traffic sign have no COCO equivalent).
M32_TO_COCO = {
    0: 0,  # pedestrian -> person
    2: 2,  # car -> car
    3: 7,  # truck -> truck
    4: 5,  # bus -> bus
    5: 6,  # train -> train
    6: 3,  # motorcycle -> motorcycle
    7: 1,  # bicycle -> bicycle
    8: 9,  # traffic light -> traffic light
}


def load_team_dataset():
    sam_images = {}
    part_members = {}
    for zp in sorted(ROOT.glob("M32_SAM3_Review_*_30imgs.zip")):
        part = re.search(r"Review_(\d+)_", zp.name)[1]
        with zipfile.ZipFile(zp) as z:
            xml_p, = [p for p in z.namelist() if Path(p).name == "annotations.xml"]
            imgs = ET.fromstring(z.read(xml_p)).findall("image")
            names = set()
            for img in imgs:
                name = Path(img.attrib["name"]).name
                names.add(name)
                sam_images[name] = z.read("images/" + name)
            part_members[part] = names

    records = []
    for zp in sorted((ROOT / "Review").glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            xml_p, = [p for p in z.namelist() if Path(p).name == "annotations.xml"]
            imgs = ET.fromstring(z.read(xml_p)).findall("image")
            names = {Path(f.attrib["name"]).name for f in imgs}
            part, = [pt for pt, s in part_members.items() if s == names]
            for f in imgs:
                name = Path(f.attrib["name"]).name
                w, h = int(f.attrib["width"]), int(f.attrib["height"])
                boxes = []
                for b in f.findall("box"):
                    lbl = b.attrib["label"]
                    if lbl not in CLASS_TO_ID:
                        continue
                    x1, y1, x2, y2 = (float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr"))
                    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
                    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cx = ((x1 + x2) / 2.0) / w
                    cy = ((y1 + y2) / 2.0) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    boxes.append((CLASS_TO_ID[lbl], cx, cy, bw, bh, min(x2 - x1, y2 - y1) < 20.0))
                records.append({
                    "name": name,
                    "part": part,
                    "reviewer": zp.stem,
                    "w": w,
                    "h": h,
                    "boxes": boxes,
                    "bytes": sam_images[name],
                })
    assert len(records) == 120, f"Expected 120 team images, got {len(records)}"
    assert len({r["name"] for r in records}) == 120, "Duplicate image names across Review ZIPs"
    return records


def stratified_split(records, val_per_part=6, seed=42):
    """Select 6 val images per part (24 val / 96 train), keeping ~20% of each class in val and ~80% in train."""
    rng = random.Random(seed)
    class_freq = Counter(cid for r in records for cid, *_ in r["boxes"])
    target_val = {c: max(1, round(n * 0.2)) if n >= 2 else 0 for c, n in class_freq.items()}
    by_part = {}
    for r in records:
        by_part.setdefault(r["part"], []).append(r)

    best_split = None
    best_err = float("inf")
    # Sample balanced 6-per-part splits and pick the one closest to 80/20 per-class counts.
    for _ in range(4000):
        val_names = set()
        val_cls = Counter()
        for part, pool in by_part.items():
            for rec in rng.sample(pool, val_per_part):
                val_names.add(rec["name"])
                for cid, *_ in rec["boxes"]:
                    val_cls[cid] += 1
        # Hard constraint: every class with >=2 total boxes must have >=1 in val AND >=1 in train.
        if any(class_freq[c] >= 2 and (val_cls[c] < 1 or val_cls[c] >= class_freq[c]) for c in class_freq):
            continue
        err = sum(((val_cls[c] - target_val[c]) / max(1, target_val[c])) ** 2 for c in class_freq)
        if err < best_err:
            best_err = err
            best_split = val_names

    assert best_split is not None, "Could not find a valid stratified split"
    train_recs = [r for r in records if r["name"] not in best_split]
    val_recs = [r for r in records if r["name"] in best_split]
    assert len(train_recs) == 96 and len(val_recs) == 24
    assert {r["name"] for r in train_recs}.isdisjoint({r["name"] for r in val_recs})
    return train_recs, val_recs


def write_yolo_datasets(train_recs, val_recs, coco_names):
    for d in (DATA_DIR, V0_DIR):
        if d.exists():
            shutil.rmtree(d)

    for split, recs in (("train", train_recs), ("val", val_recs)):
        (DATA_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            (DATA_DIR / "images" / split / r["name"]).write_bytes(r["bytes"])
            lines = []
            for cid, cx, cy, bw, bh, _ in r["boxes"]:
                assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (DATA_DIR / "labels" / split / (Path(r["name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    data_yaml = DATA_DIR / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({
            "path": str(DATA_DIR),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )

    # Mirror val split with COCO class IDs for exact Ultralytics V0 baseline evaluation on the 8 common classes.
    (V0_DIR / "images" / "val").mkdir(parents=True, exist_ok=True)
    (V0_DIR / "labels" / "val").mkdir(parents=True, exist_ok=True)
    for r in val_recs:
        (V0_DIR / "images" / "val" / r["name"]).write_bytes(r["bytes"])
        lines = [
            f"{M32_TO_COCO[cid]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            for cid, cx, cy, bw, bh, _ in r["boxes"]
            if cid in M32_TO_COCO
        ]
        (V0_DIR / "labels" / "val" / (Path(r["name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    v0_yaml = V0_DIR / "v0_coco_val.yaml"
    v0_yaml.write_text(
        yaml.safe_dump({
            "path": str(V0_DIR),
            "train": "images/val",
            "val": "images/val",
            "names": {int(k): v for k, v in coco_names.items()},
        }, sort_keys=False),
        encoding="utf-8",
    )
    return data_yaml, v0_yaml


def extract_metrics(val_res, class_map):
    """Extract overall and per-class metrics from an Ultralytics DetMetrics result."""
    per_class = {}
    for pos, cid in enumerate(val_res.box.ap_class_index):
        cid = int(cid)
        if cid in class_map:
            per_class[class_map[cid]] = {
                "mAP50_95": round(float(val_res.box.maps[cid]), 4),
                "mAP50": round(float(val_res.box.ap50[pos]), 4),
                "precision": round(float(val_res.box.p[pos]), 4),
                "recall": round(float(val_res.box.r[pos]), 4),
            }
    return {
        "mAP50_95": round(float(val_res.box.map), 4),
        "mAP50": round(float(val_res.box.map50), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
        "per_class": per_class,
    }


def main():
    weights = ROOT / "yolo26m.pt"
    base_model = YOLO(str(weights))
    records = load_team_dataset()
    train_recs, val_recs = stratified_split(records, val_per_part=6, seed=42)
    data_yaml, v0_yaml = write_yolo_datasets(train_recs, val_recs, base_model.names)

    train_cls = Counter(CLASSES[cid] for r in train_recs for cid, *_ in r["boxes"])
    val_cls = Counter(CLASSES[cid] for r in val_recs for cid, *_ in r["boxes"])
    lt20_total = sum(1 for r in records for *_, is_lt20 in r["boxes"] if is_lt20)
    print(f"Dataset ready: train={len(train_recs)} imgs ({sum(train_cls.values())} boxes), val={len(val_recs)} imgs ({sum(val_cls.values())} boxes), boxes<20px={lt20_total}")
    print("Train classes:", dict(train_cls))
    print("Val classes:", dict(val_cls))

    print("\n=== Step 1: Evaluating V0 Baseline (yolo26m.pt pretrained, 8 overlapping COCO classes) ===")
    v0_res = base_model.val(
        data=str(v0_yaml),
        split="val",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        project=str(RUNS_DIR),
        name="v0_baseline",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    coco_to_m32_name = {coco_id: CLASSES[m32_id] for m32_id, coco_id in M32_TO_COCO.items()}
    v0_metrics = extract_metrics(v0_res, coco_to_m32_name)
    print("V0 Baseline (8 common classes):", json.dumps(v0_metrics, indent=2))

    print("\n=== Step 2: Fine-tuning V1 (yolo26m.pt on 96 team-labeled train images) ===")
    train_model = YOLO(str(weights))
    train_model.train(
        data=str(data_yaml),
        epochs=60,
        patience=20,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        cache="ram",
        optimizer="AdamW",
        lr0=0.0005,
        cos_lr=True,
        seed=42,
        project=str(RUNS_DIR),
        name="v1_yolo26m",
        exist_ok=True,
        plots=True,
    )

    best_pt = RUNS_DIR / "v1_yolo26m" / "weights" / "best.pt"
    assert best_pt.exists(), f"Missing trained weights: {best_pt}"

    print("\n=== Step 3: Evaluating V1 best.pt on 24 val images ===")
    v1_model = YOLO(str(best_pt))
    v1_res = v1_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        project=str(RUNS_DIR),
        name="v1_eval",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    v1_metrics = extract_metrics(v1_res, {i: n for i, n in enumerate(CLASSES)})
    common_names = [CLASSES[m32_id] for m32_id in M32_TO_COCO if CLASSES[m32_id] in v1_metrics["per_class"]]
    v1_common_avg = {
        k: round(sum(v1_metrics["per_class"][c][k] for c in common_names) / len(common_names), 4)
        for k in ("mAP50_95", "mAP50", "precision", "recall")
    }
    print("V1 Fine-tuned (all 10 classes):", json.dumps(v1_metrics, indent=2))
    print("V1 Fine-tuned (same 8 common classes as V0):", json.dumps(v1_common_avg, indent=2))

    print("\n=== Step 4: Running inference demo on 6 val images ===")
    demo_imgs = [str(DATA_DIR / "images" / "val" / r["name"]) for r in val_recs[:6]]
    demo_res = v1_model.predict(
        source=demo_imgs,
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        project=str(RUNS_DIR),
        name="v1_demo",
        exist_ok=True,
        verbose=False,
    )
    demo_counts = {Path(r.path).name: len(r.boxes) for r in demo_res}
    print("Demo predictions:", demo_counts)

    report = {
        "model": "yolo26m.pt",
        "imgsz": 640,
        "epochs": 60,
        "seed": 42,
        "dataset": {
            "total_images": len(records),
            "train_images": len(train_recs),
            "val_images": len(val_recs),
            "train_boxes": sum(train_cls.values()),
            "val_boxes": sum(val_cls.values()),
            "boxes_lt20px_included": lt20_total,
            "train_classes": dict(train_cls),
            "val_classes": dict(val_cls),
            "val_image_names": [r["name"] for r in val_recs],
        },
        "v0_baseline_8common": v0_metrics,
        "v1_finetuned_all10": v1_metrics,
        "v1_finetuned_8common_avg": v1_common_avg,
        "best_weights": str(best_pt),
        "demo_dir": str(RUNS_DIR / "v1_demo"),
        "demo_box_counts": demo_counts,
    }
    (OUT / "v1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved report to:", OUT / "v1_report.json")


if __name__ == "__main__":
    main()
