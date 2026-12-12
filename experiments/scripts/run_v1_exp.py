"""Controlled ablations for M32 YOLO26m V1: >=20px cleanup, freeze=10, imgsz=960, plus 200-image external BDD100K val check."""
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

from run_v1 import (
    CLASSES,
    M32_TO_COCO,
    ROOT,
    OUT,
    RUNS_DIR,
    extract_metrics,
    load_team_dataset,
    stratified_split,
)

CLEAN_DIR = OUT / "dataset_clean20"
CLEAN_V0_DIR = OUT / "v0_clean20_val"
EXT_DIR = OUT / "ext_bdd_val200"
EXT_V0_DIR = OUT / "ext_bdd_val200_v0"


def filter_ge20(recs):
    out = []
    for r in recs:
        kept = [b for b in r["boxes"] if not b[5]]
        out.append({**r, "boxes": kept})
    return out


def write_dataset(base_dir, v0_dir, train_recs, val_recs, coco_names):
    for d in (base_dir, v0_dir):
        if d.exists():
            shutil.rmtree(d)

    for split, recs in (("train", train_recs), ("val", val_recs)):
        (base_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (base_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            (base_dir / "images" / split / r["name"]).write_bytes(r["bytes"])
            lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh, _ in r["boxes"]]
            (base_dir / "labels" / split / (Path(r["name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    data_yaml = base_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({
            "path": str(base_dir),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )

    (v0_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (v0_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    for r in val_recs:
        (v0_dir / "images" / "val" / r["name"]).write_bytes(r["bytes"])
        lines = [
            f"{M32_TO_COCO[cid]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            for cid, cx, cy, bw, bh, _ in r["boxes"]
            if cid in M32_TO_COCO
        ]
        (v0_dir / "labels" / "val" / (Path(r["name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    v0_yaml = v0_dir / "v0_coco_val.yaml"
    v0_yaml.write_text(
        yaml.safe_dump({
            "path": str(v0_dir),
            "train": "images/val",
            "val": "images/val",
            "names": {int(k): v for k, v in coco_names.items()},
        }, sort_keys=False),
        encoding="utf-8",
    )
    return data_yaml, v0_yaml


def build_external_bdd_val(coco_names, n_images=200):
    """Extract first n_images from M32_BDD100K_5000_YOLO.zip/val (filtered >=20px on 1280x720)."""
    for d in (EXT_DIR, EXT_V0_DIR):
        if d.exists():
            shutil.rmtree(d)
        (d / "images" / "val").mkdir(parents=True, exist_ok=True)
        (d / "labels" / "val").mkdir(parents=True, exist_ok=True)

    cls_counts = Counter()
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as z:
        val_imgs = sorted(n for n in z.namelist() if n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg"))[:n_images]
        assert len(val_imgs) == n_images
        for img_entry in val_imgs:
            name = Path(img_entry).name
            stem = Path(name).stem
            img_bytes = z.read(img_entry)
            lbl_entry = f"bdd100k-m32-5k/labels/val/{stem}.txt"
            raw_lines = z.read(lbl_entry).decode("utf-8").splitlines()
            m32_lines, coco_lines = [], []
            for line in raw_lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                # BDD100K images are 1280x720; enforce >=20px on both sides to match M32 guideline.
                if bw * 1280.0 < 20.0 or bh * 720.0 < 20.0:
                    continue
                cls_counts[CLASSES[cid]] += 1
                m32_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if cid in M32_TO_COCO:
                    coco_lines.append(f"{M32_TO_COCO[cid]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            for d, lines in ((EXT_DIR, m32_lines), (EXT_V0_DIR, coco_lines)):
                (d / "images" / "val" / name).write_bytes(img_bytes)
                (d / "labels" / "val" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    ext_yaml = EXT_DIR / "data.yaml"
    ext_yaml.write_text(
        yaml.safe_dump({
            "path": str(EXT_DIR),
            "train": "images/val",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )
    ext_v0_yaml = EXT_V0_DIR / "v0_coco_val.yaml"
    ext_v0_yaml.write_text(
        yaml.safe_dump({
            "path": str(EXT_V0_DIR),
            "train": "images/val",
            "val": "images/val",
            "names": {int(k): v for k, v in coco_names.items()},
        }, sort_keys=False),
        encoding="utf-8",
    )
    return ext_yaml, ext_v0_yaml, dict(cls_counts)


def common8_avg(m32_metrics):
    common = [CLASSES[m32_id] for m32_id in M32_TO_COCO if CLASSES[m32_id] in m32_metrics["per_class"]]
    return {
        k: round(sum(m32_metrics["per_class"][c][k] for c in common) / len(common), 4)
        for k in ("mAP50_95", "mAP50", "precision", "recall")
    }


def eval_model(weight_path, yaml_path, imgsz, name, class_map):
    res = YOLO(str(weight_path)).val(
        data=str(yaml_path),
        split="val",
        imgsz=imgsz,
        batch=8,
        device=0,
        workers=0,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    return extract_metrics(res, class_map)


def main():
    weights = ROOT / "yolo26m.pt"
    base_model = YOLO(str(weights))
    coco_to_m32 = {coco_id: CLASSES[m32_id] for m32_id, coco_id in M32_TO_COCO.items()}
    m32_map = {i: n for i, n in enumerate(CLASSES)}

    records = load_team_dataset()
    train_raw, val_raw = stratified_split(records, val_per_part=6, seed=42)
    train_clean, val_clean = filter_ge20(train_raw), filter_ge20(val_raw)
    clean_yaml, clean_v0_yaml = write_dataset(CLEAN_DIR, CLEAN_V0_DIR, train_clean, val_clean, base_model.names)
    ext_yaml, ext_v0_yaml, ext_cls = build_external_bdd_val(base_model.names, n_images=200)

    train_boxes = sum(len(r["boxes"]) for r in train_clean)
    val_boxes = sum(len(r["boxes"]) for r in val_clean)
    print(f"Clean >=20px dataset: train=96 imgs ({train_boxes} boxes), val=24 imgs ({val_boxes} boxes)")
    print(f"External BDD100K val (>=20px): 200 imgs ({sum(ext_cls.values())} boxes), classes={ext_cls}")

    results = {
        "clean_dataset": {"train_images": 96, "train_boxes": train_boxes, "val_images": 24, "val_boxes": val_boxes},
        "external_bdd_val200": {"images": 200, "boxes": sum(ext_cls.values()), "classes": ext_cls},
        "experiments": {},
    }

    # V0 baselines at 640 and 960 on clean 24 team val + 200 external val
    for sz in (640, 960):
        v0_team = eval_model(weights, clean_v0_yaml, sz, f"exp_v0_team_{sz}", coco_to_m32)
        v0_ext = eval_model(weights, ext_v0_yaml, sz, f"exp_v0_ext_{sz}", coco_to_m32)
        results["experiments"][f"V0_pretrained_{sz}"] = {
            "team_val_8common": v0_team,
            "ext200_val_8common": v0_ext,
        }
        print(f"V0@{sz}: team8 mAP50-95={v0_team['mAP50_95']} | ext200_8 mAP50-95={v0_ext['mAP50_95']}")

    # Three controlled V1 fine-tune runs on the exact same cleaned >=20px split
    configs = [
        ("V1_clean20_640", dict(imgsz=640, freeze=None, epochs=50, lr0=0.0005)),
        ("V1_freeze10_640", dict(imgsz=640, freeze=10, epochs=50, lr0=0.001)),
        ("V1_freeze10_960", dict(imgsz=960, freeze=10, epochs=50, lr0=0.001)),
    ]

    for exp_name, cfg in configs:
        print(f"\n=== Training {exp_name}: {cfg} ===")
        model = YOLO(str(weights))
        model.train(
            data=str(clean_yaml),
            epochs=cfg["epochs"],
            patience=15,
            imgsz=cfg["imgsz"],
            batch=8,
            device=0,
            workers=0,
            cache="ram",
            optimizer="AdamW",
            lr0=cfg["lr0"],
            cos_lr=True,
            freeze=cfg["freeze"],
            seed=42,
            project=str(RUNS_DIR),
            name=exp_name,
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        best_pt = RUNS_DIR / exp_name / "weights" / "best.pt"
        assert best_pt.exists(), f"Missing {best_pt}"
        team_m = eval_model(best_pt, clean_yaml, cfg["imgsz"], f"{exp_name}_eval_team", m32_map)
        ext_m = eval_model(best_pt, ext_yaml, cfg["imgsz"], f"{exp_name}_eval_ext", m32_map)
        results["experiments"][exp_name] = {
            "config": cfg,
            "weights": str(best_pt),
            "team_val_all10": team_m,
            "team_val_8common_avg": common8_avg(team_m),
            "ext200_val_all10": ext_m,
            "ext200_val_8common_avg": common8_avg(ext_m),
        }
        print(
            f"{exp_name}: team10 mAP50-95={team_m['mAP50_95']} (8common={common8_avg(team_m)['mAP50_95']}) | "
            f"ext200_10 mAP50-95={ext_m['mAP50_95']} (8common={common8_avg(ext_m)['mAP50_95']})"
        )

    out_path = OUT / "v1_ablation_report.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved ablation report to:", out_path)


if __name__ == "__main__":
    main()
