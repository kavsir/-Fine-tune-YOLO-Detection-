"""Systematic optimization for M32 Phase 1 YOLO26 fine-tuning on visually audited team labels."""
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
import yaml
from ultralytics import YOLO

from run_v1 import CLASSES, CLASS_TO_ID, M32_TO_COCO, ROOT, OUT, RUNS_DIR, extract_metrics
from run_v1_exp import EXT_DIR, EXT_V0_DIR, common8_avg

AUDITED_DIR = OUT / "dataset_audited"
AUDITED_V0_DIR = OUT / "v0_audited_val"
CLEAN_XML_DIR = OUT / "cleaned_annotations"
REMAP_CLASSES = ["person" if c == "pedestrian" else c for c in CLASSES]


def load_audited_records():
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
    for xml_path in sorted(CLEAN_XML_DIR.glob("*_cleaned_annotations.xml")):
        root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
        imgs = root.findall("image")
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
                assert min(x2 - x1, y2 - y1) >= 20.0 - 1e-4, f"Found <20px box in cleaned XML: {name}"
                boxes.append((CLASS_TO_ID[lbl], ((x1 + x2) / 2.0) / w, ((y1 + y2) / 2.0) / h, (x2 - x1) / w, (y2 - y1) / h))
            records.append({"name": name, "part": part, "w": w, "h": h, "boxes": boxes, "bytes": sam_images[name]})
    assert len(records) == 120
    return records


def build_audited_dataset(records, val_names, coco_names):
    for d in (AUDITED_DIR, AUDITED_V0_DIR):
        if d.exists():
            shutil.rmtree(d)

    val_set = set(val_names)
    train_recs = [r for r in records if r["name"] not in val_set]
    val_recs = [r for r in records if r["name"] in val_set]
    assert len(train_recs) == 96 and len(val_recs) == 24
    assert {r["name"] for r in train_recs}.isdisjoint(val_set)

    for split, recs in (("train", train_recs), ("val", val_recs)):
        (AUDITED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (AUDITED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            (AUDITED_DIR / "images" / split / r["name"]).write_bytes(r["bytes"])
            lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in r["boxes"]]
            (AUDITED_DIR / "labels" / split / f"{Path(r['name']).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # Rare-class oversampled train list (strictly within the 96 train images).
    bal_paths = []
    for r in train_recs:
        cids = {cid for cid, *_ in r["boxes"]}
        if 5 in cids:  # train (only 2 images in train split)
            reps = 3
        elif cids & {1, 4, 6, 7}:  # rider, bus, motorcycle, bicycle
            reps = 2
        else:
            reps = 1
        img_abs = str((AUDITED_DIR / "images" / "train" / r["name"]).resolve())
        bal_paths.extend([img_abs] * reps)
    bal_txt = AUDITED_DIR / "train_balanced.txt"
    bal_txt.write_text("\n".join(bal_paths), encoding="utf-8")

    # Training YAML uses 'person' for class 0 so Ultralytics cls_remap transfers 8/10 pretrained COCO head rows.
    train_yaml = AUDITED_DIR / "data_remap8.yaml"
    train_yaml.write_text(
        yaml.safe_dump({
            "path": str(AUDITED_DIR),
            "train": "train_balanced.txt",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(REMAP_CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )

    # Canonical M32 eval YAML with 'pedestrian'
    eval_yaml = AUDITED_DIR / "data.yaml"
    eval_yaml.write_text(
        yaml.safe_dump({
            "path": str(AUDITED_DIR),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )

    # V0 COCO val mirror
    (AUDITED_V0_DIR / "images" / "val").mkdir(parents=True, exist_ok=True)
    (AUDITED_V0_DIR / "labels" / "val").mkdir(parents=True, exist_ok=True)
    for r in val_recs:
        (AUDITED_V0_DIR / "images" / "val" / r["name"]).write_bytes(r["bytes"])
        lines = [f"{M32_TO_COCO[cid]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in r["boxes"] if cid in M32_TO_COCO]
        (AUDITED_V0_DIR / "labels" / "val" / f"{Path(r['name']).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    v0_yaml = AUDITED_V0_DIR / "v0_coco_val.yaml"
    v0_yaml.write_text(
        yaml.safe_dump({
            "path": str(AUDITED_V0_DIR),
            "train": "images/val",
            "val": "images/val",
            "names": {int(k): v for k, v in coco_names.items()},
        }, sort_keys=False),
        encoding="utf-8",
    )
    return train_yaml, eval_yaml, v0_yaml, train_recs, val_recs, len(bal_paths)


def fix_ckpt_names_to_m32(src_pt, dst_pt):
    """Rename class 0 from 'person' back to canonical M32 'pedestrian' inside saved checkpoint."""
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        m = ckpt.get(key)
        if m is not None and hasattr(m, "names") and isinstance(m.names, dict) and 0 in m.names:
            m.names[0] = "pedestrian"
    torch.save(ckpt, dst_pt)
    check_names = YOLO(str(dst_pt)).names
    assert check_names[0] == "pedestrian" and len(check_names) == 10, check_names
    return dst_pt


def eval_ckpt(weight_path, yaml_path, imgsz, batch, name, class_map, augment=False):
    res = YOLO(str(weight_path)).val(
        data=str(yaml_path),
        split="val",
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=0,
        augment=augment,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    return extract_metrics(res, class_map)


def run_two_stage(tag, base_weights, train_yaml, eval_yaml, ext_yaml, imgsz, batch, s1_epochs=55, s2_epochs=35, s1_lr=0.001, s2_lr=0.00015):
    m32_map = {i: n for i, n in enumerate(CLASSES)}
    out = {}

    # Stage 1: Freeze backbone (freeze=10), train neck + head with 8/10 pretrained cls remap & balanced train
    s1_name = f"{tag}_s1"
    print(f"\n=== [{s1_name}] {base_weights.name} imgsz={imgsz} batch={batch} freeze=10 lr0={s1_lr} ===")
    YOLO(str(base_weights)).train(
        data=str(train_yaml),
        epochs=s1_epochs,
        patience=18,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=0,
        cache="ram",
        optimizer="AdamW",
        lr0=s1_lr,
        cos_lr=True,
        freeze=10,
        erasing=0.2,
        mixup=0.1,
        close_mosaic=12,
        seed=42,
        project=str(RUNS_DIR),
        name=s1_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    s1_best = RUNS_DIR / s1_name / "weights" / "best.pt"
    s1_m32 = RUNS_DIR / s1_name / "weights" / "best_m32.pt"
    fix_ckpt_names_to_m32(s1_best, s1_m32)
    s1_team = eval_ckpt(s1_m32, eval_yaml, imgsz, batch, f"{s1_name}_eval_team", m32_map)
    s1_ext = eval_ckpt(s1_m32, ext_yaml, imgsz, batch, f"{s1_name}_eval_ext", m32_map)
    out[s1_name] = {
        "weights": str(s1_m32),
        "imgsz": imgsz,
        "team_val_all10": s1_team,
        "team_val_8common_avg": common8_avg(s1_team),
        "ext200_val_all10": s1_ext,
        "ext200_val_8common_avg": common8_avg(s1_ext),
    }
    print(f"  {s1_name}: team10={s1_team['mAP50_95']} (mAP50={s1_team['mAP50']}) | ext200_10={s1_ext['mAP50_95']} (mAP50={s1_ext['mAP50']}, 8com={common8_avg(s1_ext)['mAP50_95']})")

    # Stage 2: Gentle full-network unfreeze from Stage 1 best.pt
    s2_name = f"{tag}_s2"
    print(f"\n=== [{s2_name}] unfreeze full from {s1_name} imgsz={imgsz} lr0={s2_lr} ===")
    YOLO(str(s1_best)).train(
        data=str(train_yaml),
        epochs=s2_epochs,
        patience=15,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=0,
        cache="ram",
        optimizer="AdamW",
        lr0=s2_lr,
        warmup_epochs=2.0,
        cos_lr=True,
        freeze=None,
        erasing=0.15,
        mixup=0.05,
        close_mosaic=10,
        seed=42,
        project=str(RUNS_DIR),
        name=s2_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    s2_best = RUNS_DIR / s2_name / "weights" / "best.pt"
    s2_m32 = RUNS_DIR / s2_name / "weights" / "best_m32.pt"
    fix_ckpt_names_to_m32(s2_best, s2_m32)
    s2_team = eval_ckpt(s2_m32, eval_yaml, imgsz, batch, f"{s2_name}_eval_team", m32_map)
    s2_ext = eval_ckpt(s2_m32, ext_yaml, imgsz, batch, f"{s2_name}_eval_ext", m32_map)
    out[s2_name] = {
        "weights": str(s2_m32),
        "imgsz": imgsz,
        "team_val_all10": s2_team,
        "team_val_8common_avg": common8_avg(s2_team),
        "ext200_val_all10": s2_ext,
        "ext200_val_8common_avg": common8_avg(s2_ext),
    }
    print(f"  {s2_name}: team10={s2_team['mAP50_95']} (mAP50={s2_team['mAP50']}) | ext200_10={s2_ext['mAP50_95']} (mAP50={s2_ext['mAP50']}, 8com={common8_avg(s2_ext)['mAP50_95']})")
    return out


def main():
    v1_prev = json.loads((OUT / "v1_report.json").read_text(encoding="utf-8"))
    val_names = v1_prev["dataset"]["val_image_names"]

    y26m = ROOT / "yolo26m.pt"
    y26l = ROOT / "yolo26l.pt"
    base_m = YOLO(str(y26m))
    coco_to_m32 = {coco_id: CLASSES[m32_id] for m32_id, coco_id in M32_TO_COCO.items()}

    records = load_audited_records()
    train_yaml, eval_yaml, v0_yaml, train_recs, val_recs, bal_len = build_audited_dataset(records, val_names, base_m.names)
    ext_yaml = EXT_DIR / "data.yaml"
    ext_v0_yaml = EXT_V0_DIR / "v0_coco_val.yaml"
    assert ext_yaml.exists() and ext_v0_yaml.exists(), "Run run_v1_exp.py first to build ext_bdd_val200"

    train_cls = Counter(CLASSES[cid] for r in train_recs for cid, *_ in r["boxes"])
    val_cls = Counter(CLASSES[cid] for r in val_recs for cid, *_ in r["boxes"])
    print(f"Audited dataset: train=96 imgs ({sum(train_cls.values())} boxes, balanced list={bal_len}), val=24 imgs ({sum(val_cls.values())} boxes)")
    print("Train classes:", dict(train_cls))
    print("Val classes:", dict(val_cls))

    report = {
        "dataset": {
            "train_images": 96,
            "train_boxes": sum(train_cls.values()),
            "balanced_train_entries": bal_len,
            "val_images": 24,
            "val_boxes": sum(val_cls.values()),
            "train_classes": dict(train_cls),
            "val_classes": dict(val_cls),
        },
        "baselines": {},
        "candidates": {},
    }

    # Evaluate V0 pretrained baselines fairly on audited 24 team val + ext200
    for tag, wpath, sz, bsz in (
        ("V0_y26m_640", y26m, 640, 8),
        ("V0_y26m_960", y26m, 960, 8),
        ("V0_y26m_1280", y26m, 1280, 4),
        ("V0_y26l_960", y26l, 960, 6),
    ):
        tm = eval_ckpt(wpath, v0_yaml, sz, bsz, f"opt_{tag}_team", coco_to_m32)
        em = eval_ckpt(wpath, ext_v0_yaml, sz, bsz, f"opt_{tag}_ext", coco_to_m32)
        report["baselines"][tag] = {"imgsz": sz, "team_val_8common": tm, "ext200_val_8common": em}
        print(f"Baseline {tag}: team8={tm['mAP50_95']} (mAP50={tm['mAP50']}) | ext200_8={em['mAP50_95']} (mAP50={em['mAP50']})")

    # Run systematic optimization ladder
    for res_dict in (
        run_two_stage("Opt_y26m_960", y26m, train_yaml, eval_yaml, ext_yaml, imgsz=960, batch=8, s1_epochs=55, s2_epochs=35, s1_lr=0.001, s2_lr=0.00015),
        run_two_stage("Opt_y26m_1280", y26m, train_yaml, eval_yaml, ext_yaml, imgsz=1280, batch=4, s1_epochs=50, s2_epochs=30, s1_lr=0.001, s2_lr=0.00012),
        run_two_stage("Opt_y26l_960", y26l, train_yaml, eval_yaml, ext_yaml, imgsz=960, batch=6, s1_epochs=50, s2_epochs=30, s1_lr=0.001, s2_lr=0.00012),
    ):
        report["candidates"].update(res_dict)

    # Pick winner by combined generalization score: 0.5 * team_val_all10 mAP50-95 + 0.5 * ext200_val_all10 mAP50-95
    best_name, best_info = max(
        report["candidates"].items(),
        key=lambda kv: 0.5 * kv[1]["team_val_all10"]["mAP50_95"] + 0.5 * kv[1]["ext200_val_all10"]["mAP50_95"],
    )
    final_pt = OUT / "M32_best_yolo26.pt"
    shutil.copy2(best_info["weights"], final_pt)
    report["winner"] = {
        "name": best_name,
        "imgsz": best_info["imgsz"],
        "weights": str(final_pt),
        "team_val_all10_mAP50_95": best_info["team_val_all10"]["mAP50_95"],
        "ext200_val_all10_mAP50_95": best_info["ext200_val_all10"]["mAP50_95"],
    }

    # Also test TTA (augment=True) on winner
    m32_map = {i: n for i, n in enumerate(CLASSES)}
    tta_team = eval_ckpt(final_pt, eval_yaml, best_info["imgsz"], 4, f"{best_name}_tta_team", m32_map, augment=True)
    tta_ext = eval_ckpt(final_pt, ext_yaml, best_info["imgsz"], 4, f"{best_name}_tta_ext", m32_map, augment=True)
    report["winner_tta"] = {"team_val_all10": tta_team, "ext200_val_all10": tta_ext}
    print(f"\nWINNER: {best_name} -> {final_pt}")
    print(f"  Standard: team10={best_info['team_val_all10']['mAP50_95']} | ext200_10={best_info['ext200_val_all10']['mAP50_95']}")
    print(f"  TTA:      team10={tta_team['mAP50_95']} | ext200_10={tta_ext['mAP50_95']}")

    (OUT / "v1_opt_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", OUT / "v1_opt_report.json")


if __name__ == "__main__":
    main()
