"""M32 V9 (Option 1): Full Phase 4 Dataset (4,400 GT) + YOLO26l@960 (RFS + Focaler-Inner-CIoU + EFL + WiSE-FT Soup) + WBF + Per-Class Thresholds."""
import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

from run_norcal_wbf_eval import (
    WEAK_CLASSES,
    evaluate_operating_point,
    filter_gts_single_class,
    filter_preds_single_class,
)
from run_plan_b_rtdetr_wbf import (
    CLASSES,
    draw_panel,
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
    wbf_per_image,
)
from run_v5_idea1 import (
    extract_metrics,
    install_focaler_inner_ciou,
    make_soup,
    rename_ckpt_to_m32,
    verify_focaler_inner_ciou,
)
from run_v6_decoupled_ltod import EqualizedFocalLoss, patch_v8_cls_loss

RAW_DRIVE = ROOT / "Phase3_Submissions" / "raw_drive"
BDD_ZIP = ROOT / "M32_BDD100K_5000_YOLO.zip"
RARE400_IMGS = ROOT / "Phase4_Audit_And_AddData" / "03_Data_BoSung_400_LopYeu_BDD70k" / "images"

DS_V3 = PILOT / "v3_dataset"
DS_V9 = PILOT / "v9_p4_dataset"
RUNS_V9 = PILOT / "runs_v9"

V8_BEST_PT = PILOT / "M32_V8_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
V9_BEST_PT = PILOT / "M32_V9_best_yolo26l.pt"
REPORT_V9 = PILOT / "v9_phase4_p1_report.json"
DEMO_V9 = PILOT / "final_demo_v9"

YAML_RFS = DS_V9 / "m32_v9_rfs.yaml"
YAML_CLEAN = DS_V9 / "m32_v9_clean.yaml"
YAML_TEST_V2 = DS_V9 / "m32_v9_test_v2.yaml"
SUMMARY_JSON = DS_V9 / "dataset_summary.json"

CLS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def read_p4_zip_xml(zip_path: Path):
    """Parse CVAT annotations.xml from a Phase 4 ZIP into {image_name: (w, h, yolo_lines)}."""
    out = {}
    kept_boxes = 0
    dropped_small = 0
    with zipfile.ZipFile(zip_path) as zf:
        xnames = sorted([n for n in zf.namelist() if n.lower().endswith(".xml")], key=len)
        rt = ET.fromstring(zf.read(xnames[0]))
    for im in rt.findall("image"):
        nm = os.path.basename(im.attrib["name"])
        w = float(im.attrib.get("width", 1280.0))
        h = float(im.attrib.get("height", 720.0))
        lines = []
        for bx in im.findall("box"):
            lbl = bx.attrib.get("label", "")
            if lbl not in CLS_TO_ID:
                continue
            xtl = max(0.0, min(w, float(bx.attrib["xtl"])))
            ytl = max(0.0, min(h, float(bx.attrib["ytl"])))
            xbr = max(0.0, min(w, float(bx.attrib["xbr"])))
            ybr = max(0.0, min(h, float(bx.attrib["ybr"])))
            bw = xbr - xtl
            bh = ybr - ytl
            if bw <= 0.0 or bh <= 0.0 or min(round(bw, 2), round(bh, 2)) < 20.0:
                dropped_small += 1
                continue
            xc = ((xtl + xbr) * 0.5) / w
            yc = ((ytl + ybr) * 0.5) / h
            lines.append(f"{CLS_TO_ID[lbl]} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}")
            kept_boxes += 1
        out[nm] = (w, h, lines)
    return out, kept_boxes, dropped_small


def count_yolo_dir(lbl_dir: Path, stems: list[str] | None = None):
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    files = [lbl_dir / f"{s}.txt" for s in stems] if stems is not None else sorted(lbl_dir.glob("*.txt"))
    for p in files:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            ps = ln.split()
            if len(ps) == 5:
                counts[int(ps[0])] += 1
    return {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}, counts


def write_yaml(path: Path, train_ref: str, val_ref: str = "images/val", test_ref: str | None = "images/test"):
    lines = [f"path: {DS_V9.as_posix()}", f"train: {train_ref}", f"val: {val_ref}"]
    if test_ref:
        lines.append(f"test: {test_ref}")
    lines.append("names:")
    lines.extend(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_unit_checks(clean_counts: np.ndarray):
    """CPU unit checks for Focaler-Inner-CIoU and EqualizedFocalLoss."""
    verify_focaler_inner_ciou()
    torch.manual_seed(42)
    pred = torch.zeros(2, 16, len(CLASSES), requires_grad=True)
    with torch.no_grad():
        pred[0, 0, 5] = -4.6
        pred[0, 1, 5] = 0.0
    targ = torch.zeros(2, 16, len(CLASSES))
    targ[1, 2, 2] = 0.85
    targ[1, 3, 5] = 0.90
    efl = EqualizedFocalLoss(train_counts=clean_counts, num_classes=len(CLASSES), gamma_b=1.5, scale_factor=2.5, device="cpu")
    out = efl(pred, targ)
    assert out.shape == (2, 16, len(CLASSES)) and torch.isfinite(out).all()
    out.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    gamma_j, _ = efl._compute_gamma_and_weight()
    assert float(gamma_j[5]) > float(gamma_j[2]), f"Rare train gamma {gamma_j[5]} <= car {gamma_j[2]}"
    print(f"[CPU TEST PASS] EqualizedFocalLoss gamma[train]={gamma_j[5]:.3f} > gamma[car]={gamma_j[2]:.3f}, grad_norm={pred.grad.norm():.4f}")


def stage_build():
    print("\n=== STAGE BUILD: ASSEMBLING CLEAN PHASE 4 DATASET (v9_p4_dataset) ===")
    if DS_V9.exists():
        shutil.rmtree(DS_V9)
    for sub in ["images/train", "images/val", "images/test", "images/test_v2", "labels/train", "labels/val", "labels/test", "labels/test_v2"]:
        (DS_V9 / sub).mkdir(parents=True, exist_ok=True)

    # 1. Copy base V3 train, val, test
    for sp in ["train", "val", "test"]:
        for p in sorted((DS_V3 / "images" / sp).glob("*.jpg")):
            shutil.copy2(p, DS_V9 / "images" / sp / p.name)
        for p in sorted((DS_V3 / "labels" / sp).glob("*.txt")):
            shutil.copy2(p, DS_V9 / "labels" / sp / p.name)
    for p in sorted((DS_V3 / "images" / "test").glob("*.jpg")):
        shutil.copy2(p, DS_V9 / "images" / "test_v2" / p.name)
    for p in sorted((DS_V3 / "labels" / "test").glob("*.txt")):
        shutil.copy2(p, DS_V9 / "labels" / "test_v2" / p.name)

    v3_counts_dict, _ = count_yolo_dir(DS_V9 / "labels" / "train")

    # 2. Apply P4_AuditGT (320) & P4_Test300v2 (83)
    audit_imgs = 0
    for zp in sorted(RAW_DRIVE.rglob("P4_AuditGT_*_done.zip")):
        mp, _, drp = read_p4_zip_xml(zp)
        for nm, (_, _, lines) in mp.items():
            assert (DS_V9 / "images" / "train" / nm).exists(), f"Missing AuditGT train image: {nm}"
            (DS_V9 / "labels" / "train" / f"{Path(nm).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            audit_imgs += 1

    test_v2_imgs = 0
    for zp in sorted(RAW_DRIVE.rglob("P4_Test300v2_*_done.zip")):
        mp, _, drp = read_p4_zip_xml(zp)
        for nm, (_, _, lines) in mp.items():
            assert (DS_V9 / "images" / "test_v2" / nm).exists(), f"Missing Test_300v2 image: {nm}"
            (DS_V9 / "labels" / "test_v2" / f"{Path(nm).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            test_v2_imgs += 1

    # 3. Extract P4_Add845 images from BDD5k + write labels
    add845_map = {}
    for zp in sorted(RAW_DRIVE.rglob("P4_Add845_*_done.zip")):
        mp, _, _ = read_p4_zip_xml(zp)
        add845_map.update(mp)

    ext1000_names = set()
    with zipfile.ZipFile(BDD_ZIP) as bz:
        bdd_train_idx = {}
        for n in bz.namelist():
            if n.startswith("bdd100k-m32-5k/images/train/") and n.endswith(".jpg"):
                bdd_train_idx[os.path.basename(n)] = n
            elif n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg"):
                ext1000_names.add(os.path.basename(n))
        for nm, (_, _, lines) in add845_map.items():
            assert nm in bdd_train_idx, f"Add845 image missing from BDD5k train: {nm}"
            assert not (DS_V9 / "images" / "train" / nm).exists(), f"Duplicate train image in Add845: {nm}"
            (DS_V9 / "images" / "train" / nm).write_bytes(bz.read(bdd_train_idx[nm]))
            (DS_V9 / "labels" / "train" / f"{Path(nm).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # 4. Copy P4_Rare400 images + write labels (excluding any overlap with val/test/ext1000)
    val_names = {p.name for p in (DS_V9 / "images" / "val").glob("*.jpg")}
    test_names = {p.name for p in (DS_V9 / "images" / "test").glob("*.jpg")}
    rare400_map = {}
    for zp in sorted(RAW_DRIVE.rglob("P4_Rare400_*_done.zip")):
        mp, _, _ = read_p4_zip_xml(zp)
        rare400_map.update(mp)

    rare_added = 0
    rare_dropped_leak = []
    for nm, (xw, xh, lines) in rare400_map.items():
        if nm in val_names or nm in test_names or nm in ext1000_names:
            rare_dropped_leak.append(nm)
            continue
        src_jpg = RARE400_IMGS / nm
        assert src_jpg.exists(), f"Rare400 jpg missing on disk: {src_jpg}"
        assert not (DS_V9 / "images" / "train" / nm).exists(), f"Duplicate Rare400 image: {nm}"
        with Image.open(src_jpg) as pim:
            pw, ph = pim.size
            assert abs(pw - xw) < 2 and abs(ph - xh) < 2, f"Size mismatch {nm}: disk=({pw},{ph}) vs xml=({xw},{xh})"
        shutil.copy2(src_jpg, DS_V9 / "images" / "train" / nm)
        (DS_V9 / "labels" / "train" / f"{Path(nm).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        rare_added += 1

    assert len(rare_dropped_leak) <= 10, f"Too many Rare400 overlaps with val/test/ext1000: {rare_dropped_leak}"

    # 5. Hard Leakage Assertions
    train_imgs = sorted((DS_V9 / "images" / "train").glob("*.jpg"))
    train_names = {p.name for p in train_imgs}
    assert len(train_names & val_names) == 0, "Leakage: train intersects Val_300"
    assert len(train_names & test_names) == 0, "Leakage: train intersects Test_300"
    assert len(train_names & ext1000_names) == 0, "Leakage: train intersects ext1000"
    if not rare_dropped_leak:
        assert len(train_imgs) == 4400, f"Expected 4400 train images, got {len(train_imgs)}"

    # 6. LVIS Repeat Factor Sampling (t=0.04, cap r_i <= 4)
    n_train = len(train_imgs)
    img_cls_sets = {}
    cls_img_freq = np.zeros(len(CLASSES), dtype=np.int64)
    for p in train_imgs:
        lp = DS_V9 / "labels" / "train" / f"{p.stem}.txt"
        cids = {int(ln.split()[0]) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()}
        img_cls_sets[p] = cids
        for c in cids:
            cls_img_freq[c] += 1

    t_rfs = 0.04
    r_c = {i: max(1.0, math.sqrt(t_rfs / max(1e-9, cls_img_freq[i] / n_train))) for i in range(len(CLASSES))}
    rfs_entries = []
    rep_hist = Counter()
    rfs_stems = []
    for p in train_imgs:
        cids = img_cls_sets[p]
        r_i = min(4, max(1, math.ceil(max((r_c[c] for c in cids), default=1.0))))
        rep_hist[r_i] += 1
        rfs_entries.extend([p.as_posix()] * r_i)
        rfs_stems.extend([p.stem] * r_i)

    rng = random.Random(42)
    rng.shuffle(rfs_entries)
    clean_entries = [p.as_posix() for p in train_imgs]

    (DS_V9 / "train_clean.txt").write_text("\n".join(clean_entries) + "\n", encoding="utf-8")
    (DS_V9 / "train_rfs.txt").write_text("\n".join(rfs_entries) + "\n", encoding="utf-8")
    write_yaml(YAML_RFS, (DS_V9 / "train_rfs.txt").as_posix())
    write_yaml(YAML_CLEAN, (DS_V9 / "train_clean.txt").as_posix())
    write_yaml(YAML_TEST_V2, (DS_V9 / "train_clean.txt").as_posix(), val_ref="images/test_v2", test_ref="images/test")

    clean_counts_dict, clean_counts_arr = count_yolo_dir(DS_V9 / "labels" / "train")
    rfs_counts_dict, _ = count_yolo_dir(DS_V9 / "labels" / "train", stems=rfs_stems)

    summary = {
        "train_images": n_train,
        "audit_gt_updated": audit_imgs,
        "test_v2_updated": test_v2_imgs,
        "add845_added": len(add845_map),
        "rare400_added": rare_added,
        "rare400_dropped_leak": rare_dropped_leak,
        "val_images": len(val_names),
        "test_images": len(test_names),
        "rfs_threshold_t": t_rfs,
        "rfs_class_factors": {CLASSES[i]: round(r_c[i], 3) for i in range(len(CLASSES))},
        "rfs_repeat_hist": {str(k): int(v) for k, v in sorted(rep_hist.items())},
        "rfs_total_entries": len(rfs_entries),
        "counts_v3_3155": v3_counts_dict,
        "counts_v9_clean": clean_counts_dict,
        "counts_v9_rfs": rfs_counts_dict,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dataset built: {n_train} train imgs -> RFS {len(rfs_entries)} entries | rare dropped={len(rare_dropped_leak)}")
    print("  V3  rare:", {c: v3_counts_dict[c] for c in WEAK_CLASSES})
    print("  V9  rare:", {c: clean_counts_dict[c] for c in WEAK_CLASSES})
    print("  RFS rare:", {c: rfs_counts_dict[c] for c in WEAK_CLASSES})
    run_unit_checks(clean_counts_arr)
    return summary


def stage_train():
    print("\n=== STAGE TRAIN: YOLO26l@960 (S1 RFS+Focaler -> S2 Clean+EFL -> WiSE-FT Soup) ===")
    assert V8_BEST_PT.exists() and SUMMARY_JSON.exists(), "Run --stage build first"
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    clean_counts_arr = np.array([summary["counts_v9_clean"][c] for c in CLASSES], dtype=np.int64)

    install_focaler_inner_ciou()

    # S1: RFS + Focaler-Inner-CIoU warm-started from M32_V8_best_yolo26.pt
    s1_best = RUNS_V9 / "V9_y26l_S1_rfs" / "weights" / "best.pt"
    if s1_best.exists():
        print(f"[REUSE] Found S1 checkpoint: {s1_best}")
    else:
        m1 = YOLO(str(V8_BEST_PT))
        m1.train(
            data=str(YAML_RFS),
            imgsz=960,
            epochs=16,
            patience=6,
            batch=4,
            nbs=32,
            device=0,
            workers=0,
            cache=False,
            amp=True,
            optimizer="MuSGD",
            lr0=0.0025,
            lrf=0.05,
            cos_lr=True,
            warmup_epochs=1.5,
            multi_scale=0.10,
            mosaic=1.0,
            mixup=0.10,
            copy_paste=0.10,
            erasing=0.10,
            close_mosaic=6,
            seed=42,
            project=str(RUNS_V9),
            name="V9_y26l_S1_rfs",
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        del m1
        gc.collect()
        torch.cuda.empty_cache()

    # S2: Clean 4,400 GT + Equalized Focal Loss
    s2_best = RUNS_V9 / "V9_y26l_S2_efl" / "weights" / "best.pt"
    if s2_best.exists():
        print(f"[REUSE] Found S2 checkpoint: {s2_best}")
    else:
        with patch_v8_cls_loss(lambda dev: EqualizedFocalLoss(clean_counts_arr, num_classes=len(CLASSES), gamma_b=1.5, scale_factor=2.5, device=dev)):
            m2 = YOLO(str(s1_best))
            m2.train(
                data=str(YAML_CLEAN),
                imgsz=960,
                epochs=6,
                patience=4,
                batch=4,
                nbs=32,
                device=0,
                workers=0,
                cache=False,
                amp=True,
                optimizer="MuSGD",
                lr0=0.0008,
                lrf=0.05,
                cls=1.0,
                cos_lr=True,
                warmup_epochs=1.0,
                mosaic=0.4,
                mixup=0.0,
                copy_paste=0.0,
                close_mosaic=3,
                seed=43,
                project=str(RUNS_V9),
                name="V9_y26l_S2_efl",
                exist_ok=True,
                plots=True,
                verbose=False,
            )
        del m2
        gc.collect()
        torch.cuda.empty_cache()

    # WiSE-FT Model Soup selection STRICTLY on Val_300
    soup_dir = RUNS_V9 / "soups"
    soup_dir.mkdir(parents=True, exist_ok=True)
    candidates = [("V9_S1_rfs", s1_best), ("V9_S2_efl", s2_best)]
    for alpha, tag in [(0.3, "V9_soup30"), (0.5, "V9_soup50"), (0.7, "V9_soup70")]:
        sp_pt = soup_dir / f"{tag}.pt"
        make_soup(s1_best, s2_best, alpha=alpha, out_pt=sp_pt)
        candidates.append((tag, sp_pt))

    soup_val = {}
    best_tag, best_pt, best_score = None, None, -1.0
    print("\n=== WiSE-FT SOUP SELECTION ON Val_300 ===")
    for tag, pt in candidates:
        m = YOLO(str(pt))
        res = m.val(data=str(YAML_CLEAN), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        soup_val[tag] = met
        rare_s = {k: met["per_class"][k]["mAP50_95"] for k in WEAK_CLASSES if k in met["per_class"]}
        print(f"  {tag:<12} | Val_300={met['mAP50_95']:.4f} / {met['mAP50']:.4f} | rare={rare_s}")
        if met["mAP50_95"] > best_score:
            best_score = met["mAP50_95"]
            best_tag, best_pt = tag, pt
        del m
        gc.collect()
        torch.cuda.empty_cache()

    rename_ckpt_to_m32(best_pt, V9_BEST_PT)
    train_meta = {"soup_val300": soup_val, "winner_tag": best_tag, "winner_val300_map50_95": best_score}
    (RUNS_V9 / "train_summary.json").write_text(json.dumps(train_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f">>> SAVED BEST V9 WEIGHT: {V9_BEST_PT} ({best_tag}, Val_300={best_score:.4f})")
    return train_meta


def build_ext1000_v9():
    ext_dir = DS_V9 / "ext1000_tmp"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    (ext_dir / "images").mkdir(parents=True)
    (ext_dir / "labels").mkdir(parents=True)
    with zipfile.ZipFile(BDD_ZIP) as dz:
        for n in dz.namelist():
            if n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg"):
                im = Path(n).name
                stem = Path(im).stem
                (ext_dir / "images" / im).write_bytes(dz.read(n))
                lbl_path = f"bdd100k-m32-5k/labels/val/{stem}.txt"
                l10 = []
                if lbl_path in dz.namelist():
                    for line in dz.read(lbl_path).decode("utf-8").splitlines():
                        ps = line.split()
                        if len(ps) != 5:
                            continue
                        if min(round(float(ps[3]) * 1280.0, 2), round(float(ps[4]) * 720.0, 2)) < 20.0:
                            continue
                        l10.append(line)
                (ext_dir / "labels" / f"{stem}.txt").write_text("\n".join(l10), encoding="utf-8")
    y10 = ext_dir / "ext1000_10.yaml"
    y10.write_text(f"path: {ext_dir.as_posix()}\ntrain: images\nval: images\nnames:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n", encoding="utf-8")
    return y10, ext_dir


def stage_eval():
    print("\n=== STAGE EVAL: 4-BENCHMARK EVAL + WBF + VAL-TUNED PER-CLASS THRESHOLDS + DEMOS ===")
    assert V9_BEST_PT.exists() and V8_BEST_PT.exists() and RTDETR_PT.exists()
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    train_meta = json.loads((RUNS_V9 / "train_summary.json").read_text(encoding="utf-8")) if (RUNS_V9 / "train_summary.json").exists() else {}
    rt_imgsz = 800
    if (PILOT / "plan_b_rtdetr_wbf_report.json").exists():
        rt_imgsz = int(json.loads((PILOT / "plan_b_rtdetr_wbf_report.json").read_text(encoding="utf-8")).get("rtdetr_imgsz", 800))

    ext_dir = None
    try:
        y_ext, ext_dir = build_ext1000_v9()
        splits = [
            ("val_300", YAML_CLEAN, "val", DS_V9 / "images" / "val", DS_V9 / "labels" / "val"),
            ("test_300", YAML_CLEAN, "test", DS_V9 / "images" / "test", DS_V9 / "labels" / "test"),
            ("test_300_v2", YAML_TEST_V2, "val", DS_V9 / "images" / "test_v2", DS_V9 / "labels" / "test_v2"),
            ("ext1000", y_ext, "val", ext_dir / "images", ext_dir / "labels"),
        ]
        stems_by_sp, gts_by_sp = {}, {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_sp[sp_key] = stems
            gts_by_sp[sp_key] = load_gt_labels(lbl_dir, stems)

        preds = {}
        off_metrics = {}
        models_spec = [
            ("V9_y26l", YOLO(str(V9_BEST_PT)), 960, False),
            ("V8_LightCP", YOLO(str(V8_BEST_PT)), 960, False),
            ("RTDETR_L", RTDETR(str(RTDETR_PT)), rt_imgsz, True),
        ]
        for mname, mobj, isz, is_rt in models_spec:
            preds[mname], off_metrics[mname] = {}, {}
            for sp_key, y_path, sp_arg, _, _ in splits:
                pd, om = val_and_collect_predictions(mobj, y_path, sp_arg, isz, stems_by_sp[sp_key], is_rtdetr=is_rt)
                preds[mname][sp_key] = pd
                off_metrics[mname][sp_key] = om
                print(f"  {mname:<11} | {sp_key:<11} | mAP50-95={om['mAP50_95']:.4f} | mAP50={om['mAP50']:.4f} | {om['speed_ms']}ms")
            del mobj
            gc.collect()
            torch.cuda.empty_cache()

        # TTA on V9_y26l
        m_tta = YOLO(str(V9_BEST_PT))
        tta_eval = {}
        for sp_key, y_path, sp_arg, _, _ in splits:
            r_tta = m_tta.val(data=str(y_path), split=sp_arg, imgsz=960, augment=True, batch=8, workers=0, device=0, plots=False, verbose=False)
            tta_eval[sp_key] = extract_metrics(r_tta)
            print(f"  V9_y26l+TTA | {sp_key:<11} | mAP50-95={tta_eval[sp_key]['mAP50_95']:.4f} | mAP50={tta_eval[sp_key]['mAP50']:.4f}")
        del m_tta
        gc.collect()
        torch.cuda.empty_cache()

        # Sanity check Val_300 custom evaluator vs official .val()
        for mname in ["V9_y26l", "V8_LightCP", "RTDETR_L"]:
            cm_val = evaluate_predictions_dict(preds[mname]["val_300"], gts_by_sp["val_300"], off_metrics[mname]["val_300"]["speed_ms"])
            diff = abs(cm_val["mAP50_95"] - off_metrics[mname]["val_300"]["mAP50_95"])
            assert diff <= 0.002, f"Sanity failed for {mname}: diff={diff}"
            print(f"  [PASS] Sanity {mname}: diff={diff:.4f}")

        # WBF grid search STRICTLY on Val_300
        wbf_grid = []
        best_wbf_cfg = None
        best_wbf_val = -1.0
        for wy in [0.75, 0.80, 0.85]:
            wr = round(1.0 - wy, 2)
            for iou_t in [0.60, 0.65, 0.70]:
                fused_val = {
                    st: wbf_per_image(
                        [preds["V9_y26l"]["val_300"][st][0], preds["RTDETR_L"]["val_300"][st][0]],
                        [preds["V9_y26l"]["val_300"][st][1], preds["RTDETR_L"]["val_300"][st][1]],
                        [preds["V9_y26l"]["val_300"][st][2], preds["RTDETR_L"]["val_300"][st][2]],
                        [wy, wr], iou_thr=iou_t,
                    )
                    for st in stems_by_sp["val_300"]
                }
                m_w = evaluate_predictions_dict(fused_val, gts_by_sp["val_300"], 0.0)
                wbf_grid.append({"w_y": wy, "w_rt": wr, "iou": iou_t, "val_mAP50_95": m_w["mAP50_95"], "val_mAP50": m_w["mAP50"]})
                if m_w["mAP50_95"] > best_wbf_val:
                    best_wbf_val = m_w["mAP50_95"]
                    best_wbf_cfg = (wy, wr, iou_t)
        wy, wr, iou_t = best_wbf_cfg
        print(f"  >>> WBF Val_300 winner: w=({wy}/{wr}), iou={iou_t} -> Val_300={best_wbf_val:.4f}")

        wbf_preds = {}
        wbf_eval = {}
        for sp_key in stems_by_sp:
            spd = off_metrics["V9_y26l"][sp_key]["speed_ms"] + off_metrics["RTDETR_L"][sp_key]["speed_ms"]
            fp = {
                st: wbf_per_image(
                    [preds["V9_y26l"][sp_key][st][0], preds["RTDETR_L"][sp_key][st][0]],
                    [preds["V9_y26l"][sp_key][st][1], preds["RTDETR_L"][sp_key][st][1]],
                    [preds["V9_y26l"][sp_key][st][2], preds["RTDETR_L"][sp_key][st][2]],
                    [wy, wr], iou_thr=iou_t,
                )
                for st in stems_by_sp[sp_key]
            }
            wbf_preds[sp_key] = fp
            wbf_eval[sp_key] = evaluate_predictions_dict(fp, gts_by_sp[sp_key], spd)

        # Fit per-class thresholds on Val_300 for V9_y26l and WBF_V9_RTDETR
        thr_grid = np.round(np.arange(0.05, 0.76, 0.05), 2)
        val_gt_cnt = np.zeros(len(CLASSES), dtype=np.int64)
        for _, (_, gcs) in gts_by_sp["val_300"].items():
            for c in gcs.tolist():
                val_gt_cnt[c] += 1

        def fit_thresholds(p_val_dict):
            best_thrs = {}
            for cid, cname in enumerate(CLASSES):
                gt_n = int(val_gt_cnt[cid])
                pc = filter_preds_single_class(p_val_dict, cid)
                gc_sub = filter_gts_single_class(gts_by_sp["val_300"], cid)
                bt, bf1 = 0.25, -1.0
                for t in thr_grid:
                    if gt_n < 5 and not (0.15 <= t <= 0.50):
                        continue
                    f1_c = evaluate_operating_point(pc, gc_sub, {c: float(t) for c in CLASSES})["per_class"][cname]["f1"]
                    if f1_c > bf1 + 1e-6 or (abs(f1_c - bf1) < 1e-6 and abs(t - 0.25) < abs(bt - 0.25)):
                        bf1, bt = f1_c, float(t)
                best_thrs[cname] = round(bt, 2)
            return best_thrs

        thrs_v9 = fit_thresholds(preds["V9_y26l"]["val_300"])
        thrs_wbf = fit_thresholds(wbf_preds["val_300"])

        op_points = {}
        for tag, p_sp, thrs in [("V9_y26l", preds["V9_y26l"], thrs_v9), ("WBF_V9_RTDETR", wbf_preds, thrs_wbf)]:
            op_points[tag] = {
                "thresholds": thrs,
                "splits": {
                    sp_key: {
                        "at_025": evaluate_operating_point(p_sp[sp_key], gts_by_sp[sp_key], 0.25),
                        "at_per_cls_thr": evaluate_operating_point(p_sp[sp_key], gts_by_sp[sp_key], thrs),
                    }
                    for sp_key in stems_by_sp
                },
            }

        # Historical comparison table
        leaderboard = []
        v4_rep = json.loads((PILOT / "v4_plan_a_report.json").read_text(encoding="utf-8")) if (PILOT / "v4_plan_a_report.json").exists() else {}
        if v4_rep:
            ev4 = v4_rep["evaluation"].get("V4_best", v4_rep["evaluation"].get("V4_standalone", {}))
            leaderboard.append({
                "model": "V4_y26l (3155+pseudo)",
                "val300": ev4.get("val_300", {}).get("mAP50_95"),
                "test_v1": ev4.get("test_300", {}).get("mAP50_95"),
                "test_v2": None,
                "ext1000": ev4.get("ext1000", {}).get("mAP50_95"),
            })
        for tag, mdict in [("V8_LightCP (3155)", off_metrics["V8_LightCP"]), ("RTDETR_L (3155)", off_metrics["RTDETR_L"]), ("V9_y26l (4400)", off_metrics["V9_y26l"]), ("V9_y26l+TTA", tta_eval), ("WBF_V9_RTDETR", wbf_eval)]:
            t1 = mdict["test_300"]
            pc = t1["per_class"]
            leaderboard.append({
                "model": tag,
                "val300": mdict["val_300"]["mAP50_95"],
                "test_v1": t1["mAP50_95"],
                "test_v1_mAP50": t1["mAP50"],
                "test_v2": mdict["test_300_v2"]["mAP50_95"],
                "ext1000": mdict["ext1000"]["mAP50_95"],
                "test_v1_rare": {c: pc.get(c, {}).get("mAP50_95") for c in WEAK_CLASSES},
                "speed_ms": t1["speed_ms"],
            })

        # Demos on Test_300_v2 rare-class images
        if DEMO_V9.exists():
            shutil.rmtree(DEMO_V9)
        DEMO_V9.mkdir(parents=True)
        cand = []
        for lbl_p in sorted((DS_V9 / "labels" / "test_v2").glob("*.txt")):
            lns = [l.split() for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            cids = {int(l[0]) for l in lns}
            sc = (10 if 5 in cids else 0) + len(cids & {1, 6, 7}) * 3 + min(len(lns), 15) * 0.2
            cand.append((sc, lbl_p.stem, lns))
        cand.sort(key=lambda x: -x[0])

        def to_draw(tup, w, h, thr=0.25):
            pb, ps, pc = tup
            out = []
            for b, s, c in zip(pb, ps, pc):
                if float(s) < thr:
                    continue
                x1, y1, x2, y2 = float(b[0]) * w, float(b[1]) * h, float(b[2]) * w, float(b[3]) * h
                if min(round(x2 - x1, 2), round(y2 - y1, 2)) >= 20.0:
                    out.append((CLASSES[int(c)], x1, y1, x2, y2, float(s)))
            return out

        demo_files = []
        for _, st, gt_lns in cand[:6]:
            im = Image.open(DS_V9 / "images" / "test_v2" / f"{st}.jpg").convert("RGB")
            w, h = im.size
            gt_bxs = [
                (CLASSES[int(p[0])], (float(p[1]) - float(p[3]) / 2) * w, (float(p[2]) - float(p[4]) / 2) * h,
                 (float(p[1]) + float(p[3]) / 2) * w, (float(p[2]) + float(p[4]) / 2) * h, None)
                for p in gt_lns
            ]
            grid = Image.new("RGB", (w * 2, h * 2), (16, 24, 39))
            grid.paste(draw_panel(im, gt_bxs, f"Team GT Test_300_v2 ({len(gt_bxs)})"), (0, 0))
            grid.paste(draw_panel(im, to_draw(preds["V8_LightCP"]["test_300_v2"][st], w, h), "V8_LightCP (3,155)"), (w, 0))
            grid.paste(draw_panel(im, to_draw(preds["V9_y26l"]["test_300_v2"][st], w, h), "V9_y26l (4,400 + RFS + EFL)"), (0, h))
            grid.paste(draw_panel(im, to_draw(wbf_preds["test_300_v2"][st], w, h), "WBF (V9_y26l + RT-DETR-L)"), (w, h))
            out_f = DEMO_V9 / f"v9_demo_{st}.jpg"
            grid.resize((1920, 1080), Image.Resampling.LANCZOS).save(out_f, quality=92)
            demo_files.append(out_f.name)

        report = {
            "dataset": summary,
            "training": train_meta,
            "wbf_grid_val300": wbf_grid,
            "wbf_winner_cfg": {"w_yolo": wy, "w_rtdetr": wr, "iou_thr": iou_t},
            "evaluation": {**off_metrics, "V9_y26l+TTA": tta_eval, "WBF_V9_RTDETR": wbf_eval},
            "operating_points": op_points,
            "leaderboard": leaderboard,
            "demos": demo_files,
        }
        REPORT_V9.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== V9 LEADERBOARD SUMMARY ===")
        for r in leaderboard:
            print(r)
        print(f"Saved report -> {REPORT_V9}")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "train", "eval", "all"], default="all")
    args = ap.parse_args()
    t0 = time.time()
    if args.stage in ("build", "all"):
        stage_build()
    if args.stage in ("train", "all"):
        stage_train()
    if args.stage in ("eval", "all"):
        stage_eval()
    print(f"Total stage '{args.stage}' time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
