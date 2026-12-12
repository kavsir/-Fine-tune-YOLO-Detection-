"""M32 Plan A (V4): Clean Self-Training on 845 Thuy Images (Teacher V3 + TTA, conf>=0.70, >=20px) + MuSGD + Multi-Scale + Cross-Run Model Soup."""
import csv
import io
import json
import os
import shutil
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
DS_V3 = PILOT / "v3_dataset"
DS_V4 = PILOT / "v4_dataset"
RUNS_V4 = PILOT / "runs_v4"
V3_PT = PILOT / "M32_V3_best_yolo26.pt"
V4_STANDALONE_PT = PILOT / "M32_V4_standalone_yolo26.pt"
V4_BEST_PT = PILOT / "M32_V4_best_yolo26.pt"
REPORT_A = PILOT / "v4_plan_a_report.json"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
CLASSES_INIT = ["person"] + CLASSES[1:]
C2I = {c: i for i, c in enumerate(CLASSES)}


def load_thuy_filenames_only() -> list[str]:
    """Read ONLY the 845 image filenames from Thuy's Phase 3 ZIPs (ignore all contaminated <box> tags)."""
    zips = [
        ROOT / "Phase3_Submissions/clean/Tier1_LowConf/P3_LowConf_04_Thuy_done.zip",
        ROOT / "Phase3_Submissions/clean/Tier2_MedConf/P3_MedConf_04_Thuy_done.zip",
        ROOT / "Phase3_Submissions/clean/Tier3_HighConf/P3_HighConf_04_Thuy_done.zip",
    ]
    names = []
    for zp in zips:
        assert zp.exists(), f"Missing Thuy zip: {zp}"
        with zipfile.ZipFile(zp) as z:
            xname = sorted([n for n in z.namelist() if n.lower().endswith(".xml")], key=len)[0]
            rt = ET.fromstring(z.read(xname))
            for im in rt.findall("image"):
                names.append(Path(im.attrib["name"]).name)
    assert len(names) == 845 and len(set(names)) == 845, f"Expected 845 unique Thuy images, got {len(names)} / {len(set(names))}"
    return sorted(names)


def build_v4_dataset():
    """Assemble v4_dataset with clean 3,155 GT + 845 Teacher-V3 pseudo-labels (0 BDD100K leak)."""
    meta_path = DS_V4 / "pseudo_meta.json"
    yaml_s1_init = DS_V4 / "m32_v4_s1_init.yaml"
    yaml_s2_init = DS_V4 / "m32_v4_s2_init.yaml"
    yaml_m32 = DS_V4 / "m32_v4.yaml"

    if meta_path.exists() and yaml_s1_init.exists() and yaml_s2_init.exists() and yaml_m32.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("gt_train_imgs") == 3155 and meta.get("pseudo_total_imgs") == 845 and meta.get("pseudo_total_boxes", 0) >= 1000:
            print(f"[REUSE] Verified v4_dataset found: {meta}")
            return yaml_s1_init, yaml_s2_init, yaml_m32, meta

    if DS_V4.exists():
        shutil.rmtree(DS_V4)
    for sub in ("images/train", "images/val", "images/test", "images/train_pseudo",
                "labels/train", "labels/val", "labels/test", "labels/train_pseudo"):
        (DS_V4 / sub).mkdir(parents=True, exist_ok=True)

    # 1. Copy verified pure GT splits from v3_dataset (3,155 train / 300 val / 300 test)
    for sp in ("train", "val", "test"):
        for src in (DS_V3 / "images" / sp).glob("*.jpg"):
            shutil.copy2(src, DS_V4 / "images" / sp / src.name)
        for src in (DS_V3 / "labels" / sp).glob("*.txt"):
            shutil.copy2(src, DS_V4 / "labels" / sp / src.name)

    gt_train_names = {p.name for p in (DS_V4 / "images" / "train").glob("*.jpg")}
    val_names = {p.name for p in (DS_V4 / "images" / "val").glob("*.jpg")}
    test_names = {p.name for p in (DS_V4 / "images" / "test").glob("*.jpg")}
    assert len(gt_train_names) == 3155 and len(val_names) == 300 and len(test_names) == 300

    # 2. Load 845 Thuy filenames + SHA-256 anti-leakage checks
    thuy_names = load_thuy_filenames_only()
    thuy_set = set(thuy_names)
    assert len(thuy_set & gt_train_names) == 0, "Thuy overlap with GT train!"
    assert len(thuy_set & val_names) == 0, "Thuy overlap with Val_300!"
    assert len(thuy_set & test_names) == 0, "Thuy overlap with Test_300!"

    sha_map = {}
    bdd_split_map = {}
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        for r in csv.DictReader(io.StringIO(dz.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            sha_map[r["image"]] = r["sha256"]
            bdd_split_map[r["image"]] = r["split"]

        gt_shas = {sha_map[n] for n in gt_train_names if n in sha_map}
        val_shas = {sha_map[n] for n in val_names if n in sha_map}
        test_shas = {sha_map[n] for n in test_names if n in sha_map}
        thuy_shas = {sha_map[n] for n in thuy_names if n in sha_map}
        assert len(thuy_shas & gt_shas) == 0, "SHA leak Thuy vs GT train"
        assert len(thuy_shas & val_shas) == 0, "SHA leak Thuy vs Val"
        assert len(thuy_shas & test_shas) == 0, "SHA leak Thuy vs Test"

        for nm in thuy_names:
            sp = bdd_split_map[nm]
            (DS_V4 / "images" / "train_pseudo" / nm).write_bytes(dz.read(f"bdd100k-m32-5k/images/{sp}/{nm}"))

    # 3. Generate clean Teacher pseudo-labels with M32_V3_best_yolo26.pt + TTA (conf >= 0.70, min_side >= 20px)
    print(f"Generating clean Teacher V3+TTA pseudo-labels for {len(thuy_names)} images (conf>=0.70, >=20px)...")
    teacher = YOLO(str(V3_PT))
    pseudo_paths = [DS_V4 / "images" / "train_pseudo" / nm for nm in thuy_names]
    pseudo_cls_counts = Counter()
    non_empty_pseudo = []
    total_pseudo_boxes = 0

    for i in range(0, len(pseudo_paths), 16):
        batch_paths = pseudo_paths[i:i + 16]
        preds = teacher.predict(
            [str(p) for p in batch_paths],
            imgsz=960, conf=0.70, augment=True, device=0, verbose=False, stream=False
        )
        for p, r in zip(batch_paths, preds):
            h_img, w_img = r.orig_shape
            lines = []
            for b in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                bw_px, bh_px = x2 - x1, y2 - y1
                if min(round(bw_px, 2), round(bh_px, 2)) < 20.0:
                    continue
                cid = int(b.cls.item())
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w_img))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h_img))
                bw = max(0.0, min(1.0, bw_px / w_img))
                bh = max(0.0, min(1.0, bh_px / h_img))
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                pseudo_cls_counts[CLASSES[cid]] += 1
                total_pseudo_boxes += 1
            (DS_V4 / "labels" / "train_pseudo" / f"{p.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            if lines:
                non_empty_pseudo.append(p.as_posix())

    assert total_pseudo_boxes >= 1000, f"Teacher produced too few pseudo boxes: {total_pseudo_boxes}"

    # 4. Build rare-class balanced GT list (3,356 entries, identical to V3) + S1 semi list
    gt_bal_paths = []
    for lbl_p in sorted((DS_V4 / "labels" / "train").glob("*.txt")):
        cids = {int(l.split()[0]) for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        reps = 1
        if 5 in cids:  # train
            reps = 8
        elif 6 in cids or 1 in cids:  # motorcycle or rider
            reps = 2
        img_str = (DS_V4 / "images" / "train" / f"{lbl_p.stem}.jpg").as_posix()
        gt_bal_paths.extend([img_str] * reps)

    s1_paths = gt_bal_paths + non_empty_pseudo
    (DS_V4 / "train_s1_semi.txt").write_text("\n".join(s1_paths) + "\n", encoding="utf-8")
    (DS_V4 / "train_s2_gt.txt").write_text("\n".join(gt_bal_paths) + "\n", encoding="utf-8")

    def write_yaml(p: Path, names_list, train_ref):
        p.write_text(
            f"path: {DS_V4.as_posix()}\ntrain: {train_ref}\nval: images/val\ntest: images/test\nnames:\n"
            + "\n".join(f"  {i}: {c}" for i, c in enumerate(names_list)) + "\n",
            encoding="utf-8",
        )

    write_yaml(yaml_s1_init, CLASSES_INIT, (DS_V4 / "train_s1_semi.txt").as_posix())
    write_yaml(yaml_s2_init, CLASSES_INIT, (DS_V4 / "train_s2_gt.txt").as_posix())
    write_yaml(yaml_m32, CLASSES, "images/train")

    meta = {
        "gt_train_imgs": len(gt_train_names),
        "gt_balanced_entries": len(gt_bal_paths),
        "pseudo_total_imgs": len(thuy_names),
        "pseudo_nonempty_imgs": len(non_empty_pseudo),
        "pseudo_total_boxes": total_pseudo_boxes,
        "pseudo_classes": dict(pseudo_cls_counts),
        "s1_total_entries": len(s1_paths),
        "anti_leakage_verified": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== V4 SEMI-SUPERVISED DATASET BUILT ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return yaml_s1_init, yaml_s2_init, yaml_m32, meta


def rename_ckpt_to_m32(src_pt: Path, dst_pt: Path):
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    m32_names = {i: c for i, c in enumerate(CLASSES)}
    if "model" in ckpt and hasattr(ckpt["model"], "names"):
        ckpt["model"].names = m32_names
    if "ema" in ckpt and ckpt["ema"] is not None and hasattr(ckpt["ema"], "names"):
        ckpt["ema"].names = m32_names
    if "train_args" in ckpt and isinstance(ckpt["train_args"], dict):
        ckpt["train_args"]["names"] = m32_names
    torch.save(ckpt, dst_pt)


def make_soup(pt_a: Path, pt_b: Path, alpha: float, out_pt: Path):
    """Blend (1 - alpha) * pt_a + alpha * pt_b on effective (EMA or model) floating-point params."""
    c1 = torch.load(pt_a, map_location="cpu", weights_only=False)
    c2 = torch.load(pt_b, map_location="cpu", weights_only=False)
    w1 = c1["ema"] if c1.get("ema") is not None else c1["model"]
    w2 = c2["ema"] if c2.get("ema") is not None else c2["model"]
    sd1 = w1.state_dict()
    sd2 = w2.state_dict()
    blended = {}
    for k in sd2:
        if sd2[k].is_floating_point():
            blended[k] = (alpha * sd2[k].float() + (1.0 - alpha) * sd1[k].float()).to(sd2[k].dtype)
        else:
            blended[k] = sd2[k]
    c2["model"].load_state_dict(blended)
    c2["ema"] = None
    torch.save(c2, out_pt)
    rename_ckpt_to_m32(out_pt, out_pt)


def extract_metrics(res, idx_to_m32):
    per_cls = {}
    for pos, cid in enumerate(res.box.ap_class_index.tolist()):
        if cid in idx_to_m32:
            per_cls[idx_to_m32[cid]] = {
                "mAP50_95": round(float(res.box.maps[cid]), 4),
                "mAP50": round(float(res.box.ap50[pos]), 4),
                "precision": round(float(res.box.p[pos]), 4),
                "recall": round(float(res.box.r[pos]), 4),
            }
    p = float(res.box.mp)
    r = float(res.box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "mAP50_95": round(float(res.box.map), 4),
        "mAP50": round(float(res.box.map50), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "speed_ms": round(float(res.speed["inference"]), 2),
        "per_class": per_cls,
    }


def build_ext1000_eval():
    ext_dir = DS_V4 / "ext1000"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    (ext_dir / "images").mkdir(parents=True)
    (ext_dir / "labels").mkdir(parents=True)
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        for n in dz.namelist():
            if n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg"):
                im = Path(n).name
                stem = Path(im).stem
                (ext_dir / "images" / im).write_bytes(dz.read(n))
                lbl_path = f"bdd100k-m32-5k/labels/val/{stem}.txt"
                l10 = []
                if lbl_path in dz.namelist():
                    for line in dz.read(lbl_path).decode("utf-8").splitlines():
                        parts = line.split()
                        if len(parts) != 5:
                            continue
                        bw_px, bh_px = float(parts[3]) * 1280.0, float(parts[4]) * 720.0
                        if min(round(bw_px, 2), round(bh_px, 2)) < 20.0:
                            continue
                        l10.append(line)
                (ext_dir / "labels" / f"{stem}.txt").write_text("\n".join(l10), encoding="utf-8")
    y10 = ext_dir / "ext1000_10.yaml"
    y10.write_text(f"path: {ext_dir.as_posix()}\ntrain: images\nval: images\nnames:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n", encoding="utf-8")
    return y10, ext_dir


def main():
    t0 = time.time()
    yaml_s1_init, yaml_s2_init, yaml_m32, ds_meta = build_v4_dataset()

    # Stage 1: Semi-supervised ~4,000 imgs, MuSGD, multi_scale=0.15, freeze=10
    s1_name = "V4_y26l_960_musgd_s1"
    s1_best = RUNS_V4 / s1_name / "weights" / "best.pt"
    if s1_best.exists():
        print(f"[REUSE] Stage 1 best found: {s1_best}")
    else:
        print("\n=== V4 STAGE 1 (Semi-Supervised + MuSGD + multi_scale=0.15) ===")
        YOLO(str(PILOT / "yolo26l.pt")).train(
            data=str(yaml_s1_init), imgsz=960, multi_scale=0.15, epochs=12, patience=5,
            batch=6, nbs=64, device=0, workers=0, cache=False,
            optimizer="MuSGD", lr0=0.005, lrf=0.05, momentum=0.90, cos_lr=True, warmup_epochs=2.0,
            freeze=10, mixup=0.10, erasing=0.20, close_mosaic=3, seed=42,
            project=str(RUNS_V4), name=s1_name, exist_ok=True, plots=True, verbose=False,
        )
    s1_m32 = RUNS_V4 / s1_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s1_best, s1_m32)

    # Stage 2: Pure 3,155 GT ONLY, MuSGD, freeze=0, multi_scale=0.10 (OOM fallback to 0.0)
    s2_name = "V4_y26l_960_musgd_s2"
    s2_best = RUNS_V4 / s2_name / "weights" / "best.pt"
    s2_ms = 0.10
    if s2_best.exists():
        print(f"[REUSE] Stage 2 best found: {s2_best}")
    else:
        print("\n=== V4 STAGE 2 (Pure 3,155 GT + MuSGD + freeze=0 + close_mosaic=8) ===")
        try:
            YOLO(str(s1_best)).train(
                data=str(yaml_s2_init), imgsz=960, multi_scale=0.10, epochs=18, patience=6,
                batch=4, nbs=64, device=0, workers=0, cache=False,
                optimizer="MuSGD", lr0=0.0015, lrf=0.05, momentum=0.90, cos_lr=True, warmup_epochs=1.0,
                freeze=0, mixup=0.08, erasing=0.15, close_mosaic=8, seed=42,
                project=str(RUNS_V4), name=s2_name, exist_ok=True, plots=True, verbose=False,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("[WARN] Stage 2 CUDA OOM with multi_scale=0.10, retrying with multi_scale=0.0...")
                torch.cuda.empty_cache()
                s2_ms = 0.0
                YOLO(str(s1_best)).train(
                    data=str(yaml_s2_init), imgsz=960, multi_scale=0.0, epochs=18, patience=6,
                    batch=4, nbs=64, device=0, workers=0, cache=False,
                    optimizer="MuSGD", lr0=0.0015, lrf=0.05, momentum=0.90, cos_lr=True, warmup_epochs=1.0,
                    freeze=0, mixup=0.08, erasing=0.15, close_mosaic=8, seed=42,
                    project=str(RUNS_V4), name=s2_name, exist_ok=True, plots=True, verbose=False,
                )
            else:
                raise
    s2_m32 = RUNS_V4 / s2_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s2_best, s2_m32)

    # Within-V4 Soup selection strictly on Val_300
    print("\n=== WITHIN-V4 SOUP SELECTION (Val_300) ===")
    v4_cands = [("v4_s1", s1_m32), ("v4_s2", s2_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp = RUNS_V4 / f"V4_soup{int(alpha * 100)}.pt"
        make_soup(s1_best, s2_best, alpha, sp)
        v4_cands.append((f"v4_soup{int(alpha * 100)}", sp))

    within_scores = {}
    st_name, st_pt, st_map = None, None, -1.0
    for cname, cpt in v4_cands:
        res = YOLO(str(cpt)).val(data=str(yaml_m32), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
        within_scores[cname] = {"mAP50_95": met["mAP50_95"], "mAP50": met["mAP50"], "precision": met["precision"], "recall": met["recall"], "f1": met["f1"]}
        print(f"  {cname:<12} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        if met["mAP50_95"] > st_map:
            st_map, st_name, st_pt = met["mAP50_95"], cname, cpt
    shutil.copy2(st_pt, V4_STANDALONE_PT)
    print(f"  >>> V4 STANDALONE WINNER: {st_name} ({st_map:.4f}) -> {V4_STANDALONE_PT.name}")

    # Cross-Run Soup (V3 + V4_standalone) on Val_300
    print("\n=== CROSS-RUN SOUP (V3 + V4) ON Val_300 ===")
    cross_cands = [("V3_baseline", V3_PT), ("V4_standalone", V4_STANDALONE_PT)]
    for alpha in (0.3, 0.5, 0.7):
        cp = RUNS_V4 / f"V3_V4_cross_soup{int(alpha * 100)}.pt"
        make_soup(V3_PT, V4_STANDALONE_PT, alpha, cp)
        cross_cands.append((f"cross_soup{int(alpha * 100)}", cp))

    cross_scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    for cname, cpt in cross_cands:
        res = YOLO(str(cpt)).val(data=str(yaml_m32), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
        cross_scores[cname] = {"mAP50_95": met["mAP50_95"], "mAP50": met["mAP50"], "precision": met["precision"], "recall": met["recall"], "f1": met["f1"]}
        print(f"  {cname:<15} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt
    shutil.copy2(best_pt, V4_BEST_PT)
    rename_ckpt_to_m32(V4_BEST_PT, V4_BEST_PT)
    print(f"  >>> OVERALL BEST YOLO: {best_name} ({best_map:.4f}) -> {V4_BEST_PT.name}")

    # Full Locked Evaluation (Val_300, Test_300, ext1000)
    print("\n=== FULL LOCKED EVALUATION (PLAN A) ===")
    y_ext10, d_ext = build_ext1000_eval()
    eval_models = [("V4_standalone", V4_STANDALONE_PT, False)]
    if best_name != "V4_standalone":
        eval_models.append(("V4_best", V4_BEST_PT, False))
    eval_models.append(("V4_best_TTA", V4_BEST_PT, True))

    eval_out = {}
    idx_to_m32 = {i: c for i, c in enumerate(CLASSES)}
    for mname, wpt, tta in eval_models:
        m = YOLO(str(wpt))
        eval_out[mname] = {}
        for sp_key, y10, sp_arg in [("val_300", yaml_m32, "val"), ("test_300", yaml_m32, "test"), ("ext1000", y_ext10, "val")]:
            res = m.val(data=str(y10), split=sp_arg, imgsz=960, batch=8 if not tta else 4, workers=0, device=0, augment=tta, plots=False, verbose=False)
            met = extract_metrics(res, idx_to_m32)
            eval_out[mname][sp_key] = met
            print(f"  {mname:<14} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f} | {met['speed_ms']:.1f}ms")

    if d_ext.exists():
        shutil.rmtree(d_ext)

    report = {
        "total_elapsed_sec": round(time.time() - t0, 1),
        "dataset": ds_meta,
        "training": {
            "stage2_multi_scale_used": s2_ms,
            "within_v4_winner": st_name,
            "within_v4_val300": within_scores,
            "cross_run_winner": best_name,
            "cross_run_val300": cross_scores,
        },
        "evaluation": eval_out,
        "weights": {
            "v4_standalone": str(V4_STANDALONE_PT),
            "v4_best": str(V4_BEST_PT),
        },
    }
    REPORT_A.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== PLAN A COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_A} ===")


if __name__ == "__main__":
    main()
