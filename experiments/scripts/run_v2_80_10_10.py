"""Train & evaluate M32 YOLO26l@960 on full 1,095 team-labeled images re-split 80/10/10 (875 Train / 110 Val / 110 Test) + strictly unseen ext400_unseen."""
import csv
import io
import json
import random
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
SRC_DS = PILOT / "v2_dataset"
DS_DIR = PILOT / "v2_80_10_10_dataset"
RUNS_DIR = PILOT / "runs_v2_80_10_10"
OUT_PT = PILOT / "M32_V2_80_10_10_yolo26.pt"
REPORT_JSON = PILOT / "v2_80_10_10_report.json"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
CLASSES_INIT = ["person"] + CLASSES[1:]
M32_TO_COCO = {
    "pedestrian": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "bus": 5, "train": 6, "truck": 7, "traffic light": 9,
}
COCO_TO_M32 = {v: k for k, v in M32_TO_COCO.items()}


def stratified_split_80_10_10(items, n_val=110, n_test=110, seed=42):
    """Deterministic stratified split ensuring all 10 classes appear in train, val, and test."""
    n = len(items)
    n_train = n - n_val - n_test
    tot_cls = Counter()
    for it in items:
        tot_cls.update(it["cls"])
    target_val = {c: tot_cls[c] * (n_val / n) for c in range(10)}
    target_test = {c: tot_cls[c] * (n_test / n) for c in range(10)}

    rng = random.Random(seed)
    idx_all = list(range(n))
    best_score = float("inf")
    best_split = None

    for _ in range(5000):
        rng.shuffle(idx_all)
        vi = idx_all[:n_val]
        ti = idx_all[n_val : n_val + n_test]
        vc, tc = Counter(), Counter()
        for i in vi:
            vc.update(items[i]["cls"])
        for i in ti:
            tc.update(items[i]["cls"])
        # Hard constraint: every class must be present in train, val, and test
        ok = True
        score = 0.0
        for c in range(10):
            tr_c = tot_cls[c] - vc[c] - tc[c]
            if vc[c] < 1 or tc[c] < 1 or tr_c < 1:
                ok = False
                break
            score += ((vc[c] - target_val[c]) ** 2) / max(1.0, target_val[c])
            score += ((tc[c] - target_test[c]) ** 2) / max(1.0, target_test[c])
        if ok and score < best_score:
            best_score = score
            best_split = (idx_all[n_val + n_test :], list(vi), list(ti))

    assert best_split is not None, "Could not find valid 10-class stratified 80/10/10 split!"
    tr_idx, val_idx, test_idx = best_split
    assert len(tr_idx) == n_train and len(val_idx) == n_val and len(test_idx) == n_test
    return tr_idx, val_idx, test_idx


def build_datasets():
    """Pool all 1,095 verified team images into 875/110/110 + build strictly disjoint ext400_unseen."""
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for sp in ("train", "val", "test"):
        (DS_DIR / "images" / sp).mkdir(parents=True)
        (DS_DIR / "labels" / sp).mkdir(parents=True)

    # Load SHA-256 map from BDD100K 5K zip
    sha_map = {}
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        for r in csv.DictReader(io.StringIO(dz.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            sha_map[r["image"]] = r["sha256"]

    # Pool all 1,095 verified images from v2_dataset/{train,val,test}
    pool = []
    seen = set()
    for sp in ("train", "val", "test"):
        for img_p in sorted((SRC_DS / "images" / sp).glob("*.jpg")):
            im = img_p.name
            assert im not in seen
            seen.add(im)
            lbl_p = SRC_DS / "labels" / sp / f"{img_p.stem}.txt"
            txt = lbl_p.read_text(encoding="utf-8") if lbl_p.exists() else ""
            c_cnt = Counter()
            for line in txt.splitlines():
                if line.strip():
                    c_cnt[int(line.split()[0])] += 1
            pool.append({"name": im, "img_p": img_p, "txt": txt, "cls": c_cnt, "sha": sha_map.get(im, "")})
    assert len(pool) == 1095, f"Expected 1095 team images, got {len(pool)}"

    tr_idx, val_idx, test_idx = stratified_split_80_10_10(pool, n_val=110, n_test=110, seed=42)
    split_map = {"train": tr_idx, "val": val_idx, "test": test_idx}
    split_names, split_shas, split_cls = {}, {}, {}

    bal_paths = []
    for sp, idxs in split_map.items():
        names, shas, c_tot = set(), set(), Counter()
        for i in idxs:
            it = pool[i]
            names.add(it["name"])
            if it["sha"]:
                shas.add(it["sha"])
            shutil.copy2(it["img_p"], DS_DIR / "images" / sp / it["name"])
            (DS_DIR / "labels" / sp / f"{Path(it['name']).stem}.txt").write_text(it["txt"], encoding="utf-8")
            for cid, cnt in it["cls"].items():
                c_tot[CLASSES[cid]] += cnt
            if sp == "train":
                reps = 6 if it["cls"][5] > 0 else (2 if (it["cls"][1] > 0 or it["cls"][6] > 0) else 1)
                bal_paths.extend([(DS_DIR / "images" / "train" / it["name"]).as_posix()] * reps)
        split_names[sp] = names
        split_shas[sp] = shas
        split_cls[sp] = c_tot

    # Build ext400_unseen: the 400 BDD100K val images NEVER included in any of the 1,095 team images
    all_team_names = split_names["train"] | split_names["val"] | split_names["test"]
    all_team_shas = split_shas["train"] | split_shas["val"] | split_shas["test"]
    ext_dir = DS_DIR / "ext400_unseen"
    (ext_dir / "images").mkdir(parents=True)
    (ext_dir / "labels").mkdir(parents=True)
    (ext_dir / "coco8" / "images").mkdir(parents=True)
    (ext_dir / "coco8" / "labels").mkdir(parents=True)

    ext_names, ext_shas, ext_boxes = set(), set(), 0
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        for n in sorted(dz.namelist()):
            if not (n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg")):
                continue
            im = Path(n).name
            sha = sha_map.get(im, "")
            if im in all_team_names or (sha and sha in all_team_shas):
                continue
            ext_names.add(im)
            if sha:
                ext_shas.add(sha)
            raw = dz.read(n)
            stem = Path(im).stem
            (ext_dir / "images" / im).write_bytes(raw)
            (ext_dir / "coco8" / "images" / im).write_bytes(raw)
            lbl_path = f"bdd100k-m32-5k/labels/val/{stem}.txt"
            l10, l8 = [], []
            if lbl_path in dz.namelist():
                for line in dz.read(lbl_path).decode("utf-8").splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    if min(float(parts[3]) * 1280.0, float(parts[4]) * 720.0) < 20.0:
                        continue
                    l10.append(line)
                    ext_boxes += 1
                    cname = CLASSES[cid]
                    if cname in M32_TO_COCO:
                        l8.append(f"{M32_TO_COCO[cname]} " + " ".join(parts[1:]))
            (ext_dir / "labels" / f"{stem}.txt").write_text("\n".join(l10), encoding="utf-8")
            (ext_dir / "coco8" / "labels" / f"{stem}.txt").write_text("\n".join(l8), encoding="utf-8")

    # Anti-leakage assertions across all 4 sets
    sets_n = [split_names["train"], split_names["val"], split_names["test"], ext_names]
    sets_s = [split_shas["train"], split_shas["val"], split_shas["test"], ext_shas]
    assert sum(len(s) for s in sets_n) == len(set().union(*sets_n)), "Filename leak!"
    assert sum(len(s) for s in sets_s) == len(set().union(*sets_s)), "SHA-256 leak!"

    bal_txt = DS_DIR / "train_balanced.txt"
    bal_txt.write_text("\n".join(bal_paths) + "\n", encoding="utf-8")

    def write_yaml(path: Path, root_dir: Path, names_list, train_ref="images/train", val_ref="images/val", test_ref="images/test"):
        lines = [f"path: {root_dir.as_posix()}", f"train: {train_ref}", f"val: {val_ref}"]
        if test_ref:
            lines.append(f"test: {test_ref}")
        lines.append("names:")
        if isinstance(names_list, dict):
            lines.extend(f"  {k}: {v}" for k, v in names_list.items())
        else:
            lines.extend(f"  {i}: {c}" for i, c in enumerate(names_list))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    y_init = write_yaml(DS_DIR / "m32_801010_init.yaml", DS_DIR, CLASSES_INIT, train_ref=bal_txt.as_posix())
    y_m32 = write_yaml(DS_DIR / "m32_801010.yaml", DS_DIR, CLASSES)
    y_ext10 = write_yaml(ext_dir / "ext400_10.yaml", ext_dir, CLASSES, train_ref="images", val_ref="images", test_ref=None)
    coco_names = YOLO(str(PILOT / "yolo26l.pt")).names
    y_ext8 = write_yaml(ext_dir / "coco8" / "ext400_8.yaml", ext_dir / "coco8", coco_names, train_ref="images", val_ref="images", test_ref=None)

    # Build COCO8 views for val_110 & test_110 to evaluate V0 fairly
    def make_coco8_split(sp):
        vd = DS_DIR / f"coco8_{sp}"
        (vd / "images").mkdir(parents=True)
        (vd / "labels").mkdir(parents=True)
        for img_p in (DS_DIR / "images" / sp).glob("*.jpg"):
            shutil.copy2(img_p, vd / "images" / img_p.name)
            lp = DS_DIR / "labels" / sp / f"{img_p.stem}.txt"
            out_l = []
            if lp.exists():
                for line in lp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    cn = CLASSES[int(parts[0])]
                    if cn in M32_TO_COCO:
                        out_l.append(f"{M32_TO_COCO[cn]} " + " ".join(parts[1:]))
            (vd / "labels" / f"{img_p.stem}.txt").write_text("\n".join(out_l), encoding="utf-8")
        return write_yaml(vd / f"coco8_{sp}.yaml", vd, coco_names, train_ref="images", val_ref="images", test_ref=None), vd

    y_cval, d_cval = make_coco8_split("val")
    y_ctest, d_ctest = make_coco8_split("test")

    summary = {
        sp: {"images": len(split_names[sp]), "boxes": sum(split_cls[sp].values()), "classes": dict(split_cls[sp])}
        for sp in ("train", "val", "test")
    }
    summary["ext400_unseen"] = {"images": len(ext_names), "boxes": ext_boxes}
    summary["train_balanced_entries"] = len(bal_paths)
    summary["anti_leakage_verified"] = True
    print("=== 80/10/10 DATASET BUILT (ANTI-LEAKAGE PASS) ===")
    for sp in ("train", "val", "test"):
        print(f"  {sp:<6}: {summary[sp]['images']} imgs, {summary[sp]['boxes']} boxes | {summary[sp]['classes']}")
    print(f"  ext400_unseen: {len(ext_names)} imgs, {ext_boxes} boxes (>=20px)")
    print(f"  train_balanced.txt: {len(bal_paths)} entries")
    return y_init, y_m32, y_ext10, y_ext8, y_cval, y_ctest, (d_cval, d_ctest), summary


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


def make_soup(s1_pt: Path, s2_pt: Path, alpha: float, out_pt: Path):
    c1 = torch.load(s1_pt, map_location="cpu", weights_only=False)
    c2 = torch.load(s2_pt, map_location="cpu", weights_only=False)
    for key in ("ema", "model"):
        if c1.get(key) is not None and c2.get(key) is not None:
            sd1, sd2 = c1[key].state_dict(), c2[key].state_dict()
            c2[key].load_state_dict({
                k: (alpha * sd2[k].float() + (1.0 - alpha) * sd1[k].float()).to(sd2[k].dtype) if sd2[k].is_floating_point() else sd2[k]
                for k in sd2
            })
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
    m = {
        "mAP50_95": round(float(res.box.map), 4),
        "mAP50": round(float(res.box.map50), 4),
        "precision": round(float(res.box.mp), 4),
        "recall": round(float(res.box.mr), 4),
        "speed_ms": round(float(res.speed["inference"]), 2),
        "per_class": per_cls,
    }
    common = [per_cls[c]["mAP50_95"] for c in M32_TO_COCO if c in per_cls]
    if common:
        m["mAP50_95_8common"] = round(sum(common) / len(common), 4)
        m["mAP50_8common"] = round(sum(per_cls[c]["mAP50"] for c in M32_TO_COCO if c in per_cls) / len(common), 4)
        m["mAP50_95_all10_effective"] = round(sum(common) / max(len(common) + 2, 10), 4)
        m["mAP50_all10_effective"] = round(sum(per_cls[c]["mAP50"] for c in M32_TO_COCO if c in per_cls) / max(len(common) + 2, 10), 4)
    return m


def main():
    t0 = time.time()
    y_init, y_m32, y_ext10, y_ext8, y_cval, y_ctest, tmp_dirs, ds_summary = build_datasets()

    # Stage 1: Frozen backbone (freeze=10)
    print("\n================ STAGE 1: YOLO26l@960 (875 train, freeze=10) ================")
    YOLO(str(PILOT / "yolo26l.pt")).train(
        data=str(y_init), imgsz=960, epochs=45, patience=15, batch=8, device=0, workers=0,
        cache="ram", optimizer="AdamW", lr0=0.0005, lrf=0.05, cos_lr=True, freeze=10,
        mixup=0.10, erasing=0.20, close_mosaic=8, seed=42,
        project=str(RUNS_DIR), name="V2_801010_s1", exist_ok=True, plots=True, verbose=False,
    )
    s1_best = RUNS_DIR / "V2_801010_s1" / "weights" / "best.pt"
    s1_m32 = RUNS_DIR / "V2_801010_s1" / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s1_best, s1_m32)

    # Stage 2: Gentle deep unfreeze (freeze=4, batch=4, zero warmup shock)
    print("\n================ STAGE 2: YOLO26l@960 (875 train, freeze=4, warmup=0) ================")
    YOLO(str(s1_best)).train(
        data=str(y_init), imgsz=960, epochs=35, patience=12, batch=4, device=0, workers=0,
        cache="ram", optimizer="AdamW", lr0=0.0001, lrf=0.05, cos_lr=True,
        warmup_epochs=0.0, warmup_bias_lr=0.0001, freeze=4,
        mixup=0.05, erasing=0.15, close_mosaic=8, seed=42,
        project=str(RUNS_DIR), name="V2_801010_s2", exist_ok=True, plots=True, verbose=False,
    )
    s2_best = RUNS_DIR / "V2_801010_s2" / "weights" / "best.pt"
    s2_m32 = RUNS_DIR / "V2_801010_s2" / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s2_best, s2_m32)

    # Select best among S1, S2, Soup(30/50/70) strictly on Val 110
    print("\n================ MODEL SOUP SELECTION ON VAL 110 ================")
    cands = [("s1", s1_m32), ("s2", s2_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp_pt = RUNS_DIR / f"V2_801010_soup{int(alpha*100)}.pt"
        make_soup(s1_best, s2_best, alpha, sp_pt)
        cands.append((f"soup{int(alpha*100)}", sp_pt))

    val_cands = {}
    best_name, best_pt, best_map = None, None, -1.0
    for cname, cpt in cands:
        res = YOLO(str(cpt)).val(data=str(y_m32), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
        val_cands[cname] = {k: met[k] for k in ("mAP50_95", "mAP50", "precision", "recall")}
        print(f"  {cname:<8} Val_110: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f}")
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt

    shutil.copy2(best_pt, OUT_PT)
    print(f"  >>> WINNER: {best_name} (Val_110 mAP50-95={best_map:.4f}) -> {OUT_PT.name}")

    # Head-to-head evaluation on Val_110, Test_110, and 100% unseen ext400_unseen
    print("\n================ FINAL HEAD-TO-HEAD EVALUATION ================")
    models = [
        ("V0_y26l_960", PILOT / "yolo26l.pt", True, False),
        ("V1_y26l_960_96imgs", PILOT / "M32_best_yolo26.pt", False, False),
        ("V2_y26l_960_495imgs", PILOT / "M32_V2_best_yolo26.pt", False, False),
        ("V2_y26l_960_875imgs", OUT_PT, False, False),
        ("V2_y26l_960_875_TTA", OUT_PT, False, True),
    ]
    eval_res = {}
    for mname, wp, is_coco, use_tta in models:
        m = YOLO(str(wp))
        eval_res[mname] = {}
        for sp_key, y10, y8, sp_arg in [
            ("val_110", y_m32, y_cval, "val"),
            ("test_110", y_m32, y_ctest, "test"),
            ("ext400_unseen", y_ext10, y_ext8, "val"),
        ]:
            if is_coco:
                res = m.val(data=str(y8), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
                met = extract_metrics(res, COCO_TO_M32)
            else:
                res = m.val(data=str(y10), split=sp_arg, imgsz=960, batch=8 if not use_tta else 4, workers=0, device=0, augment=use_tta, plots=False, verbose=False)
                met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
            eval_res[mname][sp_key] = met
            m95 = met["mAP50_95_all10_effective"] if is_coco else met["mAP50_95"]
            m50 = met["mAP50_all10_effective"] if is_coco else met["mAP50"]
            print(f"  {mname:<21} | {sp_key:<13} | mAP50-95={m95:.4f} | mAP50={m50:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f}")

    for td in tmp_dirs:
        if td.exists():
            shutil.rmtree(td)

    rep = {
        "elapsed_sec": round(time.time() - t0, 1),
        "dataset": ds_summary,
        "winner": best_name,
        "val110_candidates": val_cands,
        "evaluation": eval_res,
        "weights": str(OUT_PT),
    }
    REPORT_JSON.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 80/10/10 EXPERIMENT COMPLETE in {rep['elapsed_sec']}s -> {REPORT_JSON} ===")


if __name__ == "__main__":
    main()
