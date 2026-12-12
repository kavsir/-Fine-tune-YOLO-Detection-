"""End-to-end M32 V2 Dataset Build, 2-Stage Fine-tune + Model Soup (YOLO26l & YOLO26m @ 960), Final Locked Evaluation (Val_300, Test_300, ext1000), and Visual Demo Panels."""
import csv
import io
import json
import shutil
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
DS_DIR = PILOT / "v2_dataset"
RUNS_DIR = PILOT / "runs_v2"
DEMO_OUT = PILOT / "final_demo_v2"
REPORT_JSON = PILOT / "v2_final_report.json"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
# Temporary class 0 name 'person' enables Ultralytics cls_remap=True to transfer 8/10 COCO cls head rows (instead of 7/10).
CLASSES_INIT = ["person"] + CLASSES[1:]
C2I = {c: i for i, c in enumerate(CLASSES)}
M32_TO_COCO = {
    "pedestrian": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "bus": 5, "train": 6, "truck": 7, "traffic light": 9,
}
COCO_TO_M32 = {v: k for k, v in M32_TO_COCO.items()}

COLORS = {
    "pedestrian": (255, 107, 116), "rider": (255, 179, 71), "car": (56, 217, 208),
    "truck": (96, 165, 250), "bus": (167, 139, 250), "train": (244, 114, 182),
    "motorcycle": (251, 146, 60), "bicycle": (74, 222, 128),
    "traffic light": (250, 204, 21), "traffic sign": (248, 198, 106),
}


def load_xml_items(path: Path):
    """Read CVAT XML directly from .xml file or inside a .zip archive."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            xname = [n for n in z.namelist() if n.lower().endswith(".xml")][0]
            root = ET.fromstring(z.read(xname))
    else:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
    out = []
    for el in root.findall("image"):
        im = Path(el.attrib["name"]).name
        w, h = float(el.attrib["width"]), float(el.attrib["height"])
        boxes = []
        for b in el.findall("box"):
            lbl = b.attrib["label"]
            x1, y1, x2, y2 = [float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
            boxes.append((lbl, x1, y1, x2, y2))
        out.append((im, w, h, boxes))
    return out


def build_v2_dataset():
    """Assemble clean anti-leakage 495 train / 300 val / 300 test dataset strictly from team labels."""
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for sp in ("train", "val", "test"):
        (DS_DIR / "images" / sp).mkdir(parents=True)
        (DS_DIR / "labels" / sp).mkdir(parents=True)

    # Load SHA-256 map from BDD100K 5K metadata for anti-leakage proof
    sha_map = {}
    bdd_split_map = {}
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        for r in csv.DictReader(io.StringIO(dz.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            sha_map[r["image"]] = r["sha256"]
            bdd_split_map[r["image"]] = r["split"]

        # Sources (strictly team-labeled, latest 0-rule clean versions)
        train_sources = [
            PILOT / "cleaned_annotations/an_cleaned_annotations.xml",
            PILOT / "cleaned_annotations/Lonh_cleaned_annotations.xml",
            ROOT / "Phase2_Submissions/clean/Phase1_Updated/Part03_Thanh_Reviewed_1.zip",
            ROOT / "Phase2_Submissions/clean/Phase1_Updated/Part04_Thuy_PreLabel.zip",
            ROOT / "Phase2_Submissions/clean/Train_V2_500/TrainV2_02_Long_done.zip",
            ROOT / "Phase2_Submissions/clean/Train_V2_500/TrainV2_03_Thanh_done.zip",
            ROOT / "Phase2_Submissions/clean/Train_V2_500/TrainV2_04_Thuy_done.zip",
        ]
        val_sources = sorted((ROOT / "Phase2_Submissions/clean/Val_300").glob("*.zip"))
        test_sources = sorted((ROOT / "Phase2_Submissions/clean/Test_300").glob("*.zip"))

        split_names = {"train": set(), "val": set(), "test": set()}
        split_shas = {"train": set(), "val": set(), "test": set()}
        split_cls = {"train": Counter(), "val": Counter(), "test": Counter()}
        train_img_classes = {}

        def write_split(sp, sources):
            for src in sources:
                for im, w, h, boxes in load_xml_items(src):
                    assert im not in split_names[sp], f"Duplicate image {im} in {sp}"
                    split_names[sp].add(im)
                    if im in sha_map:
                        split_shas[sp].add(sha_map[im])
                    bdd_sp = bdd_split_map[im]
                    (DS_DIR / "images" / sp / im).write_bytes(dz.read(f"bdd100k-m32-5k/images/{bdd_sp}/{im}"))
                    lines = []
                    cset = set()
                    for lbl, x1, y1, x2, y2 in boxes:
                        xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                        yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                        bw = max(0.0, min(1.0, (x2 - x1) / w))
                        bh = max(0.0, min(1.0, (y2 - y1) / h))
                        cid = C2I[lbl]
                        lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                        split_cls[sp][lbl] += 1
                        cset.add(lbl)
                    (DS_DIR / "labels" / sp / f"{Path(im).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                    if sp == "train":
                        train_img_classes[im] = cset

        write_split("train", train_sources)
        write_split("val", val_sources)
        write_split("test", test_sources)

    # Hard anti-leakage assertions across train, val, test (both filename and SHA-256)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert len(split_names[a] & split_names[b]) == 0, f"Name leak between {a} & {b}"
        assert len(split_shas[a] & split_shas[b]) == 0, f"SHA-256 leak between {a} & {b}"

    # Build rare-class balanced train list (strictly within the 495 train images)
    bal_paths = []
    for im in sorted(split_names["train"]):
        cset = train_img_classes[im]
        reps = 1
        if "train" in cset:
            reps = 5
        elif "motorcycle" in cset or "rider" in cset:
            reps = 2
        p_str = (DS_DIR / "images" / "train" / im).as_posix()
        bal_paths.extend([p_str] * reps)
    bal_txt = DS_DIR / "train_balanced.txt"
    bal_txt.write_text("\n".join(bal_paths) + "\n", encoding="utf-8")

    # Write YAML configs (init with 'person' for 8/10 COCO remap, plus canonical M32 names)
    def write_yaml(fname, names_list, train_ref):
        p = DS_DIR / fname
        p.write_text(
            f"path: {DS_DIR.as_posix()}\ntrain: {train_ref}\nval: images/val\ntest: images/test\nnames:\n"
            + "\n".join(f"  {i}: {c}" for i, c in enumerate(names_list)) + "\n",
            encoding="utf-8",
        )
        return p

    yaml_init = write_yaml("m32_v2_init.yaml", CLASSES_INIT, bal_txt.as_posix())
    yaml_m32 = write_yaml("m32_v2.yaml", CLASSES, "images/train")

    summary = {
        sp: {"images": len(split_names[sp]), "boxes": sum(split_cls[sp].values()), "classes": dict(split_cls[sp])}
        for sp in ("train", "val", "test")
    }
    summary["train_balanced_entries"] = len(bal_paths)
    summary["anti_leakage_verified"] = True
    print("=== V2 DATASET BUILT (ANTI-LEAKAGE PASS) ===")
    for sp in ("train", "val", "test"):
        print(f"  {sp:<6}: {summary[sp]['images']} imgs, {summary[sp]['boxes']} boxes | {summary[sp]['classes']}")
    print(f"  train_balanced.txt: {len(bal_paths)} entries")
    return yaml_init, yaml_m32, summary


def rename_ckpt_to_m32(src_pt: Path, dst_pt: Path):
    """Ensure saved checkpoint carries canonical M32 10-class names (0: pedestrian)."""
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
    """Linear weight interpolation: alpha * S2 + (1 - alpha) * S1 on floating parameters."""
    c1 = torch.load(s1_pt, map_location="cpu", weights_only=False)
    c2 = torch.load(s2_pt, map_location="cpu", weights_only=False)
    for key in ("ema", "model"):
        if c1.get(key) is not None and c2.get(key) is not None:
            sd1 = c1[key].state_dict()
            sd2 = c2[key].state_dict()
            blended = {}
            for k in sd2:
                if sd2[k].is_floating_point():
                    blended[k] = (alpha * sd2[k].float() + (1.0 - alpha) * sd1[k].float()).to(sd2[k].dtype)
                else:
                    blended[k] = sd2[k]
            c2[key].load_state_dict(blended)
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
    common_vals = [per_cls[c]["mAP50_95"] for c in M32_TO_COCO if c in per_cls]
    if len(common_vals) == 8:
        m["mAP50_95_8common"] = round(sum(common_vals) / 8.0, 4)
        m["mAP50_8common"] = round(sum(per_cls[c]["mAP50"] for c in M32_TO_COCO) / 8.0, 4)
        m["mAP50_95_all10_effective"] = round(sum(common_vals) / 10.0, 4)
        m["mAP50_all10_effective"] = round(sum(per_cls[c]["mAP50"] for c in M32_TO_COCO) / 10.0, 4)
    return m


def train_two_stage_and_soup(tag: str, base_pt: Path, yaml_init: Path, yaml_m32: Path, final_out_pt: Path, reuse_s1: bool = True):
    """Run Stage 1 (or reuse converged best.pt) -> Turbo Stage 2 (workers=4, batch=6, freeze=6) -> Soup on Val_300."""
    print(f"\n================ TRAINING {tag} (TURBO) ================")
    t0 = time.time()

    s1_name = f"{tag}_s1"
    s1_best = RUNS_DIR / s1_name / "weights" / "best.pt"
    if reuse_s1 and s1_best.exists():
        print(f"  [REUSE] Converged Stage 1 checkpoint found: {s1_best} ({s1_best.stat().st_size:,} bytes)")
    else:
        m1 = YOLO(str(base_pt))
        m1.train(
            data=str(yaml_init), imgsz=960, epochs=25, patience=8, batch=8, device=0,
            workers=4, cache="ram", optimizer="AdamW", lr0=0.0005, lrf=0.05, cos_lr=True,
            freeze=10, mixup=0.10, erasing=0.20, close_mosaic=5, seed=42,
            project=str(RUNS_DIR), name=s1_name, exist_ok=True, plots=True, verbose=False,
        )
    s1_m32 = RUNS_DIR / s1_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s1_best, s1_m32)

    # Turbo Stage 2: workers=4 parallelizes CPU mosaic/aug; freeze=6 + batch=6 stays safely <7 GB VRAM on RTX 4070
    s2_name = f"{tag}_s2"
    m2 = YOLO(str(s1_best))
    m2.train(
        data=str(yaml_init),
        imgsz=960,
        epochs=18,
        patience=6,
        batch=6,
        device=0,
        workers=4,
        cache="ram",
        optimizer="AdamW",
        lr0=0.0001,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=0.0,
        warmup_bias_lr=0.0001,
        freeze=6,
        mixup=0.05,
        erasing=0.15,
        close_mosaic=4,
        seed=42,
        project=str(RUNS_DIR),
        name=s2_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    s2_best = RUNS_DIR / s2_name / "weights" / "best.pt"
    s2_m32 = RUNS_DIR / s2_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s2_best, s2_m32)

    # Evaluate S1, S2, and Soup candidates strictly on Val_300
    candidates = [("s1", s1_m32), ("s2", s2_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp_pt = RUNS_DIR / f"{tag}_soup{int(alpha*100)}.pt"
        make_soup(s1_best, s2_best, alpha, sp_pt)
        candidates.append((f"soup{int(alpha*100)}", sp_pt))

    val_scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    for cname, cpt in candidates:
        res = YOLO(str(cpt)).val(data=str(yaml_m32), split="val", imgsz=960, batch=8, workers=4, device=0, plots=False, verbose=False)
        met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
        val_scores[cname] = {"mAP50_95": met["mAP50_95"], "mAP50": met["mAP50"], "precision": met["precision"], "recall": met["recall"]}
        print(f"  [{tag}] {cname:<8} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f}")
        if met["mAP50_95"] > best_map:
            best_map = met["mAP50_95"]
            best_name = cname
            best_pt = cpt

    shutil.copy2(best_pt, final_out_pt)
    elapsed = round(time.time() - t0, 1)
    print(f"  >>> WINNER {tag}: {best_name} (Val_300 mAP50-95={best_map:.4f}) saved -> {final_out_pt.name} ({elapsed}s)")
    return {"winner": best_name, "elapsed_sec": elapsed, "val300_candidates": val_scores}


def build_coco8_yaml_for_split(split: str):
    """Create lightweight COCO-8 label view for evaluating pretrained V0 on val/test."""
    view_dir = DS_DIR / f"coco8_{split}"
    if view_dir.exists():
        shutil.rmtree(view_dir)
    (view_dir / "images").mkdir(parents=True)
    (view_dir / "labels").mkdir(parents=True)
    for img_p in (DS_DIR / "images" / split).glob("*.jpg"):
        shutil.copy2(img_p, view_dir / "images" / img_p.name)
        lbl_p = DS_DIR / "labels" / split / f"{img_p.stem}.txt"
        out_lines = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                cname = CLASSES[int(parts[0])]
                if cname in M32_TO_COCO:
                    out_lines.append(f"{M32_TO_COCO[cname]} " + " ".join(parts[1:]))
        (view_dir / "labels" / f"{img_p.stem}.txt").write_text("\n".join(out_lines), encoding="utf-8")
    coco_names = YOLO(str(PILOT / "yolo26l.pt")).names
    y = view_dir / f"coco8_{split}.yaml"
    y.write_text(
        f"path: {view_dir.as_posix()}\ntrain: images\nval: images\nnames:\n"
        + "\n".join(f"  {i}: {c}" for i, c in coco_names.items()) + "\n",
        encoding="utf-8",
    )
    return y, view_dir


def build_ext1000_eval():
    """Build external 1,000-image BDD100K val set (>= 20 px GT) for apples-to-apples comparison vs authors."""
    ext_dir = DS_DIR / "ext1000"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    (ext_dir / "images").mkdir(parents=True)
    (ext_dir / "labels").mkdir(parents=True)
    (ext_dir / "coco8" / "images").mkdir(parents=True)
    (ext_dir / "coco8" / "labels").mkdir(parents=True)
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        imgs = [n for n in dz.namelist() if n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg")]
        for n in imgs:
            im = Path(n).name
            stem = Path(im).stem
            raw = dz.read(n)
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
                    bw_px, bh_px = float(parts[3]) * 1280.0, float(parts[4]) * 720.0
                    if min(bw_px, bh_px) < 20.0:
                        continue
                    l10.append(line)
                    cname = CLASSES[cid]
                    if cname in M32_TO_COCO:
                        l8.append(f"{M32_TO_COCO[cname]} " + " ".join(parts[1:]))
            (ext_dir / "labels" / f"{stem}.txt").write_text("\n".join(l10), encoding="utf-8")
            (ext_dir / "coco8" / "labels" / f"{stem}.txt").write_text("\n".join(l8), encoding="utf-8")
    y10 = ext_dir / "ext1000_10.yaml"
    y10.write_text(f"path: {ext_dir.as_posix()}\ntrain: images\nval: images\nnames:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n", encoding="utf-8")
    coco_names = YOLO(str(PILOT / "yolo26l.pt")).names
    y8 = ext_dir / "coco8" / "ext1000_8.yaml"
    y8.write_text(f"path: {(ext_dir / 'coco8').as_posix()}\ntrain: images\nval: images\nnames:\n" + "\n".join(f"  {i}: {c}" for i, c in coco_names.items()) + "\n", encoding="utf-8")
    return y10, y8, ext_dir


def draw_panel(img_rgb: Image.Image, boxes, title: str):
    im = img_rgb.copy()
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        tfont = ImageFont.truetype("arialbd.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
        tfont = font
    for lbl, x1, y1, x2, y2, score in boxes:
        clr = COLORS.get(lbl, (255, 255, 255))
        dr.rectangle([x1, y1, x2, y2], outline=clr, width=3)
        tag = f"{lbl} {score:.2f}" if score is not None else lbl
        tw = len(tag) * 9 + 8
        ty = max(0, y1 - 22)
        dr.rectangle([x1, ty, x1 + tw, ty + 22], fill=clr)
        dr.text((x1 + 4, ty + 2), tag, fill=(16, 24, 39), font=font)
    dr.rectangle([0, 0, im.width, 38], fill=(16, 24, 39))
    dr.text((12, 6), title, fill=(244, 247, 251), font=tfont)
    return im


def generate_test_demos(v2_pt: Path):
    """Create 6 side-by-side 4-panel (GT | V0 | V1 | V2) comparisons on unseen Test_300 images."""
    if DEMO_OUT.exists():
        shutil.rmtree(DEMO_OUT)
    DEMO_OUT.mkdir(parents=True)

    # Pick 6 diverse Test_300 images containing rare classes / signs / lights / night
    cand = []
    for lbl_p in sorted((DS_DIR / "labels" / "test").glob("*.txt")):
        lines = [l.split() for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        cids = {int(l[0]) for l in lines}
        rare = len(cids & {1, 3, 4, 5, 6, 7})
        score = (10 if 5 in cids else 0) + rare * 3 + (2 if 9 in cids else 0) + min(len(lines), 15) * 0.2
        cand.append((score, lbl_p.stem, lines))
    cand.sort(key=lambda x: -x[0])
    chosen = cand[:6]

    m_v0 = YOLO(str(PILOT / "yolo26l.pt"))
    m_v1 = YOLO(str(PILOT / "M32_best_yolo26.pt"))
    m_v2 = YOLO(str(v2_pt))

    saved = []
    for _, stem, gt_lines in chosen:
        img_p = DS_DIR / "images" / "test" / f"{stem}.jpg"
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        gt_boxes = []
        for parts in gt_lines:
            cid = int(parts[0])
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            gt_boxes.append((CLASSES[cid], (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h, None))

        def pred_boxes(model, is_coco=False):
            r = model.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
            out = []
            for b in r.boxes:
                cid = int(b.cls.item())
                if is_coco:
                    if cid not in COCO_TO_M32:
                        continue
                    lbl = COCO_TO_M32[cid]
                else:
                    lbl = CLASSES[cid]
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                if min(x2 - x1, y2 - y1) < 20.0:
                    continue
                out.append((lbl, x1, y1, x2, y2, float(b.conf.item())))
            return out

        p_gt = draw_panel(im, gt_boxes, f"Team GT ({len(gt_boxes)} boxes)")
        p_v0 = draw_panel(im, pred_boxes(m_v0, True), "V0 Pretrained (YOLO26l · 8 cls)")
        p_v1 = draw_panel(im, pred_boxes(m_v1, False), "V1 Fine-tuned (96 imgs)")
        p_v2 = draw_panel(im, pred_boxes(m_v2, False), "V2 Fine-tuned (495 imgs)")

        # 2x2 crisp grid (2560 x 1440 -> resize to 1920 x 1080)
        grid = Image.new("RGB", (w * 2, h * 2), (16, 24, 39))
        grid.paste(p_gt, (0, 0))
        grid.paste(p_v0, (w, 0))
        grid.paste(p_v1, (0, h))
        grid.paste(p_v2, (w, h))
        grid = grid.resize((1920, 1080), Image.Resampling.LANCZOS)
        out_f = DEMO_OUT / f"test_compare_{stem}.jpg"
        grid.save(out_f, quality=92)
        saved.append(out_f.name)
    print(f"Saved {len(saved)} Test_300 4-panel demo images to {DEMO_OUT}: {saved}")
    return saved


def main():
    t_start = time.time()
    yaml_init, yaml_m32, ds_summary = build_v2_dataset()

    v2_l_pt = PILOT / "M32_V2_best_yolo26.pt"
    train_l = train_two_stage_and_soup("V2_y26l_960", PILOT / "yolo26l.pt", yaml_init, yaml_m32, v2_l_pt, reuse_s1=True)

    # Final ONE-SHOT LOCKED EVALUATION across Val_300, Test_300, and ext1000
    print("\n================ FINAL LOCKED EVALUATION ================")
    y_coco_val, d_cv = build_coco8_yaml_for_split("val")
    y_coco_test, d_ct = build_coco8_yaml_for_split("test")
    y_ext10, y_ext8, d_ext = build_ext1000_eval()

    models = [
        ("V0_y26l_960", PILOT / "yolo26l.pt", True, False),
        ("V1_y26m_960", PILOT / "M32_best_yolo26m.pt", False, False),
        ("V1_y26l_960", PILOT / "M32_best_yolo26.pt", False, False),
        ("V2_y26l_960", v2_l_pt, False, False),
        ("V2_y26l_960_TTA", v2_l_pt, False, True),
    ]

    eval_results = {}
    for mname, wpath, is_coco, use_tta in models:
        m = YOLO(str(wpath))
        eval_results[mname] = {}
        for sp_key, y10, y8, sp_arg in [
            ("val_300", yaml_m32, y_coco_val, "val"),
            ("test_300", yaml_m32, y_coco_test, "test"),
            ("ext1000", y_ext10, y_ext8, "val"),
        ]:
            if use_tta and sp_key == "ext1000":
                continue
            if is_coco:
                res = m.val(data=str(y8), split="val", imgsz=960, batch=8, workers=4, device=0, plots=False, verbose=False)
                met = extract_metrics(res, COCO_TO_M32)
            else:
                res = m.val(data=str(y10), split=sp_arg, imgsz=960, batch=8 if not use_tta else 4, workers=4, device=0, augment=use_tta, plots=False, verbose=False)
                met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
            eval_results[mname][sp_key] = met
            m95 = met["mAP50_95_all10_effective"] if is_coco else met["mAP50_95"]
            m50 = met["mAP50_all10_effective"] if is_coco else met["mAP50"]
            print(f"  {mname:<16} | {sp_key:<8} | 10-cls mAP50-95={m95:.4f} | mAP50={m50:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f} | {met['speed_ms']:.1f}ms")

    demo_files = generate_test_demos(v2_l_pt)

    for d in (d_cv, d_ct, d_ext):
        if d.exists():
            shutil.rmtree(d)

    full_report = {
        "total_elapsed_sec": round(time.time() - t_start, 1),
        "dataset": ds_summary,
        "training": {"V2_y26l_960": train_l},
        "evaluation": eval_results,
        "demo_files": demo_files,
        "weights": {"v2_l": str(v2_l_pt)},
    }
    REPORT_JSON.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL V2 TRAINING & LOCKED EVALUATION COMPLETE in {full_report['total_elapsed_sec']}s ===")
    print("Saved report:", REPORT_JSON)


if __name__ == "__main__":
    main()
