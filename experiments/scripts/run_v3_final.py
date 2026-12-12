"""End-to-end M32 V3 Dataset Build (3,155 Pure Manual Train Images), 2-Stage Fine-tune + Model Soup (YOLO26l @ 960), Final Locked Evaluation (Val_300, Test_300, ext1000), and 4-Panel Visual Demo."""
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
DS_DIR = PILOT / "v3_dataset"
RUNS_DIR = PILOT / "runs_v3"
DEMO_OUT = PILOT / "final_demo_v3"
REPORT_JSON = PILOT / "v3_final_report.json"
FINAL_PT = PILOT / "M32_V3_best_yolo26.pt"
V2_REPORT_JSON = PILOT / "v2_final_report.json"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
# Temporary class 0 name 'person' enables Ultralytics cls_remap=True to transfer 8/10 COCO cls head rows.
CLASSES_INIT = ["person"] + CLASSES[1:]
C2I = {c: i for i, c in enumerate(CLASSES)}
M32_TO_COCO = {
    "pedestrian": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "bus": 5, "train": 6, "truck": 7, "traffic light": 9,
}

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
            xname = sorted([n for n in z.namelist() if n.lower().endswith(".xml")], key=len)[0]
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


def build_v3_dataset():
    """Assemble clean anti-leakage 3,155 train / 300 val / 300 test dataset strictly from verified manual labels."""
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for sp in ("train", "val", "test"):
        (DS_DIR / "images" / sp).mkdir(parents=True)
        (DS_DIR / "labels" / sp).mkdir(parents=True)

    sha_map = {}
    bdd_split_map = {}
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        for r in csv.DictReader(io.StringIO(dz.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            sha_map[r["image"]] = r["sha256"]
            bdd_split_map[r["image"]] = r["split"]

        # Pure manual-reviewed train sources (3,155 imgs = 120 P1 + 500 P2 + 2,535 P3 An/Long/Thanh; excludes Thuy's 845 P3 imgs)
        train_sources = [
            PILOT / "cleaned_annotations/an_cleaned_annotations.xml",
            PILOT / "cleaned_annotations/Lonh_cleaned_annotations.xml",
            ROOT / "Phase2_Submissions/clean/Phase1_Updated/Part03_Thanh_Reviewed_1.zip",
            ROOT / "Phase2_Submissions/clean/Phase1_Updated/Part04_Thuy_PreLabel.zip",
            ROOT / "Phase3_Submissions/clean/Phase2_Backlog/TrainV2_01_An_done.zip",
            ROOT / "Phase2_Submissions/clean/Train_V2_500/TrainV2_02_Long_done.zip",
            ROOT / "Phase2_Submissions/clean/Train_V2_500/TrainV2_03_Thanh_done.zip",
            ROOT / "Phase2_Submissions/clean/Train_V2_500/TrainV2_04_Thuy_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier1_LowConf/P3_LowConf_01_An_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier1_LowConf/P3_LowConf_02_Long_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier1_LowConf/P3_LowConf_03_Thanh_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier2_MedConf/P3_MedConf_01_An_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier2_MedConf/P3_MedConf_02_Long_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier2_MedConf/P3_MedConf_03_Thanh_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier3_HighConf/P3_HighConf_01_An_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier3_HighConf/P3_HighConf_02_Long_done.zip",
            ROOT / "Phase3_Submissions/clean/Tier3_HighConf/P3_HighConf_03_Thanh_done.zip",
        ]
        val_sources = sorted((ROOT / "Phase2_Submissions/clean/Val_300").glob("*.zip"))
        test_sources = sorted((ROOT / "Phase2_Submissions/clean/Test_300").glob("*.zip"))

        split_names = {"train": set(), "val": set(), "test": set()}
        split_shas = {"train": set(), "val": set(), "test": set()}
        split_cls = {"train": Counter(), "val": Counter(), "test": Counter()}
        train_img_classes = {}
        under20_train = []

        def write_split(sp, sources):
            for src in sources:
                assert src.exists(), f"Missing source: {src}"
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
                        if sp == "train" and min(round(x2 - x1, 2), round(y2 - y1, 2)) < 20.0:
                            under20_train.append((src.name, im, lbl, round(x2 - x1, 2), round(y2 - y1, 2)))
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

    # Hard assertions: exact counts, zero <20px boxes in train, and zero cross-split leakage
    assert len(split_names["train"]) == 3155, f"Expected 3155 train imgs, got {len(split_names['train'])}"
    assert len(split_names["val"]) == 300, f"Expected 300 val imgs, got {len(split_names['val'])}"
    assert len(split_names["test"]) == 300, f"Expected 300 test imgs, got {len(split_names['test'])}"
    assert len(under20_train) == 0, f"Found {len(under20_train)} <20px train boxes: {under20_train[:5]}"
    total_train_boxes = sum(split_cls["train"].values())
    assert total_train_boxes == 28614, f"Expected 28614 train boxes, got {total_train_boxes}"
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert len(split_names[a] & split_names[b]) == 0, f"Name leak between {a} & {b}"
        assert len(split_shas[a] & split_shas[b]) == 0, f"SHA-256 leak between {a} & {b}"

    # Rare-class balanced train list strictly within the 3,155 train images
    bal_paths = []
    for im in sorted(split_names["train"]):
        cset = train_img_classes[im]
        reps = 1
        if "train" in cset:
            reps = 8
        elif "motorcycle" in cset or "rider" in cset:
            reps = 2
        p_str = (DS_DIR / "images" / "train" / im).as_posix()
        bal_paths.extend([p_str] * reps)
    bal_txt = DS_DIR / "train_balanced.txt"
    bal_txt.write_text("\n".join(bal_paths) + "\n", encoding="utf-8")

    def write_yaml(fname, names_list, train_ref):
        p = DS_DIR / fname
        p.write_text(
            f"path: {DS_DIR.as_posix()}\ntrain: {train_ref}\nval: images/val\ntest: images/test\nnames:\n"
            + "\n".join(f"  {i}: {c}" for i, c in enumerate(names_list)) + "\n",
            encoding="utf-8",
        )
        return p

    yaml_init = write_yaml("m32_v3_init.yaml", CLASSES_INIT, bal_txt.as_posix())
    yaml_m32 = write_yaml("m32_v3.yaml", CLASSES, "images/train")

    summary = {
        sp: {"images": len(split_names[sp]), "boxes": sum(split_cls[sp].values()), "classes": dict(split_cls[sp])}
        for sp in ("train", "val", "test")
    }
    summary["train_balanced_entries"] = len(bal_paths)
    summary["anti_leakage_verified"] = True
    summary["under20px_train_boxes"] = 0
    print("=== V3 DATASET BUILT (3,155 PURE MANUAL IMGS · ANTI-LEAKAGE PASS) ===")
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
    """Linear weight interpolation: alpha * S2 + (1 - alpha) * S1 on effective (EMA or model) parameters."""
    c1 = torch.load(s1_pt, map_location="cpu", weights_only=False)
    c2 = torch.load(s2_pt, map_location="cpu", weights_only=False)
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


def train_two_stage_and_soup(tag: str, base_pt: Path, yaml_init: Path, yaml_m32: Path, final_out_pt: Path, reuse_s1: bool = True):
    """Run Stage 1 (freeze=10) -> Stage 2 (freeze=0 full unfreeze) -> Model Soup selection on Val_300."""
    print(f"\n================ TRAINING {tag} (V3 2-STAGE + SOUP) ================")
    t0 = time.time()

    s1_name = f"{tag}_s1"
    s1_best = RUNS_DIR / s1_name / "weights" / "best.pt"
    if reuse_s1 and s1_best.exists():
        print(f"  [REUSE] Stage 1 checkpoint found: {s1_best} ({s1_best.stat().st_size:,} bytes)")
    else:
        m1 = YOLO(str(base_pt))
        m1.train(
            data=str(yaml_init), imgsz=960, epochs=15, patience=5, batch=8, device=0,
            workers=0, cache=False, optimizer="AdamW", lr0=0.0006, lrf=0.05, cos_lr=True,
            freeze=10, mixup=0.10, erasing=0.20, close_mosaic=3, seed=42,
            project=str(RUNS_DIR), name=s1_name, exist_ok=True, plots=True, verbose=False,
        )
    s1_m32 = RUNS_DIR / s1_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s1_best, s1_m32)

    s2_name = f"{tag}_s2"
    m2 = YOLO(str(s1_best))
    m2.train(
        data=str(yaml_init),
        imgsz=960,
        epochs=20,
        patience=6,
        batch=4,
        nbs=64,
        device=0,
        workers=0,
        cache=False,
        optimizer="AdamW",
        lr0=0.00015,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=1.0,
        freeze=0,
        mixup=0.08,
        erasing=0.15,
        close_mosaic=5,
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

    candidates = [("s1", s1_m32), ("s2", s2_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp_pt = RUNS_DIR / f"{tag}_soup{int(alpha * 100)}.pt"
        make_soup(s1_best, s2_best, alpha, sp_pt)
        candidates.append((f"soup{int(alpha * 100)}", sp_pt))

    val_scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    for cname, cpt in candidates:
        res = YOLO(str(cpt)).val(data=str(yaml_m32), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res, {i: c for i, c in enumerate(CLASSES)})
        val_scores[cname] = {"mAP50_95": met["mAP50_95"], "mAP50": met["mAP50"], "precision": met["precision"], "recall": met["recall"], "f1": met["f1"]}
        print(f"  [{tag}] {cname:<8} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f}")
        if met["mAP50_95"] > best_map:
            best_map = met["mAP50_95"]
            best_name = cname
            best_pt = cpt

    shutil.copy2(best_pt, final_out_pt)
    elapsed = round(time.time() - t0, 1)
    print(f"  >>> WINNER {tag}: {best_name} (Val_300 mAP50-95={best_map:.4f}) saved -> {final_out_pt.name} ({elapsed}s)")
    return {"winner": best_name, "elapsed_sec": elapsed, "val300_candidates": val_scores}


def build_ext1000_eval():
    """Build external 1,000-image BDD100K val set (>= 20 px GT) for apples-to-apples comparison vs authors."""
    ext_dir = DS_DIR / "ext1000"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    (ext_dir / "images").mkdir(parents=True)
    (ext_dir / "labels").mkdir(parents=True)
    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as dz:
        imgs = [n for n in dz.namelist() if n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg")]
        for n in imgs:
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


def generate_test_demos(v3_pt: Path):
    """Create 6 side-by-side 4-panel (Team GT | V1 | V2 | V3) comparisons on unseen Test_300 images."""
    if DEMO_OUT.exists():
        shutil.rmtree(DEMO_OUT)
    DEMO_OUT.mkdir(parents=True)

    cand = []
    for lbl_p in sorted((DS_DIR / "labels" / "test").glob("*.txt")):
        lines = [l.split() for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        cids = {int(l[0]) for l in lines}
        rare = len(cids & {1, 3, 4, 5, 6, 7})
        score = (10 if 5 in cids else 0) + rare * 3 + (2 if 9 in cids else 0) + min(len(lines), 15) * 0.2
        cand.append((score, lbl_p.stem, lines))
    cand.sort(key=lambda x: -x[0])
    chosen = cand[:6]

    m_v1 = YOLO(str(PILOT / "M32_best_yolo26.pt"))
    m_v2 = YOLO(str(PILOT / "M32_V2_best_yolo26.pt"))
    m_v3 = YOLO(str(v3_pt))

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

        def pred_boxes(model):
            r = model.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
            out = []
            for b in r.boxes:
                cid = int(b.cls.item())
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                if min(round(x2 - x1, 2), round(y2 - y1, 2)) < 20.0:
                    continue
                out.append((CLASSES[cid], x1, y1, x2, y2, float(b.conf.item())))
            return out

        p_gt = draw_panel(im, gt_boxes, f"Team GT ({len(gt_boxes)} boxes)")
        p_v1 = draw_panel(im, pred_boxes(m_v1), "V1 Fine-tuned (96 imgs)")
        p_v2 = draw_panel(im, pred_boxes(m_v2), "V2 Fine-tuned (495 imgs)")
        p_v3 = draw_panel(im, pred_boxes(m_v3), "V3 Fine-tuned (3,155 imgs)")

        grid = Image.new("RGB", (w * 2, h * 2), (16, 24, 39))
        grid.paste(p_gt, (0, 0))
        grid.paste(p_v1, (w, 0))
        grid.paste(p_v2, (0, h))
        grid.paste(p_v3, (w, h))
        grid = grid.resize((1920, 1080), Image.Resampling.LANCZOS)
        out_f = DEMO_OUT / f"test_compare_{stem}.jpg"
        grid.save(out_f, quality=92)
        saved.append(out_f.name)
    print(f"Saved {len(saved)} Test_300 4-panel demo images to {DEMO_OUT}: {saved}")
    return saved


def main():
    t_start = time.time()
    yaml_init, yaml_m32, ds_summary = build_v3_dataset()

    train_l = train_two_stage_and_soup("V3_y26l_960", PILOT / "yolo26l.pt", yaml_init, yaml_m32, FINAL_PT, reuse_s1=True)

    print("\n================ FINAL LOCKED EVALUATION (V3 & V3+TTA) ================")
    y_ext10, d_ext = build_ext1000_eval()

    eval_results = {}
    if V2_REPORT_JSON.exists():
        v2_rep = json.loads(V2_REPORT_JSON.read_text(encoding="utf-8"))
        for bk in ("V0_y26l_960", "V1_y26m_960", "V1_y26l_960", "V2_y26l_960", "V2_y26l_960_TTA"):
            if bk in v2_rep.get("evaluation", {}):
                eval_results[bk] = v2_rep["evaluation"][bk]

    idx_to_m32 = {i: c for i, c in enumerate(CLASSES)}
    for mname, use_tta in [("V3_y26l_960", False), ("V3_y26l_960_TTA", True)]:
        m = YOLO(str(FINAL_PT))
        eval_results[mname] = {}
        for sp_key, y10, sp_arg in [
            ("val_300", yaml_m32, "val"),
            ("test_300", yaml_m32, "test"),
            ("ext1000", y_ext10, "val"),
        ]:
            res = m.val(data=str(y10), split=sp_arg, imgsz=960, batch=8 if not use_tta else 4, workers=0, device=0, augment=use_tta, plots=False, verbose=False)
            met = extract_metrics(res, idx_to_m32)
            eval_results[mname][sp_key] = met
            print(f"  {mname:<16} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f} | F1={met['f1']:.4f} | {met['speed_ms']:.1f}ms")

    print("\n================ COMPARISON SUMMARY (V0 -> V1 -> V2 -> V3 -> V3+TTA) ================")
    for sp_key in ("val_300", "test_300", "ext1000"):
        print(f"--- Split: {sp_key} ---")
        for mname in ("V0_y26l_960", "V1_y26m_960", "V1_y26l_960", "V2_y26l_960", "V2_y26l_960_TTA", "V3_y26l_960", "V3_y26l_960_TTA"):
            if mname in eval_results and sp_key in eval_results[mname]:
                met = eval_results[mname][sp_key]
                m95 = met.get("mAP50_95_all10_effective", met["mAP50_95"])
                m50 = met.get("mAP50_all10_effective", met["mAP50"])
                p, r = met["precision"], met["recall"]
                f1 = met.get("f1", round((2 * p * r / (p + r)) if (p + r) > 0 else 0.0, 4))
                print(f"  {mname:<16} | mAP50-95={m95:.4f} | mAP50={m50:.4f} | P={p:.4f} | R={r:.4f} | F1={f1:.4f} | {met['speed_ms']:.1f}ms")

    if "V2_y26l_960" in eval_results and "V3_y26l_960" in eval_results:
        for sp_key in ("test_300", "ext1000"):
            print(f"\n--- Per-Class Delta (V3 vs V2) on {sp_key} ---")
            c2 = eval_results["V2_y26l_960"][sp_key]["per_class"]
            c3 = eval_results["V3_y26l_960"][sp_key]["per_class"]
            for cls in CLASSES:
                if cls in c3:
                    v2_m = c2.get(cls, {}).get("mAP50_95", 0.0)
                    v3_m = c3[cls]["mAP50_95"]
                    v2_50 = c2.get(cls, {}).get("mAP50", 0.0)
                    v3_50 = c3[cls]["mAP50"]
                    print(f"  {cls:<14} | mAP50-95: {v2_m:.4f} -> {v3_m:.4f} ({v3_m - v2_m:+.4f}) | mAP50: {v2_50:.4f} -> {v3_50:.4f} ({v3_50 - v2_50:+.4f})")

    demo_files = generate_test_demos(FINAL_PT)

    if d_ext.exists():
        shutil.rmtree(d_ext)

    full_report = {
        "total_elapsed_sec": round(time.time() - t_start, 1),
        "dataset": ds_summary,
        "training": {"V3_y26l_960": train_l},
        "evaluation": eval_results,
        "demo_files": demo_files,
        "weights": {"v3_l": str(FINAL_PT)},
    }
    REPORT_JSON.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL V3 TRAINING & LOCKED EVALUATION COMPLETE in {full_report['total_elapsed_sec']}s ===")
    print("Saved report:", REPORT_JSON)


if __name__ == "__main__":
    main()
