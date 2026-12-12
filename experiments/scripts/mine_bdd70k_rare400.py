"""Mine 400 zero-leakage rare-class BDD100K train images (train, motorcycle, rider, bicycle)
from HuggingFace dronefreak/BDD100K (70k official train), pre-label cleanly with WBF
(M32_V5_best_yolo26 + M32_RTDETR_l_best), and package 4 balanced CVAT 1.1 ZIPs (100 imgs/teammate).
"""
import csv
import gc
import hashlib
import io
import json
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
CACHE_PARQUET = PILOT / "cache" / "bdd100k_train_index.parquet"
PARQUET_URL = "https://huggingface.co/datasets/dronefreak/BDD100K/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"

OUT_ROOT = ROOT / "Phase4_Audit_And_AddData"
OUT_RARE_DIR = OUT_ROOT / "03_Data_BoSung_400_LopYeu_BDD70k"
IMG_DIR = OUT_RARE_DIR / "images"
LBL_DIR = OUT_RARE_DIR / "labels_wbf"

V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
DATASET_ZIP = ROOT / "M32_BDD100K_5000_YOLO.zip"
LABELS_JSON = ROOT / "M32_CVAT_Labels_Phase1.json"
V3_DS = PILOT / "v3_dataset"
V5_PSEUDO_IMGS = PILOT / "v5_dataset" / "images" / "train_pseudo"
EXT1000_DIR = PILOT / "ext_bdd_val1000"

sys.path.insert(0, str(PILOT))
from prepare_phase4_audit_and_add_data import (
    CLASSES,
    TEAM,
    WEAK_CIDS,
    build_cvat_xml,
    inspect_cvat_xml,
    run_batch_predict,
    sha256_file,
    wbf_clusters_px,
)

CAT_MAP = {
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "train": "train",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "traffic light": "traffic light",
    "traffic sign": "traffic sign",
}

BOX_COLORS = {
    "train": (244, 114, 182),
    "motorcycle": (251, 146, 60),
    "rider": (250, 204, 21),
    "bicycle": (74, 222, 128),
    "car": (56, 217, 208),
    "pedestrian": (248, 113, 113),
    "truck": (96, 165, 250),
    "bus": (167, 139, 250),
    "traffic light": (253, 224, 71),
    "traffic sign": (251, 191, 36),
}


def hf_path_to_url(hf_path: str) -> str:
    m = re.match(r"^hf://datasets/([^/@]+/[^/@]+)@([^/]+)/(.+)$", hf_path)
    if m:
        repo, rev, subpath = m.groups()
        return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{subpath}"
    if hf_path.startswith("http://") or hf_path.startswith("https://"):
        return hf_path
    return f"https://huggingface.co/datasets/dronefreak/BDD100K/resolve/main/{hf_path.lstrip('/')}"


def build_exclusion_sets():
    names = set()
    shas = set()
    with zipfile.ZipFile(DATASET_ZIP) as zf:
        for r in csv.DictReader(io.StringIO(zf.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            names.add(r["image"])
            shas.add(r["sha256"])
    for folder in [
        V3_DS / "images" / "train",
        V3_DS / "images" / "val",
        V3_DS / "images" / "test",
        V5_PSEUDO_IMGS,
        EXT1000_DIR,
    ]:
        for p in folder.rglob("*.jpg"):
            names.add(p.name)
            shas.add(sha256_file(p))
    return names, shas


def download_one(cand: dict, dst_dir: Path):
    out_p = dst_dir / cand["image"]
    if out_p.exists() and out_p.stat().st_size > 1000:
        try:
            with Image.open(out_p) as im:
                w, h = im.size
            return cand, out_p, w, h, sha256_file(out_p)
        except Exception:
            out_p.unlink(missing_ok=True)

    for attempt in range(3):
        try:
            resp = requests.get(cand["url"], timeout=25)
            resp.raise_for_status()
            data = resp.content
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            sha = hashlib.sha256(data).hexdigest()
            out_p.write_bytes(data)
            return cand, out_p, w, h, sha
        except Exception:
            if attempt == 2:
                return cand, None, 0, 0, None
            time.sleep(0.5 * (attempt + 1))


def render_rare_preview(records: list[dict], boxes_map: dict, out_path: Path):
    """Render 4x3 grid showing 3 samples from each rare quota: train, motorcycle, rider, bicycle."""
    by_q = {"train": [], "motorcycle": [], "rider": [], "bicycle": []}
    for r in records:
        if r["primary_quota"] == "train" and len(by_q["train"]) < 3:
            by_q["train"].append(r)
        elif r["primary_quota"] == "motorcycle" and len(by_q["motorcycle"]) < 3:
            by_q["motorcycle"].append(r)
        elif r["primary_quota"] == "rider_bicycle":
            if r["bdd_counts"].get("rider", 0) >= r["bdd_counts"].get("bicycle", 0) and len(by_q["rider"]) < 3:
                by_q["rider"].append(r)
            elif len(by_q["bicycle"]) < 3:
                by_q["bicycle"].append(r)
    chosen = by_q["train"] + by_q["motorcycle"] + by_q["rider"] + by_q["bicycle"]
    for r in records:
        if len(chosen) >= 12:
            break
        if r not in chosen:
            chosen.append(r)

    tw, th, img_h = 420, 260, 236
    cols, rows_n = 3, 4
    canvas = Image.new("RGB", (cols * tw, rows_n * th + 36), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, cols * tw, 36], fill=(28, 34, 46))
    draw.text((12, 11), "BO SUNG 400 ANH LOP YEU (BDD70K) | PRE-LABEL WBF V5+RT-DETR (0% TRUNG EXT1000/VAL/TEST)", fill=(235, 240, 248), font=font)

    for idx, r in enumerate(chosen[:12]):
        ri, ci = divmod(idx, cols)
        ox, oy = ci * tw, 36 + ri * th
        im = Image.open(r["path"]).convert("RGB")
        ow, oh = im.size
        sx, sy = tw / ow, img_h / oh
        canvas.paste(im.resize((tw, img_h), Image.BILINEAR), (ox, oy))
        for bx in boxes_map[r["image"]]:
            cname = CLASSES[bx["cid"]]
            col = BOX_COLORS.get(cname, (200, 200, 200))
            x1, y1, x2, y2 = bx["xy"]
            b = [ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy]
            draw.rectangle(b, outline=col, width=2)
            if bx["cid"] in WEAK_CIDS:
                draw.text((b[0] + 2, max(oy + 2, b[1] - 11)), cname, fill=col, font=font)
        draw.rectangle([ox, oy + img_h, ox + tw, oy + th], fill=(24, 28, 38))
        title = f"[{r['primary_quota'][:5].upper()}] {r['image'][:15]} | BDD: {r['bdd_rare_hint']}"
        draw.text((ox + 6, oy + img_h + 6), title[:62], fill=(226, 232, 240), font=font)

    canvas.save(out_path, optimize=True)


def main():
    assert V5_BEST_PT.exists() and RTDETR_PT.exists()
    assert DATASET_ZIP.exists() and LABELS_JSON.exists()

    CACHE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    if not CACHE_PARQUET.exists() or CACHE_PARQUET.stat().st_size < 1_000_000:
        print("Downloading BDD100K 70k train parquet index...")
        with requests.get(PARQUET_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with CACHE_PARQUET.open("wb") as f:
                for ch in r.iter_content(chunk_size=1024 * 1024):
                    if ch:
                        f.write(ch)

    excl_names, excl_shas = build_exclusion_sets()
    print(f"[EXCLUSION] Guarding against {len(excl_names)} existing filenames / {len(excl_shas)} SHA-256 hashes.")

    df = pq.read_table(CACHE_PARQUET).to_pandas()
    print(f"Loaded {len(df)} BDD100K train rows from parquet.")

    # Verify bbox format dynamically on first 100 boxes -> [x, y, w, h]
    checked = 0
    for objs in df["objects"].iloc[:50]:
        for b in objs["bbox"]:
            assert float(b[2]) > 0 and float(b[3]) > 0 and float(b[0]) + float(b[2]) <= 1285.0, f"Unexpected bbox format: {b}"
            checked += 1
            if checked >= 100:
                break
        if checked >= 100:
            break

    train_cands = []
    moto_cands = []
    rb_cands = []
    pool_stats = Counter()

    for _, row in df.iterrows():
        img_info = row["image"]
        raw_path = img_info["path"] if isinstance(img_info, dict) else str(img_info)
        fname = Path(raw_path).name
        if fname in excl_names:
            continue

        objs = row["objects"]
        cats = objs["category"]
        bboxes = objs["bbox"]
        occs = objs["occluded"]

        rare_cnt = Counter()
        clear_cnt = Counter()
        max_min_side = Counter()

        for cat_raw, bb, occ in zip(cats, bboxes, occs):
            cname = CAT_MAP.get(str(cat_raw).lower())
            if cname not in ("train", "motorcycle", "rider", "bicycle"):
                continue
            bw, bh = float(bb[2]), float(bb[3])
            ms = min(bw, bh)
            if ms < 20.0:
                continue
            rare_cnt[cname] += 1
            if not bool(occ) and ms >= 24.0:
                clear_cnt[cname] += 1
            if ms > max_min_side[cname]:
                max_min_side[cname] = ms

        if not rare_cnt:
            continue

        for k, v in rare_cnt.items():
            pool_stats[k] += v

        tod = str(row["timeofday"]) if str(row["timeofday"]) in ("daytime", "night", "dawn/dusk", "undefined") else "undefined"
        wea = str(row["weather"])
        hint_str = ", ".join(f"{k}:{rare_cnt[k]}" for k in ("train", "motorcycle", "rider", "bicycle") if rare_cnt[k] > 0)

        rec = {
            "image": fname,
            "url": hf_path_to_url(raw_path),
            "timeofday": tod,
            "weather": wea,
            "bdd_counts": dict(rare_cnt),
            "clear_counts": dict(clear_cnt),
            "bdd_rare_hint": hint_str,
        }

        if rare_cnt["train"] > 0:
            rec["primary_quota"] = "train"
            rec["_sort"] = (-clear_cnt["train"], -rare_cnt["train"], -max_min_side["train"], fname)
            train_cands.append(rec)
        elif rare_cnt["motorcycle"] > 0:
            rec["primary_quota"] = "motorcycle"
            rec["_sort"] = (-(clear_cnt["motorcycle"] + clear_cnt["rider"]), -rare_cnt["motorcycle"], -max_min_side["motorcycle"], fname)
            moto_cands.append(rec)
        else:
            rec["primary_quota"] = "rider_bicycle"
            rec["_sort"] = (-(2 * clear_cnt["rider"] + clear_cnt["bicycle"]), -(2 * rare_cnt["rider"] + rare_cnt["bicycle"]), -(max(max_min_side["rider"], max_min_side["bicycle"])), fname)
            rb_cands.append(rec)

    train_cands.sort(key=lambda x: x["_sort"])
    moto_cands.sort(key=lambda x: x["_sort"])
    rb_cands.sort(key=lambda x: x["_sort"])

    print(f"Eligible candidates outside 5k: train={len(train_cands)}, motorcycle={len(moto_cands)}, rider/bicycle={len(rb_cands)}")

    # Test 1 image URL before batch download
    probe = (train_cands or moto_cands or rb_cands)[0]
    r_probe = requests.get(probe["url"], timeout=20)
    r_probe.raise_for_status()
    print(f"[URL PROBE PASS] {probe['image']} ({len(r_probe.content)} bytes)")

    # Prepare output dirs cleanly
    if OUT_RARE_DIR.exists():
        shutil.rmtree(OUT_RARE_DIR)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)

    # Target quotas: up to 100 train, up to 130 motorcycle, rest up to 400 rider_bicycle
    q_train_target = min(100, len(train_cands))
    q_moto_target = min(130, len(moto_cands))
    q_rb_target = 400 - q_train_target - q_moto_target
    assert len(rb_cands) >= q_rb_target, f"Not enough rider/bicycle candidates: {len(rb_cands)}"

    def fetch_quota(cands, target_n, seen_shas):
        accepted = []
        cursor = 0
        while len(accepted) < target_n and cursor < len(cands):
            need = target_n - len(accepted)
            batch = cands[cursor : cursor + need + 10]
            cursor += len(batch)
            with ThreadPoolExecutor(max_workers=12) as ex:
                futs = [ex.submit(download_one, c, IMG_DIR) for c in batch]
                results = [f.result() for f in as_completed(futs)]
            # Preserve candidate rank order
            by_img = {c["image"]: (c, p, w, h, sha) for c, p, w, h, sha in results}
            for c in batch:
                if len(accepted) >= target_n:
                    # Clean up extra downloaded file if any
                    _, ep, _, _, _ = by_img[c["image"]]
                    if ep is not None and ep.exists():
                        ep.unlink(missing_ok=True)
                    continue
                _, p, w, h, sha = by_img[c["image"]]
                if p is None or sha in seen_shas or sha in excl_shas:
                    if p is not None and p.exists():
                        p.unlink(missing_ok=True)
                    continue
                seen_shas.add(sha)
                c["path"] = p
                c["width"] = w
                c["height"] = h
                c["sha256"] = sha
                accepted.append(c)
        return accepted

    seen_shas = set()
    sel_train = fetch_quota(train_cands, q_train_target, seen_shas)
    sel_moto = fetch_quota(moto_cands, q_moto_target, seen_shas)
    sel_rb = fetch_quota(rb_cands, q_rb_target, seen_shas)
    selected = sel_train + sel_moto + sel_rb
    assert len(selected) == 400, f"Expected 400 images, got {len(selected)}"
    assert len({r["image"] for r in selected} & excl_names) == 0
    assert len({r["sha256"] for r in selected} & excl_shas) == 0
    print(f"[DOWNLOAD + ANTI-LEAKAGE PASS] 400 images: train={len(sel_train)}, motorcycle={len(sel_moto)}, rider/bicycle={len(sel_rb)}")

    # Run pure WBF pre-labeling (V5 Best @960 + RT-DETR-l @800)
    paths = [r["path"] for r in selected]
    m_yolo = YOLO(str(V5_BEST_PT))
    yolo_preds = run_batch_predict(m_yolo, paths, imgsz=960, half=True, tag="V5_best@960")
    del m_yolo
    gc.collect()
    torch.cuda.empty_cache()

    m_rt = RTDETR(str(RTDETR_PT))
    rt_preds = run_batch_predict(m_rt, paths, imgsz=800, half=False, tag="RTDETR_l@800")
    del m_rt
    gc.collect()
    torch.cuda.empty_cache()

    boxes_map = {}
    wbf_cls_total = Counter()
    dual_total = 0
    solo_total = 0

    for r in selected:
        w, h = r["width"], r["height"]
        yb, ys, yl = yolo_preds[r["image"]]
        rb, rs, rl = rt_preds[r["image"]]
        clusters = wbf_clusters_px(yb, ys, yl, rb, rs, rl, w, h, w_y=0.8, w_r=0.2, iou_thr=0.65)
        kept = []
        for cl in clusters:
            c = cl["cid"]
            fc = cl["fused_conf"]
            my = cl["max_yolo"]
            is_d = cl["is_dual"]
            if (is_d and fc >= 0.45) or (my >= 0.65) or (c in WEAK_CIDS and ((is_d and fc >= 0.35) or my >= 0.50)):
                kept.append(cl)
                wbf_cls_total[CLASSES[c]] += 1
                if is_d:
                    dual_total += 1
                else:
                    solo_total += 1
        boxes_map[r["image"]] = kept

        # Save pure WBF YOLO label txt
        yolo_lines = []
        for cl in kept:
            x1, y1, x2, y2 = cl["xy"]
            xc = ((x1 + x2) * 0.5) / w
            yc = ((y1 + y2) * 0.5) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            yolo_lines.append(f"{cl['cid']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (LBL_DIR / f"{r['path'].stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        scores = [cl["fused_conf"] for cl in kept]
        mean_c = sum(scores) / len(scores) if scores else 0.0
        min_c = min(scores) if scores else 0.0
        low_cnt = sum(1 for s in scores if s < 0.55)
        r["wbf_n_boxes"] = len(kept)
        r["wbf_weak_boxes"] = sum(1 for cl in kept if cl["cid"] in WEAK_CIDS)
        r["mean_conf"] = round(mean_c, 4)
        r["rank_score"] = round(0.0 if not scores else (0.70 * mean_c + 0.30 * min_c - 0.015 * low_cnt), 4)

    # Sort by quota + difficulty then deal round-robin across 4 teammates (100 each)
    q_order = {"train": 0, "motorcycle": 1, "rider_bicycle": 2}
    selected.sort(key=lambda r: (q_order[r["primary_quota"]], r["rank_score"], r["image"]))

    buckets = {m: [] for m in TEAM}
    for idx, r in enumerate(selected):
        member = TEAM[idx % len(TEAM)]
        r["assignee"] = member
        buckets[member].append(r)

    labels_schema = json.loads(LABELS_JSON.read_text(encoding="utf-8-sig"))
    schema_map = {l["name"]: l for l in labels_schema}
    zips_meta = []

    for p_idx, member in enumerate(TEAM):
        chunk = sorted(buckets[member], key=lambda r: r["image"])
        task_name = f"M32_P4_Rare400_{p_idx+1:02d}_{member}_{len(chunk)}imgs"
        xml_str = build_cvat_xml(task_name, chunk, boxes_map, labels_schema, source_tag="auto")
        n_boxes, cls_cnt, r_hits, h_hits = inspect_cvat_xml(xml_str, schema_map)
        assert r_hits == 0, f"{task_name}: unexpected {r_hits} rule hits!"
        zp = OUT_RARE_DIR / f"{task_name}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as oz:
            oz.writestr("annotations.xml", xml_str.encode("utf-8"))
            for r in chunk:
                oz.writestr(f"images/{r['image']}", r["path"].read_bytes())
                r["batch_zip"] = zp.name
        zips_meta.append({
            "zip": zp.name, "path": str(zp), "assignee": member,
            "images": len(chunk), "boxes": n_boxes, "size_mb": round(zp.stat().st_size / 1e6, 2),
            "rule_hits": r_hits, "hint_hits": h_hits,
        })

    # Save manifest CSV
    csv_fields = [
        "assignee", "batch_zip", "image", "sha256", "primary_quota",
        "bdd_rare_hint", "wbf_n_boxes", "wbf_weak_boxes", "mean_conf",
        "timeofday", "weather",
    ]
    with (OUT_RARE_DIR / "rare400_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in selected:
            w.writerow({k: r[k] for k in csv_fields})

    bdd_rare_selected = Counter()
    for r in selected:
        for k, v in r["bdd_counts"].items():
            bdd_rare_selected[k] += v

    summary = {
        "anti_leakage_verified": True,
        "source": "huggingface:dronefreak/BDD100K (train 70k split)",
        "total_images": len(selected),
        "quotas": {"train": len(sel_train), "motorcycle": len(sel_moto), "rider_bicycle": len(sel_rb)},
        "bdd_rare_boxes_present_in_400imgs": dict(bdd_rare_selected),
        "wbf_prelabel_boxes": sum(wbf_cls_total.values()),
        "wbf_dual_consensus": dual_total,
        "wbf_solo_highconf": solo_total,
        "wbf_classes": {c: wbf_cls_total[c] for c in CLASSES},
        "zips": zips_meta,
    }
    (OUT_RARE_DIR / "rare400_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    render_rare_preview(selected, boxes_map, OUT_RARE_DIR / "rare400_preview_top12.png")

    print("\n=== RARE 400 MINING & PRE-LABEL COMPLETE ===")
    print("Quotas:", summary["quotas"])
    print("BDD rare objects present (for team review):", summary["bdd_rare_boxes_present_in_400imgs"])
    print("WBF pre-label classes:", summary["wbf_classes"])
    print("Saved to:", OUT_RARE_DIR)


if __name__ == "__main__":
    main()
