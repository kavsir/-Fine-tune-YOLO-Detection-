"""Phase 4 Data Audit & Expansion:
1) Audit all 3,155 GT train images with WBF (M32_V5_best_yolo26 + M32_RTDETR_l_best) + geometric/semantic checks
   to isolate the weakest/most suspect 320 GT images (80/teammate) into CVAT 1.1 ZIPs + CSVs + top-12 montage PNG.
2) Freshly pre-label all 845 clean unlabeled train images (0% overlap with Val_300/Test_300/ext1000)
   using WBF (V5 Best + RT-DETR) into 4 balanced CVAT 1.1 ZIPs (~211/teammate).
"""
import csv
import gc
import hashlib
import io
import json
import shutil
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
OUT_ROOT = ROOT / "Phase4_Audit_And_AddData"
OUT_AUDIT_DIR = OUT_ROOT / "01_Data_Yeu_NghiLoi_3155GT"
OUT_ADD_DIR = OUT_ROOT / "02_Data_BoSung_845_WBF"

V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
DATASET_ZIP = ROOT / "M32_BDD100K_5000_YOLO.zip"
LABELS_JSON = ROOT / "M32_CVAT_Labels_Phase1.json"
V3_DS = PILOT / "v3_dataset"
V5_PSEUDO_IMGS = PILOT / "v5_dataset" / "images" / "train_pseudo"
EXT1000_DIR = PILOT / "ext_bdd_val1000"

sys.path.insert(0, str(ROOT / "M32 Reviewer"))
from guideline_checks import area, inspect_frame, overlap

TEAM = ["An", "Long", "Thanh", "Thuy"]
CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
WEAK_CIDS = {1, 5, 6, 7}  # rider, train, motorcycle, bicycle


def esc_xml(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def iou_xyxy(a, b) -> float:
    inter = overlap(a, b)
    if inter <= 0.0:
        return 0.0
    u = area(a) + area(b) - inter
    return inter / u if u > 0.0 else 0.0


def wbf_clusters_px(yb, ys, yl, rb, rs, rl, img_w: int, img_h: int, w_y: float = 0.8, w_r: float = 0.2, iou_thr: float = 0.65):
    """Run Weighted Boxes Fusion per class in pixel coords and return cluster dicts."""
    w_sum = w_y + w_r
    by_cls = {}
    for b, s, l in zip(yb, ys, yl):
        if b[2] > b[0] and b[3] > b[1]:
            by_cls.setdefault(int(l), []).append((float(s) * w_y, float(s), 0, b))
    for b, s, l in zip(rb, rs, rl):
        if b[2] > b[0] and b[3] > b[1]:
            by_cls.setdefault(int(l), []).append((float(s) * w_r, float(s), 1, b))

    raw_clusters = []
    for cid, items in by_cls.items():
        items.sort(key=lambda x: -x[0])
        clusters = []
        for wconf, raw_s, mid, b in items:
            if not clusters:
                clusters.append({
                    "sum_wb": b * wconf, "sum_w": wconf, "scores": [wconf],
                    "models": {mid}, "max_yolo": raw_s if mid == 0 else 0.0,
                    "max_rt": raw_s if mid == 1 else 0.0, "box": b.copy(),
                })
                continue
            c_boxes = np.stack([c["box"] for c in clusters], axis=0)
            ix1 = np.maximum(c_boxes[:, 0], b[0])
            iy1 = np.maximum(c_boxes[:, 1], b[1])
            ix2 = np.minimum(c_boxes[:, 2], b[2])
            iy2 = np.minimum(c_boxes[:, 3], b[3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_c = (c_boxes[:, 2] - c_boxes[:, 0]) * (c_boxes[:, 3] - c_boxes[:, 1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            ious = inter / np.maximum(1e-9, area_c + area_b - inter)
            best_i = int(np.argmax(ious))
            if float(ious[best_i]) >= iou_thr:
                cl = clusters[best_i]
                cl["sum_wb"] += b * wconf
                cl["sum_w"] += wconf
                cl["scores"].append(wconf)
                cl["models"].add(mid)
                if mid == 0 and raw_s > cl["max_yolo"]:
                    cl["max_yolo"] = raw_s
                if mid == 1 and raw_s > cl["max_rt"]:
                    cl["max_rt"] = raw_s
                cl["box"] = cl["sum_wb"] / max(1e-9, cl["sum_w"])
            else:
                clusters.append({
                    "sum_wb": b * wconf, "sum_w": wconf, "scores": [wconf],
                    "models": {mid}, "max_yolo": raw_s if mid == 0 else 0.0,
                    "max_rt": raw_s if mid == 1 else 0.0, "box": b.copy(),
                })

        for cl in clusters:
            bx = cl["box"]
            x1 = max(0.0, min(float(bx[0]), float(img_w)))
            y1 = max(0.0, min(float(bx[1]), float(img_h)))
            x2 = max(0.0, min(float(bx[2]), float(img_w)))
            y2 = max(0.0, min(float(bx[3]), float(img_h)))
            bw, bh = x2 - x1, y2 - y1
            if min(round(bw, 5), round(bh, 5)) < 20.0:
                continue
            if y2 >= img_h - 25 and bw >= 400 and bh <= 250:
                continue
            fused_conf = sum(cl["scores"]) / w_sum
            raw_clusters.append({
                "cid": cid,
                "xy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "fused_conf": float(fused_conf),
                "is_dual": len(cl["models"]) == 2,
                "max_yolo": float(cl["max_yolo"]),
                "max_rt": float(cl["max_rt"]),
            })

    # Class-agnostic dedup at IoU >= 0.85 keeping highest fused_conf
    raw_clusters.sort(key=lambda x: -x["fused_conf"])
    kept = []
    for cl in raw_clusters:
        if any(iou_xyxy(cl["xy"], k["xy"]) >= 0.85 for k in kept):
            continue
        kept.append(cl)
    return kept


def load_gt_boxes_px(lbl_path: Path, img_w: int, img_h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, min((xc - bw / 2.0) * img_w, float(img_w)))
        y1 = max(0.0, min((yc - bh / 2.0) * img_h, float(img_h)))
        x2 = max(0.0, min((xc + bw / 2.0) * img_w, float(img_w)))
        y2 = max(0.0, min((yc + bh / 2.0) * img_h, float(img_h)))
        if x2 > x1 and y2 > y1:
            boxes.append({"cid": cid, "xy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
    return boxes


def build_cvat_xml(task_name: str, rows: list[dict], boxes_map: dict, labels_schema: list[dict], source_tag: str):
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<annotations>",
        "  <version>1.1</version>",
        "  <meta>",
        "    <task>",
        f"      <name>{esc_xml(task_name)}</name>",
        f"      <size>{len(rows)}</size>",
        "      <mode>annotation</mode>",
        "      <overlap>0</overlap>",
        "      <labels>",
    ]
    for lbl in labels_schema:
        lines.append(f"        <label><name>{esc_xml(lbl['name'])}</name><color>{esc_xml(lbl['color'])}</color><type>{esc_xml(lbl['type'])}</type><attributes>")
        for attr in lbl.get("attributes", []):
            vals = "\n".join(attr.get("values", []))
            lines.append(
                f"          <attribute><name>{esc_xml(attr['name'])}</name><mutable>{str(attr.get('mutable', False)).lower()}</mutable>"
                f"<input_type>{esc_xml(attr['input_type'])}</input_type><default_value>{esc_xml(attr.get('default_value', ''))}</default_value>"
                f"<values>{esc_xml(vals)}</values></attribute>"
            )
        lines.append("        </attributes></label>")
    lines.extend(["      </labels>", "    </task>", "  </meta>"])

    schema_by_name = {l["name"]: l for l in labels_schema}
    for idx, r in enumerate(rows):
        w, h = int(r["width"]), int(r["height"])
        lines.append(f'  <image id="{idx}" name="{esc_xml(r["image"])}" width="{w}" height="{h}">')
        for bx in boxes_map[r["image"]]:
            name = CLASSES[bx["cid"]]
            x1, y1, x2, y2 = bx["xy"]
            near_edge = min(x1, y1, w - x2, h - y2) <= 2.0
            lines.append(
                f'    <box label="{esc_xml(name)}" source="{source_tag}" occluded="0" '
                f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">'
            )
            for attr in schema_by_name[name].get("attributes", []):
                aname = attr["name"]
                val = ("true" if near_edge else "false") if aname == "outside_frame" else attr.get("default_value", "")
                lines.append(f'      <attribute name="{esc_xml(aname)}">{esc_xml(val)}</attribute>')
            lines.append("    </box>")
        tod = r["timeofday"] if r["timeofday"] in ("undefined", "daytime", "night", "dawn/dusk") else "undefined"
        wea = "raining" if r["weather"] == "rainy" else "no_rain"
        lines.append('    <tag label="timeofday" source="auto">')
        lines.append(f'      <attribute name="value">{esc_xml(tod)}</attribute>')
        lines.append("    </tag>")
        lines.append('    <tag label="weather" source="auto">')
        lines.append(f'      <attribute name="value">{esc_xml(wea)}</attribute>')
        lines.append("    </tag>")
        lines.append("  </image>")
    lines.append("</annotations>")
    return "\n".join(lines)


def inspect_cvat_xml(xml_str: str, schema_map: dict):
    root = ET.fromstring(xml_str)
    rule_hits, hint_hits, total_boxes = 0, 0, 0
    cls_cnt = Counter()
    for img_el in root.findall("image"):
        boxes = [
            dict(
                label=b.attrib["label"],
                xy=[float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")],
                occluded=b.get("occluded") == "1",
                attrs={a.get("name"): a.text or "" for a in b.findall("attribute")},
                source=b.get("source", ""),
            )
            for b in img_el.findall("box")
        ]
        tags = [
            dict(label=t.attrib["label"], attrs={a.get("name"): a.text or "" for a in t.findall("attribute")})
            for t in img_el.findall("tag")
        ]
        total_boxes += len(boxes)
        for b in boxes:
            cls_cnt[b["label"]] += 1
        for iss in inspect_frame(
            dict(name=img_el.attrib["name"], w=int(img_el.attrib["width"]), h=int(img_el.attrib["height"]), team=boxes, tags=tags),
            schema_map,
        ):
            if iss["level"] == "rule":
                rule_hits += 1
            else:
                hint_hits += 1
    return total_boxes, cls_cnt, rule_hits, hint_hits


def render_top12_montage(top12_records: list[dict], out_path: Path):
    """Render 4x3 grid of top 12 weakest GT images: Green=Team GT, Red=Missing WBF, Yellow=Mismatch WBF."""
    tw, th = 420, 260
    img_h = 236
    cols, rows_n = 3, 4
    canvas = Image.new("RGB", (cols * tw, rows_n * th + 36), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, cols * tw, 36], fill=(28, 34, 46))
    draw.text((12, 11), "TOP 12 ANH GT NGHI LOI / YEU NHAT  |  Xanh la: GT cu  |  Do: WBF nghi bo sot  |  Vang: Nghi nham lop", fill=(235, 240, 248), font=font)

    for idx, rec in enumerate(top12_records[:12]):
        r_i, c_i = divmod(idx, cols)
        ox, oy = c_i * tw, 36 + r_i * th
        im = Image.open(rec["path"]).convert("RGB")
        ow, oh = im.size
        sx, sy = tw / ow, img_h / oh
        im_r = im.resize((tw, img_h), Image.BILINEAR)
        canvas.paste(im_r, (ox, oy))

        # Draw boxes on tile
        for b in rec["gt_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            box_c = [ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy]
            draw.rectangle(box_c, outline=(74, 222, 128), width=2)
        for b in rec["missing_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            box_c = [ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy]
            draw.rectangle(box_c, outline=(248, 113, 113), width=2)
            draw.text((box_c[0] + 2, max(oy + 2, box_c[1] - 11)), f"+{CLASSES[b['cid']][:6]}", fill=(248, 113, 113), font=font)
        for b in rec["mismatch_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            box_c = [ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy]
            draw.rectangle(box_c, outline=(250, 204, 21), width=2)
            draw.text((box_c[0] + 2, max(oy + 2, box_c[1] - 11)), f"!{CLASSES[b['cid']][:6]}", fill=(250, 204, 21), font=font)

        draw.rectangle([ox, oy + img_h, ox + tw, oy + th], fill=(24, 28, 38))
        title = f"#{idx+1} [{rec['assignee']}] {rec['image'][:16]} | score={rec['weakness_score']:.1f}"
        draw.text((ox + 6, oy + img_h + 6), title, fill=(226, 232, 240), font=font)

    canvas.save(out_path, optimize=True)


def run_batch_predict(model, paths: list[Path], imgsz: int, half: bool, tag: str):
    out = {}
    t0 = time.time()
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        res_list = model.predict([str(p) for p in batch], imgsz=imgsz, conf=0.25, half=half, max_det=300, device=0, verbose=False)
        for p, r in zip(batch, res_list):
            if len(r.boxes) == 0:
                out[p.name] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            else:
                out[p.name] = (
                    r.boxes.xyxy.cpu().numpy().astype(np.float32),
                    r.boxes.conf.cpu().numpy().astype(np.float32),
                    r.boxes.cls.cpu().numpy().astype(np.int64),
                )
        done = min(i + 16, len(paths))
        if done % 800 == 0 or done == len(paths):
            print(f"  [{tag}] {done}/{len(paths)} imgs ({time.time() - t0:.1f}s)")
    return out


def main():
    assert V5_BEST_PT.exists(), f"Missing {V5_BEST_PT}"
    assert RTDETR_PT.exists(), f"Missing {RTDETR_PT}"
    assert DATASET_ZIP.exists(), f"Missing {DATASET_ZIP}"
    assert LABELS_JSON.exists(), f"Missing {LABELS_JSON}"

    train_imgs = sorted((V3_DS / "images" / "train").glob("*.jpg"))
    val_imgs = sorted((V3_DS / "images" / "val").glob("*.jpg"))
    test_imgs = sorted((V3_DS / "images" / "test").glob("*.jpg"))
    add_imgs = sorted(V5_PSEUDO_IMGS.glob("*.jpg"))
    ext_imgs = sorted(EXT1000_DIR.rglob("*.jpg"))

    assert len(train_imgs) == 3155, f"Expected 3155 train imgs, got {len(train_imgs)}"
    assert len(add_imgs) == 845, f"Expected 845 add imgs, got {len(add_imgs)}"
    assert len(ext_imgs) == 1000, f"Expected 1000 ext1000 imgs, got {len(ext_imgs)}"

    train_names = {p.name for p in train_imgs}
    add_names = {p.name for p in add_imgs}
    guard_names = {p.name for p in val_imgs} | {p.name for p in test_imgs} | {p.name for p in ext_imgs}

    assert len(train_names & add_names) == 0, "Overlap between train_3155 and add_845!"
    assert len(train_names & guard_names) == 0, "Overlap between train_3155 and guard sets!"
    assert len(add_names & guard_names) == 0, "Overlap between add_845 and guard sets!"

    guard_shas = {sha256_file(p) for p in val_imgs + test_imgs + ext_imgs}
    train_shas = {sha256_file(p) for p in train_imgs}
    add_shas = {sha256_file(p) for p in add_imgs}
    assert len(train_shas & guard_shas) == 0, "SHA-256 overlap in train_3155!"
    assert len(add_shas & guard_shas) == 0, "SHA-256 overlap in add_845!"
    assert len(train_shas & add_shas) == 0, "SHA-256 overlap between train_3155 and add_845!"
    print(f"[ANTI-LEAKAGE PASS] 3,155 GT + 845 Add verified 0 overlap (filename & SHA-256) against Val_300/Test_300/ext1000 ({len(guard_names)} imgs).")

    # Load metadata from M32_BDD100K_5000_YOLO.zip
    meta_by_name = {}
    with zipfile.ZipFile(DATASET_ZIP) as zf:
        for r in csv.DictReader(io.StringIO(zf.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            meta_by_name[r["image"]] = r

    all_paths = train_imgs + add_imgs
    print(f"Running Dual-Model GPU Inference on {len(all_paths)} images...")
    m_yolo = YOLO(str(V5_BEST_PT))
    yolo_preds = run_batch_predict(m_yolo, all_paths, imgsz=960, half=True, tag="V5_best@960")
    del m_yolo
    gc.collect()
    torch.cuda.empty_cache()

    m_rt = RTDETR(str(RTDETR_PT))
    rt_preds = run_batch_predict(m_rt, all_paths, imgsz=800, half=False, tag="RTDETR_l@800")
    del m_rt
    gc.collect()
    torch.cuda.empty_cache()

    # Fuse per image via WBF
    wbf_map = {}
    for p in all_paths:
        meta = meta_by_name.get(p.name, {})
        w = int(meta.get("width", 1280))
        h = int(meta.get("height", 720))
        yb, ys, yl = yolo_preds[p.name]
        rb, rs, rl = rt_preds[p.name]
        wbf_map[p.name] = wbf_clusters_px(yb, ys, yl, rb, rs, rl, w, h, w_y=0.8, w_r=0.2, iou_thr=0.65)

    # Clean output dirs
    for d in (OUT_AUDIT_DIR, OUT_ADD_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    labels_schema = json.loads(LABELS_JSON.read_text(encoding="utf-8-sig"))
    schema_map = {l["name"]: l for l in labels_schema}

    # --- PART A: Audit 3,155 GT images ---
    gt_boxes_by_name = {}
    gt_cls_total = Counter()
    audit_records = []

    for p in train_imgs:
        meta = meta_by_name[p.name]
        w, h = int(meta["width"]), int(meta["height"])
        gt_boxes = load_gt_boxes_px(V3_DS / "labels" / "train" / f"{p.stem}.txt", w, h)
        gt_boxes_by_name[p.name] = gt_boxes
        for b in gt_boxes:
            gt_cls_total[CLASSES[b["cid"]]] += 1

        wbf_all = wbf_map[p.name]
        wbf_audit = [cl for cl in wbf_all if (cl["is_dual"] and cl["fused_conf"] >= 0.45) or (cl["max_yolo"] >= 0.70)]

        # 1. rider_ped_conflict
        gt_peds = [b for b in gt_boxes if b["cid"] == 0]
        gt_riders = [b for b in gt_boxes if b["cid"] == 1]
        gt_bikes = [b for b in gt_boxes if b["cid"] in (6, 7)]

        ped_overlap_bike = sum(1 for ped in gt_peds if any(iou_xyxy(ped["xy"], bk["xy"]) > 0.15 for bk in gt_bikes))
        orphan_rider = 0
        for rd in gt_riders:
            rx1, ry1, rx2, ry2 = rd["xy"]
            rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
            ok = False
            for bk in gt_bikes:
                bx1, by1, bx2, by2 = bk["xy"]
                bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                if iou_xyxy(rd["xy"], bk["xy"]) > 0.05 or (abs(rcx - bcx) < 0.08 * w and abs(rcy - bcy) < 0.12 * h):
                    ok = True
                    break
            if not ok:
                orphan_rider += 1
        rider_ped_conflict = ped_overlap_bike + orphan_rider

        # 2 & 3. Missing GT rare & missing GT high-conf + collect boxes for montage
        missing_boxes = []
        missing_rare_cls = Counter()
        missing_hc_cls = Counter()
        missing_gt_rare = 0
        missing_gt_highconf = 0

        for cl in wbf_all:
            is_rare_cand = cl["cid"] in WEAK_CIDS and ((cl["is_dual"] and cl["fused_conf"] >= 0.45) or cl["max_yolo"] >= 0.65)
            is_hc_cand = (cl["is_dual"] and cl["fused_conf"] >= 0.65) or cl["max_yolo"] >= 0.82
            if not (is_rare_cand or is_hc_cand):
                continue
            max_any_iou = max((iou_xyxy(cl["xy"], g["xy"]) for g in gt_boxes), default=0.0)
            max_same_iou = max((iou_xyxy(cl["xy"], g["xy"]) for g in gt_boxes if g["cid"] == cl["cid"]), default=0.0)
            if is_rare_cand and max_same_iou < 0.35:
                missing_gt_rare += 1
                missing_rare_cls[CLASSES[cl["cid"]]] += 1
                missing_boxes.append(cl)
            elif is_hc_cand and max_any_iou < 0.35:
                missing_gt_highconf += 1
                missing_hc_cls[CLASSES[cl["cid"]]] += 1
                missing_boxes.append(cl)

        # 4. Class mismatch (GT overlaps strong WBF box IoU >= 0.55 with different class)
        mismatch_boxes = []
        mismatch_pairs = []
        class_mismatch = 0
        for g in gt_boxes:
            best_cl = None
            best_iou = 0.55
            for cl in wbf_audit:
                if not (cl["is_dual"] or cl["max_yolo"] >= 0.75):
                    continue
                ov = iou_xyxy(g["xy"], cl["xy"])
                if ov >= best_iou:
                    best_iou = ov
                    best_cl = cl
            if best_cl is not None and best_cl["cid"] != g["cid"]:
                class_mismatch += 1
                mismatch_boxes.append(best_cl)
                mismatch_pairs.append(f"{CLASSES[g['cid']]}->{CLASSES[best_cl['cid']]}")

        # 5. Orphan GT (GT box not matched by any WBF >= 0.25)
        orphan_gt = 0
        for g in gt_boxes:
            if max((iou_xyxy(g["xy"], cl["xy"]) for cl in wbf_all), default=0.0) < 0.25:
                orphan_gt += 1

        has_weak_class = any(b["cid"] in WEAK_CIDS for b in gt_boxes) or any(cl["cid"] in WEAK_CIDS for cl in wbf_audit)
        weakness_score = round(
            6.0 * rider_ped_conflict
            + 4.5 * missing_gt_rare
            + 3.5 * class_mismatch
            + 2.0 * missing_gt_highconf
            + 0.8 * orphan_gt
            + (1.5 if has_weak_class and (missing_gt_highconf + class_mismatch + orphan_gt) > 0 else 0.0),
            3,
        )

        reason_parts = []
        if rider_ped_conflict > 0:
            reason_parts.append(f"Xung dot rider/ped ({rider_ped_conflict})")
        if missing_gt_rare > 0:
            cls_str = ", ".join(f"{k}:{v}" for k, v in missing_rare_cls.items())
            reason_parts.append(f"Nghi thieu lop yeu ({cls_str})")
        if class_mismatch > 0:
            reason_parts.append(f"Lech lop ({', '.join(mismatch_pairs[:3])})")
        if missing_gt_highconf > 0:
            cls_str = ", ".join(f"{k}:{v}" for k, v in missing_hc_cls.items())
            reason_parts.append(f"Nghi bo sot high-conf ({cls_str})")
        if orphan_gt > 0:
            reason_parts.append(f"GT du/lệch ({orphan_gt})")

        audit_records.append({
            "image": p.name,
            "path": p,
            "meta": meta,
            "gt_boxes": gt_boxes,
            "missing_boxes": missing_boxes,
            "mismatch_boxes": mismatch_boxes,
            "n_gt": len(gt_boxes),
            "rider_ped_conflict": rider_ped_conflict,
            "missing_gt_rare": missing_gt_rare,
            "class_mismatch": class_mismatch,
            "missing_gt_highconf": missing_gt_highconf,
            "orphan_gt": orphan_gt,
            "has_weak_class": has_weak_class,
            "weakness_score": weakness_score,
            "reasons": "; ".join(reason_parts) if reason_parts else "On dinh",
        })

    audit_records.sort(
        key=lambda r: (
            -r["weakness_score"],
            -r["rider_ped_conflict"],
            -r["missing_gt_rare"],
            -r["class_mismatch"],
            -r["missing_gt_highconf"],
            r["image"],
        )
    )

    # Save full 3,155 audit CSV
    full_csv_fields = [
        "rank", "image", "n_gt", "weakness_score", "rider_ped_conflict",
        "missing_gt_rare", "class_mismatch", "missing_gt_highconf", "orphan_gt",
        "has_weak_class", "reasons", "timeofday", "weather",
    ]
    with (OUT_ROOT / "weak_data_full_3155_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=full_csv_fields)
        w.writeheader()
        for rank_idx, r in enumerate(audit_records, 1):
            w.writerow({
                "rank": rank_idx, "image": r["image"], "n_gt": r["n_gt"],
                "weakness_score": r["weakness_score"], "rider_ped_conflict": r["rider_ped_conflict"],
                "missing_gt_rare": r["missing_gt_rare"], "class_mismatch": r["class_mismatch"],
                "missing_gt_highconf": r["missing_gt_highconf"], "orphan_gt": r["orphan_gt"],
                "has_weak_class": r["has_weak_class"], "reasons": r["reasons"],
                "timeofday": r["meta"]["timeofday"], "weather": r["meta"]["weather"],
            })

    # Verify all rider_ped_conflict > 0 land in Top 320
    top320 = audit_records[:320]
    conflict_total = sum(1 for r in audit_records if r["rider_ped_conflict"] > 0)
    conflict_in_320 = sum(1 for r in top320 if r["rider_ped_conflict"] > 0)
    assert conflict_in_320 == conflict_total, f"Missed conflicts: {conflict_in_320}/{conflict_total}"

    # Deal round-robin across TEAM (80 each)
    audit_buckets = {m: [] for m in TEAM}
    for idx, r in enumerate(top320):
        member = TEAM[idx % len(TEAM)]
        r["assignee"] = member
        audit_buckets[member].append(r)

    audit_zips_meta = []
    manual_rule_hits_total = 0
    for p_idx, member in enumerate(TEAM):
        chunk = sorted(audit_buckets[member], key=lambda r: r["image"])
        task_name = f"M32_P4_Audit_{p_idx+1:02d}_{member}_{len(chunk)}imgs"
        rows_meta = [r["meta"] for r in chunk]
        xml_str = build_cvat_xml(task_name, rows_meta, gt_boxes_by_name, labels_schema, source_tag="manual")
        n_boxes, cls_cnt, r_hits, h_hits = inspect_cvat_xml(xml_str, schema_map)
        manual_rule_hits_total += r_hits
        zp = OUT_AUDIT_DIR / f"{task_name}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as oz:
            oz.writestr("annotations.xml", xml_str.encode("utf-8"))
            for r in chunk:
                oz.writestr(f"images/{r['image']}", r["path"].read_bytes())
                r["batch_zip"] = zp.name
        audit_zips_meta.append({
            "zip": zp.name, "path": str(zp), "assignee": member,
            "images": len(chunk), "boxes": n_boxes, "size_mb": round(zp.stat().st_size / 1e6, 2),
            "rule_hits": r_hits, "hint_hits": h_hits,
        })

    sel_csv_fields = [
        "rank", "assignee", "batch_zip", "image", "n_gt", "weakness_score",
        "rider_ped_conflict", "missing_gt_rare", "class_mismatch", "missing_gt_highconf",
        "orphan_gt", "has_weak_class", "reasons",
    ]
    with (OUT_ROOT / "weak_data_selected_320.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=sel_csv_fields)
        w.writeheader()
        for rank_idx, r in enumerate(top320, 1):
            w.writerow({k: r[k] for k in sel_csv_fields if k != "rank"} | {"rank": rank_idx})

    render_top12_montage(top320, OUT_ROOT / "top12_weak_gt_examples.png")

    # --- PART B: Pre-label 845 clean add-data images with WBF ---
    add_boxes_by_name = {}
    add_records = []
    add_cls_total = Counter()

    for p in add_imgs:
        meta = meta_by_name[p.name]
        wbf_all = wbf_map[p.name]
        kept = []
        for cl in wbf_all:
            c = cl["cid"]
            fc = cl["fused_conf"]
            my = cl["max_yolo"]
            is_d = cl["is_dual"]
            ok = (is_d and fc >= 0.45) or (my >= 0.65) or (c in WEAK_CIDS and ((is_d and fc >= 0.35) or my >= 0.50))
            if ok:
                kept.append(cl)
                add_cls_total[CLASSES[c]] += 1
        add_boxes_by_name[p.name] = kept

        scores = [cl["fused_conf"] for cl in kept]
        mean_c = sum(scores) / len(scores) if scores else 0.0
        min_c = min(scores) if scores else 0.0
        low_cnt = sum(1 for s in scores if s < 0.55)
        has_weak = any(cl["cid"] in WEAK_CIDS for cl in kept)
        rank_score = 0.0 if not scores else (0.70 * mean_c + 0.30 * min_c - 0.015 * low_cnt)
        add_records.append({
            "image": p.name, "path": p, "meta": meta,
            "n_boxes": len(kept),
            "n_dual": sum(1 for cl in kept if cl["is_dual"]),
            "n_solo": sum(1 for cl in kept if not cl["is_dual"]),
            "mean_conf": round(mean_c, 4), "min_conf": round(min_c, 4),
            "has_weak_class": has_weak, "rank_score": round(rank_score, 4),
        })

    add_records.sort(key=lambda r: (r["rank_score"], r["mean_conf"], r["image"]))
    add_buckets = {m: [] for m in TEAM}
    for idx, r in enumerate(add_records):
        member = TEAM[idx % len(TEAM)]
        r["assignee"] = member
        add_buckets[member].append(r)

    add_zips_meta = []
    for p_idx, member in enumerate(TEAM):
        chunk = sorted(add_buckets[member], key=lambda r: r["image"])
        task_name = f"M32_P4_AddData_{p_idx+1:02d}_{member}_{len(chunk)}imgs"
        rows_meta = [r["meta"] for r in chunk]
        xml_str = build_cvat_xml(task_name, rows_meta, add_boxes_by_name, labels_schema, source_tag="auto")
        n_boxes, cls_cnt, r_hits, h_hits = inspect_cvat_xml(xml_str, schema_map)
        assert r_hits == 0, f"{task_name}: unexpected {r_hits} guideline rule violations!"
        zp = OUT_ADD_DIR / f"{task_name}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as oz:
            oz.writestr("annotations.xml", xml_str.encode("utf-8"))
            for r in chunk:
                oz.writestr(f"images/{r['image']}", r["path"].read_bytes())
                r["batch_zip"] = zp.name
        add_zips_meta.append({
            "zip": zp.name, "path": str(zp), "assignee": member,
            "images": len(chunk), "boxes": n_boxes, "size_mb": round(zp.stat().st_size / 1e6, 2),
            "rule_hits": r_hits, "hint_hits": h_hits,
        })

    add_csv_fields = ["assignee", "batch_zip", "image", "n_boxes", "n_dual", "n_solo", "mean_conf", "min_conf", "has_weak_class", "rank_score"]
    with (OUT_ROOT / "add_data_845_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=add_csv_fields)
        w.writeheader()
        for r in add_records:
            w.writerow({k: r[k] for k in add_csv_fields})

    # Summary JSON
    error_breakdown = {
        "rider_ped_conflict_imgs": conflict_total,
        "rider_ped_conflict_boxes": sum(r["rider_ped_conflict"] for r in audit_records),
        "missing_gt_rare_imgs": sum(1 for r in audit_records if r["missing_gt_rare"] > 0),
        "missing_gt_rare_boxes": sum(r["missing_gt_rare"] for r in audit_records),
        "class_mismatch_imgs": sum(1 for r in audit_records if r["class_mismatch"] > 0),
        "class_mismatch_boxes": sum(r["class_mismatch"] for r in audit_records),
        "missing_gt_highconf_imgs": sum(1 for r in audit_records if r["missing_gt_highconf"] > 0),
        "missing_gt_highconf_boxes": sum(r["missing_gt_highconf"] for r in audit_records),
        "orphan_gt_imgs": sum(1 for r in audit_records if r["orphan_gt"] > 0),
        "orphan_gt_boxes": sum(r["orphan_gt"] for r in audit_records),
        "clean_zero_issue_imgs": sum(1 for r in audit_records if r["weakness_score"] == 0),
    }

    top60_rows = [
        {
            "rank": i + 1, "assignee": r["assignee"], "image": r["image"],
            "n_gt": r["n_gt"], "weakness_score": r["weakness_score"],
            "rider_ped_conflict": r["rider_ped_conflict"], "missing_gt_rare": r["missing_gt_rare"],
            "class_mismatch": r["class_mismatch"], "missing_gt_highconf": r["missing_gt_highconf"],
            "orphan_gt": r["orphan_gt"], "reasons": r["reasons"],
        }
        for i, r in enumerate(top320[:60])
    ]

    summary = {
        "anti_leakage_verified": True,
        "models_used": {"yolo": str(V5_BEST_PT), "rtdetr": str(RTDETR_PT), "wbf": [0.8, 0.2, 0.65]},
        "audit_pool": {
            "total_gt_imgs": len(train_imgs),
            "total_gt_boxes": sum(gt_cls_total.values()),
            "selected_weak_imgs": len(top320),
            "manual_rule_hits": manual_rule_hits_total,
            "error_breakdown": error_breakdown,
            "gt_classes": {c: gt_cls_total[c] for c in CLASSES},
            "zips": audit_zips_meta,
        },
        "add_data_pool": {
            "total_add_imgs": len(add_imgs),
            "total_add_boxes": sum(add_cls_total.values()),
            "dual_consensus_boxes": sum(r["n_dual"] for r in add_records),
            "solo_highconf_boxes": sum(r["n_solo"] for r in add_records),
            "weak_class_imgs": sum(1 for r in add_records if r["has_weak_class"]),
            "add_classes": {c: add_cls_total[c] for c in CLASSES},
            "zips": add_zips_meta,
        },
        "projected_after_review": {
            "total_gt_imgs": len(train_imgs) + len(add_imgs),
            "projected_classes": {c: gt_cls_total[c] + add_cls_total[c] for c in CLASSES},
        },
        "top60_weak_rows": top60_rows,
    }
    (OUT_ROOT / "phase4_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PHASE 4 AUDIT & ADD DATA COMPLETE ===")
    print(f"Audit 3,155 GT -> Top {len(top320)} flagged | breakdown={error_breakdown}")
    print(f"Add 845 imgs   -> {sum(add_cls_total.values())} WBF boxes (dual={summary['add_data_pool']['dual_consensus_boxes']}, solo={summary['add_data_pool']['solo_highconf_boxes']}, weak_imgs={summary['add_data_pool']['weak_class_imgs']})")
    print("GT classes :", {c: gt_cls_total[c] for c in CLASSES})
    print("Add classes:", {c: add_cls_total[c] for c in CLASSES})
    print("Saved to:", OUT_ROOT)


if __name__ == "__main__":
    main()
