"""Lock Val (300) + Test (300) + Train V2 (500) splits and pre-label with M32_best_yolo26.pt into CVAT 1.1 ZIPs."""
import csv
import io
import json
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "Phase2_Prelabel"
WEIGHTS = ROOT / "yolo_pilot" / "M32_best_yolo26.pt"
DATASET_ZIP = ROOT / "M32_BDD100K_5000_YOLO.zip"
LABELS_JSON = ROOT / "M32_CVAT_Labels_Phase1.json"

sys.path.insert(0, str(ROOT / "M32 Reviewer"))
from guideline_checks import inspect_frame, overlap, area

TEAM = ["An", "Long", "Thanh", "Thuy"]
CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
RARE_CIDS = {1, 3, 4, 5, 6, 7}  # rider, truck, bus, train, motorcycle, bicycle


def esc_xml(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def stratified_sample(rows, n, seed=42):
    """Stratify by (timeofday, weather=='rainy') deterministically."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["timeofday"], r["weather"] == "rainy")].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    total = len(rows)
    chosen = []
    # Proportional allocation per bucket
    keys = sorted(buckets.keys())
    remainders = []
    for k in keys:
        exact = n * len(buckets[k]) / total
        take = int(exact)
        chosen.extend(buckets[k][:take])
        remainders.append((exact - take, k, buckets[k][take:]))
    for _, _, rest in sorted(remainders, key=lambda x: -x[0]):
        if len(chosen) >= n:
            break
        if rest:
            chosen.append(rest[0])
    # Top up if still short due to rounding
    chosen_names = {r["image"] for r in chosen}
    if len(chosen) < n:
        leftover = [r for r in rows if r["image"] not in chosen_names]
        rng.shuffle(leftover)
        chosen.extend(leftover[: n - len(chosen)])
    rng.shuffle(chosen)
    return chosen[:n]


def predict_filtered(model, zf, rows, split_folder, imgsz=960, conf=0.25, batch_size=16):
    """Run M32_best_yolo26.pt on images from zip and apply M32 guideline post-filtering."""
    preds = {}
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        pil_imgs = []
        for r in chunk:
            raw = zf.read(f"bdd100k-m32-5k/images/{split_folder}/{r['image']}")
            pil_imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        results = model.predict(pil_imgs, imgsz=imgsz, conf=conf, device=0, verbose=False)
        for r, res in zip(chunk, results):
            w, h = int(r["width"]), int(r["height"])
            raw_boxes = []
            for b in res.boxes:
                cid = int(b.cls.item())
                score = float(b.conf.item())
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
                y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
                bw, bh = x2 - x1, y2 - y1
                # Guideline rule: >= 20 px on both dimensions on original 1280x720 image.
                if min(bw, bh) < 20.0:
                    continue
                # Guard against wide ego-vehicle hood/dashboard false positives along bottom edge.
                if y2 >= h - 25 and bw >= 400 and bh <= 250:
                    continue
                raw_boxes.append((score, cid, [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]))

            # Deduplicate overlapping boxes (both same-class & cross-class IoU >= 0.85) by keeping highest confidence.
            raw_boxes.sort(key=lambda x: -x[0])
            kept = []
            for score, cid, xy in raw_boxes:
                dup = False
                for _, kcid, kxy in kept:
                    inter = overlap(xy, kxy)
                    if inter <= 0:
                        continue
                    u = area(xy) + area(kxy) - inter
                    if u > 0 and (inter / u) >= 0.85:
                        dup = True
                        break
                if not dup:
                    kept.append((score, cid, xy))
            preds[r["image"]] = kept
    return preds


def build_cvat_xml(task_name, rows, preds_map, labels_schema):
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
        for _, cid, xy in preds_map[r["image"]]:
            name = CLASSES[cid]
            x1, y1, x2, y2 = xy
            near_edge = min(x1, y1, w - x2, h - y2) <= 2.0
            lines.append(
                f'    <box label="{esc_xml(name)}" source="auto" occluded="0" '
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


def write_cvat_zips(zf, folder_name, prefix, split_folder, rows, preds_map, labels_schema, manifest_rows, split_tag):
    out_dir = OUT_ROOT / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    per_person = len(rows) // len(TEAM)
    assert per_person * len(TEAM) == len(rows)
    schema_map = {l["name"]: l for l in labels_schema}
    rule_count = 0
    hint_count = 0
    cls_counts = Counter()

    for p_idx, member in enumerate(TEAM):
        chunk = rows[p_idx * per_person : (p_idx + 1) * per_person]
        task_name = f"{prefix}_{p_idx+1:02d}_{member}_{len(chunk)}imgs"
        xml_str = build_cvat_xml(task_name, chunk, preds_map, labels_schema)

        # Verify every image in the generated XML passes guideline_checks.py with 0 rules
        root = ET.fromstring(xml_str)
        for img_el in root.findall("image"):
            boxes = [dict(
                label=b.attrib["label"],
                xy=[float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")],
                occluded=b.get("occluded") == "1",
                attrs={a.get("name"): a.text or "" for a in b.findall("attribute")},
                source=b.get("source", ""),
            ) for b in img_el.findall("box")]
            tags = [dict(label=t.attrib["label"], attrs={a.get("name"): a.text or "" for a in t.findall("attribute")}) for t in img_el.findall("tag")]
            for b in boxes:
                cls_counts[b["label"]] += 1
            for iss in inspect_frame(dict(name=img_el.attrib["name"], w=int(img_el.attrib["width"]), h=int(img_el.attrib["height"]), team=boxes, tags=tags), schema_map):
                if iss["level"] == "rule":
                    rule_count += 1
                else:
                    hint_count += 1

        zip_path = out_dir / f"{task_name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as out_z:
            out_z.writestr("annotations.xml", xml_str.encode("utf-8"))
            for r in chunk:
                img_bytes = zf.read(f"bdd100k-m32-5k/images/{split_folder}/{r['image']}")
                out_z.writestr(f"images/{r['image']}", img_bytes)
                manifest_rows.append({
                    "split": split_tag,
                    "batch_zip": zip_path.name,
                    "assignee": member,
                    "image": r["image"],
                    "sha256": r["sha256"],
                    "timeofday": r["timeofday"],
                    "weather": r["weather"],
                    "prelabel_boxes": len(preds_map[r["image"]]),
                })

    assert rule_count == 0, f"{folder_name}: unexpected {rule_count} rule violations!"
    return {"images": len(rows), "boxes": sum(cls_counts.values()), "rules": rule_count, "hints": hint_count, "classes": dict(cls_counts)}


def main():
    assert WEIGHTS.exists(), f"Missing weights: {WEIGHTS}"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("Val_300", "Test_300", "Train_V2_500"):
        if (OUT_ROOT / sub).exists():
            shutil.rmtree(OUT_ROOT / sub)

    labels_schema = json.loads(LABELS_JSON.read_text(encoding="utf-8-sig"))
    model = YOLO(str(WEIGHTS))

    with zipfile.ZipFile(DATASET_ZIP) as zf:
        sel = list(csv.DictReader(io.StringIO(zf.read("bdd100k-m32-5k/metadata/sam3_review_selection.csv").decode("utf-8-sig"))))
        all_imgs = list(csv.DictReader(io.StringIO(zf.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))))

        phase1_names = {r["image"] for r in sel}
        phase1_shas = {r["sha256"] for r in all_imgs if r["image"] in phase1_names}

        # 1. Lock Val (300) and Test (300) from the 1,000 BDD100K val pool (stratified by timeofday & rain)
        val_pool = [r for r in all_imgs if r["split"] == "val"]
        val_test_600 = stratified_sample(val_pool, 600, seed=42)
        val_300 = stratified_sample(val_test_600, 300, seed=101)
        val_300_names = {r["image"] for r in val_300}
        test_300 = [r for r in val_test_600 if r["image"] not in val_300_names]
        assert len(val_300) == 300 and len(test_300) == 300

        # 2. Pick Train V2 (500) from 3,880 remaining train images using ONLY our own V1 predictions (zero peeking at Berkeley labels)
        train_rem = [r for r in all_imgs if r["split"] == "train" and r["image"] not in phase1_names and r["sha256"] not in phase1_shas]
        cand_1200 = stratified_sample(train_rem, 1200, seed=42)
        print(f"Pre-labeling {len(val_300)} Val + {len(test_300)} Test + {len(cand_1200)} Train candidates with {WEIGHTS.name}...")
        preds_val = predict_filtered(model, zf, val_300, "val")
        preds_test = predict_filtered(model, zf, test_300, "val")
        preds_cand = predict_filtered(model, zf, cand_1200, "train")

        # Prioritize 200 images where V1 detected rare classes (rider/truck/bus/train/motorcycle/bicycle) + 300 representative images
        rare_rows = sorted(
            [r for r in cand_1200 if any(cid in RARE_CIDS for _, cid, _ in preds_cand[r["image"]])],
            key=lambda r: (-len({cid for _, cid, _ in preds_cand[r["image"]] if cid in RARE_CIDS}), -sum(1 for _, cid, _ in preds_cand[r["image"]] if cid in RARE_CIDS), r["image"]),
        )
        picked_rare = rare_rows[:200]
        picked_rare_names = {r["image"] for r in picked_rare}
        other_cand = [r for r in cand_1200 if r["image"] not in picked_rare_names]
        picked_other = stratified_sample(other_cand, 500 - len(picked_rare), seed=42)
        train_v2_500 = picked_rare + picked_other
        random.Random(42).shuffle(train_v2_500)
        assert len(train_v2_500) == 500

        # Anti-leakage assertions across Phase 1, Val 300, Test 300, Train V2 500 (both name & sha256)
        sets_names = [
            phase1_names,
            {r["image"] for r in val_300},
            {r["image"] for r in test_300},
            {r["image"] for r in train_v2_500},
        ]
        sets_shas = [
            phase1_shas,
            {r["sha256"] for r in val_300},
            {r["sha256"] for r in test_300},
            {r["sha256"] for r in train_v2_500},
        ]
        assert sum(len(s) for s in sets_names) == len(set().union(*sets_names)), "Image name leakage detected!"
        assert sum(len(s) for s in sets_shas) == len(set().union(*sets_shas)), "Image SHA-256 leakage detected!"

        manifest_rows = []
        s_val = write_cvat_zips(zf, "Val_300", "M32_Val", "val", val_300, preds_val, labels_schema, manifest_rows, "val_300")
        s_test = write_cvat_zips(zf, "Test_300", "M32_Test", "val", test_300, preds_test, labels_schema, manifest_rows, "test_300")
        s_train = write_cvat_zips(zf, "Train_V2_500", "M32_V2_Train", "train", train_v2_500, preds_cand, labels_schema, manifest_rows, "train_v2_500")

    # Save locked split manifest CSV & summary JSON
    with (OUT_ROOT / "splits_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["split", "batch_zip", "assignee", "image", "sha256", "timeofday", "weather", "prelabel_boxes"])
        w.writeheader()
        w.writerows(manifest_rows)

    summary = {
        "model_weights": str(WEIGHTS),
        "imgsz": 960,
        "conf": 0.25,
        "min_box_px": 20,
        "dedup_iou": 0.85,
        "anti_leakage_verified": True,
        "phase1_excluded_images": len(phase1_names),
        "splits": {"val_300": s_val, "test_300": s_test, "train_v2_500": s_train},
    }
    (OUT_ROOT / "prelabel_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2 PRE-LABEL COMPLETE ===")
    for k, v in summary["splits"].items():
        print(f"  {k:12s}: {v['images']} imgs, {v['boxes']} boxes, rules={v['rules']}, hints={v['hints']}")
        print(f"    classes: {v['classes']}")
    print("Saved to:", OUT_ROOT)


if __name__ == "__main__":
    main()
