"""Pre-label all 3,380 remaining BDD100K train images with Model V2 (M32_V2_best_yolo26.pt),
split into 3 confidence tiers (Low / Med / High) and 4 balanced CVAT 1.1 ZIPs per tier (An, Long, Thanh, Thuy)."""
import csv
import io
import json
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

ROOT = Path(r"D:\build phase1")
OUT_ROOT = ROOT / "Phase3_Prelabel_3380"
WEIGHTS = ROOT / "yolo_pilot" / "M32_V2_best_yolo26.pt"
DATASET_ZIP = ROOT / "M32_BDD100K_5000_YOLO.zip"
LABELS_JSON = ROOT / "M32_CVAT_Labels_Phase1.json"
P2_MANIFEST = ROOT / "Phase2_Prelabel" / "splits_manifest.csv"

sys.path.insert(0, str(ROOT / "M32 Reviewer"))
from guideline_checks import inspect_frame, overlap, area

TEAM = ["An", "Long", "Thanh", "Thuy"]
CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
RARE_CIDS = {1, 3, 4, 5, 6, 7}


def esc_xml(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def predict_v2_filtered(model, zf, rows, imgsz=960, conf=0.25, batch_size=24):
    """Run M32_V2_best_yolo26.pt with M32 guideline post-filtering & per-image confidence stats."""
    preds = {}
    stats = {}
    t0 = time.time()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        pil_imgs = [Image.open(io.BytesIO(zf.read(f"bdd100k-m32-5k/images/train/{r['image']}"))).convert("RGB") for r in chunk]
        results = model.predict(pil_imgs, imgsz=imgsz, conf=conf, device=0, half=True, verbose=False)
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
                if min(bw, bh) < 20.0:
                    continue
                if y2 >= h - 25 and bw >= 400 and bh <= 250:
                    continue
                raw_boxes.append((score, cid, [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]))

            raw_boxes.sort(key=lambda x: -x[0])
            kept = []
            for score, cid, xy in raw_boxes:
                dup = False
                for _, _, kxy in kept:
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
            scores = [s for s, _, _ in kept]
            mean_c = sum(scores) / len(scores) if scores else 0.0
            min_c = min(scores) if scores else 0.0
            low_cnt = sum(1 for s in scores if s < 0.45)
            has_rare = any(cid in RARE_CIDS for _, cid, _ in kept)
            # Composite uncertainty score: lower = harder / needs deeper human review
            # Empty images (0 boxes) get 0.0 so they always land in Tier 1 (LowConf) for miss-check.
            rank_score = 0.0 if not scores else (0.70 * mean_c + 0.30 * min_c - 0.015 * low_cnt)
            stats[r["image"]] = {
                "n_boxes": len(kept),
                "mean_conf": round(mean_c, 4),
                "min_conf": round(min_c, 4),
                "low_conf_boxes": low_cnt,
                "has_rare": has_rare,
                "rank_score": round(rank_score, 4),
            }
        done = min(start + batch_size, len(rows))
        if done % 600 == 0 or done == len(rows):
            print(f"  Pre-labeled {done}/{len(rows)} imgs ({time.time() - t0:.1f}s)")
    return preds, stats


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


def main():
    import shutil

    assert WEIGHTS.exists(), f"Missing V2 weights: {WEIGHTS}"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("Tier1_LowConf", "Tier2_MedConf", "Tier3_HighConf"):
        if (OUT_ROOT / sub).exists():
            shutil.rmtree(OUT_ROOT / sub)

    labels_schema = json.loads(LABELS_JSON.read_text(encoding="utf-8-sig"))
    schema_map = {l["name"]: l for l in labels_schema}

    # Collect all already-used images & SHA-256 hashes (Phase 1 + Val_300 + Test_300 + Train_V2_500)
    used_names = set()
    used_shas = set()
    with P2_MANIFEST.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            used_names.add(r["image"])
            used_shas.add(r["sha256"])

    model = YOLO(str(WEIGHTS))

    with zipfile.ZipFile(DATASET_ZIP) as zf:
        sel = list(csv.DictReader(io.StringIO(zf.read("bdd100k-m32-5k/metadata/sam3_review_selection.csv").decode("utf-8-sig"))))
        all_imgs = list(csv.DictReader(io.StringIO(zf.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))))
        p1_names = {r["image"] for r in sel}
        used_names |= p1_names
        for r in all_imgs:
            if r["image"] in p1_names:
                used_shas.add(r["sha256"])

        rem_train = [r for r in all_imgs if r["split"] == "train" and r["image"] not in used_names and r["sha256"] not in used_shas]
        print(f"Remaining unused train images: {len(rem_train)} (excluded {len(used_names)} Phase 1 + Phase 2 images)")
        assert len(rem_train) == 3380, f"Expected 3380 remaining train images, got {len(rem_train)}"

        preds, stats = predict_v2_filtered(model, zf, rem_train)

        # Sort ascending by composite confidence score (lowest / hardest first)
        ordered = sorted(rem_train, key=lambda r: (stats[r["image"]]["rank_score"], stats[r["image"]]["mean_conf"], r["image"]))

        # Exact 4-divisible confidence tiers: 844 (25%) + 1352 (40%) + 1184 (35%) = 3380
        tier_specs = [
            ("Tier1_LowConf", "M32_P3_LowConf", ordered[:844]),
            ("Tier2_MedConf", "M32_P3_MedConf", ordered[844 : 844 + 1352]),
            ("Tier3_HighConf", "M32_P3_HighConf", ordered[844 + 1352 :]),
        ]
        assert sum(len(x[2]) for x in tier_specs) == len(rem_train)

        manifest_rows = []
        summary = {"model_weights": str(WEIGHTS), "total_images": len(rem_train), "anti_leakage_verified": True, "tiers": {}}

        for tier_dir, prefix, tier_rows in tier_specs:
            out_dir = OUT_ROOT / tier_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            # Round-robin deal across 4 members so every teammate gets identical difficulty & confidence distribution
            buckets = {m: [] for m in TEAM}
            for idx, r in enumerate(tier_rows):
                buckets[TEAM[idx % len(TEAM)]].append(r)

            tier_boxes = 0
            tier_rules = 0
            tier_hints = 0
            tier_cls = Counter()
            tier_confs = [stats[r["image"]]["mean_conf"] for r in tier_rows]
            tier_zips_meta = []

            for p_idx, member in enumerate(TEAM):
                # Sort alphabetically so XML id=0..N-1 always matches CVAT's alphabetical frame order even when images/ folder is uploaded
                chunk = sorted(buckets[member], key=lambda r: r["image"])
                task_name = f"{prefix}_{p_idx+1:02d}_{member}_{len(chunk)}imgs"
                xml_str = build_cvat_xml(task_name, chunk, preds, labels_schema)

                # Verify 0 guideline rule violations
                root = ET.fromstring(xml_str)
                z_boxes = 0
                for img_el in root.findall("image"):
                    boxes = [dict(
                        label=b.attrib["label"],
                        xy=[float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")],
                        occluded=b.get("occluded") == "1",
                        attrs={a.get("name"): a.text or "" for a in b.findall("attribute")},
                        source=b.get("source", ""),
                    ) for b in img_el.findall("box")]
                    tags = [dict(label=t.attrib["label"], attrs={a.get("name"): a.text or "" for a in t.findall("attribute")}) for t in img_el.findall("tag")]
                    z_boxes += len(boxes)
                    for b in boxes:
                        tier_cls[b["label"]] += 1
                    for iss in inspect_frame(dict(name=img_el.attrib["name"], w=int(img_el.attrib["width"]), h=int(img_el.attrib["height"]), team=boxes, tags=tags), schema_map):
                        if iss["level"] == "rule":
                            tier_rules += 1
                        else:
                            tier_hints += 1
                tier_boxes += z_boxes

                zip_path = out_dir / f"{task_name}.zip"
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as out_z:
                    out_z.writestr("annotations.xml", xml_str.encode("utf-8"))
                    for r in chunk:
                        out_z.writestr(f"images/{r['image']}", zf.read(f"bdd100k-m32-5k/images/train/{r['image']}"))
                        st = stats[r["image"]]
                        manifest_rows.append({
                            "tier": tier_dir,
                            "batch_zip": zip_path.name,
                            "assignee": member,
                            "image": r["image"],
                            "sha256": r["sha256"],
                            "n_boxes": st["n_boxes"],
                            "mean_conf": st["mean_conf"],
                            "min_conf": st["min_conf"],
                            "low_conf_boxes": st["low_conf_boxes"],
                            "has_rare": st["has_rare"],
                            "rank_score": st["rank_score"],
                            "timeofday": r["timeofday"],
                            "weather": r["weather"],
                        })
                tier_zips_meta.append({"zip": zip_path.name, "assignee": member, "images": len(chunk), "boxes": z_boxes, "size_mb": round(zip_path.stat().st_size / 1e6, 1)})

            assert tier_rules == 0, f"{tier_dir}: unexpected {tier_rules} rule violations!"
            non_zero_confs = [c for c in tier_confs if c > 0]
            summary["tiers"][tier_dir] = {
                "images": len(tier_rows),
                "per_member": len(tier_rows) // 4,
                "boxes": tier_boxes,
                "empty_images": sum(1 for r in tier_rows if stats[r["image"]]["n_boxes"] == 0),
                "rare_images": sum(1 for r in tier_rows if stats[r["image"]]["has_rare"]),
                "mean_conf_avg": round(sum(tier_confs) / len(tier_confs), 4),
                "mean_conf_range": [round(min(non_zero_confs) if non_zero_confs else 0.0, 4), round(max(tier_confs), 4)],
                "rank_score_range": [stats[tier_rows[0]["image"]]["rank_score"], stats[tier_rows[-1]["image"]]["rank_score"]],
                "rules": tier_rules,
                "hints": tier_hints,
                "classes": dict(tier_cls),
                "zips": tier_zips_meta,
            }

    # Final global anti-leakage assertion
    out_names = {r["image"] for r in manifest_rows}
    out_shas = {r["sha256"] for r in manifest_rows}
    assert len(out_names) == 3380 and len(out_names & used_names) == 0 and len(out_shas & used_shas) == 0

    with (OUT_ROOT / "confidence_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)
    (OUT_ROOT / "prelabel_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PHASE 3 PRE-LABEL (3,380 REMAINING TRAIN IMGS BY CONFIDENCE) COMPLETE ===")
    for k, v in summary["tiers"].items():
        print(f"  {k:<15}: {v['images']} imgs ({v['per_member']}/ng) | {v['boxes']} boxes | avg_conf={v['mean_conf_avg']:.3f} | empty={v['empty_images']} | rare_imgs={v['rare_images']} | rules={v['rules']}")
        print(f"    classes: {v['classes']}")
    print("Saved to:", OUT_ROOT)


if __name__ == "__main__":
    main()
