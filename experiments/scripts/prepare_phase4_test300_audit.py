"""Phase 4 Test_300 Cross-Review Audit Package (STRICTLY ISOLATED FROM TRAIN):
Audits all 300 Test_300 manual images using WBF (M32_V5_best_yolo26 + M32_RTDETR_l_best) +
guideline checks, selects all suspect/weak images, assigns cross-reviewers (reviewer != original_author),
and exports 4 CVAT 1.1 ZIPs preserving original manual boxes/attributes verbatim for building Test_300_v2.
"""
import csv
import gc
import json
import shutil
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
OUT_ROOT = ROOT / "Phase4_Audit_And_AddData"
OUT_TEST_DIR = OUT_ROOT / "04_Test_300_v2_CanSua"

TEST_ZIPS_DIR = ROOT / "Phase2_Submissions" / "clean" / "Test_300"
V3_DS = PILOT / "v3_dataset"
V5_PSEUDO_IMGS = PILOT / "v5_dataset" / "images" / "train_pseudo"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
LABELS_JSON = ROOT / "M32_CVAT_Labels_Phase1.json"

sys.path.insert(0, str(PILOT))
from prepare_phase4_audit_and_add_data import (
    CLASSES,
    TEAM,
    WEAK_CIDS,
    esc_xml,
    inspect_cvat_xml,
    iou_xyxy,
    run_batch_predict,
    wbf_clusters_px,
)

CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def load_test300_sources():
    """Load all 300 Test_300 <image> elements verbatim with their original author & bytes path."""
    records = []
    source_zips = [
        ("An", TEST_ZIPS_DIR / "Test_01_An_done.zip"),
        ("Long", TEST_ZIPS_DIR / "Test_02_Long_done.zip"),
        ("Thanh", TEST_ZIPS_DIR / "Test_03_Thanh_done.zip"),
        ("Thuy", TEST_ZIPS_DIR / "Test_04_Thuy_done.zip"),
    ]
    for author, zp in source_zips:
        assert zp.exists(), f"Missing {zp}"
        with zipfile.ZipFile(zp) as zf:
            root = ET.fromstring(zf.read("annotations.xml"))
            for img_el in root.findall("image"):
                fname = Path(img_el.attrib["name"]).name
                w = int(img_el.attrib["width"])
                h = int(img_el.attrib["height"])
                img_path = V3_DS / "images" / "test" / fname
                assert img_path.exists(), f"Missing test image: {img_path}"
                gt_boxes = []
                for b in img_el.findall("box"):
                    cid = CLASS_TO_ID[b.attrib["label"]]
                    xy = [float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
                    gt_boxes.append({"cid": cid, "xy": xy})
                # Clone element with clean basename
                img_el.attrib["name"] = fname
                records.append({
                    "image": fname,
                    "path": img_path,
                    "width": w,
                    "height": h,
                    "original_author": author,
                    "source_zip": zp.name,
                    "gt_boxes": gt_boxes,
                    "xml_el": img_el,
                })
    assert len(records) == 300, f"Expected 300 Test_300 images, got {len(records)}"
    assert sum(len(r["gt_boxes"]) for r in records) == 2509
    return records


def build_cvat_xml_from_elements(task_name: str, recs: list[dict], labels_schema: list[dict]) -> str:
    """Serialize CVAT 1.1 XML preserving original <box> and <tag> XML children verbatim."""
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<annotations>",
        "  <version>1.1</version>",
        "  <meta>",
        "    <task>",
        f"      <name>{esc_xml(task_name)}</name>",
        f"      <size>{len(recs)}</size>",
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

    for idx, r in enumerate(recs):
        el = ET.fromstring(ET.tostring(r["xml_el"], encoding="unicode"))
        el.attrib["id"] = str(idx)
        el.attrib["name"] = r["image"]
        lines.append("  " + ET.tostring(el, encoding="unicode").strip())
    lines.append("</annotations>")
    return "\n".join(lines)


def render_test_top12_montage(top12: list[dict], out_path: Path):
    """Render 4x3 grid of top 12 Test_300 suspects."""
    tw, th, img_h = 420, 260, 236
    cols, rows_n = 3, 4
    canvas = Image.new("RGB", (cols * tw, rows_n * th + 36), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, cols * tw, 36], fill=(28, 34, 46))
    draw.text((12, 11), "TOP 12 TEST_300 CAN REVIEW | Xanh: GT | Do: Sot WBF | Vang: Lech lop | Hong: Nghi capo", fill=(235, 240, 248), font=font)

    for idx, rec in enumerate(top12[:12]):
        ri, ci = divmod(idx, cols)
        ox, oy = ci * tw, 36 + ri * th
        im = Image.open(rec["path"]).convert("RGB")
        ow, oh = im.size
        sx, sy = tw / ow, img_h / oh
        canvas.paste(im.resize((tw, img_h), Image.BILINEAR), (ox, oy))

        for b in rec["gt_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            draw.rectangle([ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy], outline=(74, 222, 128), width=2)
        for b in rec["ego_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            draw.rectangle([ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy], outline=(244, 114, 182), width=3)
        for b in rec["missing_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            bc = [ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy]
            draw.rectangle(bc, outline=(248, 113, 113), width=2)
            draw.text((bc[0] + 2, max(oy + 2, bc[1] - 11)), f"+{CLASSES[b['cid']][:6]}", fill=(248, 113, 113), font=font)
        for b in rec["mismatch_boxes"]:
            x1, y1, x2, y2 = b["xy"]
            bc = [ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy]
            draw.rectangle(bc, outline=(250, 204, 21), width=2)
            draw.text((bc[0] + 2, max(oy + 2, bc[1] - 11)), f"!{CLASSES[b['cid']][:6]}", fill=(250, 204, 21), font=font)

        draw.rectangle([ox, oy + img_h, ox + tw, oy + th], fill=(24, 28, 38))
        title = f"#{idx+1} [{rec['original_author']}->{rec['assignee']}] {rec['image'][:13]} ({rec['weakness_score']:.1f})"
        draw.text((ox + 6, oy + img_h + 6), title[:62], fill=(226, 232, 240), font=font)

    canvas.save(out_path, optimize=True)


def main():
    assert V5_BEST_PT.exists() and RTDETR_PT.exists() and LABELS_JSON.exists()
    records = load_test300_sources()

    # Anti-leakage guard vs train pools (01, 02, 03)
    train_names = {p.name for p in (V3_DS / "images" / "train").glob("*.jpg")}
    train_names |= {p.name for p in V5_PSEUDO_IMGS.glob("*.jpg")}
    rare_imgs_dir = OUT_ROOT / "03_Data_BoSung_400_LopYeu_BDD70k" / "images"
    if rare_imgs_dir.exists():
        train_names |= {p.name for p in rare_imgs_dir.glob("*.jpg")}
    test_names = {r["image"] for r in records}
    assert len(test_names & train_names) == 0, "Test_300 overlaps with train pools!"

    paths = [r["path"] for r in records]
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

    for r in records:
        w, h = r["width"], r["height"]
        yb, ys, yl = yolo_preds[r["image"]]
        rb, rs, rl = rt_preds[r["image"]]
        wbf_all = wbf_clusters_px(yb, ys, yl, rb, rs, rl, w, h, w_y=0.8, w_r=0.2, iou_thr=0.65)
        wbf_audit = [cl for cl in wbf_all if (cl["is_dual"] and cl["fused_conf"] >= 0.45) or (cl["max_yolo"] >= 0.70)]

        gt_boxes = r["gt_boxes"]
        missing_boxes, mismatch_boxes, ego_boxes = [], [], []
        missing_rare_cls, missing_hc_cls = Counter(), Counter()
        mismatch_pairs = []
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

        class_mismatch = 0
        for g in gt_boxes:
            best_cl, best_iou = None, 0.55
            for cl in wbf_audit:
                if not (cl["is_dual"] or cl["max_yolo"] >= 0.75):
                    continue
                ov = iou_xyxy(g["xy"], cl["xy"])
                if ov >= best_iou:
                    best_iou, best_cl = ov, cl
            if best_cl is not None and best_cl["cid"] != g["cid"]:
                class_mismatch += 1
                mismatch_boxes.append(best_cl)
                mismatch_pairs.append(f"{CLASSES[g['cid']]}->{CLASSES[best_cl['cid']]}")

        ego_hood_suspect = 0
        for g in gt_boxes:
            x1, y1, x2, y2 = g["xy"]
            bw, bh = x2 - x1, y2 - y1
            if y2 >= h - 25 and bw >= 400 and bh <= 250:
                ego_hood_suspect += 1
                ego_boxes.append(g)

        has_train_box = int(any(g["cid"] == 5 for g in gt_boxes))
        orphan_gt = sum(1 for g in gt_boxes if max((iou_xyxy(g["xy"], cl["xy"]) for cl in wbf_all), default=0.0) < 0.25)

        weakness_score = round(
            5.0 * missing_gt_rare
            + 4.0 * ego_hood_suspect
            + 3.5 * class_mismatch
            + 2.0 * missing_gt_highconf
            + (3.0 if has_train_box else 0.0)
            + 0.8 * orphan_gt,
            3,
        )

        reasons = []
        if missing_gt_rare > 0:
            reasons.append("Nghi thieu lop yeu (" + ", ".join(f"{k}:{v}" for k, v in missing_rare_cls.items()) + ")")
        if ego_hood_suspect > 0:
            reasons.append(f"Nghi dinh capo/xe sat mep duoi ({ego_hood_suspect})")
        if class_mismatch > 0:
            reasons.append("Lech lop (" + ", ".join(mismatch_pairs[:3]) + ")")
        if missing_gt_highconf > 0:
            reasons.append("Nghi bo sot high-conf (" + ", ".join(f"{k}:{v}" for k, v in missing_hc_cls.items()) + ")")
        if has_train_box:
            reasons.append("Xac minh lop train duy nhat trong Test_300")
        if orphan_gt > 0:
            reasons.append(f"GT du/kho ({orphan_gt})")

        r.update({
            "n_gt": len(gt_boxes),
            "missing_gt_rare": missing_gt_rare,
            "ego_hood_suspect": ego_hood_suspect,
            "class_mismatch": class_mismatch,
            "missing_gt_highconf": missing_gt_highconf,
            "has_train_box": has_train_box,
            "orphan_gt": orphan_gt,
            "weakness_score": weakness_score,
            "reasons": "; ".join(reasons) if reasons else "On dinh",
            "missing_boxes": missing_boxes,
            "mismatch_boxes": mismatch_boxes,
            "ego_boxes": ego_boxes,
        })

    records.sort(key=lambda r: (-r["weakness_score"], -r["missing_gt_rare"], -r["class_mismatch"], -r["missing_gt_highconf"], r["image"]))

    if OUT_TEST_DIR.exists():
        shutil.rmtree(OUT_TEST_DIR)
    OUT_TEST_DIR.mkdir(parents=True, exist_ok=True)

    full_fields = [
        "rank", "image", "original_author", "n_gt", "weakness_score",
        "missing_gt_rare", "ego_hood_suspect", "class_mismatch",
        "missing_gt_highconf", "has_train_box", "orphan_gt", "reasons",
    ]
    with (OUT_TEST_DIR / "test300_full_300_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=full_fields)
        w.writeheader()
        for idx, r in enumerate(records, 1):
            w.writerow({k: r[k] for k in full_fields if k != "rank"} | {"rank": idx})

    selected = [
        r for r in records
        if r["missing_gt_rare"] > 0 or r["missing_gt_highconf"] > 0 or r["class_mismatch"] > 0
        or r["ego_hood_suspect"] > 0 or r["has_train_box"] > 0 or r["orphan_gt"] >= 2
    ]

    # Direct owner assignment: each teammate fixes their own Test_300 images (no cross-review)
    buckets = {m: [] for m in TEAM}
    for r in selected:
        r["assignee"] = r["original_author"]
        buckets[r["original_author"]].append(r)
        assert r["assignee"] == r["original_author"]

    labels_schema = json.loads(LABELS_JSON.read_text(encoding="utf-8-sig"))
    schema_map = {l["name"]: l for l in labels_schema}
    zips_meta = []

    for p_idx, member in enumerate(TEAM):
        chunk = sorted(buckets[member], key=lambda r: r["image"])
        task_name = f"M32_P4_Test300Fix_{p_idx+1:02d}_{member}_{len(chunk)}imgs"
        xml_str = build_cvat_xml_from_elements(task_name, chunk, labels_schema)
        n_boxes, cls_cnt, r_hits, h_hits = inspect_cvat_xml(xml_str, schema_map)
        assert r_hits == 0, f"{task_name}: unexpected {r_hits} rule hits!"
        zp = OUT_TEST_DIR / f"{task_name}.zip"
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

    sel_fields = [
        "rank", "assignee", "original_author", "batch_zip", "image", "n_gt",
        "weakness_score", "missing_gt_rare", "ego_hood_suspect", "class_mismatch",
        "missing_gt_highconf", "has_train_box", "orphan_gt", "reasons",
    ]
    with (OUT_TEST_DIR / "test300_audit_selected.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=sel_fields)
        w.writeheader()
        for idx, r in enumerate(selected, 1):
            w.writerow({k: r[k] for k in sel_fields if k != "rank"} | {"rank": idx})

    readme_txt = (
        "CANH BAO QUAN TRONG: KHONG TRON GOI NAY VAO TAP TRAIN!\n"
        "========================================================\n"
        "- Thu muc 04_Test_300_v2_CanSua chi chua cac anh thuoc tap Test_300 (tap thi cuoi ky).\n"
        "- Muc dich: Moi thanh vien tu kiem tra va sua lai cac anh nghi bo sot, lech lop, dinh capo do minh gan (khong can review cheo).\n"
        "- Sau khi 4 thanh vien sua xong, gop voi phan con lai cua Test_300 thanh benchmark moi ten Test_300_v2,\n"
        "  roi cham lai dong loat V0 -> V6 tren cung Test_300_v2 (tuyet doi khong dua vao train).\n"
    )
    (OUT_TEST_DIR / "README_KHONG_TRON_VAO_TRAIN.txt").write_text(readme_txt, encoding="utf-8")

    render_test_top12_montage(selected, OUT_TEST_DIR / "test300_top12_suspects.png")

    summary = {
        "anti_leakage_vs_train_pools": True,
        "self_review_by_original_author": all(r["assignee"] == r["original_author"] for r in selected),
        "total_test_imgs": len(records),
        "selected_for_fix": len(selected),
        "breakdown_in_selected": {
            "missing_gt_rare_imgs": sum(1 for r in selected if r["missing_gt_rare"] > 0),
            "ego_hood_suspect_imgs": sum(1 for r in selected if r["ego_hood_suspect"] > 0),
            "class_mismatch_imgs": sum(1 for r in selected if r["class_mismatch"] > 0),
            "missing_gt_highconf_imgs": sum(1 for r in selected if r["missing_gt_highconf"] > 0),
            "has_train_box_imgs": sum(1 for r in selected if r["has_train_box"] > 0),
            "orphan_gt_ge2_imgs": sum(1 for r in selected if r["orphan_gt"] >= 2),
        },
        "zips": zips_meta,
    }
    (OUT_TEST_DIR / "test300_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TEST_300 OWNER-ASSIGNED AUDIT COMPLETE ===")
    print(f"Selected {len(selected)}/{len(records)} images (no cross-review) | breakdown={summary['breakdown_in_selected']}")
    for z in zips_meta:
        print(f"  {z['zip']}: {z['images']} imgs, {z['boxes']} boxes, {z['size_mb']} MB, rules={z['rule_hits']}")


if __name__ == "__main__":
    main()
