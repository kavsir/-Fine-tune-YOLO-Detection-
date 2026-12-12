"""M32 Experiment 3 (V7): Cluster-Preserving SAM2.1 Mask Copy-Paste + Neck/Head Fine-Tuning (freeze=11 + Feature KD + WiSE-FT)."""
import argparse
import gc
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from ultralytics import RTDETR, SAM, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

from run_norcal_wbf_eval import (
    WEAK_CLASSES,
    build_ext1000_tmp,
    compute_confusion_matrix,
)
from run_plan_b_rtdetr_wbf import (
    CLASSES,
    COLORS,
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
    wbf_per_image,
)
from run_v5_idea1 import extract_metrics, make_soup, rename_ckpt_to_m32

DS_V5 = PILOT / "v5_dataset"
DS_V7 = PILOT / "v7_copypaste_dataset"
BANK_DIR = DS_V7 / "mask_bank"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
RUNS_V7 = PILOT / "runs_v7_copypaste"
V7_BEST_PT = PILOT / "M32_V7_copypaste_best_yolo26.pt"
MONTAGE_OUT = PILOT / "v7_copypaste_samples.jpg"
REPORT_V7 = PILOT / "v7_copypaste_report.json"

UNIT_PROBS = [
    ("rider_bike", 0.35),
    ("rider_moto", 0.25),
    ("moto_solo", 0.25),
    ("bike_solo", 0.15),
]


def load_sam_model():
    """Load SAM2.1-base (fallback to sam2_b.pt / mobile_sam.pt if needed)."""
    for ckpt in ("sam2.1_b.pt", "sam2_b.pt", "mobile_sam.pt"):
        try:
            print(f"[SAM] Loading {ckpt}...")
            return SAM(ckpt), ckpt
        except Exception as e:
            print(f"[SAM] Failed {ckpt}: {e}")
    raise RuntimeError("Could not load any SAM checkpoint.")


def read_yolo_labels_px(lbl_path: Path, img_w: int, img_h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        ps = ln.split()
        if len(ps) != 5:
            continue
        cid = int(ps[0])
        xc, yc, bw, bh = map(float, ps[1:5])
        x1 = max(0.0, (xc - bw * 0.5) * img_w)
        y1 = max(0.0, (yc - bh * 0.5) * img_h)
        x2 = min(float(img_w), (xc + bw * 0.5) * img_w)
        y2 = min(float(img_h), (yc + bh * 0.5) * img_h)
        if x2 > x1 and y2 > y1:
            boxes.append((cid, x1, y1, x2, y2))
    return boxes


def group_rare_units(boxes):
    """Group rare boxes into atomic paste units: rider_bike, rider_moto, moto_solo, bike_solo."""
    riders = [i for i, b in enumerate(boxes) if b[0] == 1]
    motos = [i for i, b in enumerate(boxes) if b[0] == 6]
    bikes = [i for i, b in enumerate(boxes) if b[0] == 7]

    used_v = set()
    units = []
    for ri in riders:
        _, rx1, ry1, rx2, ry2 = boxes[ri]
        rw, rh = rx2 - rx1, ry2 - ry1
        ex1, ey1, ex2, ey2 = rx1 - 0.15 * rw, ry1, rx2 + 0.15 * rw, ry2 + 0.35 * rh
        best_v, best_ov = None, 0.0
        for vi in motos + bikes:
            _, vx1, vy1, vx2, vy2 = boxes[vi]
            ix = max(0.0, min(ex2, vx2) - max(ex1, vx1))
            iy = max(0.0, min(ey2, vy2) - max(ey1, vy1))
            inter = ix * iy
            ov = inter / max(1.0, min(rw * rh, (vx2 - vx1) * (vy2 - vy1)))
            if ov > best_ov:
                best_ov, best_v = ov, vi
        if best_v is not None and best_ov >= 0.10:
            used_v.add(best_v)
            vb = boxes[best_v]
            kind = "rider_moto" if vb[0] == 6 else "rider_bike"
            ux1, uy1 = min(rx1, vb[1]), min(ry1, vb[2])
            ux2, uy2 = max(rx2, vb[3]), max(ry2, vb[4])
            if min(ux2 - ux1, uy2 - uy1) >= 30.0:
                units.append({"kind": kind, "members": [boxes[ri], vb], "union": (ux1, uy1, ux2, uy2)})

    for vi in motos:
        if vi not in used_v:
            _, x1, y1, x2, y2 = boxes[vi]
            if min(x2 - x1, y2 - y1) >= 30.0:
                units.append({"kind": "moto_solo", "members": [boxes[vi]], "union": (x1, y1, x2, y2)})

    for vi in bikes:
        if vi not in used_v:
            _, x1, y1, x2, y2 = boxes[vi]
            if min(x2 - x1, y2 - y1) >= 30.0:
                units.append({"kind": "bike_solo", "members": [boxes[vi]], "union": (x1, y1, x2, y2)})

    return units


def build_mask_bank(unique_train_imgs: list[Path]):
    """Extract clean SAM2.1 RGBA cutouts for atomic rare clusters."""
    meta_file = BANK_DIR / "bank_meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if len(meta.get("units", [])) >= 150:
            print(f"[REUSE] Found mask bank with {len(meta['units'])} units at {BANK_DIR}")
            return meta

    if BANK_DIR.exists():
        shutil.rmtree(BANK_DIR)
    BANK_DIR.mkdir(parents=True, exist_ok=True)

    lbl_dir = DS_V5 / "labels" / "train"
    img_candidates = []
    for img_p in unique_train_imgs:
        lp = lbl_dir / f"{img_p.stem}.txt"
        boxes = read_yolo_labels_px(lp, 1280, 720)
        units = group_rare_units(boxes)
        if units:
            img_candidates.append((img_p, units))

    print(f"[PHASE 1] Extracting SAM masks across {len(img_candidates)} rare-class train images...")
    sam, sam_name = load_sam_model()
    saved_units = []
    rejected_fill = 0
    uid = 0

    for img_p, units in img_candidates:
        img_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        ih, iw = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Prompt SAM once per image with all member boxes
        all_prompt_boxes = []
        unit_slices = []
        for u in units:
            s_idx = len(all_prompt_boxes)
            for _, x1, y1, x2, y2 in u["members"]:
                all_prompt_boxes.append([x1, y1, x2, y2])
            unit_slices.append((u, s_idx, len(all_prompt_boxes)))

        res_list = sam.predict(str(img_p), bboxes=all_prompt_boxes, verbose=False)
        if not res_list or res_list[0].masks is None:
            continue
        masks_t = res_list[0].masks.data
        if len(masks_t) != len(all_prompt_boxes):
            continue
        masks_np = masks_t.detach().cpu().numpy()

        for u, s_idx, e_idx in unit_slices:
            ux1, uy1, ux2, uy2 = u["union"]
            cx1 = max(0, int(np.floor(ux1)) - 2)
            cy1 = max(0, int(np.floor(uy1)) - 2)
            cx2 = min(iw, int(np.ceil(ux2)) + 2)
            cy2 = min(ih, int(np.ceil(uy2)) + 2)
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                continue

            # Build union mask clamped strictly within each member box + 2px pad
            union_mask = np.zeros((ih, iw), dtype=np.float32)
            box_area_mask = np.zeros((ih, iw), dtype=bool)
            for offset, (_, bx1, by1, bx2, by2) in enumerate(u["members"]):
                m_raw = (masks_np[s_idx + offset] > 0.5).astype(np.float32)
                if m_raw.shape != (ih, iw):
                    m_raw = cv2.resize(m_raw, (iw, ih), interpolation=cv2.INTER_NEAREST)
                px1 = max(0, int(np.floor(bx1)) - 2)
                py1 = max(0, int(np.floor(by1)) - 2)
                px2 = min(iw, int(np.ceil(bx2)) + 2)
                py2 = min(ih, int(np.ceil(by2)) + 2)
                clamp_m = np.zeros((ih, iw), dtype=bool)
                clamp_m[py1:py2, px1:px2] = True
                union_mask = np.maximum(union_mask, m_raw * clamp_m.astype(np.float32))
                box_area_mask |= clamp_m

            fill_ratio = float(union_mask[box_area_mask].sum() / max(1, int(box_area_mask.sum())))
            if not (0.15 <= fill_ratio <= 0.96):
                rejected_fill += 1
                continue

            crop_bgr = img_bgr[cy1:cy2, cx1:cx2]
            crop_mask = union_mask[cy1:cy2, cx1:cx2]
            fg_vals = gray[cy1:cy2, cx1:cx2][crop_mask > 0.5]
            src_luma = float(np.mean(fg_vals)) if fg_vals.size > 0 else float(np.mean(gray[cy1:cy2, cx1:cx2]))

            # Soft 1.5px Gaussian-feathered alpha without expanding outside mask boundary
            alpha_f = cv2.GaussianBlur(crop_mask, (3, 3), 0.75)
            alpha_u8 = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
            bgra = np.dstack([crop_bgr, alpha_u8])

            fname = f"u_{uid:04d}_{u['kind']}.png"
            cv2.imwrite(str(BANK_DIR / fname), bgra)
            rel_boxes = [
                {
                    "cid": int(cid),
                    "x1": float(bx1 - cx1),
                    "y1": float(by1 - cy1),
                    "x2": float(bx2 - cx1),
                    "y2": float(by2 - cy1),
                }
                for cid, bx1, by1, bx2, by2 in u["members"]
            ]
            saved_units.append(
                {
                    "id": uid,
                    "kind": u["kind"],
                    "png": fname,
                    "w": int(cx2 - cx1),
                    "h": int(cy2 - cy1),
                    "src_luma": round(src_luma, 2),
                    "src_y_bottom_norm": round(float(uy2) / ih, 4),
                    "fill_ratio": round(fill_ratio, 3),
                    "boxes": rel_boxes,
                }
            )
            uid += 1

    del sam
    gc.collect()
    torch.cuda.empty_cache()

    kind_counts = dict(Counter(u["kind"] for u in saved_units))
    meta = {"sam_ckpt": sam_name, "rejected_fill": rejected_fill, "kind_counts": kind_counts, "units": saved_units}
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PHASE 1 DONE] Saved {len(saved_units)} mask units (rejected_fill={rejected_fill}) -> {kind_counts}")
    return meta


def render_montage(sample_records: list[tuple[Path, list[tuple]]], out_path: Path):
    """Render a 2x3 visual QA montage of synthesized Copy-Paste images with drawn boxes."""
    tiles = []
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for img_p, pasted_boxes in sample_records[:6]:
        im = Image.open(img_p).convert("RGB")
        dr = ImageDraw.Draw(im)
        for cid, x1, y1, x2, y2 in pasted_boxes:
            cname = CLASSES[cid]
            clr = COLORS.get(cname, (255, 255, 255))
            dr.rectangle([x1, y1, x2, y2], outline=clr, width=4)
            tag = f"CP:{cname}"
            dr.rectangle([x1, max(0, y1 - 22), x1 + len(tag) * 10 + 6, max(0, y1 - 22) + 22], fill=clr)
            dr.text((x1 + 3, max(0, y1 - 20)), tag, fill=(16, 24, 39), font=font)
        tiles.append(im.resize((640, 360), Image.Resampling.BILINEAR))
    if not tiles:
        return
    canvas = Image.new("RGB", (640 * 3, 360 * 2), (16, 24, 39))
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, 3)
        canvas.paste(t, (c * 640, r * 360))
    canvas.save(out_path, quality=92)
    print(f"[QA MONTAGE] Saved 2x3 visual check -> {out_path}")


def build_v7_dataset(unique_train_imgs: list[Path], bank_meta: dict):
    """Synthesize 600 perspective/lighting-consistent Copy-Paste images and build train_v7.txt."""
    cp_img_dir = DS_V7 / "images" / "train_cp"
    cp_lbl_dir = DS_V7 / "labels" / "train_cp"
    train_txt = DS_V7 / "train_v7.txt"
    yaml_v7 = DS_V7 / "m32_v7_copypaste.yaml"
    syn_meta_p = DS_V7 / "synthesis_meta.json"

    if syn_meta_p.exists() and train_txt.exists() and yaml_v7.exists() and MONTAGE_OUT.exists():
        meta = json.loads(syn_meta_p.read_text(encoding="utf-8"))
        if meta.get("num_synth_imgs", 0) >= 550:
            print(f"[REUSE] Found synthesized V7 dataset ({meta['num_synth_imgs']} cp imgs) at {DS_V7}")
            return yaml_v7, meta

    for d in (cp_img_dir, cp_lbl_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    lbl_dir_v5 = DS_V5 / "labels" / "train"

    # Prioritize destination images with 0 rare classes (rider=1, train=5, motorcycle=6, bicycle=7)
    clean_dst, other_dst = [], []
    for img_p in unique_train_imgs:
        boxes = read_yolo_labels_px(lbl_dir_v5 / f"{img_p.stem}.txt", 1280, 720)
        if any(b[0] in (1, 5, 6, 7) for b in boxes):
            other_dst.append((img_p, boxes))
        else:
            clean_dst.append((img_p, boxes))
    rng.shuffle(clean_dst)
    rng.shuffle(other_dst)
    dst_pool = (clean_dst + other_dst)[:600]

    # Preload unit crops into RAM & apply strict quality + perimeter boxiness filters
    unit_crops = {}
    units_by_kind = {k: [] for k, _ in UNIT_PROBS}
    rejected_quality = Counter()
    for u in bank_meta["units"]:
        kind = u["kind"]
        if kind not in units_by_kind:
            continue
        if not (0.22 <= u["fill_ratio"] <= 0.75) or min(u["w"], u["h"]) < 36 or u["src_y_bottom_norm"] < 0.55:
            rejected_quality["meta_filter"] += 1
            continue
        crop = cv2.imread(str(BANK_DIR / u["png"]), cv2.IMREAD_UNCHANGED)
        if crop is None or crop.shape[2] < 4:
            rejected_quality["missing"] += 1
            continue
        uh, uw = crop.shape[:2]
        alpha_ch = crop[:, :, 3]
        border_mask = np.zeros((uh, uw), dtype=bool)
        border_mask[:2, :] = True
        border_mask[-2:, :] = True
        border_mask[:, :2] = True
        border_mask[:, -2:] = True
        border_fill = float(np.mean(alpha_ch[border_mask] > 128))
        if border_fill > 0.65:
            rejected_quality["boxy_border"] += 1
            continue
        unit_crops[u["png"]] = crop
        units_by_kind[kind].append(u)

    filtered_counts = {k: len(v) for k, v in units_by_kind.items()}
    print(f"[PHASE 2 FILTER] Kept units={filtered_counts} | rejected={dict(rejected_quality)}")
    for k, cnt in filtered_counts.items():
        assert cnt >= 15, f"Filtered units too low for {k}: {cnt} < 15"

    kinds = [k for k, _ in UNIT_PROBS]
    weights = [w for _, w in UNIT_PROBS]

    added_counts = Counter()
    synth_paths = []
    montage_samples = []

    print(f"[PHASE 2] Synthesizing Copy-Paste onto {len(dst_pool)} destination train images...")
    for idx, (dst_img_p, existing_boxes) in enumerate(dst_pool):
        img = cv2.imread(str(dst_img_p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        dst_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dst_luma = float(np.mean(dst_gray))

        road_y2s = [b[4] for b in existing_boxes if b[0] in (0, 2, 3, 4) and b[4] >= 0.56 * ih]
        if len(road_y2s) >= 2:
            road_ymin = max(0.60 * ih, float(np.percentile(road_y2s, 25)))
            road_ymax = min(0.90 * ih, float(np.percentile(road_y2s, 95)) + 0.03 * ih)
            if road_ymax <= road_ymin + 20.0:
                road_ymin = max(0.60 * ih, road_ymin - 15.0)
                road_ymax = min(0.90 * ih, road_ymin + 45.0)
        else:
            road_ymin, road_ymax = 0.62 * ih, 0.88 * ih

        occupied = [(b[1], b[2], b[3], b[4]) for b in existing_boxes]
        all_labels = list(existing_boxes)
        pasted_here = []

        n_to_paste = 1 if rng.random() < 0.5 else 2
        for _ in range(n_to_paste):
            placed = False
            # Try up to 4 candidate unit draws if collision occurs
            for _try_u in range(4):
                kind = rng.choices(kinds, weights=weights, k=1)[0]
                cands = units_by_kind.get(kind, [])
                if not cands:
                    continue
                luma_ok = [u for u in cands if abs(u["src_luma"] - dst_luma) <= 45.0]
                pool = luma_ok if luma_ok else sorted(cands, key=lambda u: abs(u["src_luma"] - dst_luma))[: max(5, len(cands) // 3)]
                u = rng.choice(pool)
                crop = unit_crops[u["png"]]
                if crop is None:
                    continue

                do_flip = rng.random() < 0.5
                uh, uw = crop.shape[:2]
                src_yb = max(1.0, u["src_y_bottom_norm"] * ih)
                if (road_ymin - 35.0) <= src_yb <= (road_ymax + 35.0):
                    dst_yb = float(np.clip(src_yb + rng.uniform(-25.0, 25.0), road_ymin, road_ymax))
                else:
                    dst_yb = float(rng.uniform(road_ymin, road_ymax))
                scale = float(np.clip(rng.uniform(0.85, 1.15), 0.85, 1.15))

                nw = max(16, int(round(uw * scale)))
                nh = max(16, int(round(uh * scale)))
                if nw >= iw - 10 or nh >= ih - 10:
                    continue
                y1 = int(round(dst_yb - nh))
                y2 = y1 + nh
                if y1 < 0 or y2 > ih:
                    continue

                # Check scaled member boxes stay >= 20px min side
                scaled_boxes = []
                valid_size = True
                for b in u["boxes"]:
                    bx1 = (uw - b["x2"]) if do_flip else b["x1"]
                    bx2 = (uw - b["x1"]) if do_flip else b["x2"]
                    sx1, sy1 = bx1 * (nw / uw), b["y1"] * (nh / uh)
                    sx2, sy2 = bx2 * (nw / uw), b["y2"] * (nh / uh)
                    if min(sx2 - sx1, sy2 - sy1) < 20.0:
                        valid_size = False
                        break
                    scaled_boxes.append((b["cid"], sx1, sy1, sx2, sy2))
                if not valid_size:
                    continue

                # Collision search across 25 random x positions
                for _x_try in range(25):
                    x1 = rng.randint(4, max(4, iw - nw - 4))
                    x2 = x1 + nw
                    conflict = False
                    u_area = float(nw * nh)
                    for ox1, oy1, ox2, oy2 in occupied:
                        ix = max(0.0, min(x2, ox2) - max(x1, ox1))
                        iy = max(0.0, min(y2, oy2) - max(y1, oy1))
                        inter = ix * iy
                        if inter <= 0.0:
                            continue
                        o_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                        iou = inter / max(1.0, u_area + o_area - inter)
                        ios = inter / min(u_area, o_area)
                        if iou > 0.05 or ios > 0.15:
                            conflict = True
                            break
                    if not conflict:
                        # Resize + flip + adapt illumination + alpha blend
                        c_rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
                        if do_flip:
                            c_rs = cv2.flip(c_rs, 1)
                        fg_bgr = c_rs[:, :, :3].astype(np.float32)
                        alpha = (c_rs[:, :, 3:4].astype(np.float32)) / 255.0
                        patch_luma = float(np.mean(dst_gray[y1:y2, x1:x2]))
                        gain = float(np.clip(0.7 + 0.3 * (patch_luma / max(10.0, u["src_luma"])), 0.78, 1.22))
                        fg_bgr = np.clip(fg_bgr * gain, 0.0, 255.0)
                        roi = img[y1:y2, x1:x2].astype(np.float32)
                        img[y1:y2, x1:x2] = np.clip(fg_bgr * alpha + roi * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)

                        occupied.append((float(x1), float(y1), float(x2), float(y2)))
                        for cid, sx1, sy1, sx2, sy2 in scaled_boxes:
                            nb = (cid, x1 + sx1, y1 + sy1, x1 + sx2, y1 + sy2)
                            all_labels.append(nb)
                            pasted_here.append(nb)
                            added_counts[CLASSES[cid]] += 1
                        placed = True
                        break
                if placed:
                    break

        if not pasted_here:
            continue

        out_name = f"cp_{idx:04d}_{dst_img_p.stem}"
        out_img_p = cp_img_dir / f"{out_name}.jpg"
        out_lbl_p = cp_lbl_dir / f"{out_name}.txt"
        cv2.imwrite(str(out_img_p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        lbl_lines = []
        for cid, bx1, by1, bx2, by2 in all_labels:
            xc = np.clip(((bx1 + bx2) * 0.5) / iw, 0.0, 1.0)
            yc = np.clip(((by1 + by2) * 0.5) / ih, 0.0, 1.0)
            bw = np.clip((bx2 - bx1) / iw, 1e-4, 1.0)
            bh = np.clip((by2 - by1) / ih, 1e-4, 1.0)
            lbl_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        out_lbl_p.write_text("\n".join(lbl_lines), encoding="utf-8")
        synth_paths.append(out_img_p.as_posix())
        if len(montage_samples) < 6 and len(pasted_here) >= 2:
            montage_samples.append((out_img_p, pasted_here))

    # Assertions on synthesized dataset
    assert len(synth_paths) >= 550, f"Too few synthesized images: {len(synth_paths)}"
    assert added_counts["rider"] >= 350, f"Too few rider added: {added_counts['rider']}"
    assert added_counts["motorcycle"] >= 300, f"Too few motorcycle added: {added_counts['motorcycle']}"
    assert added_counts["bicycle"] >= 300, f"Too few bicycle added: {added_counts['bicycle']}"
    for lp in cp_lbl_dir.glob("*.txt"):
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.split()
            assert len(ps) == 5, f"Invalid label format in {lp}: {ln}"
            cid = int(ps[0])
            vals = list(map(float, ps[1:5]))
            assert 0 <= cid < len(CLASSES), f"Invalid cid in {lp}: {cid}"
            assert all(0.0 <= v <= 1.0 for v in vals) and vals[2] > 0 and vals[3] > 0, f"Bad coords in {lp}: {ln}"

    render_montage(montage_samples, MONTAGE_OUT)

    # Combine V5 pure GT list + synthesized images
    base_entries = [l.strip() for l in (DS_V5 / "train_s2_gt.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    combined_entries = base_entries + synth_paths
    train_txt.write_text("\n".join(combined_entries) + "\n", encoding="utf-8")

    yaml_text = (
        f"path: {DS_V7.as_posix()}\n"
        f"train: {train_txt.as_posix()}\n"
        f"val: {(DS_V5 / 'images' / 'val').as_posix()}\n"
        f"test: {(DS_V5 / 'images' / 'test').as_posix()}\n"
        "names:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        + "\n"
    )
    yaml_v7.write_text(yaml_text, encoding="utf-8")

    meta = {
        "num_synth_imgs": len(synth_paths),
        "base_entries": len(base_entries),
        "total_v7_entries": len(combined_entries),
        "added_boxes": dict(added_counts),
    }
    syn_meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PHASE 2 PASS] Synthesized {len(synth_paths)} imgs -> added={dict(added_counts)} | total={len(combined_entries)}")
    return yaml_v7, meta


def freeze_backbone_11_bn(trainer):
    """Keep frozen backbone layers 0..10 BatchNorm in eval() mode (supports DistillationModel wrapper)."""
    base = getattr(trainer.model, "student_model", trainer.model)
    for mod in base.model[:11].modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    lines = [l.strip() for l in (DS_V5 / "train_s2_gt.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    unique_train_imgs = [Path(p) for p in dict.fromkeys(lines)]
    print(f"[TRAIN GT] {len(unique_train_imgs)} unique pure GT images")

    bank_meta = build_mask_bank(unique_train_imgs)
    yaml_v7, syn_meta = build_v7_dataset(unique_train_imgs, bank_meta)
    if args.build_only:
        print("[BUILD-ONLY] Stopping after dataset synthesis and visual QA montage.")
        return

    # Phase 3: Neck + Head Fine-Tuning (freeze=11 + Feature KD dis=2.0)
    RUNS_V7.mkdir(parents=True, exist_ok=True)
    run_name = "V7_y26l_960_cp_neck"
    v7_raw_pt = RUNS_V7 / run_name / "weights" / "best.pt"
    v7_last_pt = RUNS_V7 / run_name / "weights" / "last.pt"
    resume_epoch = -1
    if v7_last_pt.exists():
        resume_epoch = int(torch.load(v7_last_pt, map_location="cpu", weights_only=False).get("epoch", -1))

    if v7_raw_pt.exists() and resume_epoch < 0:
        print(f"[REUSE] Found completed V7 checkpoint: {v7_raw_pt}")
    elif v7_last_pt.exists() and resume_epoch >= 0:
        print(f"\n=== PHASE 3 (RESUME from epoch {resume_epoch + 1}/10): {v7_last_pt} ===")
        model = YOLO(str(v7_last_pt))
        model.add_callback("on_train_epoch_start", freeze_backbone_11_bn)
        model.add_callback("on_train_batch_start", freeze_backbone_11_bn)
        model.train(resume=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("\n=== PHASE 3: TRAINING V7 (freeze=11 + Feature KD dis=2.0 + Copy-Paste) ===")
        for batch_sz, wrk in [(6, 2), (4, 2), (4, 0)]:
            try:
                model = YOLO(str(V5_BEST_PT))
                model.add_callback("on_train_epoch_start", freeze_backbone_11_bn)
                model.add_callback("on_train_batch_start", freeze_backbone_11_bn)
                model.train(
                    data=str(yaml_v7),
                    imgsz=960,
                    epochs=10,
                    patience=5,
                    batch=batch_sz,
                    nbs=64,
                    device=0,
                    workers=wrk,
                    cache=False,
                    seed=42,
                    freeze=11,
                    distill_model=str(V5_BEST_PT),
                    dis=2.0,
                    optimizer="AdamW",
                    lr0=0.00015,
                    lrf=0.05,
                    cos_lr=True,
                    warmup_epochs=0.0,
                    warmup_bias_lr=0.00015,
                    mosaic=0.0,
                    mixup=0.0,
                    erasing=0.10,
                    scale=0.3,
                    fliplr=0.5,
                    project=str(RUNS_V7),
                    name=run_name,
                    exist_ok=True,
                    plots=True,
                    verbose=False,
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()
                break
            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" in msg or "multiprocessing" in msg or "spawn" in msg:
                    print(f"[WARN] Retrying without batch={batch_sz}, workers={wrk} due to: {e}")
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                raise

    # Phase 4: WiSE-FT Soup Selection on Val_300
    v7_raw_m32 = RUNS_V7 / "V7_raw_m32.pt"
    rename_ckpt_to_m32(v7_raw_pt, v7_raw_m32)
    cands = [("V7_raw", 1.0, v7_raw_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp = RUNS_V7 / f"V7_soup{int(alpha * 100)}.pt"
        make_soup(V5_BEST_PT, v7_raw_m32, alpha, sp)
        cands.append((f"V7_soup{int(alpha * 100)}", alpha, sp))

    soup_scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    print("\n=== PHASE 4: WiSE-FT SOUP SELECTION ON Val_300 ===")
    for cname, alpha, cpt in cands:
        m = YOLO(str(cpt))
        res = m.val(data=str(yaml_v7), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        soup_scores[cname] = {
            "alpha": alpha,
            "mAP50_95": met["mAP50_95"],
            "mAP50": met["mAP50"],
            "f1": met["f1"],
            "weak_per_class": {c: met["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in WEAK_CLASSES},
        }
        wk = soup_scores[cname]["weak_per_class"]
        print(
            f"  {cname:<12} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | "
            f"rid={wk['rider']:.4f} trn={wk['train']:.4f} mot={wk['motorcycle']:.4f} bic={wk['bicycle']:.4f}"
        )
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt

    shutil.copy2(best_pt, V7_BEST_PT)
    rename_ckpt_to_m32(V7_BEST_PT, V7_BEST_PT)
    print(f"\n>>> V7 WINNER: {best_name} (Val_300={best_map:.4f}) -> {V7_BEST_PT.name}")

    # Locked Final Evaluation across Val_300, Test_300, ext1000 + Confusion Matrix Delta
    ext_dir = None
    try:
        y_ext10, ext_dir = build_ext1000_tmp()
        splits = [
            ("val_300", yaml_v7, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
            ("test_300", yaml_v7, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
            ("ext1000", y_ext10, "val", ext_dir / "images", ext_dir / "labels"),
        ]
        stems_by_split, gts_by_split = {}, {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_split[sp_key] = stems
            gts_by_split[sp_key] = load_gt_labels(lbl_dir, stems)

        eval_out = {}
        val_preds_cm = {}
        v7_best_preds, v7_best_speed = {}, {}

        eval_models = [("V5_best", V5_BEST_PT), ("V7_raw", v7_raw_m32)]
        if best_name != "V7_raw":
            eval_models.append(("V7_best", V7_BEST_PT))

        print("\n=== LOCKED FINAL EVALUATION (Val_300 / Test_300 / ext1000) ===")
        for mname, wpt in eval_models:
            m = YOLO(str(wpt))
            eval_out[mname] = {}
            collect_all = (mname == "V7_best") or (mname == "V7_raw" and best_name == "V7_raw")
            for sp_key, y_path, sp_arg, _, _ in splits:
                if sp_key == "val_300" or collect_all:
                    preds_sp, met = val_and_collect_predictions(m, y_path, sp_arg, 960, stems_by_split[sp_key], is_rtdetr=False)
                    if sp_key == "val_300":
                        val_preds_cm[mname] = preds_sp
                    if collect_all:
                        v7_best_preds[sp_key] = preds_sp
                        v7_best_speed[sp_key] = met["speed_ms"]
                else:
                    res = m.val(data=str(y_path), split=sp_arg, imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
                    met = extract_metrics(res)
                eval_out[mname][sp_key] = met
                print(f"  {mname:<10} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
            del m
            gc.collect()
            torch.cuda.empty_cache()

        if best_name == "V7_raw":
            eval_out["V7_best"] = eval_out["V7_raw"]
            val_preds_cm["V7_best"] = val_preds_cm["V7_raw"]

        # Bonus WBF (V7_best + RT-DETR-L)
        print("\n=== WBF ENSEMBLE (V7_best + RT-DETR-L @ 0.8/0.2, iou=0.65) ===")
        rep_b = json.loads((PILOT / "plan_b_rtdetr_wbf_report.json").read_text(encoding="utf-8"))
        rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))
        m_r = RTDETR(str(RTDETR_PT))
        wbf_out = {}
        for sp_key, y_path, sp_arg, _, _ in splits:
            stems = stems_by_split[sp_key]
            rp, rm = val_and_collect_predictions(m_r, y_path, sp_arg, rt_imgsz, stems, is_rtdetr=True)
            yp = v7_best_preds[sp_key]
            fused = {}
            tw0 = time.time()
            for st in stems:
                fused[st] = wbf_per_image([yp[st][0], rp[st][0]], [yp[st][1], rp[st][1]], [yp[st][2], rp[st][2]], [0.8, 0.2], iou_thr=0.65)
            wbf_ms = (time.time() - tw0) * 1000.0 / len(stems)
            met = evaluate_predictions_dict(fused, gts_by_split[sp_key], v7_best_speed[sp_key] + rm["speed_ms"] + wbf_ms)
            wbf_out[sp_key] = met
            print(f"  WBF_V7_RT  | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        del m_r
        gc.collect()
        torch.cuda.empty_cache()
        eval_out["WBF_V7_RTDETR"] = wbf_out

        # Val_300 Confusion Matrix Delta
        cm_v5, anat_v5 = compute_confusion_matrix(val_preds_cm["V5_best"], gts_by_split["val_300"], conf_thr=0.25, iou_thr=0.50)
        cm_v7, anat_v7 = compute_confusion_matrix(val_preds_cm["V7_best"], gts_by_split["val_300"], conf_thr=0.25, iou_thr=0.50)
        print("\n=== VAL_300 WEAK-CLASS CONFUSION MATRIX DELTA (V5_best -> V7_best) ===")
        for cname in WEAK_CLASSES:
            a5, a7 = anat_v5[cname], anat_v7[cname]
            print(
                f"  {cname:<10} (GT={a5['gt_count']}): TP {a5['tp']}->{a7['tp']} | "
                f"FN {a5['fn_total']}->{a7['fn_total']} (miscls {a5['misclassified_as']}->{a7['misclassified_as']}) | "
                f"FP {a5['fp_total']}->{a7['fp_total']}"
            )

        for sp_key in ("val_300", "test_300", "ext1000"):
            print(f"\n--- SUMMARY [{sp_key}] ---")
            print(f"{'Model':<15} | {'mAP50-95':>8} | {'mAP50':>7} | {'rider':>6} | {'train':>6} | {'moto':>6} | {'bicyc':>6} | {'F1':>6}")
            print("-" * 81)
            for mname in ("V5_best", "V7_raw", "V7_best", "WBF_V7_RTDETR"):
                m = eval_out[mname][sp_key]
                pc = m["per_class"]
                print(
                    f"{mname:<15} | {m['mAP50_95']:>8.4f} | {m['mAP50']:>7.4f} | "
                    f"{pc.get('rider', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('train', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('motorcycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('bicycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{m['f1']:>6.4f}"
                )

        report = {
            "total_elapsed_sec": round(time.time() - t0, 1),
            "mask_bank": {k: v for k, v in bank_meta.items() if k != "units"},
            "synthesis": syn_meta,
            "wise_ft_val300": {"winner": best_name, "candidates": soup_scores},
            "val300_confusion_matrix_delta": {
                "labels": CLASSES + ["BG"],
                "V5_best_cm": cm_v5.tolist(),
                "V7_best_cm": cm_v7.tolist(),
                "V5_best_weak": anat_v5,
                "V7_best_weak": anat_v7,
            },
            "evaluation": eval_out,
            "weights": {"v7_raw": str(v7_raw_pt), "v7_best": str(V7_BEST_PT)},
        }
        REPORT_V7.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== V7 COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_V7} ===")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)
            print(f"[CLEANUP] Removed {ext_dir}")


if __name__ == "__main__":
    main()
