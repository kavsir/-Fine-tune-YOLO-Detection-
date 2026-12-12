"""M32 Zero-Retrain Diagnostic & Calibration: Confusion Matrix + NorCal + Per-Class WBF + Per-Class Thresholds."""
import gc
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from ultralytics import RTDETR, YOLO
from ultralytics.utils.metrics import box_iou

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))
from run_plan_b_rtdetr_wbf import (
    CLASSES,
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
    wbf_per_image,
)

DS_V5 = PILOT / "v5_dataset"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
YAML_M32 = DS_V5 / "m32_v5.yaml"
TRAIN_GT_TXT = DS_V5 / "train_s2_gt.txt"
REPORT_OUT = PILOT / "norcal_wbf_report.json"

WEAK_CLASSES = ["rider", "train", "motorcycle", "bicycle"]
WEAK_CIDS = [CLASSES.index(c) for c in WEAK_CLASSES]


def build_ext1000_tmp():
    ext_dir = DS_V5 / "ext1000_tmp"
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
    y10.write_text(
        f"path: {ext_dir.as_posix()}\ntrain: images\nval: images\nnames:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        + "\n",
        encoding="utf-8",
    )
    return y10, ext_dir


def compute_train_class_counts():
    """Count exact GT boxes per class across unique images listed in train_s2_gt.txt."""
    lines = [l.strip() for l in TRAIN_GT_TXT.read_text(encoding="utf-8").splitlines() if l.strip()]
    unique_imgs = list(dict.fromkeys(lines))
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    lbl_dir = DS_V5 / "labels" / "train"
    for img_p in unique_imgs:
        stem = Path(img_p).stem
        lp = lbl_dir / f"{stem}.txt"
        if not lp.exists():
            continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.split()
            if len(ps) == 5:
                cid = int(ps[0])
                if 0 <= cid < len(CLASSES):
                    counts[cid] += 1
    return len(unique_imgs), {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}, counts


def wbf_per_image_per_class(boxes_list, scores_list, labels_list, class_weights, class_iou_thrs, max_det=300):
    """Pure-NumPy WBF allowing per-class model weights and per-class clustering IoU threshold."""
    by_cls = {}
    for m_idx, (b_arr, s_arr, l_arr) in enumerate(zip(boxes_list, scores_list, labels_list)):
        for b, s, l in zip(b_arr, s_arr, l_arr):
            cid = int(l)
            mw = float(class_weights[cid][m_idx])
            if mw <= 0.0:
                continue
            if float(b[2]) <= float(b[0]) or float(b[3]) <= float(b[1]):
                continue
            by_cls.setdefault(cid, []).append((float(s) * mw, float(s), mw, b))

    out_boxes, out_scores, out_labels = [], [], []
    for cls_id, items in by_cls.items():
        w_sum = float(sum(class_weights[cls_id]))
        iou_thr = float(class_iou_thrs[cls_id])
        items.sort(key=lambda x: -x[0])
        clusters = []
        for wconf, raw_s, mw, b in items:
            if not clusters:
                clusters.append({"sum_wb": b * wconf, "sum_w": wconf, "scores": [wconf], "box": b.copy()})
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
                cl["box"] = cl["sum_wb"] / max(1e-9, cl["sum_w"])
            else:
                clusters.append({"sum_wb": b * wconf, "sum_w": wconf, "scores": [wconf], "box": b.copy()})
        for cl in clusters:
            out_boxes.append(cl["box"])
            out_scores.append(sum(cl["scores"]) / max(1e-9, w_sum))
            out_labels.append(cls_id)

    if not out_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    ob = np.stack(out_boxes, axis=0).astype(np.float32)
    os_ = np.array(out_scores, dtype=np.float32)
    ol = np.array(out_labels, dtype=np.int64)
    order = np.argsort(-os_)[:max_det]
    return ob[order], os_[order], ol[order]


def fuse_dataset(yp, rp, stems, class_weights, class_iou_thrs, max_det=300):
    fused = {}
    for st in stems:
        yb, ys, yl = yp[st]
        rb, rs, rl = rp[st]
        fused[st] = wbf_per_image_per_class([yb, rb], [ys, rs], [yl, rl], class_weights, class_iou_thrs, max_det=max_det)
    return fused


def compute_confusion_matrix(preds_dict, gts, conf_thr=0.25, iou_thr=0.50):
    """Class-agnostic greedy 1-to-1 IoU matching confusion matrix (11x11: rows=true 0..9 + BG, cols=pred 0..9 + BG)."""
    nc = len(CLASSES)
    cm = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    fp_details = {c: [] for c in CLASSES}
    fn_rescue = {c: {"total_fn": 0, "misclassified_as": {}, "missed_bg": 0, "rescued_below_thr": 0, "rescue_scores": []} for c in CLASSES}

    for st, (gt_b, gt_c) in gts.items():
        pb_all, ps_all, pc_all = preds_dict.get(
            st, (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
        )
        keep = ps_all >= conf_thr
        pb = torch.from_numpy(pb_all[keep])
        ps = ps_all[keep]
        pc = pc_all[keep]

        n_gt = len(gt_c)
        n_pr = len(pc)
        matched_gt = set()
        matched_pr = set()

        if n_gt > 0 and n_pr > 0:
            iou_m = box_iou(gt_b, pb).numpy()
            pairs = []
            gi_idx, pi_idx = np.where(iou_m >= iou_thr)
            for gi, pi in zip(gi_idx.tolist(), pi_idx.tolist()):
                pairs.append((float(iou_m[gi, pi]), int(gi), int(pi)))
            pairs.sort(key=lambda x: -x[0])
            for val, gi, pi in pairs:
                if gi not in matched_gt and pi not in matched_pr:
                    matched_gt.add(gi)
                    matched_pr.add(pi)
                    tc = int(gt_c[gi])
                    prc = int(pc[pi])
                    cm[tc, prc] += 1
                    if tc != prc:
                        cname = CLASSES[tc]
                        pname = CLASSES[prc]
                        fn_rescue[cname]["total_fn"] += 1
                        fn_rescue[cname]["misclassified_as"][pname] = fn_rescue[cname]["misclassified_as"].get(pname, 0) + 1
                        fp_details[pname].append({"img": st, "score": round(float(ps[pi]), 4), "source": f"gt:{cname}", "iou": round(val, 4)})

        # Unmatched GTs -> FN (col 10)
        for gi in range(n_gt):
            if gi not in matched_gt:
                tc = int(gt_c[gi])
                cm[tc, nc] += 1
                cname = CLASSES[tc]
                fn_rescue[cname]["total_fn"] += 1
                fn_rescue[cname]["missed_bg"] += 1
                # Low-confidence rescue check: same-class box with IoU >= 0.50 at 0.001 <= conf < conf_thr
                low_mask = (pc_all == tc) & (ps_all < conf_thr) & (ps_all >= 0.001)
                if np.any(low_mask):
                    low_b = torch.from_numpy(pb_all[low_mask])
                    low_s = ps_all[low_mask]
                    ious_low = box_iou(gt_b[gi : gi + 1], low_b).numpy()[0]
                    hit = ious_low >= iou_thr
                    if np.any(hit):
                        best_s = float(np.max(low_s[hit]))
                        fn_rescue[cname]["rescued_below_thr"] += 1
                        fn_rescue[cname]["rescue_scores"].append(round(best_s, 4))

        # Unmatched Preds -> BG FP (row 10)
        for pi in range(n_pr):
            if pi not in matched_pr:
                prc = int(pc[pi])
                cm[nc, prc] += 1
                pname = CLASSES[prc]
                # Find max IoU with any GT for diagnostic clarity
                max_iou, nearest_gt = 0.0, "background"
                if n_gt > 0:
                    ious_p = box_iou(gt_b, pb[pi : pi + 1]).numpy()[:, 0]
                    bi = int(np.argmax(ious_p))
                    max_iou = float(ious_p[bi])
                    if max_iou > 0.05:
                        nearest_gt = f"gt:{CLASSES[int(gt_c[bi])]}"
                fp_details[pname].append({"img": st, "score": round(float(ps[pi]), 4), "source": nearest_gt, "iou": round(max_iou, 4)})

    weak_anatomy = {}
    for cname in WEAK_CLASSES:
        cid = CLASSES.index(cname)
        gt_total = int(cm[cid, :].sum())
        tp = int(cm[cid, cid])
        fp_from_gt = {CLASSES[r]: int(cm[r, cid]) for r in range(nc) if r != cid and cm[r, cid] > 0}
        fp_bg = int(cm[nc, cid])
        top_fps = sorted(fp_details[cname], key=lambda x: -x["score"])[:5]
        weak_anatomy[cname] = {
            "gt_count": gt_total,
            "tp": tp,
            "fn_total": fn_rescue[cname]["total_fn"],
            "misclassified_as": fn_rescue[cname]["misclassified_as"],
            "missed_bg": fn_rescue[cname]["missed_bg"],
            "rescued_below_025": fn_rescue[cname]["rescued_below_thr"],
            "rescue_max_scores": sorted(fn_rescue[cname]["rescue_scores"], reverse=True),
            "fp_total": int(cm[:, cid].sum()) - tp,
            "fp_from_other_gt": fp_from_gt,
            "fp_from_bg": fp_bg,
            "top5_fps": top_fps,
        }
    return cm, weak_anatomy


def apply_norcal(preds_dict, train_counts: np.ndarray, gamma: float):
    """Logit-space NorCal: s'_c = sigmoid(logit(s_c) + gamma * log(N_max / N_c))."""
    if gamma == 0.0:
        return preds_dict
    n_max = float(np.max(train_counts))
    shifts = gamma * np.log(n_max / np.maximum(1.0, train_counts.astype(np.float64)))
    out = {}
    for st, (pb, ps, pc) in preds_dict.items():
        if len(ps) == 0:
            out[st] = (pb, ps, pc)
            continue
        s_clip = np.clip(ps.astype(np.float64), 1e-6, 1.0 - 1e-6)
        logits = np.log(s_clip / (1.0 - s_clip))
        new_logits = logits + shifts[pc]
        new_s = (1.0 / (1.0 + np.exp(-np.clip(new_logits, -30.0, 30.0)))).astype(np.float32)
        od = np.argsort(-new_s)
        out[st] = (pb[od], new_s[od], pc[od])
    return out


def apply_rider_context_boost(preds_dict, boost: float = 1.0, vehicle_thr: float = 0.20, min_iou: float = 0.05):
    """Boost rider scores when overlapping or sitting directly above a predicted bicycle/motorcycle."""
    if boost == 1.0:
        return preds_dict
    bike_cid = CLASSES.index("bicycle")
    moto_cid = CLASSES.index("motorcycle")
    rider_cid = CLASSES.index("rider")
    out = {}
    for st, (pb, ps, pc) in preds_dict.items():
        if len(ps) == 0:
            out[st] = (pb, ps, pc)
            continue
        veh_mask = ((pc == bike_cid) | (pc == moto_cid)) & (ps >= vehicle_thr)
        rid_mask = pc == rider_cid
        if not np.any(veh_mask) or not np.any(rid_mask):
            out[st] = (pb, ps, pc)
            continue
        new_s = ps.copy()
        veh_boxes = pb[veh_mask]
        # Expand rider box downward by 25% of its height to catch rider sitting atop a bike/moto
        for idx in np.flatnonzero(rid_mask):
            rb = pb[idx].copy()
            rh = rb[3] - rb[1]
            rb_exp = np.array([rb[0], rb[1], rb[2], min(1.0, rb[3] + 0.25 * rh)], dtype=np.float32)
            ix1 = np.maximum(veh_boxes[:, 0], rb_exp[0])
            iy1 = np.maximum(veh_boxes[:, 1], rb_exp[1])
            ix2 = np.minimum(veh_boxes[:, 2], rb_exp[2])
            iy2 = np.minimum(veh_boxes[:, 3], rb_exp[3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_v = (veh_boxes[:, 2] - veh_boxes[:, 0]) * (veh_boxes[:, 3] - veh_boxes[:, 1])
            area_r = (rb_exp[2] - rb_exp[0]) * (rb_exp[3] - rb_exp[1])
            ious = inter / np.maximum(1e-9, area_v + area_r - inter)
            if float(np.max(ious)) >= min_iou:
                new_s[idx] = min(0.9999, float(new_s[idx]) * boost)
        od = np.argsort(-new_s)
        out[st] = (pb[od], new_s[od], pc[od])
    return out


def evaluate_operating_point(preds_dict, gts, class_thrs=0.25, iou_thr=0.50):
    """Compute exact per-class and macro P/R/F1 at specified operating confidence thresholds."""
    nc = len(CLASSES)
    if isinstance(class_thrs, (int, float)):
        thr_arr = np.full(nc, float(class_thrs), dtype=np.float32)
    else:
        thr_arr = np.array([float(class_thrs[c]) for c in CLASSES], dtype=np.float32)

    tp_c = np.zeros(nc, dtype=np.int64)
    fp_c = np.zeros(nc, dtype=np.int64)
    gt_c_cnt = np.zeros(nc, dtype=np.int64)

    for st, (gt_b, gt_c) in gts.items():
        for cid in gt_c.tolist():
            gt_c_cnt[cid] += 1
        pb_all, ps_all, pc_all = preds_dict.get(
            st, (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
        )
        if len(pc_all) == 0:
            continue
        keep = ps_all >= thr_arr[pc_all]
        pb_f = pb_all[keep]
        ps_f = ps_all[keep]
        pc_f = pc_all[keep]
        for cid in range(nc):
            pm = pc_f == cid
            gm = gt_c == cid
            if not np.any(pm):
                continue
            if not torch.any(gm):
                fp_c[cid] += int(np.sum(pm))
                continue
            p_boxes = torch.from_numpy(pb_f[pm])
            p_scores = ps_f[pm]
            od = np.argsort(-p_scores)
            p_boxes = p_boxes[od]
            g_boxes = gt_b[gm]
            ious = box_iou(g_boxes, p_boxes).numpy()
            used_gt = set()
            for j in range(len(p_boxes)):
                col = ious[:, j]
                best_g = -1
                best_v = iou_thr
                for g_idx in range(len(g_boxes)):
                    if g_idx not in used_gt and col[g_idx] >= best_v:
                        best_v = float(col[g_idx])
                        best_g = g_idx
                if best_g >= 0:
                    used_gt.add(best_g)
                    tp_c[cid] += 1
                else:
                    fp_c[cid] += 1

    per_cls = {}
    p_list, r_list, f1_list = [], [], []
    for cid, cname in enumerate(CLASSES):
        tp, fp, gt_n = int(tp_c[cid]), int(fp_c[cid]), int(gt_c_cnt[cid])
        fn = gt_n - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / gt_n if gt_n > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_cls[cname] = {"gt": gt_n, "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
        if gt_n > 0:
            p_list.append(p)
            r_list.append(r)
            f1_list.append(f1)

    return {
        "macro_precision": round(float(np.mean(p_list)), 4),
        "macro_recall": round(float(np.mean(r_list)), 4),
        "macro_f1": round(float(np.mean(f1_list)), 4),
        "weak_mean_f1": round(float(np.mean([per_cls[c]["f1"] for c in WEAK_CLASSES if per_cls[c]["gt"] > 0])), 4),
        "per_class": per_cls,
    }


def filter_preds_single_class(preds_dict, cid):
    out = {}
    for st, (pb, ps, pc) in preds_dict.items():
        m = pc == cid
        out[st] = (pb[m], ps[m], pc[m])
    return out


def filter_gts_single_class(gts, cid):
    out = {}
    for st, (gb, gc_t) in gts.items():
        m = gc_t == cid
        out[st] = (gb[m], gc_t[m])
    return out


def print_cm_table(cm, title):
    print(f"\n--- {title} (rows=True 0..9 + BG, cols=Pred 0..9 + BG) ---")
    short = ["ped", "rid", "car", "trk", "bus", "trn", "mot", "bic", "tlg", "tsg", "BG"]
    header = "TRUE\\PRED | " + " ".join(f"{s:>5}" for s in short)
    print(header)
    print("-" * len(header))
    for r, rname in enumerate(short):
        vals = " ".join(f"{int(cm[r, c]):>5}" for c in range(len(short)))
        print(f"{rname:<9} | {vals}")


def main():
    t0 = time.time()
    n_train_imgs, train_counts_dict, train_counts_arr = compute_train_class_counts()
    print(f"[TRAIN GT] {n_train_imgs} unique GT imgs -> counts: {train_counts_dict}")

    rep_b = json.loads((PILOT / "plan_b_rtdetr_wbf_report.json").read_text(encoding="utf-8"))
    rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))

    splits = [
        ("val_300", YAML_M32, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
        ("test_300", YAML_M32, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
    ]

    ext_dir = None
    try:
        y_ext10, ext_dir = build_ext1000_tmp()
        splits.append(("ext1000", y_ext10, "val", ext_dir / "images", ext_dir / "labels"))

        stems_by_split = {}
        gts_by_split = {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_split[sp_key] = stems
            gts_by_split[sp_key] = load_gt_labels(lbl_dir, stems)

        # Collect V5_best predictions once per split
        print("\n=== STEP 1: COLLECTING V5_BEST PREDICTIONS ===")
        yolo_preds, yolo_off = {}, {}
        m_y = YOLO(str(V5_BEST_PT))
        for sp_key, y_path, sp_arg, _, _ in splits:
            yp, ym = val_and_collect_predictions(m_y, y_path, sp_arg, 960, stems_by_split[sp_key], is_rtdetr=False)
            yolo_preds[sp_key] = yp
            yolo_off[sp_key] = ym
            print(f"  V5_best  | {sp_key:<8} | official mAP50-95={ym['mAP50_95']:.4f} | mAP50={ym['mAP50']:.4f}")
        del m_y
        gc.collect()
        torch.cuda.empty_cache()

        # Collect RT-DETR-L predictions once per split
        print("\n=== STEP 2: COLLECTING RT-DETR-L PREDICTIONS ===")
        rt_preds, rt_off = {}, {}
        m_r = RTDETR(str(RTDETR_PT))
        for sp_key, y_path, sp_arg, _, _ in splits:
            rp, rm = val_and_collect_predictions(m_r, y_path, sp_arg, rt_imgsz, stems_by_split[sp_key], is_rtdetr=True)
            rt_preds[sp_key] = rp
            rt_off[sp_key] = rm
            print(f"  RTDETR-L | {sp_key:<8} | official mAP50-95={rm['mAP50_95']:.4f} | mAP50={rm['mAP50']:.4f}")
        del m_r
        gc.collect()
        torch.cuda.empty_cache()

        # Sanity Assertions
        print("\n=== SANITY CHECKS (Val_300) ===")
        val_stems = stems_by_split["val_300"]
        val_gts = gts_by_split["val_300"]

        v5_val_custom = evaluate_predictions_dict(yolo_preds["val_300"], val_gts, yolo_off["val_300"]["speed_ms"])
        diff_v5 = abs(v5_val_custom["mAP50_95"] - yolo_off["val_300"]["mAP50_95"])
        assert diff_v5 <= 0.001, f"Sanity 1 failed: diff={diff_v5}"
        print(f"  [PASS] Sanity 1: V5_best custom={v5_val_custom['mAP50_95']:.4f} vs official={yolo_off['val_300']['mAP50_95']:.4f} (diff={diff_v5:.4f})")

        base_cw = [(0.8, 0.2) for _ in CLASSES]
        base_iou = [0.65 for _ in CLASSES]
        wbf_ref_val = {st: wbf_per_image([yolo_preds["val_300"][st][0], rt_preds["val_300"][st][0]],
                                         [yolo_preds["val_300"][st][1], rt_preds["val_300"][st][1]],
                                         [yolo_preds["val_300"][st][2], rt_preds["val_300"][st][2]],
                                         [0.8, 0.2], iou_thr=0.65) for st in val_stems}
        wbf_pc_val = fuse_dataset(yolo_preds["val_300"], rt_preds["val_300"], val_stems, base_cw, base_iou)
        m_ref = evaluate_predictions_dict(wbf_ref_val, val_gts, 34.25)
        m_pc = evaluate_predictions_dict(wbf_pc_val, val_gts, 34.25)
        diff_wbf = abs(m_ref["mAP50_95"] - m_pc["mAP50_95"])
        assert diff_wbf <= 0.0005, f"Sanity 2 failed: diff={diff_wbf}"
        print(f"  [PASS] Sanity 2: WBF_ref={m_ref['mAP50_95']:.4f} vs WBF_per_cls={m_pc['mAP50_95']:.4f} (diff={diff_wbf:.4f})")

        # Part A: Confusion Matrix & Error Anatomy on Val_300
        print("\n=== PART A: CONFUSION MATRIX & WEAK-CLASS ANATOMY (Val_300, conf=0.25, iou=0.50) ===")
        cm_v5, anat_v5 = compute_confusion_matrix(yolo_preds["val_300"], val_gts, conf_thr=0.25, iou_thr=0.50)
        cm_rt, anat_rt = compute_confusion_matrix(rt_preds["val_300"], val_gts, conf_thr=0.25, iou_thr=0.50)
        cm_wbf, anat_wbf = compute_confusion_matrix(wbf_pc_val, val_gts, conf_thr=0.25, iou_thr=0.50)

        val_gt_counts_arr = np.zeros(len(CLASSES), dtype=np.int64)
        for _, (_, gcs) in val_gts.items():
            for c in gcs.tolist():
                val_gt_counts_arr[c] += 1
        for name_cm, cm_arr in [("V5_best", cm_v5), ("RTDETR_L", cm_rt), ("WBF_base", cm_wbf)]:
            row_sums = cm_arr[: len(CLASSES), :].sum(axis=1)
            assert np.array_equal(row_sums, val_gt_counts_arr), f"Sanity 3 failed on {name_cm}: {row_sums} vs {val_gt_counts_arr}"
        print(f"  [PASS] Sanity 3: Confusion matrix row sums == exact Val_300 GT counts ({val_gt_counts_arr.tolist()})")

        print_cm_table(cm_v5, "V5_best Val_300")
        print_cm_table(cm_wbf, "WBF_baseline (0.8/0.2, iou=0.65) Val_300")
        for model_lbl, anat in [("V5_best", anat_v5), ("RTDETR_L", anat_rt), ("WBF_baseline", anat_wbf)]:
            print(f"\n  [Weak Anatomy - {model_lbl}]")
            for cname in WEAK_CLASSES:
                a = anat[cname]
                print(
                    f"    {cname:<10}: GT={a['gt_count']} | TP={a['tp']} | FN={a['fn_total']} "
                    f"(miscls={a['misclassified_as']}, bg={a['missed_bg']}, rescued<0.25={a['rescued_below_025']} {a['rescue_max_scores']}) | "
                    f"FP={a['fp_total']} (otherGT={a['fp_from_other_gt']}, bg={a['fp_from_bg']})"
                )
                if cname in ("train", "rider") and a["top5_fps"]:
                    print(f"      top5 FPs: {a['top5_fps']}")

        # Part B: Zero-Retrain Calibration & Per-Class WBF on Val_300
        print("\n=== PART B1: NORCAL GAMMA SWEEP (Val_300) ===")
        gammas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
        norcal_sweep = {"V5_best": {}, "WBF_baseline": {}}
        best_gamma = {}
        for tag, base_preds in [("V5_best", yolo_preds["val_300"]), ("WBF_baseline", wbf_pc_val)]:
            base_map = evaluate_predictions_dict(base_preds, val_gts, 0.0)["mAP50_95"]
            best_g, best_f1 = 0.0, -1.0
            for g in gammas:
                cal_p = apply_norcal(base_preds, train_counts_arr, g)
                met = evaluate_predictions_dict(cal_p, val_gts, 0.0)
                op = evaluate_operating_point(cal_p, val_gts, 0.25)
                norcal_sweep[tag][str(g)] = {
                    "mAP50_95": met["mAP50_95"],
                    "mAP50": met["mAP50"],
                    "macro_f1_025": op["macro_f1"],
                    "weak_f1_025": op["weak_mean_f1"],
                }
                print(
                    f"  {tag:<12} gamma={g:.2f} | mAP50-95={met['mAP50_95']:.4f} | "
                    f"Macro-F1@0.25={op['macro_f1']:.4f} | Weak-F1@0.25={op['weak_mean_f1']:.4f}"
                )
                if met["mAP50_95"] >= base_map - 0.001 and op["macro_f1"] > best_f1:
                    best_f1 = op["macro_f1"]
                    best_g = g
            best_gamma[tag] = best_g
            print(f"  >>> Best gamma* for {tag}: {best_g:.2f} (Macro-F1@0.25={best_f1:.4f})")

        # Part B2: Per-Class WBF Grid Search on Val_300
        print("\n=== PART B2: PER-CLASS WBF WEIGHT & IOU SWEEP (Val_300) ===")
        w_grid = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.0]
        iou_grid = [0.50, 0.55, 0.60, 0.65, 0.70]
        per_class_sweep = {}
        reg_weights, reg_ious = [], []
        full_weights, full_ious = [], []

        for cid, cname in enumerate(CLASSES):
            gt_cnt = int(val_gt_counts_arr[cid])
            yp_c = filter_preds_single_class(yolo_preds["val_300"], cid)
            rp_c = filter_preds_single_class(rt_preds["val_300"], cid)
            gt_c = filter_gts_single_class(val_gts, cid)

            # Baseline (0.8, 0.2), iou=0.65
            base_c_p = fuse_dataset(yp_c, rp_c, val_stems, [(0.8, 0.2)] * len(CLASSES), [0.65] * len(CLASSES))
            base_c_ap = evaluate_predictions_dict(base_c_p, gt_c, 0.0)["per_class"].get(cname, {}).get("mAP50_95", 0.0)

            best_full = (base_c_ap, 0.8, 0.65)
            best_reg = (base_c_ap, 0.8, 0.65)
            for wy in w_grid:
                wr = round(1.0 - wy, 4)
                for iou_v in iou_grid:
                    cw_tmp = [(wy, wr)] * len(CLASSES)
                    ci_tmp = [iou_v] * len(CLASSES)
                    p_tmp = fuse_dataset(yp_c, rp_c, val_stems, cw_tmp, ci_tmp)
                    ap_tmp = evaluate_predictions_dict(p_tmp, gt_c, 0.0)["per_class"].get(cname, {}).get("mAP50_95", 0.0)
                    if ap_tmp > best_full[0] + 1e-6:
                        best_full = (ap_tmp, wy, iou_v)
                    if gt_cnt < 10:
                        if wy in (1.0, 0.8, 0.6) and abs(iou_v - 0.65) < 1e-6 and ap_tmp >= best_reg[0] + 0.005:
                            best_reg = (ap_tmp, wy, iou_v)
                    else:
                        if ap_tmp >= best_reg[0] + 0.005:
                            best_reg = (ap_tmp, wy, iou_v)

            reg_weights.append((best_reg[1], round(1.0 - best_reg[1], 4)))
            reg_ious.append(best_reg[2])
            full_weights.append((best_full[1], round(1.0 - best_full[1], 4)))
            full_ious.append(best_full[2])
            per_class_sweep[cname] = {
                "val_gt": gt_cnt,
                "base_ap": round(base_c_ap, 4),
                "reg": {"w_yolo": best_reg[1], "w_rt": round(1.0 - best_reg[1], 4), "iou": best_reg[2], "ap": round(best_reg[0], 4)},
                "full": {"w_yolo": best_full[1], "w_rt": round(1.0 - best_full[1], 4), "iou": best_full[2], "ap": round(best_full[0], 4)},
            }
            print(
                f"  {cname:<13} (GT={gt_cnt:>4}) | base={base_c_ap:.4f} | "
                f"reg=({best_reg[1]:.1f}/{1-best_reg[1]:.1f}, iou={best_reg[2]:.2f})->{best_reg[0]:.4f} | "
                f"full=({best_full[1]:.1f}/{1-best_full[1]:.1f}, iou={best_full[2]:.2f})->{best_full[0]:.4f}"
            )

        # Build PerClass_WBF_reg on Val_300 and tune NorCal gamma* + Per-Class Thresholds + Optional Rider Boost
        reg_val_p = fuse_dataset(yolo_preds["val_300"], rt_preds["val_300"], val_stems, reg_weights, reg_ious)
        reg_norcal_g = best_gamma["WBF_baseline"]
        reg_val_cal = apply_norcal(reg_val_p, train_counts_arr, reg_norcal_g)

        print("\n=== PART B3: OPTIONAL RIDER CONTEXT BOOST CHECK (Val_300) ===")
        base_rider_ap = evaluate_predictions_dict(reg_val_cal, val_gts, 0.0)["per_class"]["rider"]["mAP50_95"]
        best_rider_boost, best_rider_ap = 1.0, base_rider_ap
        rider_boost_sweep = {}
        for b_val in [1.0, 1.15, 1.30, 1.50]:
            bp = apply_rider_context_boost(reg_val_cal, boost=b_val)
            r_ap = evaluate_predictions_dict(bp, val_gts, 0.0)["per_class"]["rider"]["mAP50_95"]
            rider_boost_sweep[str(b_val)] = r_ap
            print(f"  rider boost={b_val:.2f} -> Val_300 rider mAP50-95={r_ap:.4f}")
            if r_ap > best_rider_ap + 1e-6:
                best_rider_ap = r_ap
                best_rider_boost = b_val
        use_rider_boost = (best_rider_ap - base_rider_ap) >= 0.005
        accepted_boost = best_rider_boost if use_rider_boost else 1.0
        print(f"  >>> Rider context boost accepted? {use_rider_boost} (boost={accepted_boost:.2f}, delta={best_rider_ap - base_rider_ap:+.4f})")

        reg_val_combo = apply_rider_context_boost(reg_val_cal, boost=accepted_boost)

        print("\n=== PART B4: PER-CLASS OPERATING THRESHOLD TUNING (Val_300 on PerClass_WBF_reg + NorCal) ===")
        thr_grid = np.round(np.arange(0.08, 0.81, 0.02), 2)
        best_thrs = {}
        for cid, cname in enumerate(CLASSES):
            gt_cnt = int(val_gt_counts_arr[cid])
            p_c = filter_preds_single_class(reg_val_combo, cid)
            g_c = filter_gts_single_class(val_gts, cid)
            best_t, best_f1_c = 0.25, -1.0
            for t in thr_grid:
                if gt_cnt < 5 and not (0.20 <= t <= 0.50):
                    continue
                op_c = evaluate_operating_point(p_c, g_c, {c: float(t) for c in CLASSES})
                f1_c = op_c["per_class"][cname]["f1"]
                if f1_c > best_f1_c + 1e-6 or (abs(f1_c - best_f1_c) < 1e-6 and abs(t - 0.25) < abs(best_t - 0.25)):
                    best_f1_c = f1_c
                    best_t = float(t)
            best_thrs[cname] = round(best_t, 2)
            print(f"  {cname:<13} (GT={gt_cnt:>4}) -> best_thr={best_t:.2f} (Val F1={best_f1_c:.4f})")

        # Step 5: Locked Final Evaluation on Val_300, Test_300, ext1000
        print("\n=== STEP 5: LOCKED FINAL EVALUATION (Val_300 / Test_300 / ext1000) ===")
        eval_results = {}
        op_results = {}

        for sp_key, _, _, _, _ in splits:
            stems = stems_by_split[sp_key]
            gts = gts_by_split[sp_key]
            yp = yolo_preds[sp_key]
            rp = rt_preds[sp_key]
            y_spd = yolo_off[sp_key]["speed_ms"]
            r_spd = rt_off[sp_key]["speed_ms"]

            wbf_base_p = fuse_dataset(yp, rp, stems, base_cw, base_iou)
            wbf_reg_p = fuse_dataset(yp, rp, stems, reg_weights, reg_ious)
            wbf_full_p = fuse_dataset(yp, rp, stems, full_weights, full_ious)

            configs = [
                ("V5_best", yp, y_spd, 0.25),
                ("RTDETR_L", rp, r_spd, 0.25),
                ("WBF_baseline", wbf_base_p, y_spd + r_spd, 0.25),
                ("V5_best_NorCal", apply_norcal(yp, train_counts_arr, best_gamma["V5_best"]), y_spd, 0.25),
                ("WBF_baseline_NorCal", apply_norcal(wbf_base_p, train_counts_arr, best_gamma["WBF_baseline"]), y_spd + r_spd, 0.25),
                (
                    "PerClass_WBF_reg_combo",
                    apply_rider_context_boost(apply_norcal(wbf_reg_p, train_counts_arr, reg_norcal_g), boost=accepted_boost),
                    y_spd + r_spd,
                    best_thrs,
                ),
                ("PerClass_WBF_full", wbf_full_p, y_spd + r_spd, 0.25),
            ]

            for cname_cfg, p_dict, spd, thr_spec in configs:
                met = evaluate_predictions_dict(p_dict, gts, spd)
                op_025 = evaluate_operating_point(p_dict, gts, 0.25)
                op_sel = evaluate_operating_point(p_dict, gts, thr_spec)
                eval_results.setdefault(cname_cfg, {})[sp_key] = met
                op_results.setdefault(cname_cfg, {})[sp_key] = {"at_025": op_025, "at_tuned_thr": op_sel}

        # Print concise side-by-side summary
        for sp_key in ["val_300", "test_300", "ext1000"]:
            print(f"\n--- SUMMARY [{sp_key}] ---")
            print(
                f"{'Config':<23} | {'mAP50-95':>8} | {'mAP50':>7} | {'rider':>6} | {'train':>6} | {'moto':>6} | {'bicyc':>6} | {'F1@0.25':>7} | {'F1@thr':>7}"
            )
            print("-" * 102)
            for cname_cfg in [
                "V5_best",
                "RTDETR_L",
                "WBF_baseline",
                "V5_best_NorCal",
                "WBF_baseline_NorCal",
                "PerClass_WBF_reg_combo",
                "PerClass_WBF_full",
            ]:
                m = eval_results[cname_cfg][sp_key]
                pc = m["per_class"]
                f_025 = op_results[cname_cfg][sp_key]["at_025"]["macro_f1"]
                f_thr = op_results[cname_cfg][sp_key]["at_tuned_thr"]["macro_f1"]
                print(
                    f"{cname_cfg:<23} | {m['mAP50_95']:>8.4f} | {m['mAP50']:>7.4f} | "
                    f"{pc.get('rider', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('train', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('motorcycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('bicycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{f_025:>7.4f} | {f_thr:>7.4f}"
                )

        report = {
            "total_elapsed_sec": round(time.time() - t0, 1),
            "train_unique_gt_imgs": n_train_imgs,
            "train_gt_counts": train_counts_dict,
            "val_gt_counts": {CLASSES[i]: int(val_gt_counts_arr[i]) for i in range(len(CLASSES))},
            "part_a_val300_confusion_matrix": {
                "labels": CLASSES + ["BG"],
                "V5_best": cm_v5.tolist(),
                "RTDETR_L": cm_rt.tolist(),
                "WBF_baseline": cm_wbf.tolist(),
            },
            "part_a_weak_anatomy_val300": {
                "V5_best": anat_v5,
                "RTDETR_L": anat_rt,
                "WBF_baseline": anat_wbf,
            },
            "part_b_val300_tuning": {
                "norcal_gamma_sweep": norcal_sweep,
                "best_gamma": best_gamma,
                "per_class_wbf_sweep": per_class_sweep,
                "reg_weights": {CLASSES[i]: list(reg_weights[i]) for i in range(len(CLASSES))},
                "reg_iou_thrs": {CLASSES[i]: reg_ious[i] for i in range(len(CLASSES))},
                "full_weights": {CLASSES[i]: list(full_weights[i]) for i in range(len(CLASSES))},
                "full_iou_thrs": {CLASSES[i]: full_ious[i] for i in range(len(CLASSES))},
                "rider_context_boost_sweep": rider_boost_sweep,
                "rider_context_boost_accepted": use_rider_boost,
                "rider_context_boost_value": accepted_boost,
                "best_per_class_thresholds": best_thrs,
            },
            "evaluation": eval_results,
            "operating_point": op_results,
        }
        REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== DONE in {report['total_elapsed_sec']}s -> {REPORT_OUT} ===")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)
            print(f"[CLEANUP] Removed {ext_dir}")


if __name__ == "__main__":
    main()
