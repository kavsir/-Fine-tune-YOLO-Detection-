"""M32 Plan B: Fine-tune RT-DETR-L (Transformer) on 3,155 Pure Manual GT + Pure-NumPy WBF Ensemble with Best YOLO26l."""
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import RTDETR, YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
DS_V3 = PILOT / "v3_dataset"
RUNS_RT = PILOT / "runs_rtdetr"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
REPORT_A = PILOT / "v4_plan_a_report.json"
REPORT_V3 = PILOT / "v3_final_report.json"
REPORT_B = PILOT / "plan_b_rtdetr_wbf_report.json"
DEMO_OUT = PILOT / "final_demo_v4_ensemble"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
COLORS = {
    "pedestrian": (255, 107, 116), "rider": (255, 179, 71), "car": (56, 217, 208),
    "truck": (96, 165, 250), "bus": (167, 139, 250), "train": (244, 114, 182),
    "motorcycle": (251, 146, 60), "bicycle": (74, 222, 128),
    "traffic light": (250, 204, 21), "traffic sign": (248, 198, 106),
}


def pick_best_yolo():
    """Auto-select whichever has higher Val_300 mAP50-95 between V4_best and V3_best."""
    v3_pt = PILOT / "M32_V3_best_yolo26.pt"
    v4_pt = PILOT / "M32_V4_best_yolo26.pt"
    v3_val = json.loads(REPORT_V3.read_text(encoding="utf-8"))["evaluation"]["V3_y26l_960"]["val_300"]["mAP50_95"]
    if v4_pt.exists() and REPORT_A.exists():
        rep_a = json.loads(REPORT_A.read_text(encoding="utf-8"))
        ev_a = rep_a["evaluation"]
        key_a = "V4_best" if "V4_best" in ev_a else "V4_standalone"
        v4_val = ev_a[key_a]["val_300"]["mAP50_95"]
        if v4_val >= v3_val:
            return v4_pt, f"V4 ({key_a}, Val_300={v4_val:.4f})", v4_val
    return v3_pt, f"V3 (Val_300={v3_val:.4f})", v3_val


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


def extract_metrics(res):
    per_cls = {}
    for pos, cid in enumerate(res.box.ap_class_index.tolist()):
        if 0 <= cid < len(CLASSES):
            per_cls[CLASSES[cid]] = {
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


def build_ext1000_eval():
    ext_dir = DS_V3 / "ext1000_tmp"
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
    y10.write_text(f"path: {ext_dir.as_posix()}\ntrain: images\nval: images\nnames:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n", encoding="utf-8")
    return y10, ext_dir


def val_and_collect_predictions(model_obj, yaml_path: Path, split_arg: str, imgsz: int, stems: list[str], is_rtdetr: bool = False):
    """Run Ultralytics .val(save_txt=True, save_conf=True) once and extract both official metrics and normalized predictions."""
    with tempfile.TemporaryDirectory() as td:
        kw = dict(
            data=str(yaml_path), split=split_arg, imgsz=imgsz,
            batch=4 if is_rtdetr else 8, workers=0, device=0,
            save_txt=True, save_conf=True, project=td, name="v",
            plots=False, verbose=False,
        )
        if is_rtdetr:
            kw["amp"] = False
        res = model_obj.val(**kw)
        off_met = extract_metrics(res)
        lbl_dir = Path(td) / "v" / "labels"
        # Map saved .txt files robustly by stem or suffix match
        txt_files = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else {}
        preds_by_img = {}
        for st in stems:
            lp = txt_files.get(st)
            if lp is None:
                # fallback if nested prefix flattened with '_'
                cands = [p for k, p in txt_files.items() if k.endswith(st)]
                lp = cands[0] if cands else None
            if lp is None or not lp.exists():
                preds_by_img[st] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
                continue
            bxs, cfs, cls_ = [], [], []
            for ln in lp.read_text(encoding="utf-8").splitlines():
                ps = ln.split()
                if len(ps) < 6:
                    continue
                cid = int(ps[0])
                xc, yc, w, h, cf = map(float, ps[1:6])
                bxs.append([max(0.0, xc - w / 2.0), max(0.0, yc - h / 2.0), min(1.0, xc + w / 2.0), min(1.0, yc + h / 2.0)])
                cfs.append(cf)
                cls_.append(cid)
            if not bxs:
                preds_by_img[st] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            else:
                b_arr = np.array(bxs, dtype=np.float32)
                c_arr = np.array(cfs, dtype=np.float32)
                l_arr = np.array(cls_, dtype=np.int64)
                od = np.argsort(-c_arr)
                preds_by_img[st] = (b_arr[od], c_arr[od], l_arr[od])
    return preds_by_img, off_met


def wbf_per_image(boxes_list, scores_list, labels_list, weights, iou_thr=0.60, max_det=300):
    """Pure-NumPy Weighted Boxes Fusion (Solovyev et al.) on normalized [0,1] xyxy coordinates."""
    w_sum = float(sum(weights))
    # Gather entries per class
    by_cls = {}
    for m_idx, (b_arr, s_arr, l_arr) in enumerate(zip(boxes_list, scores_list, labels_list)):
        mw = float(weights[m_idx])
        for b, s, l in zip(b_arr, s_arr, l_arr):
            if float(b[2]) <= float(b[0]) or float(b[3]) <= float(b[1]):
                continue
            by_cls.setdefault(int(l), []).append((float(s) * mw, float(s), mw, b))

    out_boxes, out_scores, out_labels = [], [], []
    for cls_id, items in by_cls.items():
        items.sort(key=lambda x: -x[0])  # descending weighted confidence
        clusters = []  # each: {"sum_wb": np.array(4), "sum_w": float, "scores": list[float], "box": np.array(4)}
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
            out_scores.append(sum(cl["scores"]) / w_sum)
            out_labels.append(cls_id)

    if not out_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    ob = np.stack(out_boxes, axis=0).astype(np.float32)
    os_ = np.array(out_scores, dtype=np.float32)
    ol = np.array(out_labels, dtype=np.int64)
    order = np.argsort(-os_)[:max_det]
    return ob[order], os_[order], ol[order]


def load_gt_labels(lbl_dir: Path, stems: list[str]):
    """Load YOLO normalized xywh labels -> normalized xyxy tensors per image stem."""
    gts = {}
    for st in stems:
        lp = lbl_dir / f"{st}.txt"
        bxs, clss = [], []
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                ps = line.split()
                if len(ps) != 5:
                    continue
                cid = int(ps[0])
                xc, yc, bw, bh = map(float, ps[1:5])
                bxs.append([xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0])
                clss.append(cid)
        if bxs:
            gts[st] = (torch.tensor(bxs, dtype=torch.float32), torch.tensor(clss, dtype=torch.int64))
        else:
            gts[st] = (torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64))
    return gts


def match_predictions(pred_classes: torch.Tensor, true_classes: torch.Tensor, iou: torch.Tensor, thresholds: np.ndarray):
    correct = np.zeros((pred_classes.shape[0], len(thresholds)), dtype=bool)
    correct_class = true_classes[:, None] == pred_classes
    iou_np = (iou * correct_class).cpu().numpy()
    matched = np.zeros((iou_np.shape[0], len(thresholds)), dtype=bool)
    for j in np.flatnonzero((iou_np >= thresholds.min()).any(0)):
        available = np.where(matched, 0.0, iou_np[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, range(len(thresholds))] >= thresholds
        matched[k, range(len(thresholds))] |= correct[j]
    return correct


def evaluate_predictions_dict(preds_dict: dict, gts: dict, speed_ms: float):
    """Evaluate normalized prediction dictionary identically to Ultralytics DetMetrics."""
    thresholds = np.linspace(0.5, 0.95, 10)
    metrics = DetMetrics(names={i: c for i, c in enumerate(CLASSES)})
    for st, (gt_b, gt_c) in gts.items():
        pb, ps, pc = preds_dict.get(st, (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)))
        pb_t = torch.from_numpy(pb)
        ps_t = torch.from_numpy(ps)
        pc_t = torch.from_numpy(pc)
        if len(gt_c) == 0 or len(pc_t) == 0:
            tp = np.zeros((len(pc_t), len(thresholds)), dtype=bool)
        else:
            iou_m = box_iou(gt_b, pb_t)
            tp = match_predictions(pc_t, gt_c, iou_m, thresholds)
        metrics.update_stats({
            "tp": tp,
            "conf": ps_t.numpy(),
            "pred_cls": pc_t.numpy(),
            "target_cls": gt_c.numpy(),
            "target_img": np.unique(gt_c.numpy()),
            "im_name": st,
        })
    metrics.process(plot=False)
    per_cls = {}
    for pos, cid in enumerate(metrics.box.ap_class_index.tolist()):
        if 0 <= cid < len(CLASSES):
            per_cls[CLASSES[cid]] = {
                "mAP50_95": round(float(metrics.box.maps[cid]), 4),
                "mAP50": round(float(metrics.box.ap50[pos]), 4),
                "precision": round(float(metrics.box.p[pos]), 4),
                "recall": round(float(metrics.box.r[pos]), 4),
            }
    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "mAP50_95": round(float(metrics.box.map), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "speed_ms": round(speed_ms, 2),
        "per_class": per_cls,
    }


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


def generate_ensemble_demos(yolo_preds, rt_preds, wbf_preds, yolo_label: str):
    if DEMO_OUT.exists():
        shutil.rmtree(DEMO_OUT)
    DEMO_OUT.mkdir(parents=True)

    cand = []
    for lbl_p in sorted((DS_V3 / "labels" / "test").glob("*.txt")):
        lines = [l.split() for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        cids = {int(l[0]) for l in lines}
        rare = len(cids & {1, 3, 4, 5, 6, 7})
        score = (10 if 5 in cids else 0) + rare * 3 + (2 if 9 in cids else 0) + min(len(lines), 15) * 0.2
        cand.append((score, lbl_p.stem, lines))
    cand.sort(key=lambda x: -x[0])
    chosen = cand[:6]

    def to_draw_list(pred_tuple, w, h, conf_thr=0.25):
        pb, ps, pc = pred_tuple
        out = []
        for b, s, c in zip(pb, ps, pc):
            if float(s) < conf_thr:
                continue
            x1, y1, x2, y2 = float(b[0]) * w, float(b[1]) * h, float(b[2]) * w, float(b[3]) * h
            if min(round(x2 - x1, 2), round(y2 - y1, 2)) < 20.0:
                continue
            out.append((CLASSES[int(c)], x1, y1, x2, y2, float(s)))
        return out

    saved = []
    for _, stem, gt_lines in chosen:
        im = Image.open(DS_V3 / "images" / "test" / f"{stem}.jpg").convert("RGB")
        w, h = im.size
        gt_boxes = [
            (CLASSES[int(p[0])], (float(p[1]) - float(p[3]) / 2) * w, (float(p[2]) - float(p[4]) / 2) * h,
             (float(p[1]) + float(p[3]) / 2) * w, (float(p[2]) + float(p[4]) / 2) * h, None)
            for p in gt_lines
        ]
        p_gt = draw_panel(im, gt_boxes, f"Team GT ({len(gt_boxes)} boxes)")
        p_y = draw_panel(im, to_draw_list(yolo_preds[stem], w, h, 0.25), yolo_label)
        p_r = draw_panel(im, to_draw_list(rt_preds[stem], w, h, 0.25), "RT-DETR-L (Transformer · 3,155 GT)")
        p_w = draw_panel(im, to_draw_list(wbf_preds[stem], w, h, 0.25), "WBF Ensemble (YOLO + RT-DETR)")

        grid = Image.new("RGB", (w * 2, h * 2), (16, 24, 39))
        grid.paste(p_gt, (0, 0))
        grid.paste(p_y, (w, 0))
        grid.paste(p_r, (0, h))
        grid.paste(p_w, (w, h))
        grid = grid.resize((1920, 1080), Image.Resampling.LANCZOS)
        out_f = DEMO_OUT / f"test_ensemble_{stem}.jpg"
        grid.save(out_f, quality=92)
        saved.append(out_f.name)
    print(f"Saved {len(saved)} Test_300 ensemble demos -> {DEMO_OUT}")
    return saved


def main():
    t0 = time.time()
    best_yolo_pt, best_yolo_desc, best_yolo_val_ref = pick_best_yolo()
    print(f"Selected BEST YOLO for Plan B: {best_yolo_pt.name} ({best_yolo_desc})")

    # Phase B1: Train RT-DETR-L on 3,155 pure GT
    rt_name = "RTDETR_l_800"
    rt_best = RUNS_RT / rt_name / "weights" / "best.pt"
    eval_imgsz = 800
    if rt_best.exists():
        print(f"[REUSE] RT-DETR-L checkpoint found: {rt_best}")
    else:
        print("\n=== PLAN B1: TRAINING RT-DETR-L (3,155 PURE MANUAL GT, amp=False, deterministic=False) ===")
        base_rt = PILOT / "rtdetr-l.pt"
        try:
            RTDETR(str(base_rt)).train(
                data=str(DS_V3 / "m32_v3_init.yaml"), imgsz=800, epochs=25, patience=7,
                batch=4, nbs=32, device=0, workers=0, cache=False,
                optimizer="AdamW", lr0=0.0001, lrf=0.05, weight_decay=0.0001,
                cos_lr=True, warmup_epochs=2.0, mosaic=0.8, mixup=0.0, erasing=0.10, close_mosaic=6,
                deterministic=False, amp=False, seed=42,
                project=str(RUNS_RT), name=rt_name, exist_ok=True, plots=True, verbose=False,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("[WARN] RT-DETR-L CUDA OOM at imgsz=800, falling back to imgsz=640...")
                torch.cuda.empty_cache()
                eval_imgsz = 640
                RTDETR(str(base_rt)).train(
                    data=str(DS_V3 / "m32_v3_init.yaml"), imgsz=640, epochs=25, patience=7,
                    batch=4, nbs=32, device=0, workers=0, cache=False,
                    optimizer="AdamW", lr0=0.0001, lrf=0.05, weight_decay=0.0001,
                    cos_lr=True, warmup_epochs=2.0, mosaic=0.8, mixup=0.0, erasing=0.10, close_mosaic=6,
                    deterministic=False, amp=False, seed=42,
                    project=str(RUNS_RT), name=rt_name, exist_ok=True, plots=True, verbose=False,
                )
            else:
                raise
    # Verify actual trained imgsz if reused
    args_y = RUNS_RT / rt_name / "args.yaml"
    if args_y.exists():
        for ln in args_y.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("imgsz:"):
                eval_imgsz = int(ln.split(":")[1].strip())
                break
    shutil.copy2(rt_best, RTDETR_PT)
    rename_ckpt_to_m32(RTDETR_PT, RTDETR_PT)
    print(f"Saved canonical M32 RT-DETR-L -> {RTDETR_PT.name} (imgsz={eval_imgsz})")

    # Phase B2 & B3: Single-pass .val(save_txt=True, save_conf=True) collection + Sanity checks + WBF Grid Search
    print("\n=== PLAN B2 & B3: STANDALONE EVAL + .val(save_txt) COLLECTION + WBF ENSEMBLE ===")
    y_ext10, d_ext = build_ext1000_eval()
    yaml_v3 = DS_V3 / "m32_v3.yaml"
    rt_model = RTDETR(str(RTDETR_PT))
    yolo_model = YOLO(str(best_yolo_pt))

    splits_cfg = {
        "val_300": (yaml_v3, "val", sorted((DS_V3 / "images" / "val").glob("*.jpg")), DS_V3 / "labels" / "val"),
        "test_300": (yaml_v3, "test", sorted((DS_V3 / "images" / "test").glob("*.jpg")), DS_V3 / "labels" / "test"),
        "ext1000": (y_ext10, "val", sorted((d_ext / "images").glob("*.jpg")), d_ext / "labels"),
    }

    rt_eval, yolo_eval = {}, {}
    yolo_preds, rt_preds, gts_map, lat_map = {}, {}, {}, {}
    for sp_key, (y_path, sp_arg, img_list, lbl_dir) in splits_cfg.items():
        stems = [p.stem for p in img_list]
        gts_map[sp_key] = load_gt_labels(lbl_dir, stems)
        yp, y_met = val_and_collect_predictions(yolo_model, y_path, sp_arg, 960, stems, is_rtdetr=False)
        rp, r_met = val_and_collect_predictions(rt_model, y_path, sp_arg, eval_imgsz, stems, is_rtdetr=True)
        yolo_preds[sp_key], rt_preds[sp_key] = yp, rp
        yolo_eval[sp_key], rt_eval[sp_key] = y_met, r_met
        lat_map[sp_key] = {"yolo_ms": y_met["speed_ms"], "rtdetr_ms": r_met["speed_ms"]}
        print(f"  RTDETR_l_{eval_imgsz} | {sp_key:<8} | mAP50-95={r_met['mAP50_95']:.4f} | mAP50={r_met['mAP50']:.4f} | P={r_met['precision']:.4f} | R={r_met['recall']:.4f} | F1={r_met['f1']:.4f} | {r_met['speed_ms']:.1f}ms")

    # Sanity check custom evaluator against official Ultralytics Val_300 for BOTH models (diff <= 0.005)
    sanity_y = evaluate_predictions_dict(yolo_preds["val_300"], gts_map["val_300"], lat_map["val_300"]["yolo_ms"])
    diff_y = abs(sanity_y["mAP50_95"] - yolo_eval["val_300"]["mAP50_95"])
    sanity_r = evaluate_predictions_dict(rt_preds["val_300"], gts_map["val_300"], lat_map["val_300"]["rtdetr_ms"])
    diff_r = abs(sanity_r["mAP50_95"] - rt_eval["val_300"]["mAP50_95"])
    print(f"  [SANITY YOLO]   Custom={sanity_y['mAP50_95']:.4f} vs Official={yolo_eval['val_300']['mAP50_95']:.4f} (diff={diff_y:.4f})")
    print(f"  [SANITY RTDETR] Custom={sanity_r['mAP50_95']:.4f} vs Official={rt_eval['val_300']['mAP50_95']:.4f} (diff={diff_r:.4f})")
    assert diff_y <= 0.005, f"YOLO sanity failed: diff={diff_y:.4f} > 0.005"
    assert diff_r <= 0.005, f"RTDETR sanity failed: diff={diff_r:.4f} > 0.005"

    # Grid search WBF strictly on Val_300
    grid_results = {}
    best_cfg, best_val_score = None, -1.0
    val_stems = [p.stem for p in splits_cfg["val_300"][2]]
    for w_y, w_r in [(0.80, 0.20), (0.70, 0.30), (0.60, 0.40), (0.50, 0.50)]:
        for iou_t in (0.55, 0.60, 0.65):
            fused = {}
            tw0 = time.time()
            for st in val_stems:
                yb, ys, yl = yolo_preds["val_300"][st]
                rb, rs, rl = rt_preds["val_300"][st]
                fused[st] = wbf_per_image([yb, rb], [ys, rs], [yl, rl], [w_y, w_r], iou_thr=iou_t)
            wbf_ms = (time.time() - tw0) * 1000.0 / len(val_stems)
            tot_ms = lat_map["val_300"]["yolo_ms"] + lat_map["val_300"]["rtdetr_ms"] + wbf_ms
            met = evaluate_predictions_dict(fused, gts_map["val_300"], tot_ms)
            ckey = f"w{int(w_y*100)}_{int(w_r*100)}_iou{int(iou_t*100)}"
            grid_results[ckey] = {"weights": [w_y, w_r], "iou_thr": iou_t, "mAP50_95": met["mAP50_95"], "mAP50": met["mAP50"], "f1": met["f1"]}
            print(f"  [WBF GRID] {ckey:<16} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
            if met["mAP50_95"] > best_val_score:
                best_val_score = met["mAP50_95"]
                best_cfg = (w_y, w_r, iou_t, ckey)

    bw_y, bw_r, b_iou, b_key = best_cfg
    print(f"  >>> WBF WINNER ON Val_300: {b_key} (weights=({bw_y}, {bw_r}), iou={b_iou}) -> {best_val_score:.4f}")

    wbf_eval = {}
    wbf_test_preds = None
    for sp_key in ("val_300", "test_300", "ext1000"):
        stems = [p.stem for p in splits_cfg[sp_key][2]]
        fused = {}
        tw0 = time.time()
        for st in stems:
            yb, ys, yl = yolo_preds[sp_key][st]
            rb, rs, rl = rt_preds[sp_key][st]
            fused[st] = wbf_per_image([yb, rb], [ys, rs], [yl, rl], [bw_y, bw_r], iou_thr=b_iou)
        wbf_ms = (time.time() - tw0) * 1000.0 / len(stems)
        tot_ms = lat_map[sp_key]["yolo_ms"] + lat_map[sp_key]["rtdetr_ms"] + wbf_ms
        met = evaluate_predictions_dict(fused, gts_map[sp_key], tot_ms)
        wbf_eval[sp_key] = met
        if sp_key == "test_300":
            wbf_test_preds = fused
        print(f"  WBF_Ensemble | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f} | F1={met['f1']:.4f} | {tot_ms:.1f}ms")

    demo_files = generate_ensemble_demos(yolo_preds["test_300"], rt_preds["test_300"], wbf_test_preds, f"{best_yolo_pt.stem} (960)")

    if d_ext.exists():
        shutil.rmtree(d_ext)

    report = {
        "total_elapsed_sec": round(time.time() - t0, 1),
        "best_yolo_used": str(best_yolo_pt),
        "rtdetr_imgsz": eval_imgsz,
        "sanity_check_val300": {
            "yolo_custom": sanity_y["mAP50_95"], "yolo_official": yolo_eval["val_300"]["mAP50_95"], "yolo_diff": round(diff_y, 4),
            "rtdetr_custom": sanity_r["mAP50_95"], "rtdetr_official": rt_eval["val_300"]["mAP50_95"], "rtdetr_diff": round(diff_r, 4),
        },
        "wbf_grid_val300": grid_results,
        "wbf_winner": {"key": b_key, "weights": [bw_y, bw_r], "iou_thr": b_iou},
        "evaluation": {
            "RTDETR_l": rt_eval,
            "WBF_Ensemble": wbf_eval,
        },
        "demo_files": demo_files,
        "weights": {"rtdetr_l": str(RTDETR_PT), "yolo_best": str(best_yolo_pt)},
    }
    REPORT_B.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== PLAN B COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_B} ===")


if __name__ == "__main__":
    main()
