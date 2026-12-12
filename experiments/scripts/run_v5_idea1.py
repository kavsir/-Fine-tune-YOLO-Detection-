"""M32 Idea 1 (V5): Cross-Family Dual-Teacher Consensus (V4 YOLO26l + RT-DETR-L) + Native Feature KD (distill_model) + Focaler-Inner-CIoU + MuSGD + Multi-Scale + Model Soup."""
import argparse
import gc
import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import ultralytics.utils.loss as ul_loss
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))
from run_plan_b_rtdetr_wbf import (
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
    wbf_per_image,
)

DS_V4 = PILOT / "v4_dataset"
DS_V5 = PILOT / "v5_dataset"
RUNS_V5 = PILOT / "runs_v5"
V4_PT = PILOT / "M32_V4_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
REPORT_B = PILOT / "plan_b_rtdetr_wbf_report.json"
V5_STANDALONE_PT = PILOT / "M32_V5_standalone_yolo26.pt"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
REPORT_V5 = PILOT / "v5_idea1_report.json"

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
CLASSES_INIT = ["person"] + CLASSES[1:]

_ORIG_BBOX_IOU = ul_loss.bbox_iou


def focaler_inner_ciou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = True,
    GIoU: bool = False,
    DIoU: bool = False,
    CIoU: bool = False,
    eps: float = 1e-7,
    ratio: float = 0.75,
    d: float = 0.0,
    u: float = 0.95,
) -> torch.Tensor:
    """In-memory Focaler-Inner-CIoU drop-in (Inner-IoU arXiv:2311.02877 + Focaler-IoU arXiv:2401.10525 + CIoU)."""
    if CIoU and not xywh and not GIoU and not DIoU:
        raw_ciou = _ORIG_BBOX_IOU(box1, box2, xywh=False, CIoU=True, eps=eps)
        raw_iou = _ORIG_BBOX_IOU(box1, box2, xywh=False, CIoU=False, eps=eps)

        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = (b1_x2 - b1_x1).clamp(min=eps), (b1_y2 - b1_y1).clamp(min=eps)
        w2, h2 = (b2_x2 - b2_x1).clamp(min=eps), (b2_y2 - b2_y1).clamp(min=eps)
        x1c, y1c = (b1_x1 + b1_x2) * 0.5, (b1_y1 + b1_y2) * 0.5
        x2c, y2c = (b2_x1 + b2_x2) * 0.5, (b2_y1 + b2_y2) * 0.5

        hw1, hh1 = ratio * w1 * 0.5, ratio * h1 * 0.5
        hw2, hh2 = ratio * w2 * 0.5, ratio * h2 * 0.5
        ib1_x1, ib1_x2, ib1_y1, ib1_y2 = x1c - hw1, x1c + hw1, y1c - hh1, y1c + hh1
        ib2_x1, ib2_x2, ib2_y1, ib2_y2 = x2c - hw2, x2c + hw2, y2c - hh2, y2c + hh2

        inner_inter = (ib1_x2.minimum(ib2_x2) - ib1_x1.maximum(ib2_x1)).clamp(0.0) * (
            ib1_y2.minimum(ib2_y2) - ib1_y1.maximum(ib2_y1)
        ).clamp(0.0)
        inner_union = (ratio * w1) * (ratio * h1) + (ratio * w2) * (ratio * h2) - inner_inter + eps
        inner_iou = inner_inter / inner_union
        iou_f = ((inner_iou - d) / (u - d)).clamp(0.0, 1.0)
        return (iou_f - (raw_iou - raw_ciou)).clamp(-1.0, 1.0)
    return _ORIG_BBOX_IOU(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps)


def install_focaler_inner_ciou():
    """Patch ultralytics.utils.loss.bbox_iou in memory without modifying site-packages."""
    ul_loss.bbox_iou = focaler_inner_ciou
    print("[PATCH] Installed in-memory Focaler-Inner-CIoU (ratio=0.75, d=0.0, u=0.95)")


def verify_focaler_inner_ciou():
    """CPU unit check verifying identical boxes -> ~1.0, shifted small boxes < 1.0, finite backward gradient."""
    b_eq = torch.tensor([[100.0, 100.0, 140.0, 140.0]], dtype=torch.float32)
    val_eq = focaler_inner_ciou(b_eq, b_eq.clone(), xywh=False, CIoU=True)
    assert abs(float(val_eq.item()) - 1.0) < 1e-4, f"Identical box check failed: {val_eq}"

    b1 = torch.tensor([[100.0, 100.0, 128.0, 128.0], [300.0, 200.0, 324.0, 224.0]], dtype=torch.float32, requires_grad=True)
    b2 = torch.tensor([[104.0, 103.0, 132.0, 131.0], [320.0, 218.0, 344.0, 242.0]], dtype=torch.float32)
    val = focaler_inner_ciou(b1, b2, xywh=False, CIoU=True)
    assert torch.isfinite(val).all() and (val < 1.0).all(), f"Shifted box check failed: {val}"
    loss = (1.0 - val).sum()
    loss.backward()
    assert b1.grad is not None and torch.isfinite(b1.grad).all() and b1.grad.abs().sum() > 0, f"Bad grad: {b1.grad}"
    print(f"[CPU TEST PASS] Focaler-Inner-CIoU eq={float(val_eq.item()):.6f} | shifted={[round(float(x),4) for x in val.flatten()]} | grad_norm={float(b1.grad.norm()):.4f}")


def consensus_wbf_per_image(yb, ys, yl, rb, rs, rl, w_y: float, w_r: float, iou_thr: float, img_w: float, img_h: float):
    """Fuse V4 YOLO (idx=0) and RT-DETR-L (idx=1) predictions with WBF and gate on Cross-Family consensus or solo>=0.80."""
    w_sum = w_y + w_r
    by_cls = {}
    for b, s, l in zip(yb, ys, yl):
        if b[2] > b[0] and b[3] > b[1]:
            by_cls.setdefault(int(l), []).append((float(s) * w_y, float(s), 0, b))
    for b, s, l in zip(rb, rs, rl):
        if b[2] > b[0] and b[3] > b[1]:
            by_cls.setdefault(int(l), []).append((float(s) * w_r, float(s), 1, b))

    kept_boxes, kept_cls = [], []
    dual_cnt = 0
    solo_cnt = 0

    for cid, items in by_cls.items():
        items.sort(key=lambda x: -x[0])
        clusters = []
        for wconf, raw_s, mid, b in items:
            if not clusters:
                clusters.append({
                    "sum_wb": b * wconf, "sum_w": wconf, "scores": [wconf],
                    "models": {mid}, "max_yolo": raw_s if mid == 0 else 0.0, "box": b.copy(),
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
                cl["box"] = cl["sum_wb"] / max(1e-9, cl["sum_w"])
            else:
                clusters.append({
                    "sum_wb": b * wconf, "sum_w": wconf, "scores": [wconf],
                    "models": {mid}, "max_yolo": raw_s if mid == 0 else 0.0, "box": b.copy(),
                })

        for cl in clusters:
            fused_conf = sum(cl["scores"]) / w_sum
            is_dual = (len(cl["models"]) == 2 and fused_conf >= 0.50)
            is_solo_strict = (cl["models"] == {0} and cl["max_yolo"] >= 0.80)
            if not (is_dual or is_solo_strict):
                continue
            bx = cl["box"]
            bw_px = (float(bx[2]) - float(bx[0])) * img_w
            bh_px = (float(bx[3]) - float(bx[1])) * img_h
            if min(round(bw_px, 2), round(bh_px, 2)) < 20.0:
                continue
            kept_boxes.append(bx)
            kept_cls.append(cid)
            if is_dual:
                dual_cnt += 1
            else:
                solo_cnt += 1

    return kept_boxes, kept_cls, dual_cnt, solo_cnt


def build_v5_dataset():
    """Create v5_dataset with 3,155 pure GT + 845 Cross-Family Dual-Teacher Consensus pseudo-labels."""
    assert V4_PT.exists(), f"Missing {V4_PT}"
    assert RTDETR_PT.exists(), f"Missing {RTDETR_PT} — Plan B must finish first!"
    assert REPORT_B.exists(), f"Missing {REPORT_B} — Plan B must finish first!"

    meta_path = DS_V5 / "consensus_meta.json"
    yaml_s1_init = DS_V5 / "m32_v5_s1_init.yaml"
    yaml_s2_init = DS_V5 / "m32_v5_s2_init.yaml"
    yaml_m32 = DS_V5 / "m32_v5.yaml"

    if meta_path.exists() and yaml_s1_init.exists() and yaml_s2_init.exists() and yaml_m32.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("gt_train_imgs") == 3155 and meta.get("pseudo_total_imgs") == 845 and meta.get("consensus_total_boxes", 0) >= 1500:
            print(f"[REUSE] Verified v5_dataset found: {meta}")
            return yaml_s1_init, yaml_s2_init, yaml_m32, meta

    if DS_V5.exists():
        shutil.rmtree(DS_V5)
    for sub in ("images/train", "images/val", "images/test", "images/train_pseudo",
                "labels/train", "labels/val", "labels/test", "labels/train_pseudo"):
        (DS_V5 / sub).mkdir(parents=True, exist_ok=True)

    for sp in ("train", "val", "test"):
        for src in (DS_V4 / "images" / sp).glob("*.jpg"):
            shutil.copy2(src, DS_V5 / "images" / sp / src.name)
        for src in (DS_V4 / "labels" / sp).glob("*.txt"):
            shutil.copy2(src, DS_V5 / "labels" / sp / src.name)
    for src in (DS_V4 / "images" / "train_pseudo").glob("*.jpg"):
        shutil.copy2(src, DS_V5 / "images" / "train_pseudo" / src.name)

    pseudo_imgs = sorted((DS_V5 / "images" / "train_pseudo").glob("*.jpg"))
    gt_imgs = {p.name for p in (DS_V5 / "images" / "train").glob("*.jpg")}
    assert len(gt_imgs) == 3155 and len(pseudo_imgs) == 845

    rep_b = json.loads(REPORT_B.read_text(encoding="utf-8"))
    rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))
    win = rep_b.get("wbf_winner", {})
    w_pair = win.get("weights", [0.65, 0.35])
    w_y, w_r = float(w_pair[0]), float(w_pair[1])
    iou_thr = float(win.get("iou_thr", 0.60))
    print(f"Building Dual-Teacher Consensus pseudo-labels (YOLO w={w_y} + RT-DETR@{rt_imgsz} w={w_r}, iou={iou_thr})...")

    # Teacher 1: V4 YOLO26l + TTA
    t1 = YOLO(str(V4_PT))
    yolo_map = {}
    img_shapes = {}
    for i in range(0, len(pseudo_imgs), 16):
        batch = pseudo_imgs[i:i + 16]
        res_list = t1.predict([str(p) for p in batch], imgsz=960, conf=0.25, augment=True, max_det=300, device=0, verbose=False)
        for p, r in zip(batch, res_list):
            h, w = r.orig_shape
            img_shapes[p.stem] = (float(w), float(h))
            if len(r.boxes) == 0:
                yolo_map[p.stem] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            else:
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                xyxy[:, [0, 2]] /= float(w)
                xyxy[:, [1, 3]] /= float(h)
                yolo_map[p.stem] = (np.clip(xyxy, 0.0, 1.0), r.boxes.conf.cpu().numpy().astype(np.float32), r.boxes.cls.cpu().numpy().astype(np.int64))
    del t1
    gc.collect()
    torch.cuda.empty_cache()

    # Teacher 2: RT-DETR-L
    t2 = RTDETR(str(RTDETR_PT))
    rt_map = {}
    for i in range(0, len(pseudo_imgs), 16):
        batch = pseudo_imgs[i:i + 16]
        res_list = t2.predict([str(p) for p in batch], imgsz=rt_imgsz, conf=0.25, half=False, max_det=300, device=0, verbose=False)
        for p, r in zip(batch, res_list):
            h, w = r.orig_shape
            if len(r.boxes) == 0:
                rt_map[p.stem] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            else:
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                xyxy[:, [0, 2]] /= float(w)
                xyxy[:, [1, 3]] /= float(h)
                rt_map[p.stem] = (np.clip(xyxy, 0.0, 1.0), r.boxes.conf.cpu().numpy().astype(np.float32), r.boxes.cls.cpu().numpy().astype(np.int64))
    del t2
    gc.collect()
    torch.cuda.empty_cache()

    # Fuse & gate
    non_empty_pseudo = []
    cls_counts = Counter()
    dual_total = solo_total = 0
    for p in pseudo_imgs:
        w_img, h_img = img_shapes[p.stem]
        yb, ys, yl = yolo_map[p.stem]
        rb, rs, rl = rt_map[p.stem]
        kept_boxes, kept_cls, d_cnt, s_cnt = consensus_wbf_per_image(yb, ys, yl, rb, rs, rl, w_y, w_r, iou_thr, w_img, h_img)
        dual_total += d_cnt
        solo_total += s_cnt
        lines = []
        for bx, cid in zip(kept_boxes, kept_cls):
            xc = max(0.0, min(1.0, float(bx[0] + bx[2]) * 0.5))
            yc = max(0.0, min(1.0, float(bx[1] + bx[3]) * 0.5))
            bw = max(0.0, min(1.0, float(bx[2] - bx[0])))
            bh = max(0.0, min(1.0, float(bx[3] - bx[1])))
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            cls_counts[CLASSES[cid]] += 1
        (DS_V5 / "labels" / "train_pseudo" / f"{p.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        if lines:
            non_empty_pseudo.append(p.as_posix())

    total_boxes = dual_total + solo_total
    assert total_boxes >= 1500, f"Consensus produced too few boxes: {total_boxes}"

    gt_bal_paths = []
    for lbl_p in sorted((DS_V5 / "labels" / "train").glob("*.txt")):
        cids = {int(l.split()[0]) for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        reps = 8 if 5 in cids else (2 if (6 in cids or 1 in cids) else 1)
        gt_bal_paths.extend([(DS_V5 / "images" / "train" / f"{lbl_p.stem}.jpg").as_posix()] * reps)

    s1_paths = gt_bal_paths + non_empty_pseudo
    (DS_V5 / "train_s1_consensus.txt").write_text("\n".join(s1_paths) + "\n", encoding="utf-8")
    (DS_V5 / "train_s2_gt.txt").write_text("\n".join(gt_bal_paths) + "\n", encoding="utf-8")

    def write_yaml(p: Path, names_list, train_ref):
        p.write_text(
            f"path: {DS_V5.as_posix()}\ntrain: {train_ref}\nval: images/val\ntest: images/test\nnames:\n"
            + "\n".join(f"  {i}: {c}" for i, c in enumerate(names_list)) + "\n",
            encoding="utf-8",
        )

    write_yaml(yaml_s1_init, CLASSES_INIT, (DS_V5 / "train_s1_consensus.txt").as_posix())
    write_yaml(yaml_s2_init, CLASSES_INIT, (DS_V5 / "train_s2_gt.txt").as_posix())
    write_yaml(yaml_m32, CLASSES, "images/train")

    meta = {
        "gt_train_imgs": len(gt_imgs),
        "gt_balanced_entries": len(gt_bal_paths),
        "pseudo_total_imgs": len(pseudo_imgs),
        "pseudo_nonempty_imgs": len(non_empty_pseudo),
        "consensus_total_boxes": total_boxes,
        "dual_consensus_boxes": dual_total,
        "solo_highconf_boxes": solo_total,
        "pseudo_classes": dict(cls_counts),
        "s1_total_entries": len(s1_paths),
        "teacher_weights": [w_y, w_r, iou_thr],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== V5 CONSENSUS DATASET BUILT ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return yaml_s1_init, yaml_s2_init, yaml_m32, meta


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


def make_soup(pt_a: Path, pt_b: Path, alpha: float, out_pt: Path):
    c1 = torch.load(pt_a, map_location="cpu", weights_only=False)
    c2 = torch.load(pt_b, map_location="cpu", weights_only=False)
    w1 = c1["ema"] if c1.get("ema") is not None else c1["model"]
    w2 = c2["ema"] if c2.get("ema") is not None else c2["model"]
    sd1, sd2 = w1.state_dict(), w2.state_dict()
    blended = {
        k: (alpha * sd2[k].float() + (1.0 - alpha) * sd1[k].float()).to(sd2[k].dtype) if sd2[k].is_floating_point() else sd2[k]
        for k in sd2
    }
    c2["model"].load_state_dict(blended)
    c2["ema"] = None
    torch.save(c2, out_pt)
    rename_ckpt_to_m32(out_pt, out_pt)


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
    p, r = float(res.box.mp), float(res.box.mr)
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
    ext_dir = DS_V5 / "ext1000"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    verify_focaler_inner_ciou()
    if args.check_only:
        return

    t0 = time.time()
    yaml_s1_init, yaml_s2_init, yaml_m32, ds_meta = build_v5_dataset()
    install_focaler_inner_ciou()

    # Stage 1: Semi-Consensus ~4,000 imgs, freeze=10, Native Feature KD (dis=4.0), MuSGD, Focaler-Inner-CIoU
    s1_name = "V5_y26l_960_idea1_s1"
    s1_best = RUNS_V5 / s1_name / "weights" / "best.pt"
    s1_cfg = {"batch": 6, "multi_scale": 0.15, "distill_model": str(V4_PT), "dis": 4.0}
    if s1_best.exists():
        print(f"[REUSE] Stage 1 best found: {s1_best}")
    else:
        print("\n=== V5 STAGE 1 (Consensus Semi + Feature KD dis=4.0 + MuSGD + Focaler-Inner-CIoU) ===")
        try:
            YOLO(str(PILOT / "yolo26l.pt")).train(
                data=str(yaml_s1_init), imgsz=960, multi_scale=0.15, epochs=12, patience=5,
                batch=6, nbs=64, device=0, workers=0, cache=False,
                optimizer="MuSGD", lr0=0.005, lrf=0.05, momentum=0.90, cos_lr=True, warmup_epochs=2.0,
                freeze=10, distill_model=str(V4_PT), dis=4.0, mixup=0.10, erasing=0.20, close_mosaic=3, seed=42,
                project=str(RUNS_V5), name=s1_name, exist_ok=True, plots=True, verbose=False,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("[WARN] Stage 1 CUDA OOM, retrying with batch=4, multi_scale=0.10...")
                torch.cuda.empty_cache()
                s1_cfg.update({"batch": 4, "multi_scale": 0.10})
                YOLO(str(PILOT / "yolo26l.pt")).train(
                    data=str(yaml_s1_init), imgsz=960, multi_scale=0.10, epochs=12, patience=5,
                    batch=4, nbs=64, device=0, workers=0, cache=False,
                    optimizer="MuSGD", lr0=0.005, lrf=0.05, momentum=0.90, cos_lr=True, warmup_epochs=2.0,
                    freeze=10, distill_model=str(V4_PT), dis=4.0, mixup=0.10, erasing=0.20, close_mosaic=3, seed=42,
                    project=str(RUNS_V5), name=s1_name, exist_ok=True, plots=True, verbose=False,
                )
            else:
                raise
    s1_m32 = RUNS_V5 / s1_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s1_best, s1_m32)

    # Stage 2: Pure 3,155 GT ONLY, freeze=0, gentle Feature KD (dis=2.0), MuSGD, Focaler-Inner-CIoU
    s2_name = "V5_y26l_960_idea1_s2"
    s2_best = RUNS_V5 / s2_name / "weights" / "best.pt"
    s2_cfg = {"batch": 4, "multi_scale": 0.10, "distill_model": str(V4_PT), "dis": 2.0}
    if s2_best.exists():
        print(f"[REUSE] Stage 2 best found: {s2_best}")
    else:
        print("\n=== V5 STAGE 2 (Pure 3,155 GT + Feature KD dis=2.0 + freeze=0 + MuSGD + Focaler-Inner-CIoU) ===")
        for attempt_idx, (ms_v, dm_v) in enumerate([(0.10, str(V4_PT)), (0.0, str(V4_PT)), (0.10, None)]):
            try:
                s2_cfg.update({"multi_scale": ms_v, "distill_model": dm_v, "dis": 2.0 if dm_v else 0.0})
                kw = dict(
                    data=str(yaml_s2_init), imgsz=960, multi_scale=ms_v, epochs=18, patience=6,
                    batch=4, nbs=64, device=0, workers=0, cache=False,
                    optimizer="MuSGD", lr0=0.0015, lrf=0.05, momentum=0.90, cos_lr=True, warmup_epochs=1.0,
                    freeze=0, mixup=0.08, erasing=0.15, close_mosaic=8, seed=42,
                    project=str(RUNS_V5), name=s2_name, exist_ok=True, plots=True, verbose=False,
                )
                if dm_v is not None:
                    kw["distill_model"] = dm_v
                    kw["dis"] = 2.0
                YOLO(str(s1_best)).train(**kw)
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and attempt_idx < 2:
                    print(f"[WARN] Stage 2 OOM on attempt {attempt_idx+1} (ms={ms_v}, kd={dm_v is not None}), falling back...")
                    torch.cuda.empty_cache()
                    continue
                raise
    s2_m32 = RUNS_V5 / s2_name / "weights" / "best_m32.pt"
    rename_ckpt_to_m32(s2_best, s2_m32)

    # Within-V5 Soup + Cross-Run Soup (V4 + V5) on Val_300
    print("\n=== WITHIN-V5 SOUP SELECTION (Val_300) ===")
    v5_cands = [("v5_s1", s1_m32), ("v5_s2", s2_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp = RUNS_V5 / f"V5_soup{int(alpha * 100)}.pt"
        make_soup(s1_best, s2_best, alpha, sp)
        v5_cands.append((f"v5_soup{int(alpha * 100)}", sp))

    within_scores = {}
    st_name, st_pt, st_map = None, None, -1.0
    for cname, cpt in v5_cands:
        res = YOLO(str(cpt)).val(data=str(yaml_m32), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        within_scores[cname] = {k: met[k] for k in ("mAP50_95", "mAP50", "precision", "recall", "f1")}
        print(f"  {cname:<12} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        if met["mAP50_95"] > st_map:
            st_map, st_name, st_pt = met["mAP50_95"], cname, cpt
    shutil.copy2(st_pt, V5_STANDALONE_PT)
    print(f"  >>> V5 STANDALONE WINNER: {st_name} ({st_map:.4f}) -> {V5_STANDALONE_PT.name}")

    print("\n=== CROSS-RUN SOUP (V4 + V5) ON Val_300 ===")
    cross_cands = [("V4_baseline", V4_PT), ("V5_standalone", V5_STANDALONE_PT)]
    for alpha in (0.3, 0.5, 0.7):
        cp = RUNS_V5 / f"V4_V5_cross_soup{int(alpha * 100)}.pt"
        make_soup(V4_PT, V5_STANDALONE_PT, alpha, cp)
        cross_cands.append((f"v4_v5_soup{int(alpha * 100)}", cp))

    cross_scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    for cname, cpt in cross_cands:
        res = YOLO(str(cpt)).val(data=str(yaml_m32), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        cross_scores[cname] = {k: met[k] for k in ("mAP50_95", "mAP50", "precision", "recall", "f1")}
        print(f"  {cname:<15} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt
    shutil.copy2(best_pt, V5_BEST_PT)
    rename_ckpt_to_m32(V5_BEST_PT, V5_BEST_PT)
    print(f"  >>> V5 OVERALL WINNER: {best_name} ({best_map:.4f}) -> {V5_BEST_PT.name}")

    # Phase 4: Locked Evaluation
    print("\n=== FULL LOCKED EVALUATION (V5 IDEA 1) ===")
    y_ext10, d_ext = build_ext1000_eval()
    eval_models = [("V5_standalone", V5_STANDALONE_PT, False)]
    if best_name != "V5_standalone":
        eval_models.append(("V5_best", V5_BEST_PT, False))
    eval_models.append(("V5_best_TTA", V5_BEST_PT, True))

    eval_out = {}
    for mname, wpt, tta in eval_models:
        m = YOLO(str(wpt))
        eval_out[mname] = {}
        for sp_key, y10, sp_arg in [("val_300", yaml_m32, "val"), ("test_300", yaml_m32, "test"), ("ext1000", y_ext10, "val")]:
            res = m.val(data=str(y10), split=sp_arg, imgsz=960, batch=8 if not tta else 4, workers=0, device=0, augment=tta, plots=False, verbose=False)
            met = extract_metrics(res)
            eval_out[mname][sp_key] = met
            print(f"  {mname:<14} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f} | {met['speed_ms']:.1f}ms")

    # Bonus WBF (V5_best + RT-DETR-L) if V5_best beats V4_best on Val_300
    v4_val_score = cross_scores["V4_baseline"]["mAP50_95"]
    if best_map > v4_val_score:
        print("\n=== BONUS: WBF ENSEMBLE (V5_best + RT-DETR-L) ===")
        rep_b = json.loads(REPORT_B.read_text(encoding="utf-8"))
        rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))
        win = rep_b.get("wbf_winner", {})
        w_pair = win.get("weights", [0.65, 0.35])
        w_y, w_r, iou_thr = float(w_pair[0]), float(w_pair[1]), float(win.get("iou_thr", 0.60))

        m_y = YOLO(str(V5_BEST_PT))
        m_r = RTDETR(str(RTDETR_PT))
        wbf_out = {}
        for sp_key, y_path, sp_arg, img_dir, lbl_dir in [
            ("val_300", yaml_m32, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
            ("test_300", yaml_m32, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
            ("ext1000", y_ext10, "val", d_ext / "images", d_ext / "labels"),
        ]:
            imgs = sorted(img_dir.glob("*.jpg"))
            stems = [p.stem for p in imgs]
            gts = load_gt_labels(lbl_dir, stems)
            yp, y_met = val_and_collect_predictions(m_y, y_path, sp_arg, 960, stems, is_rtdetr=False)
            rp, r_met = val_and_collect_predictions(m_r, y_path, sp_arg, rt_imgsz, stems, is_rtdetr=True)
            fused = {}
            tw0 = time.time()
            for st in stems:
                yb, ys, yl = yp[st]
                rb, rs, rl = rp[st]
                fused[st] = wbf_per_image([yb, rb], [ys, rs], [yl, rl], [w_y, w_r], iou_thr=iou_thr)
            wbf_ms = (time.time() - tw0) * 1000.0 / len(stems)
            met = evaluate_predictions_dict(fused, gts, y_met["speed_ms"] + r_met["speed_ms"] + wbf_ms)
            wbf_out[sp_key] = met
            print(f"  WBF(V5+RT)   | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | P={met['precision']:.4f} | R={met['recall']:.4f} | {met['speed_ms']:.1f}ms")
        eval_out["WBF_V5_RTDETR"] = wbf_out

    if d_ext.exists():
        shutil.rmtree(d_ext)

    report = {
        "total_elapsed_sec": round(time.time() - t0, 1),
        "dataset": ds_meta,
        "training": {
            "loss_patch": "Focaler-Inner-CIoU (ratio=0.75, d=0.0, u=0.95)",
            "s1_cfg": s1_cfg,
            "s2_cfg": s2_cfg,
            "within_v5_winner": st_name,
            "within_v5_val300": within_scores,
            "cross_run_winner": best_name,
            "cross_run_val300": cross_scores,
        },
        "evaluation": eval_out,
        "weights": {
            "v5_standalone": str(V5_STANDALONE_PT),
            "v5_best": str(V5_BEST_PT),
        },
    }
    REPORT_V5.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== V5 IDEA 1 COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_V5} ===")


if __name__ == "__main__":
    main()
