"""M32 Bundle B (V8b): ACSL (CVPR 2021) Freeze=11 + Light Copy-Paste Unfrozen Mosaic (freeze=0, KD=2.5) + Master Leaderboard."""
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
import torch.nn.functional as F
from ultralytics import RTDETR, YOLO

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
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
    wbf_per_image,
)
from run_v5_idea1 import extract_metrics, make_soup, rename_ckpt_to_m32
from run_v6_decoupled_ltod import patch_v8_cls_loss
from run_v7_sam_copypaste import freeze_backbone_11_bn, read_yolo_labels_px

DS_V5 = PILOT / "v5_dataset"
DS_V7_BANK = PILOT / "v7_copypaste_dataset" / "mask_bank"
DS_V8 = PILOT / "v8_lightcp_dataset"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
YAML_GT = DS_V5 / "m32_v6_decoupled_gt.yaml"
RUNS_V8 = PILOT / "runs_v8"
V8_BEST_PT = PILOT / "M32_V8_best_yolo26.pt"
REPORT_V8B = PILOT / "v8b_training_report.json"

LIGHT_CP_PROBS = [
    ("rider_bike", 0.45),
    ("rider_moto", 0.30),
    ("moto_solo", 0.25),
]


class ACSLLoss(nn.Module):
    """Adaptive Class Suppression Loss (Wang et al., CVPR 2021) for BCE/sigmoid dense detection."""

    def __init__(
        self,
        num_classes: int = 10,
        xi: float = 0.15,
        rare_cids: tuple[int, ...] = (1, 5, 6, 7),
        pos_boost: float = 1.5,
        neg_supp_w: float = 0.05,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.xi = xi
        self.pos_boost = pos_boost
        self.neg_supp_w = neg_supp_w
        rare = torch.zeros(num_classes, dtype=torch.bool, device=device)
        for cid in rare_cids:
            rare[cid] = True
        self.register_buffer("rare_mask", rare.view(1, 1, num_classes))

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        if self.rare_mask.device != pred_scores.device:
            self.rare_mask = self.rare_mask.to(pred_scores.device)

        pred_f = pred_scores.float()
        targ_f = target_scores.float()
        bce = F.binary_cross_entropy_with_logits(pred_f, targ_f, reduction="none")

        with torch.no_grad():
            pos_mask = targ_f > 0
            p = pred_f.sigmoid()
            neg_w = torch.where(
                self.rare_mask & (p < self.xi),
                torch.full_like(p, self.neg_supp_w),
                torch.ones_like(p),
            )
            pos_w = torch.where(
                self.rare_mask,
                torch.full_like(p, self.pos_boost),
                torch.ones_like(p),
            )
            weights = torch.where(pos_mask, pos_w, neg_w)

        return bce * weights


def run_acsl_unit_check():
    """CPU unit check verifying ACSLLoss shape, gradients, and easy vs hard rare-negative weighting."""
    torch.manual_seed(42)
    pred = torch.zeros(2, 16, 10, requires_grad=True)
    with torch.no_grad():
        # Rare class cid=1 (rider): easy neg p~0.02 vs hard neg p~0.40
        pred[0, 0, 1] = -3.8918  # sigmoid = 0.02 < 0.15
        pred[0, 1, 1] = -0.4055  # sigmoid = 0.40 >= 0.15
        pred[0, 2, 1] = 1.0      # rare positive
    targ = torch.zeros(2, 16, 10)
    targ[0, 2, 1] = 0.90
    targ[1, 0, 2] = 0.85

    acsl = ACSLLoss(num_classes=10, xi=0.15, rare_cids=(1, 5, 6, 7), pos_boost=1.5, device="cpu")
    out = acsl(pred, targ)
    assert out.shape == (2, 16, 10), f"Shape mismatch: {out.shape}"
    assert torch.isfinite(out).all(), "Non-finite ACSL output"
    out.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all(), "Non-finite ACSL grad"

    raw_bce = F.binary_cross_entropy_with_logits(pred.detach(), targ, reduction="none")
    w_easy = float(out[0, 0, 1].detach() / raw_bce[0, 0, 1])
    w_hard = float(out[0, 1, 1].detach() / raw_bce[0, 1, 1])
    w_pos = float(out[0, 2, 1].detach() / raw_bce[0, 2, 1])
    assert abs(w_easy - 0.05) < 1e-4, f"Expected easy rare neg weight 0.05, got {w_easy}"
    assert abs(w_hard - 1.00) < 1e-4, f"Expected hard rare neg weight 1.00, got {w_hard}"
    assert abs(w_pos - 1.50) < 1e-4, f"Expected rare pos weight 1.50, got {w_pos}"
    print(f"  [PASS] Unit check ACSL: shape={tuple(out.shape)}, w_easy_neg={w_easy:.3f}, w_hard_neg={w_hard:.3f}, w_rare_pos={w_pos:.3f}")


def build_light_copypaste_dataset():
    """Synthesize 150 clean road-grounded Light Copy-Paste images (1 unit/img, max 3x reuse, no bike_solo)."""
    cp_img_dir = DS_V8 / "images" / "train_cp"
    cp_lbl_dir = DS_V8 / "labels" / "train_cp"
    train_txt = DS_V8 / "train_v8_lightcp.txt"
    yaml_v8 = DS_V8 / "m32_v8_lightcp.yaml"
    meta_p = DS_V8 / "lightcp_meta.json"

    if meta_p.exists() and train_txt.exists() and yaml_v8.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("num_synth_imgs", 0) >= 145:
            print(f"[REUSE] Found Light Copy-Paste dataset ({meta['num_synth_imgs']} cp imgs) at {DS_V8}")
            return yaml_v8, meta

    for d in (cp_img_dir, cp_lbl_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    bank_meta = json.loads((DS_V7_BANK / "bank_meta.json").read_text(encoding="utf-8"))
    unit_crops = {}
    units_by_kind = {k: [] for k, _ in LIGHT_CP_PROBS}
    for u in bank_meta["units"]:
        kind = u["kind"]
        if kind not in units_by_kind:
            continue
        if not (0.22 <= u["fill_ratio"] <= 0.75) or min(u["w"], u["h"]) < 36 or u["src_y_bottom_norm"] < 0.55:
            continue
        crop = cv2.imread(str(DS_V7_BANK / u["png"]), cv2.IMREAD_UNCHANGED)
        if crop is None or crop.shape[2] < 4:
            continue
        uh, uw = crop.shape[:2]
        alpha_ch = crop[:, :, 3]
        border_mask = np.zeros((uh, uw), dtype=bool)
        border_mask[:2, :] = True
        border_mask[-2:, :] = True
        border_mask[:, :2] = True
        border_mask[:, -2:] = True
        if float(np.mean(alpha_ch[border_mask] > 128)) > 0.65:
            continue
        unit_crops[u["png"]] = crop
        units_by_kind[kind].append(u)

    filtered_counts = {k: len(v) for k, v in units_by_kind.items()}
    print(f"[LIGHT CP] Filtered bank units: {filtered_counts}")

    lines = [l.strip() for l in (DS_V5 / "train_s2_gt.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    unique_train_imgs = [Path(p) for p in dict.fromkeys(lines)]
    lbl_dir_v5 = DS_V5 / "labels" / "train"

    rng = random.Random(108)
    clean_dst, other_dst = [], []
    for img_p in unique_train_imgs:
        boxes = read_yolo_labels_px(lbl_dir_v5 / f"{img_p.stem}.txt", 1280, 720)
        if any(b[0] in (1, 5, 6, 7) for b in boxes):
            other_dst.append((img_p, boxes))
        else:
            clean_dst.append((img_p, boxes))
    rng.shuffle(clean_dst)
    rng.shuffle(other_dst)
    dst_pool = (clean_dst + other_dst)[:200]  # extra pool in case of skips, stop at 150 images

    kinds = [k for k, _ in LIGHT_CP_PROBS]
    weights = [w for _, w in LIGHT_CP_PROBS]
    use_counts = Counter()
    added_counts = Counter()
    synth_paths = []

    for idx, (dst_img_p, existing_boxes) in enumerate(dst_pool):
        if len(synth_paths) >= 150:
            break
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

        for _try_u in range(6):
            kind = rng.choices(kinds, weights=weights, k=1)[0]
            avail = [u for u in units_by_kind[kind] if use_counts[u["png"]] < 3]
            if not avail:
                avail = [u for k2 in kinds for u in units_by_kind[k2] if use_counts[u["png"]] < 3]
            if not avail:
                break
            luma_ok = [u for u in avail if abs(u["src_luma"] - dst_luma) <= 45.0]
            pool = luma_ok if luma_ok else sorted(avail, key=lambda u: abs(u["src_luma"] - dst_luma))[: max(5, len(avail) // 3)]
            u = rng.choice(pool)
            crop = unit_crops[u["png"]]
            uh, uw = crop.shape[:2]
            do_flip = rng.random() < 0.5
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

            placed = False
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
                    if (inter / max(1.0, u_area + o_area - inter)) > 0.05 or (inter / min(u_area, o_area)) > 0.15:
                        conflict = True
                        break
                if not conflict:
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

                    use_counts[u["png"]] += 1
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
        out_name = f"lcp_{len(synth_paths):04d}_{dst_img_p.stem}"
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

    max_reuse = max(use_counts.values()) if use_counts else 0
    assert len(synth_paths) >= 145, f"Too few light CP images: {len(synth_paths)}"
    assert max_reuse <= 3, f"Max reuse exceeded 3: {max_reuse}"

    combined = lines + synth_paths
    train_txt.write_text("\n".join(combined) + "\n", encoding="utf-8")
    yaml_text = (
        f"path: {DS_V8.as_posix()}\n"
        f"train: {train_txt.as_posix()}\n"
        f"val: {(DS_V5 / 'images' / 'val').as_posix()}\n"
        f"test: {(DS_V5 / 'images' / 'test').as_posix()}\n"
        "names:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        + "\n"
    )
    yaml_v8.write_text(yaml_text, encoding="utf-8")
    meta = {
        "num_synth_imgs": len(synth_paths),
        "total_entries": len(combined),
        "max_cutout_reuse": max_reuse,
        "added_boxes": dict(added_counts),
        "filtered_bank": filtered_counts,
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[LIGHT CP DONE] {len(synth_paths)} imgs (max_reuse={max_reuse}) -> added={dict(added_counts)} | total={len(combined)}")
    return yaml_v8, meta


def ensure_gt_yaml():
    if not YAML_GT.exists():
        content = (
            f"path: {DS_V5.as_posix()}\n"
            f"train: {(DS_V5 / 'train_s2_gt.txt').as_posix()}\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
            + "\n"
        )
        YAML_GT.write_text(content, encoding="utf-8")


def train_or_resume_acsl():
    run_name = "V8_ACSL_Neck"
    best_pt = RUNS_V8 / run_name / "weights" / "best.pt"
    last_pt = RUNS_V8 / run_name / "weights" / "last.pt"
    resume_ep = int(torch.load(last_pt, map_location="cpu", weights_only=False).get("epoch", -1)) if last_pt.exists() else -1

    if best_pt.exists() and resume_ep < 0:
        print(f"[REUSE] Completed {run_name}: {best_pt}")
        return best_pt

    loss_fn = lambda dev: ACSLLoss(num_classes=len(CLASSES), xi=0.15, rare_cids=(1, 5, 6, 7), pos_boost=1.5, device=dev)
    with patch_v8_cls_loss(loss_fn):
        if last_pt.exists() and resume_ep >= 0:
            print(f"\n=== RESUME {run_name} from epoch {resume_ep + 1}/6 ===")
            m = YOLO(str(last_pt))
            m.add_callback("on_train_epoch_start", freeze_backbone_11_bn)
            m.add_callback("on_train_batch_start", freeze_backbone_11_bn)
            m.train(resume=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
            return best_pt

        print(f"\n=== TRAINING {run_name} (ACSL CVPR21 + freeze=11 on pure GT) ===")
        for batch_sz, wrk in [(6, 2), (4, 2), (4, 0)]:
            try:
                m = YOLO(str(V5_BEST_PT))
                m.add_callback("on_train_epoch_start", freeze_backbone_11_bn)
                m.add_callback("on_train_batch_start", freeze_backbone_11_bn)
                m.train(
                    data=str(YAML_GT),
                    imgsz=960,
                    epochs=6,
                    patience=4,
                    batch=batch_sz,
                    nbs=64,
                    device=0,
                    workers=wrk,
                    cache=False,
                    seed=42,
                    freeze=11,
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
                    project=str(RUNS_V8),
                    name=run_name,
                    exist_ok=True,
                    plots=True,
                    verbose=False,
                )
                del m
                gc.collect()
                torch.cuda.empty_cache()
                return best_pt
            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" in msg or "multiprocessing" in msg or "spawn" in msg:
                    print(f"[WARN] {run_name} retry from batch={batch_sz}, workers={wrk}: {e}")
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                raise
    return best_pt


def train_or_resume_lightcp(yaml_v8: Path):
    run_name = "V8_LightCP_Unfrozen_Mosaic"
    best_pt = RUNS_V8 / run_name / "weights" / "best.pt"
    last_pt = RUNS_V8 / run_name / "weights" / "last.pt"
    resume_ep = int(torch.load(last_pt, map_location="cpu", weights_only=False).get("epoch", -1)) if last_pt.exists() else -1

    if best_pt.exists() and resume_ep < 0:
        print(f"[REUSE] Completed {run_name}: {best_pt}")
        return best_pt

    if last_pt.exists() and resume_ep >= 0:
        print(f"\n=== RESUME {run_name} from epoch {resume_ep + 1}/8 ===")
        m = YOLO(str(last_pt))
        m.train(resume=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return best_pt

    print(f"\n=== TRAINING {run_name} (freeze=0 + mosaic=0.5 + Feature KD dis=2.5 + 150 LightCP) ===")
    for wrk in (2, 0):
        try:
            m = YOLO(str(V5_BEST_PT))
            m.train(
                data=str(yaml_v8),
                imgsz=960,
                epochs=8,
                patience=4,
                batch=4,
                nbs=64,
                device=0,
                workers=wrk,
                cache=False,
                seed=42,
                freeze=0,
                distill_model=str(V5_BEST_PT),
                dis=2.5,
                optimizer="AdamW",
                lr0=0.0001,
                lrf=0.05,
                cos_lr=True,
                warmup_epochs=0.0,
                warmup_bias_lr=0.0001,
                mosaic=0.5,
                close_mosaic=3,
                mixup=0.0,
                erasing=0.10,
                scale=0.3,
                fliplr=0.5,
                project=str(RUNS_V8),
                name=run_name,
                exist_ok=True,
                plots=True,
                verbose=False,
            )
            del m
            gc.collect()
            torch.cuda.empty_cache()
            return best_pt
        except RuntimeError as e:
            msg = str(e).lower()
            if ("multiprocessing" in msg or "spawn" in msg) and wrk == 2:
                print(f"[WARN] {run_name} workers=2 failed ({e}), retrying workers=0...")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise
    return best_pt


def select_wise_ft_soup(tag: str, run_best_pt: Path):
    raw_m32 = RUNS_V8 / f"{tag}_raw_m32.pt"
    rename_ckpt_to_m32(run_best_pt, raw_m32)
    cands = [(f"{tag}_raw", 1.0, raw_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp = RUNS_V8 / f"{tag}_soup{int(alpha * 100)}.pt"
        make_soup(V5_BEST_PT, raw_m32, alpha, sp)
        cands.append((f"{tag}_soup{int(alpha * 100)}", alpha, sp))

    scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    print(f"\n=== WiSE-FT SOUP SELECTION [{tag}] ON Val_300 ===")
    for cname, alpha, cpt in cands:
        m = YOLO(str(cpt))
        res = m.val(data=str(YAML_GT), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        scores[cname] = {
            "alpha": alpha,
            "mAP50_95": met["mAP50_95"],
            "mAP50": met["mAP50"],
            "f1": met["f1"],
            "weak_per_class": {c: met["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in WEAK_CLASSES},
        }
        wk = scores[cname]["weak_per_class"]
        print(
            f"  {cname:<18} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | "
            f"rid={wk['rider']:.4f} trn={wk['train']:.4f} mot={wk['motorcycle']:.4f} bic={wk['bicycle']:.4f}"
        )
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt
    return best_name, best_pt, best_map, scores


def print_master_leaderboard(v8_eval: dict):
    """Aggregate and print unified leaderboard across V5, V6, V7, V8a, V8b."""
    rows = []

    def add_row(label: str, ev_sp_dict: dict, op_dict: dict | None = None):
        v = ev_sp_dict.get("val_300", {})
        t = ev_sp_dict.get("test_300", {})
        e = ev_sp_dict.get("ext1000", {})
        pc_t = t.get("per_class", {})
        f1_t = op_dict["test_300"]["at_tuned_thr"]["macro_f1"] if op_dict and "test_300" in op_dict else t.get("f1", 0.0)
        rows.append((label, v.get("mAP50_95", 0.0), t.get("mAP50_95", 0.0), e.get("mAP50_95", 0.0),
                     pc_t.get("rider", {}).get("mAP50_95", 0.0),
                     pc_t.get("train", {}).get("mAP50_95", 0.0),
                     pc_t.get("motorcycle", {}).get("mAP50_95", 0.0),
                     pc_t.get("bicycle", {}).get("mAP50_95", 0.0),
                     f1_t))

    r_v5 = json.loads((PILOT / "v5_idea1_report.json").read_text(encoding="utf-8"))
    add_row("V5_best (baseline)", r_v5["evaluation"]["V5_best"])
    add_row("WBF_V5_RTDETR", r_v5["evaluation"]["WBF_V5_RTDETR"])

    r_nor = json.loads((PILOT / "norcal_wbf_report.json").read_text(encoding="utf-8"))
    add_row("PerClass_WBF_reg@thr", r_nor["evaluation"]["PerClass_WBF_reg_combo"], r_nor["operating_point"]["PerClass_WBF_reg_combo"])

    r_v6 = json.loads((PILOT / "v6_decoupled_ltod_report.json").read_text(encoding="utf-8"))
    add_row("V6_EQLv2_soup50", r_v6["evaluation"]["V6_EQLv2_win"])
    add_row("V6_EFL_soup50", r_v6["evaluation"]["V6_EFL_win"])
    add_row("WBF_V6_RTDETR", r_v6["evaluation"]["WBF_V6_RTDETR"])

    r_v7 = json.loads((PILOT / "v7_copypaste_report.json").read_text(encoding="utf-8"))
    add_row("V7_SAM_CopyPaste594", r_v7["evaluation"]["V7_best"])

    r_v8a = json.loads((PILOT / "v8a_zero_retrain_report.json").read_text(encoding="utf-8"))
    add_row("V5_best@per_cls_thr", r_v8a["evaluation"]["V5_best"], r_v8a["operating_point"]["V5_best"])
    add_row("V5_V0_mb25@per_cls_thr", r_v8a["evaluation"]["V5_V0_mb25"], r_v8a["operating_point"]["V5_V0_mb25"])

    for k in ("V8_ACSL_win", "V8_LightCP_win", "WBF_V8_RTDETR"):
        if k in v8_eval:
            add_row(k, v8_eval[k])

    print("\n==================== UNIFIED MASTER LEADERBOARD ====================")
    print(f"{'Method':<24} | {'Val':>6} | {'Test':>6} | {'ext1k':>6} | {'rid_T':>6} | {'trn_T':>6} | {'mot_T':>6} | {'bic_T':>6} | {'F1_T':>6}")
    print("-" * 92)
    for r in rows:
        print(f"{r[0]:<24} | {r[1]:>6.4f} | {r[2]:>6.4f} | {r[3]:>6.4f} | {r[4]:>6.4f} | {r[5]:>6.4f} | {r[6]:>6.4f} | {r[7]:>6.4f} | {r[8]:>6.4f}")
    return [
        {
            "method": r[0], "val_map50_95": r[1], "test_map50_95": r[2], "ext1000_map50_95": r[3],
            "test_rider": r[4], "test_train": r[5], "test_motorcycle": r[6], "test_bicycle": r[7], "test_f1": r[8],
        }
        for r in rows
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print("\n=== UNIT CHECKS (CPU) ===")
    run_acsl_unit_check()
    if args.check_only:
        return

    RUNS_V8.mkdir(parents=True, exist_ok=True)
    ensure_gt_yaml()
    yaml_v8, lightcp_meta = build_light_copypaste_dataset()

    acsl_best_pt = train_or_resume_acsl()
    lcp_best_pt = train_or_resume_lightcp(yaml_v8)

    acsl_name, acsl_win_pt, acsl_map, acsl_soups = select_wise_ft_soup("V8_ACSL", acsl_best_pt)
    lcp_name, lcp_win_pt, lcp_map, lcp_soups = select_wise_ft_soup("V8_LightCP", lcp_best_pt)

    if lcp_map >= acsl_map:
        v8_best_name, v8_best_src, v8_best_map = lcp_name, lcp_win_pt, lcp_map
    else:
        v8_best_name, v8_best_src, v8_best_map = acsl_name, acsl_win_pt, acsl_map

    shutil.copy2(v8_best_src, V8_BEST_PT)
    rename_ckpt_to_m32(V8_BEST_PT, V8_BEST_PT)
    print(f"\n>>> OVERALL V8 WINNER: {v8_best_name} (Val_300={v8_best_map:.4f}) -> {V8_BEST_PT.name}")

    ext_dir = None
    try:
        y_ext10, ext_dir = build_ext1000_tmp()
        splits = [
            ("val_300", YAML_GT, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
            ("test_300", YAML_GT, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
            ("ext1000", y_ext10, "val", ext_dir / "images", ext_dir / "labels"),
        ]
        stems_by_split, gts_by_split = {}, {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_split[sp_key] = stems
            gts_by_split[sp_key] = load_gt_labels(lbl_dir, stems)

        eval_out = {}
        val_preds_cm = {}
        v8_win_preds, v8_win_speed = {}, {}

        eval_targets = [
            ("V5_best", V5_BEST_PT),
            ("V8_ACSL_win", acsl_win_pt),
            ("V8_LightCP_win", lcp_win_pt),
        ]
        print("\n=== LOCKED FINAL EVALUATION (Val_300 / Test_300 / ext1000) ===")
        for mname, wpt in eval_targets:
            m = YOLO(str(wpt))
            eval_out[mname] = {}
            is_v8_win = (mname == "V8_LightCP_win" and v8_best_name == lcp_name) or (
                mname == "V8_ACSL_win" and v8_best_name == acsl_name
            )
            for sp_key, y_path, sp_arg, _, _ in splits:
                if sp_key == "val_300" or is_v8_win:
                    preds_sp, met = val_and_collect_predictions(m, y_path, sp_arg, 960, stems_by_split[sp_key], is_rtdetr=False)
                    if sp_key == "val_300":
                        val_preds_cm[mname] = preds_sp
                    if is_v8_win:
                        v8_win_preds[sp_key] = preds_sp
                        v8_win_speed[sp_key] = met["speed_ms"]
                else:
                    res = m.val(data=str(y_path), split=sp_arg, imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
                    met = extract_metrics(res)
                eval_out[mname][sp_key] = met
                print(f"  {mname:<15} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
            del m
            gc.collect()
            torch.cuda.empty_cache()

        print("\n=== WBF ENSEMBLE (V8_best + RT-DETR-L @ 0.8/0.2, iou=0.65) ===")
        rep_b = json.loads((PILOT / "plan_b_rtdetr_wbf_report.json").read_text(encoding="utf-8"))
        rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))
        m_r = RTDETR(str(RTDETR_PT))
        wbf_out = {}
        for sp_key, y_path, sp_arg, _, _ in splits:
            stems = stems_by_split[sp_key]
            rp, rm = val_and_collect_predictions(m_r, y_path, sp_arg, rt_imgsz, stems, is_rtdetr=True)
            yp = v8_win_preds[sp_key]
            fused = {}
            tw0 = time.time()
            for st in stems:
                fused[st] = wbf_per_image([yp[st][0], rp[st][0]], [yp[st][1], rp[st][1]], [yp[st][2], rp[st][2]], [0.8, 0.2], iou_thr=0.65)
            wbf_ms = (time.time() - tw0) * 1000.0 / len(stems)
            met = evaluate_predictions_dict(fused, gts_by_split[sp_key], v8_win_speed[sp_key] + rm["speed_ms"] + wbf_ms)
            wbf_out[sp_key] = met
            print(f"  WBF_V8_RT       | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        del m_r
        gc.collect()
        torch.cuda.empty_cache()
        eval_out["WBF_V8_RTDETR"] = wbf_out

        v8_cm_key = "V8_LightCP_win" if v8_best_name == lcp_name else "V8_ACSL_win"
        cm_v5, anat_v5 = compute_confusion_matrix(val_preds_cm["V5_best"], gts_by_split["val_300"], conf_thr=0.25, iou_thr=0.50)
        cm_v8, anat_v8 = compute_confusion_matrix(val_preds_cm[v8_cm_key], gts_by_split["val_300"], conf_thr=0.25, iou_thr=0.50)
        print("\n=== VAL_300 WEAK-CLASS CONFUSION MATRIX DELTA (V5_best -> V8_best) ===")
        for cname in WEAK_CLASSES:
            a5, a8 = anat_v5[cname], anat_v8[cname]
            print(
                f"  {cname:<10} (GT={a5['gt_count']}): TP {a5['tp']}->{a8['tp']} | "
                f"FN {a5['fn_total']}->{a8['fn_total']} (miscls {a5['misclassified_as']}->{a8['misclassified_as']}) | "
                f"FP {a5['fp_total']}->{a8['fp_total']}"
            )

        leaderboard = print_master_leaderboard(eval_out)
        report = {
            "total_elapsed_sec": round(time.time() - t0, 1),
            "light_copypaste": lightcp_meta,
            "wise_ft_val300": {
                "ACSL": acsl_soups,
                "LightCP": lcp_soups,
                "acsl_winner": acsl_name,
                "lightcp_winner": lcp_name,
                "overall_v8_winner": v8_best_name,
            },
            "val300_confusion_matrix_delta": {
                "labels": CLASSES + ["BG"],
                "V5_best_cm": cm_v5.tolist(),
                "V8_best_cm": cm_v8.tolist(),
                "V5_best_weak": anat_v5,
                "V8_best_weak": anat_v8,
            },
            "evaluation": eval_out,
            "master_leaderboard": leaderboard,
            "weights": {
                "v8_acsl_winner": str(acsl_win_pt),
                "v8_lightcp_winner": str(lcp_win_pt),
                "v8_best": str(V8_BEST_PT),
            },
        }
        REPORT_V8B.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== BUNDLE B COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_V8B} ===")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)
            print(f"[CLEANUP] Removed {ext_dir}")


if __name__ == "__main__":
    main()
