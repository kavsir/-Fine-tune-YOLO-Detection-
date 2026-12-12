"""M32 Experiment 2 (V6): Decoupled Stage 2 Head Fine-Tuning (EQLv2 vs EFL) + WiSE-FT Head Soup."""
import argparse
import contextlib
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import ultralytics.utils.loss as ul_loss
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

from run_norcal_wbf_eval import (
    WEAK_CLASSES,
    build_ext1000_tmp,
    compute_confusion_matrix,
    compute_train_class_counts,
)
from run_plan_b_rtdetr_wbf import (
    CLASSES,
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
    wbf_per_image,
)
from run_v5_idea1 import extract_metrics, make_soup, rename_ckpt_to_m32

DS_V5 = PILOT / "v5_dataset"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
YAML_V6 = DS_V5 / "m32_v6_decoupled_gt.yaml"
RUNS_V6 = PILOT / "runs_v6_decoupled"
V6_BEST_PT = PILOT / "M32_V6_decoupled_best_yolo26.pt"
REPORT_V6 = PILOT / "v6_decoupled_ltod_report.json"

EXPECTED_DETECT_PARAMS = 2_814_036


class EQLv2SoftLoss(nn.Module):
    """Equalization Loss v2 (Tan et al., CVPR 2021) adapted for soft TAL targets with safety floor."""

    def __init__(
        self,
        train_counts: np.ndarray,
        num_classes: int = 10,
        gamma: float = 12.0,
        mu: float = 0.8,
        alpha: float = 2.0,
        w_neg_min: float = 0.25,
        momentum: float = 0.95,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.mu = mu
        self.alpha = alpha
        self.w_neg_min = w_neg_min
        self.momentum = momentum

        counts = torch.as_tensor(train_counts, dtype=torch.float32, device=device).clamp(min=1.0)
        self.register_buffer("pos_grad", counts / counts.max())
        self.register_buffer("neg_grad", torch.ones(num_classes, dtype=torch.float32, device=device))

    def _compute_weights(self):
        g = torch.clamp(self.pos_grad / (self.neg_grad + 1e-6), 0.0, 1.0)
        q = torch.sigmoid(self.gamma * (g - self.mu))
        w_neg = torch.clamp(q, min=self.w_neg_min)
        w_pos = 1.0 + self.alpha * (1.0 - q)
        return w_pos, w_neg

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        if self.pos_grad.device != pred_scores.device:
            self.pos_grad = self.pos_grad.to(pred_scores.device)
            self.neg_grad = self.neg_grad.to(pred_scores.device)

        pred_f = pred_scores.float()
        targ_f = target_scores.float()
        bce = F.binary_cross_entropy_with_logits(pred_f, targ_f, reduction="none")

        with torch.no_grad():
            pos_mask = targ_f > 0
            neg_mask = ~pos_mask
            if self.training and torch.is_grad_enabled():
                p = pred_f.sigmoid()
                batch_pos = ((targ_f - p).abs() * pos_mask).sum(dim=(0, 1))
                batch_neg = (p * neg_mask).sum(dim=(0, 1))
                present = pos_mask.any(dim=(0, 1))
                self.pos_grad = torch.where(
                    present,
                    self.momentum * self.pos_grad + (1.0 - self.momentum) * batch_pos,
                    self.pos_grad,
                )
                self.neg_grad = self.momentum * self.neg_grad + (1.0 - self.momentum) * batch_neg

            w_pos, w_neg = self._compute_weights()

        return torch.where(pos_mask, bce * w_pos.view(1, 1, -1), bce * w_neg.view(1, 1, -1))


class EqualizedFocalLoss(nn.Module):
    """Equalized Focal Loss (Li et al., CVPR 2022) adapted for soft TAL targets."""

    def __init__(
        self,
        train_counts: np.ndarray,
        num_classes: int = 10,
        gamma_b: float = 1.5,
        scale_factor: float = 2.5,
        momentum: float = 0.95,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gamma_b = gamma_b
        self.scale_factor = scale_factor
        self.momentum = momentum

        counts = torch.as_tensor(train_counts, dtype=torch.float32, device=device).clamp(min=1.0)
        self.register_buffer("pos_grad", counts / counts.max())
        self.register_buffer("neg_grad", torch.ones(num_classes, dtype=torch.float32, device=device))

    def _compute_gamma_and_weight(self):
        g = torch.clamp(self.pos_grad / (self.neg_grad + 1e-6), 0.0, 1.0)
        gamma_v = self.scale_factor * (1.0 - g)
        gamma_j = self.gamma_b + gamma_v
        w_j = gamma_j / self.gamma_b
        return gamma_j, w_j

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        if self.pos_grad.device != pred_scores.device:
            self.pos_grad = self.pos_grad.to(pred_scores.device)
            self.neg_grad = self.neg_grad.to(pred_scores.device)

        pred_f = pred_scores.float()
        targ_f = target_scores.float()
        bce = F.binary_cross_entropy_with_logits(pred_f, targ_f, reduction="none")

        with torch.no_grad():
            p = pred_f.sigmoid()
            pos_mask = targ_f > 0
            neg_mask = ~pos_mask
            if self.training and torch.is_grad_enabled():
                batch_pos = ((targ_f - p).abs() * pos_mask).sum(dim=(0, 1))
                batch_neg = (p * neg_mask).sum(dim=(0, 1))
                present = pos_mask.any(dim=(0, 1))
                self.pos_grad = torch.where(
                    present,
                    self.momentum * self.pos_grad + (1.0 - self.momentum) * batch_pos,
                    self.pos_grad,
                )
                self.neg_grad = self.momentum * self.neg_grad + (1.0 - self.momentum) * batch_neg

            gamma_j, w_j = self._compute_gamma_and_weight()
            mod_neg = w_j.view(1, 1, -1) * (p ** gamma_j.view(1, 1, -1))
            mod_pos = w_j.view(1, 1, -1) * ((targ_f - p).abs() ** self.gamma_b)

        return torch.where(pos_mask, mod_pos * bce, mod_neg * bce)


@contextlib.contextmanager
def patch_v8_cls_loss(loss_cls_factory):
    """Temporarily replace v8DetectionLoss.bce without altering site-packages."""
    orig_init = ul_loss.v8DetectionLoss.__init__

    def wrapped_init(self, model, tal_topk=10, tal_topk2=None):
        orig_init(self, model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bce = loss_cls_factory(self.device)

    ul_loss.v8DetectionLoss.__init__ = wrapped_init
    try:
        yield
    finally:
        ul_loss.v8DetectionLoss.__init__ = orig_init


def freeze_backbone_bn(trainer):
    """Keep frozen backbone+neck BatchNorm layers in eval() so running stats never drift."""
    for mod in trainer.model.model[:23].modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


def verify_trainable_head_params(trainer):
    """Verify freeze=23 leaves only the Detect head (2,814,036 params) trainable."""
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    assert trainable == EXPECTED_DETECT_PARAMS, (
        f"Expected {EXPECTED_DETECT_PARAMS} trainable params with freeze=23, got {trainable}"
    )
    print(f"  [CHECK] Trainable params verified: {trainable:,} (Detect head only)")


def run_unit_checks(train_counts: np.ndarray):
    """Built-in CPU unit checks for EQLv2SoftLoss and EqualizedFocalLoss."""
    torch.manual_seed(42)
    # Index 2 = car (19461), Index 5 = train (9)
    pred = torch.randn(2, 16, 10, requires_grad=True)
    targ = torch.zeros(2, 16, 10)
    targ[0, 0, 2] = 0.85
    targ[1, 3, 5] = 0.90

    # 1. EQLv2SoftLoss checks
    eql = EQLv2SoftLoss(train_counts=train_counts, num_classes=10, device="cpu")
    out_eql = eql(pred, targ)
    assert out_eql.shape == (2, 16, 10), f"EQLv2 shape mismatch: {out_eql.shape}"
    assert torch.isfinite(out_eql).all(), "EQLv2 non-finite output"
    loss_eql = out_eql.sum()
    loss_eql.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all(), "EQLv2 non-finite grad"
    w_pos, w_neg = eql._compute_weights()
    assert float(w_pos[5]) > float(w_pos[2]), f"Rare train w_pos ({w_pos[5]:.4f}) not > car ({w_pos[2]:.4f})"
    assert bool((w_neg >= 0.25 - 1e-6).all()), f"EQLv2 w_neg below floor 0.25: {w_neg}"
    print(f"  [PASS] Unit check EQLv2: shape={tuple(out_eql.shape)}, w_pos[train]={w_pos[5]:.3f} > w_pos[car]={w_pos[2]:.3f}, min_w_neg={w_neg.min():.3f}")

    # 2. EqualizedFocalLoss checks
    pred2 = torch.zeros(2, 16, 10, requires_grad=True)
    with torch.no_grad():
        pred2[0, 0, 5] = -4.6  # p ~ 0.01 (easy negative)
        pred2[0, 1, 5] = 0.0   # p = 0.50 (hard negative)
    targ2 = torch.zeros(2, 16, 10)
    targ2[1, 2, 2] = 0.8
    efl = EqualizedFocalLoss(train_counts=train_counts, num_classes=10, device="cpu")
    out_efl = efl(pred2, targ2)
    assert out_efl.shape == (2, 16, 10), f"EFL shape mismatch: {out_efl.shape}"
    assert torch.isfinite(out_efl).all(), "EFL non-finite output"
    loss_efl = out_efl.sum()
    loss_efl.backward()
    assert pred2.grad is not None and torch.isfinite(pred2.grad).all(), "EFL non-finite grad"
    gamma_j, _ = efl._compute_gamma_and_weight()
    assert float(gamma_j[5]) > float(gamma_j[2]), f"Rare train gamma_j ({gamma_j[5]:.3f}) not > car ({gamma_j[2]:.3f})"
    ratio_easy_hard = float(out_efl[0, 0, 5] / out_efl[0, 1, 5])
    assert ratio_easy_hard < 0.05, f"EFL easy/hard neg ratio too high: {ratio_easy_hard:.6f}"
    print(f"  [PASS] Unit check EFL: shape={tuple(out_efl.shape)}, gamma[train]={gamma_j[5]:.3f} > gamma[car]={gamma_j[2]:.3f}, easy/hard_neg={ratio_easy_hard:.6f}")


def build_v6_yaml():
    content = (
        f"path: {DS_V5.as_posix()}\n"
        f"train: {(DS_V5 / 'train_s2_gt.txt').as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        + "\n"
    )
    YAML_V6.write_text(content, encoding="utf-8")


def train_decoupled_run(run_name: str, loss_factory, cls_gain: float):
    best_pt = RUNS_V6 / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print(f"[REUSE] Found existing {run_name} checkpoint: {best_pt}")
        return best_pt

    print(f"\n=== TRAINING DECOUPLED {run_name} (freeze=23, cls={cls_gain}) ===")
    for batch_sz in (8, 4):
        try:
            with patch_v8_cls_loss(loss_factory):
                model = YOLO(str(V5_BEST_PT))
                model.add_callback("on_train_start", verify_trainable_head_params)
                model.add_callback("on_train_epoch_start", freeze_backbone_bn)
                model.add_callback("on_train_batch_start", freeze_backbone_bn)
                model.train(
                    data=str(YAML_V6),
                    imgsz=960,
                    epochs=8,
                    patience=5,
                    batch=batch_sz,
                    nbs=64,
                    device=0,
                    workers=0,
                    cache=False,
                    seed=42,
                    freeze=23,
                    optimizer="AdamW",
                    lr0=0.0002,
                    lrf=0.05,
                    cos_lr=True,
                    warmup_epochs=0.0,
                    warmup_bias_lr=0.0002,
                    cls=cls_gain,
                    mosaic=0.0,
                    mixup=0.0,
                    erasing=0.10,
                    scale=0.3,
                    fliplr=0.5,
                    project=str(RUNS_V6),
                    name=run_name,
                    exist_ok=True,
                    plots=True,
                    verbose=False,
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()
            return best_pt
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and batch_sz == 8:
                print(f"[WARN] CUDA OOM at batch=8 for {run_name}, retrying batch=4...")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise
    return best_pt


def select_wise_ft_soup(tag: str, run_best_pt: Path):
    """Evaluate raw best.pt (alpha=1.0) and WiSE-FT head soups alpha in (0.3, 0.5, 0.7) on Val_300."""
    raw_m32 = RUNS_V6 / f"{tag}_raw_m32.pt"
    rename_ckpt_to_m32(run_best_pt, raw_m32)
    cands = [(f"{tag}_raw", 1.0, raw_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp = RUNS_V6 / f"{tag}_soup{int(alpha * 100)}.pt"
        make_soup(V5_BEST_PT, raw_m32, alpha, sp)
        cands.append((f"{tag}_soup{int(alpha * 100)}", alpha, sp))

    scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    print(f"\n=== WiSE-FT SOUP SELECTION [{tag}] ON Val_300 ===")
    for cname, alpha, cpt in cands:
        m = YOLO(str(cpt))
        res = m.val(data=str(YAML_V6), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        scores[cname] = {
            "alpha": alpha,
            "mAP50_95": met["mAP50_95"],
            "mAP50": met["mAP50"],
            "precision": met["precision"],
            "recall": met["recall"],
            "f1": met["f1"],
            "weak_per_class": {c: met["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in WEAK_CLASSES},
        }
        wk = scores[cname]["weak_per_class"]
        print(
            f"  {cname:<16} Val_300: mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | "
            f"rid={wk['rider']:.4f} trn={wk['train']:.4f} mot={wk['motorcycle']:.4f} bic={wk['bicycle']:.4f}"
        )
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt
    return best_name, best_pt, best_map, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    n_train_imgs, train_counts_dict, train_counts_arr = compute_train_class_counts()
    print(f"[TRAIN GT] {n_train_imgs} unique GT imgs -> {train_counts_dict}")

    print("\n=== UNIT CHECKS (CPU) ===")
    run_unit_checks(train_counts_arr)
    if args.check_only:
        return

    RUNS_V6.mkdir(parents=True, exist_ok=True)
    build_v6_yaml()

    # Run A: Decoupled Stage 2 with EQLv2
    eql_best_pt = train_decoupled_run(
        "V6_decoupled_EQLv2",
        lambda dev: EQLv2SoftLoss(train_counts=train_counts_arr, num_classes=len(CLASSES), device=dev),
        cls_gain=0.5,
    )

    # Run B: Decoupled Stage 2 with EFL
    efl_best_pt = train_decoupled_run(
        "V6_decoupled_EFL",
        lambda dev: EqualizedFocalLoss(train_counts=train_counts_arr, num_classes=len(CLASSES), device=dev),
        cls_gain=1.5,
    )

    # WiSE-FT Head Soup Selection strictly on Val_300
    eql_name, eql_win_pt, eql_map, eql_soup_scores = select_wise_ft_soup("V6_EQLv2", eql_best_pt)
    efl_name, efl_win_pt, efl_map, efl_soup_scores = select_wise_ft_soup("V6_EFL", efl_best_pt)

    if efl_map >= eql_map:
        v6_best_name, v6_best_src, v6_best_map = efl_name, efl_win_pt, efl_map
    else:
        v6_best_name, v6_best_src, v6_best_map = eql_name, eql_win_pt, eql_map

    shutil.copy2(v6_best_src, V6_BEST_PT)
    rename_ckpt_to_m32(V6_BEST_PT, V6_BEST_PT)
    print(f"\n>>> OVERALL V6 WINNER: {v6_best_name} (Val_300={v6_best_map:.4f}) -> {V6_BEST_PT.name}")

    # Step 5: Locked Final Evaluation + Confusion Matrix + Bonus WBF
    ext_dir = None
    try:
        y_ext10, ext_dir = build_ext1000_tmp()
        splits = [
            ("val_300", YAML_V6, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
            ("test_300", YAML_V6, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
            ("ext1000", y_ext10, "val", ext_dir / "images", ext_dir / "labels"),
        ]

        stems_by_split, gts_by_split = {}, {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_split[sp_key] = stems
            gts_by_split[sp_key] = load_gt_labels(lbl_dir, stems)

        eval_targets = [
            ("V5_best", V5_BEST_PT),
            ("V6_EQLv2_win", eql_win_pt),
            ("V6_EFL_win", efl_win_pt),
        ]

        eval_out = {}
        val_preds_for_cm = {}
        v6_winner_preds_by_split = {}
        v6_winner_speed = {}

        print("\n=== STEP 5: LOCKED FINAL EVALUATION (Val_300 / Test_300 / ext1000) ===")
        for mname, wpt in eval_targets:
            m = YOLO(str(wpt))
            eval_out[mname] = {}
            is_v6_win = (mname == "V6_EFL_win" and v6_best_name == efl_name) or (
                mname == "V6_EQLv2_win" and v6_best_name == eql_name
            )
            for sp_key, y_path, sp_arg, _, _ in splits:
                if sp_key == "val_300" or is_v6_win:
                    preds_sp, met = val_and_collect_predictions(m, y_path, sp_arg, 960, stems_by_split[sp_key], is_rtdetr=False)
                    if sp_key == "val_300" and mname in ("V5_best", "V6_EQLv2_win", "V6_EFL_win"):
                        val_preds_for_cm[mname] = preds_sp
                    if is_v6_win:
                        v6_winner_preds_by_split[sp_key] = preds_sp
                        v6_winner_speed[sp_key] = met["speed_ms"]
                else:
                    res = m.val(data=str(y_path), split=sp_arg, imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
                    met = extract_metrics(res)
                eval_out[mname][sp_key] = met
                print(f"  {mname:<14} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
            del m
            gc.collect()
            torch.cuda.empty_cache()

        # Bonus WBF (V6_best + RT-DETR-L) with baseline (0.8, 0.2), iou=0.65
        print("\n=== BONUS WBF (V6_best + RT-DETR-L @ 0.8/0.2, iou=0.65) ===")
        rep_b = json.loads((PILOT / "plan_b_rtdetr_wbf_report.json").read_text(encoding="utf-8"))
        rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))
        m_r = RTDETR(str(RTDETR_PT))
        wbf_v6_out = {}
        for sp_key, y_path, sp_arg, _, _ in splits:
            stems = stems_by_split[sp_key]
            rp, rm = val_and_collect_predictions(m_r, y_path, sp_arg, rt_imgsz, stems, is_rtdetr=True)
            yp = v6_winner_preds_by_split[sp_key]
            fused = {}
            tw0 = time.time()
            for st in stems:
                fused[st] = wbf_per_image([yp[st][0], rp[st][0]], [yp[st][1], rp[st][1]], [yp[st][2], rp[st][2]], [0.8, 0.2], iou_thr=0.65)
            wbf_ms = (time.time() - tw0) * 1000.0 / len(stems)
            met = evaluate_predictions_dict(fused, gts_by_split[sp_key], v6_winner_speed[sp_key] + rm["speed_ms"] + wbf_ms)
            wbf_v6_out[sp_key] = met
            print(f"  WBF_V6_RTDETR  | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | mAP50={met['mAP50']:.4f} | F1={met['f1']:.4f}")
        del m_r
        gc.collect()
        torch.cuda.empty_cache()
        eval_out["WBF_V6_RTDETR"] = wbf_v6_out

        # Confusion Matrix Delta on Val_300
        v6_cm_key = "V6_EFL_win" if v6_best_name == efl_name else "V6_EQLv2_win"
        cm_v5, anat_v5 = compute_confusion_matrix(val_preds_for_cm["V5_best"], gts_by_split["val_300"], conf_thr=0.25, iou_thr=0.50)
        cm_v6, anat_v6 = compute_confusion_matrix(val_preds_for_cm[v6_cm_key], gts_by_split["val_300"], conf_thr=0.25, iou_thr=0.50)

        print("\n=== VAL_300 WEAK-CLASS CONFUSION MATRIX DELTA (V5_best -> V6_best) ===")
        for cname in WEAK_CLASSES:
            a5, a6 = anat_v5[cname], anat_v6[cname]
            print(
                f"  {cname:<10} (GT={a5['gt_count']}): "
                f"TP {a5['tp']}->{a6['tp']} | FN {a5['fn_total']}->{a6['fn_total']} (miscls {a5['misclassified_as']}->{a6['misclassified_as']}) | "
                f"FP {a5['fp_total']}->{a6['fp_total']}"
            )

        # Side-by-side summary table
        for sp_key in ("val_300", "test_300", "ext1000"):
            print(f"\n--- SUMMARY [{sp_key}] ---")
            print(f"{'Model':<16} | {'mAP50-95':>8} | {'mAP50':>7} | {'rider':>6} | {'train':>6} | {'moto':>6} | {'bicyc':>6} | {'F1':>6}")
            print("-" * 82)
            for mname in ("V5_best", "V6_EQLv2_win", "V6_EFL_win", "WBF_V6_RTDETR"):
                m = eval_out[mname][sp_key]
                pc = m["per_class"]
                print(
                    f"{mname:<16} | {m['mAP50_95']:>8.4f} | {m['mAP50']:>7.4f} | "
                    f"{pc.get('rider', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('train', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('motorcycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('bicycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{m['f1']:>6.4f}"
                )

        report = {
            "total_elapsed_sec": round(time.time() - t0, 1),
            "train_gt_counts": train_counts_dict,
            "wise_ft_val300": {
                "EQLv2": eql_soup_scores,
                "EFL": efl_soup_scores,
                "eql_winner": eql_name,
                "efl_winner": efl_name,
                "overall_v6_winner": v6_best_name,
            },
            "val300_confusion_matrix_delta": {
                "labels": CLASSES + ["BG"],
                "V5_best_cm": cm_v5.tolist(),
                "V6_best_cm": cm_v6.tolist(),
                "V5_best_weak": anat_v5,
                "V6_best_weak": anat_v6,
            },
            "evaluation": eval_out,
            "weights": {
                "v6_eql_winner": str(eql_win_pt),
                "v6_efl_winner": str(efl_win_pt),
                "v6_best": str(V6_BEST_PT),
            },
        }
        REPORT_V6.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== V6 EXPERIMENT COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_V6} ===")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)
            print(f"[CLEANUP] Removed {ext_dir}")


if __name__ == "__main__":
    main()
