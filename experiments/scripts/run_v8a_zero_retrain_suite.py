"""M32 Bundle A (V8a): Zero-Retrain Suite — Tau-Normalized Classifier + V0 COCO Anti-Forgetting Fusion + Per-Class Thresholds."""
import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import RTDETR, YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

from run_norcal_wbf_eval import (
    WEAK_CLASSES,
    build_ext1000_tmp,
    evaluate_operating_point,
    filter_gts_single_class,
    filter_preds_single_class,
    fuse_dataset,
    wbf_per_image_per_class,
)
from run_plan_b_rtdetr_wbf import (
    CLASSES,
    evaluate_predictions_dict,
    load_gt_labels,
    val_and_collect_predictions,
)

DS_V5 = PILOT / "v5_dataset"
YAML_M32 = DS_V5 / "m32_v5.yaml"
V5_BEST_PT = PILOT / "M32_V5_best_yolo26.pt"
V6_EFL_PT = PILOT / "M32_V6_decoupled_best_yolo26.pt"
V0_COCO_PT = PILOT / "yolo26l.pt"
RTDETR_PT = PILOT / "M32_RTDETR_l_best.pt"
REPORT_OUT = PILOT / "v8a_zero_retrain_report.json"

# COCO IDs -> M32 IDs for rare classes {train, motorcycle, bicycle}
COCO_TO_M32_RARE = {6: 5, 3: 6, 1: 7}


def build_tau_norm_ckpt(src_pt: Path, dst_pt: Path, tau: float):
    """Apply Kang et al. (ICLR 2020) tau-normalization to Detect classification head final conv weights."""
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        mod = ckpt.get(key)
        if mod is None:
            continue
        det = mod.model[-1]
        for branch_name in ("cv3", "one2one_cv3"):
            branch = getattr(det, branch_name, None)
            if branch is None:
                continue
            for seq in branch:
                last_conv = seq[-1]
                w = last_conv.weight.data
                w_flat = w.float().view(len(CLASSES), -1)
                norms = w_flat.norm(dim=1, keepdim=True).clamp(min=1e-6)
                mean_norm = norms.mean()
                scale = (mean_norm ** tau) / (norms ** tau)
                w_new = (w_flat * scale).view_as(w).to(w.dtype)
                last_conv.weight.data.copy_(w_new)
    torch.save(ckpt, dst_pt)


def collect_v0_coco_rare_preds(img_dir: Path, stems: list[str], imgsz: int = 960):
    """Run V0 COCO pretrained YOLO26l and retain only {train, motorcycle, bicycle} remapped to M32 IDs."""
    m0 = YOLO(str(V0_COCO_PT))
    img_paths = [str(img_dir / f"{st}.jpg") for st in stems]
    preds = {}
    t_inf = []
    for i in range(0, len(img_paths), 16):
        batch_paths = img_paths[i : i + 16]
        res_list = m0.predict(
            source=batch_paths,
            imgsz=imgsz,
            conf=0.001,
            iou=0.70,
            max_det=300,
            half=True,
            device=0,
            verbose=False,
        )
        for st, res in zip(stems[i : i + 16], res_list):
            t_inf.append(float(res.speed.get("inference", 0.0)))
            if res.boxes is None or len(res.boxes) == 0:
                preds[st] = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
                continue
            xyxyn = res.boxes.xyxyn.detach().cpu().numpy().astype(np.float32)
            confs = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
            clss = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
            keep_b, keep_s, keep_c = [], [], []
            for b, s, c in zip(xyxyn, confs, clss):
                cid = int(c)
                if cid in COCO_TO_M32_RARE:
                    keep_b.append(b)
                    keep_s.append(float(s))
                    keep_c.append(COCO_TO_M32_RARE[cid])
            if not keep_b:
                preds[st] = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64))
            else:
                b_arr = np.clip(np.array(keep_b, dtype=np.float32), 0.0, 1.0)
                s_arr = np.array(keep_s, dtype=np.float32)
                c_arr = np.array(keep_c, dtype=np.int64)
                od = np.argsort(-s_arr)
                preds[st] = (b_arr[od], s_arr[od], c_arr[od])
    del m0
    gc.collect()
    torch.cuda.empty_cache()
    spd = float(np.mean(t_inf)) if t_inf else 0.0
    return preds, spd


def fuse_n_models_per_class(model_preds_list: list[dict], stems: list[str], class_weights: list[tuple], iou_thr: float = 0.60, max_det: int = 300):
    """Run WBF across N models with per-class model weights."""
    class_iou = [iou_thr] * len(CLASSES)
    out = {}
    for st in stems:
        bs, ss, ls = [], [], []
        for mp in model_preds_list:
            pb, ps, pc = mp[st]
            bs.append(pb)
            ss.append(ps)
            ls.append(pc)
        out[st] = wbf_per_image_per_class(bs, ss, ls, class_weights, class_iou, max_det=max_det)
    return out


def tune_per_class_thresholds(preds_val: dict, gts_val: dict, val_gt_counts: np.ndarray):
    """Tune per-class F1 thresholds on Val_300 with clamp [0.20, 0.50] for classes with <5 Val GT."""
    thr_grid = np.round(np.arange(0.10, 0.79, 0.02), 2)
    best_thrs = {}
    for cid, cname in enumerate(CLASSES):
        gt_cnt = int(val_gt_counts[cid])
        p_c = filter_preds_single_class(preds_val, cid)
        g_c = filter_gts_single_class(gts_val, cid)
        best_t, best_f1 = 0.25, -1.0
        for t in thr_grid:
            if gt_cnt < 5 and not (0.20 <= t <= 0.50):
                continue
            op_c = evaluate_operating_point(p_c, g_c, {c: float(t) for c in CLASSES})
            f1_c = op_c["per_class"][cname]["f1"]
            if f1_c > best_f1 + 1e-6 or (abs(f1_c - best_f1) < 1e-6 and abs(t - 0.25) < abs(best_t - 0.25)):
                best_f1 = f1_c
                best_t = float(t)
        best_thrs[cname] = round(best_t, 2)
    return best_thrs


def main():
    t0 = time.time()
    rep_b = json.loads((PILOT / "plan_b_rtdetr_wbf_report.json").read_text(encoding="utf-8"))
    rt_imgsz = int(rep_b.get("rtdetr_imgsz", 800))

    ext_dir = None
    try:
        y_ext10, ext_dir = build_ext1000_tmp()
        splits = [
            ("val_300", YAML_M32, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
            ("test_300", YAML_M32, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
            ("ext1000", y_ext10, "val", ext_dir / "images", ext_dir / "labels"),
        ]
        stems_by_split, gts_by_split = {}, {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_split[sp_key] = stems
            gts_by_split[sp_key] = load_gt_labels(lbl_dir, stems)

        val_gts = gts_by_split["val_300"]
        val_stems = stems_by_split["val_300"]
        val_gt_counts = np.zeros(len(CLASSES), dtype=np.int64)
        for _, (_, gcs) in val_gts.items():
            for c in gcs.tolist():
                val_gt_counts[c] += 1

        # --- EXP A1: Tau-Normalized Classifier on V5_best ---
        print("\n=== EXP A1: TAU-NORMALIZED CLASSIFIER SWEEP (Val_300) ===")
        taus = [0.0, 0.25, 0.50, 0.75, 1.0]
        tau_sweep = {}
        best_tau, best_tau_map = 0.0, -1.0
        with tempfile.TemporaryDirectory() as td:
            for tau in taus:
                if tau == 0.0:
                    wpt = V5_BEST_PT
                else:
                    wpt = Path(td) / f"v5_tau_{tau:.2f}.pt"
                    build_tau_norm_ckpt(V5_BEST_PT, wpt, tau)
                m_t = YOLO(str(wpt))
                tp, tm = val_and_collect_predictions(m_t, YAML_M32, "val", 960, val_stems, is_rtdetr=False)
                del m_t
                gc.collect()
                torch.cuda.empty_cache()
                op = evaluate_operating_point(tp, val_gts, 0.25)
                tau_sweep[str(tau)] = {
                    "mAP50_95": tm["mAP50_95"],
                    "mAP50": tm["mAP50"],
                    "rider_ap": tm["per_class"].get("rider", {}).get("mAP50_95", 0.0),
                    "macro_f1_025": op["macro_f1"],
                    "weak_f1_025": op["weak_mean_f1"],
                }
                print(
                    f"  tau={tau:.2f} | Val_300 mAP50-95={tm['mAP50_95']:.4f} | rider={tau_sweep[str(tau)]['rider_ap']:.4f} | "
                    f"Macro-F1@0.25={op['macro_f1']:.4f}"
                )
                if tm["mAP50_95"] > best_tau_map + 1e-6:
                    best_tau_map = tm["mAP50_95"]
                    best_tau = tau
        print(f"  >>> Best tau* = {best_tau:.2f} (Val_300 mAP50-95={best_tau_map:.4f})")

        # Collect predictions once per split for V5_best, V6_EFL, RTDETR_L, V0_COCO_rare, and V5_tau* (if tau*>0)
        print("\n=== COLLECTING BASE PREDICTIONS (Val_300 / Test_300 / ext1000) ===")
        model_preds = {}
        model_speeds = {}
        for tag, pt_path, imgsz, is_rt in [
            ("V5_best", V5_BEST_PT, 960, False),
            ("V6_EFL", V6_EFL_PT, 960, False),
            ("RTDETR_L", RTDETR_PT, rt_imgsz, True),
        ]:
            model_preds[tag], model_speeds[tag] = {}, {}
            m = RTDETR(str(pt_path)) if is_rt else YOLO(str(pt_path))
            for sp_key, y_path, sp_arg, _, _ in splits:
                p_sp, m_sp = val_and_collect_predictions(m, y_path, sp_arg, imgsz, stems_by_split[sp_key], is_rtdetr=is_rt)
                model_preds[tag][sp_key] = p_sp
                model_speeds[tag][sp_key] = m_sp["speed_ms"]
                print(f"  {tag:<10} | {sp_key:<8} | mAP50-95={m_sp['mAP50_95']:.4f}")
            del m
            gc.collect()
            torch.cuda.empty_cache()

        if best_tau > 0.0:
            model_preds["V5_tau"], model_speeds["V5_tau"] = {}, {}
            with tempfile.TemporaryDirectory() as td:
                tau_pt = Path(td) / "v5_tau_best.pt"
                build_tau_norm_ckpt(V5_BEST_PT, tau_pt, best_tau)
                m_t = YOLO(str(tau_pt))
                for sp_key, y_path, sp_arg, _, _ in splits:
                    p_sp, m_sp = val_and_collect_predictions(m_t, y_path, sp_arg, 960, stems_by_split[sp_key], is_rtdetr=False)
                    model_preds["V5_tau"][sp_key] = p_sp
                    model_speeds["V5_tau"][sp_key] = m_sp["speed_ms"]
                del m_t
                gc.collect()
                torch.cuda.empty_cache()
        else:
            model_preds["V5_tau"] = model_preds["V5_best"]
            model_speeds["V5_tau"] = model_speeds["V5_best"]

        # Collect V0 COCO rare predictions
        model_preds["V0_rare"], model_speeds["V0_rare"] = {}, {}
        for sp_key, _, _, img_dir, _ in splits:
            vp, vspd = collect_v0_coco_rare_preds(img_dir, stems_by_split[sp_key], imgsz=960)
            model_preds["V0_rare"][sp_key] = vp
            model_speeds["V0_rare"][sp_key] = vspd
            n_boxes = sum(len(v[1]) for v in vp.values())
            print(f"  V0_rare    | {sp_key:<8} | rare boxes={n_boxes} | speed={vspd:.1f}ms")

        # --- EXP A2: V0 COCO Anti-Forgetting Rare-Class Fusion Sweep on Val_300 ---
        print("\n=== EXP A2: V0 COCO ANTI-FORGETTING RARE FUSION (Val_300) ===")
        v0_sweep = {}
        best_wv0, best_v0_map = 0.0, -1.0
        rare_set = {5, 6, 7}  # train, motorcycle, bicycle
        for w_v0 in (0.0, 0.15, 0.25, 0.35, 0.50):
            cw = [(1.0 - w_v0, w_v0) if cid in rare_set else (1.0, 0.0) for cid in range(len(CLASSES))]
            fused = fuse_n_models_per_class(
                [model_preds["V5_best"]["val_300"], model_preds["V0_rare"]["val_300"]],
                val_stems,
                cw,
                iou_thr=0.60,
            )
            met = evaluate_predictions_dict(fused, val_gts, 0.0)
            pc = met["per_class"]
            v0_sweep[str(w_v0)] = {
                "mAP50_95": met["mAP50_95"],
                "train": pc.get("train", {}).get("mAP50_95", 0.0),
                "motorcycle": pc.get("motorcycle", {}).get("mAP50_95", 0.0),
                "bicycle": pc.get("bicycle", {}).get("mAP50_95", 0.0),
            }
            print(f"  V5+V0 w_v0={w_v0:.2f} | Val_300={met['mAP50_95']:.4f} | trn={v0_sweep[str(w_v0)]['train']:.4f} mot={v0_sweep[str(w_v0)]['motorcycle']:.4f} bic={v0_sweep[str(w_v0)]['bicycle']:.4f}")
            if met["mAP50_95"] > best_v0_map + 1e-6:
                best_v0_map = met["mAP50_95"]
                best_wv0 = w_v0
        print(f"  >>> Best w_v0* on Val_300 = {best_wv0:.2f} (Val_300={best_v0_map:.4f})")

        # Build locked fusion configs across all 3 splits
        wbf_base_cw = [(0.80, 0.20) for _ in CLASSES]
        cw_v5_v0_star = [(1.0 - best_wv0, best_wv0) if cid in rare_set else (1.0, 0.0) for cid in range(len(CLASSES))]
        cw_v5_v0_mb25 = [(0.75, 0.25) if cid in (6, 7) else (1.0, 0.0) for cid in range(len(CLASSES))]
        cw_3way_fixed = [(0.65, 0.15, 0.20) if cid in rare_set else (0.80, 0.20, 0.00) for cid in range(len(CLASSES))]
        cw_3way_star = [
            (round(0.80 * (1.0 - best_wv0), 4), round(0.20 * (1.0 - best_wv0), 4), best_wv0) if cid in rare_set else (0.80, 0.20, 0.00)
            for cid in range(len(CLASSES))
        ]

        # Build per-split prediction dicts for all candidate pipelines
        pipelines = {}
        for sp_key in ("val_300", "test_300", "ext1000"):
            stems = stems_by_split[sp_key]
            p_v5 = model_preds["V5_best"][sp_key]
            p_v6 = model_preds["V6_EFL"][sp_key]
            p_rt = model_preds["RTDETR_L"][sp_key]
            p_v0 = model_preds["V0_rare"][sp_key]
            p_tau = model_preds["V5_tau"][sp_key]

            s_v5 = model_speeds["V5_best"][sp_key]
            s_v6 = model_speeds["V6_EFL"][sp_key]
            s_rt = model_speeds["RTDETR_L"][sp_key]
            s_v0 = model_speeds["V0_rare"][sp_key]
            s_tau = model_speeds["V5_tau"][sp_key]

            pipelines.setdefault("V5_best", {})[sp_key] = (p_v5, s_v5)
            pipelines.setdefault("V5_tau_star", {})[sp_key] = (p_tau, s_tau)
            pipelines.setdefault("V6_EFL", {})[sp_key] = (p_v6, s_v6)
            pipelines.setdefault("WBF_V5_RT", {})[sp_key] = (fuse_n_models_per_class([p_v5, p_rt], stems, wbf_base_cw, iou_thr=0.65), s_v5 + s_rt)
            pipelines.setdefault("WBF_V6_RT", {})[sp_key] = (fuse_n_models_per_class([p_v6, p_rt], stems, wbf_base_cw, iou_thr=0.65), s_v6 + s_rt)
            pipelines.setdefault("V5_V0_star", {})[sp_key] = (fuse_n_models_per_class([p_v5, p_v0], stems, cw_v5_v0_star, iou_thr=0.60), s_v5 + s_v0)
            pipelines.setdefault("V5_V0_mb25", {})[sp_key] = (fuse_n_models_per_class([p_v5, p_v0], stems, cw_v5_v0_mb25, iou_thr=0.60), s_v5 + s_v0)
            pipelines.setdefault("WBF_3way_65_15_20", {})[sp_key] = (fuse_n_models_per_class([p_v5, p_rt, p_v0], stems, cw_3way_fixed, iou_thr=0.60), s_v5 + s_rt + s_v0)
            pipelines.setdefault("WBF_3way_star", {})[sp_key] = (fuse_n_models_per_class([p_v5, p_rt, p_v0], stems, cw_3way_star, iou_thr=0.60), s_v5 + s_rt + s_v0)

        # --- EXP A3: Per-Class Operating Thresholds tuned strictly on Val_300 ---
        print("\n=== EXP A3: PER-CLASS OPERATING THRESHOLDS (Val_300 -> Test_300 / ext1000) ===")
        thr_targets = ["V5_best", "V6_EFL", "WBF_V5_RT", "WBF_V6_RT", "V5_V0_mb25"]
        tuned_thrs = {}
        for pname in thr_targets:
            thrs = tune_per_class_thresholds(pipelines[pname]["val_300"][0], val_gts, val_gt_counts)
            tuned_thrs[pname] = thrs
            print(f"  {pname:<12} thrs: {thrs}")

        eval_out = {}
        op_out = {}
        for pname, sp_map in pipelines.items():
            eval_out[pname] = {}
            op_out[pname] = {}
            thrs = tuned_thrs.get(pname, 0.25)
            for sp_key in ("val_300", "test_300", "ext1000"):
                p_dict, spd = sp_map[sp_key]
                gts = gts_by_split[sp_key]
                eval_out[pname][sp_key] = evaluate_predictions_dict(p_dict, gts, spd)
                op_025 = evaluate_operating_point(p_dict, gts, 0.25)
                op_tun = evaluate_operating_point(p_dict, gts, thrs) if pname in tuned_thrs else op_025
                op_out[pname][sp_key] = {"at_025": op_025, "at_tuned_thr": op_tun}

        for sp_key in ("val_300", "test_300", "ext1000"):
            print(f"\n--- BUNDLE A SUMMARY [{sp_key}] ---")
            print(f"{'Pipeline':<19} | {'mAP50-95':>8} | {'mAP50':>7} | {'rider':>6} | {'train':>6} | {'moto':>6} | {'bicyc':>6} | {'F1@0.25':>7} | {'F1@thr':>7}")
            print("-" * 100)
            for pname in pipelines:
                m = eval_out[pname][sp_key]
                pc = m["per_class"]
                f025 = op_out[pname][sp_key]["at_025"]["macro_f1"]
                fthr = op_out[pname][sp_key]["at_tuned_thr"]["macro_f1"]
                print(
                    f"{pname:<19} | {m['mAP50_95']:>8.4f} | {m['mAP50']:>7.4f} | "
                    f"{pc.get('rider', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('train', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('motorcycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{pc.get('bicycle', {}).get('mAP50_95', 0.0):>6.4f} | "
                    f"{f025:>7.4f} | {fthr:>7.4f}"
                )

        report = {
            "total_elapsed_sec": round(time.time() - t0, 1),
            "exp_a1_tau_norm": {"sweep_val300": tau_sweep, "best_tau": best_tau},
            "exp_a2_v0_coco_rare": {"sweep_val300": v0_sweep, "best_w_v0": best_wv0},
            "exp_a3_tuned_thresholds": tuned_thrs,
            "evaluation": eval_out,
            "operating_point": op_out,
        }
        REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== BUNDLE A COMPLETE in {report['total_elapsed_sec']}s -> {REPORT_OUT} ===")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)
            print(f"[CLEANUP] Removed {ext_dir}")


if __name__ == "__main__":
    main()
