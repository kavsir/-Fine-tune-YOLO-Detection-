"""M32 Lightweight High-FPS Models on Untouched V8 Data (Cross-Scale KD from V8_best + Focaler-Inner-CIoU + WiSE-FT)."""
import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
sys.path.insert(0, str(PILOT))

from run_norcal_wbf_eval import WEAK_CLASSES, build_ext1000_tmp, evaluate_operating_point
from run_plan_b_rtdetr_wbf import CLASSES, load_gt_labels, val_and_collect_predictions
from run_v5_idea1 import (
    CLASSES_INIT,
    extract_metrics,
    install_focaler_inner_ciou,
    rename_ckpt_to_m32,
    verify_focaler_inner_ciou,
)
from run_v8a_zero_retrain_suite import tune_per_class_thresholds

DS_V5 = PILOT / "v5_dataset"
DS_V8 = PILOT / "v8_lightcp_dataset"
V8_TRAIN_TXT = DS_V8 / "train_v8_lightcp.txt"
YAML_V8_EVAL = DS_V8 / "m32_v8_lightcp.yaml"
V8_BEST_PT = PILOT / "M32_V8_best_yolo26.pt"
YOLO26S_PT = PILOT / "yolo26s.pt"
YOLO26N_PT = PILOT / "yolo26n.pt"

RUNS_LITE = PILOT / "runs_v8_lite"
YAML_V8_INIT = RUNS_LITE / "v8_lightcp_init_person.yaml"
OUT_26S_PT = PILOT / "M32_V8_lite_yolo26s.pt"
OUT_26N_PT = PILOT / "M32_V8_nano_yolo26n.pt"
REPORT_OUT = PILOT / "v8_lite_speed_accuracy_report.json"


def prepare_and_verify_v8_data():
    """Clear stale Ultralytics .cache files and verify exact untouched V8 dataset counts."""
    assert V8_BEST_PT.exists(), f"Missing teacher checkpoint: {V8_BEST_PT}"
    assert YOLO26S_PT.exists(), f"Missing pretrained checkpoint: {YOLO26S_PT}"
    assert YOLO26N_PT.exists(), f"Missing pretrained checkpoint: {YOLO26N_PT}"
    assert V8_TRAIN_TXT.exists(), f"Missing V8 train list: {V8_TRAIN_TXT}"
    assert YAML_V8_EVAL.exists(), f"Missing V8 eval yaml: {YAML_V8_EVAL}"

    for c_file in list((DS_V5 / "labels").glob("*.cache")) + list(DS_V8.rglob("*.cache")):
        c_file.unlink()
        print(f"[CACHE] Cleared stale cache: {c_file}")

    train_lines = [l.strip() for l in V8_TRAIN_TXT.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_imgs = sorted((DS_V5 / "images" / "val").glob("*.jpg"))
    test_imgs = sorted((DS_V5 / "images" / "test").glob("*.jpg"))
    assert len(train_lines) == 3506, f"Expected 3506 train entries in V8, got {len(train_lines)}"
    assert len(val_imgs) == 300, f"Expected 300 Val images, got {len(val_imgs)}"
    assert len(test_imgs) == 300, f"Expected 300 Test images, got {len(test_imgs)}"
    missing_train = [p for p in dict.fromkeys(train_lines) if not Path(p).exists()]
    assert not missing_train, f"Missing V8 train images: {missing_train[:3]}"

    RUNS_LITE.mkdir(parents=True, exist_ok=True)
    YAML_V8_INIT.write_text(
        f"path: {DS_V8.as_posix()}\n"
        f"train: {V8_TRAIN_TXT.as_posix()}\n"
        f"val: {(DS_V5 / 'images' / 'val').as_posix()}\n"
        f"test: {(DS_V5 / 'images' / 'test').as_posix()}\n"
        "names:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES_INIT))
        + "\n",
        encoding="utf-8",
    )
    print(f"[DATA OK] V8 untouched: train_entries={len(train_lines)} | val={len(val_imgs)} | test={len(test_imgs)}")


def _unwrap_student(mod):
    return getattr(mod, "student_model", mod)


def make_soup_safe(pt_a: Path, pt_b: Path, alpha: float, out_pt: Path):
    """Blend two checkpoints (unwrapping DistillationModel if needed) and normalize M32 class names."""
    c1 = torch.load(pt_a, map_location="cpu", weights_only=False)
    c2 = torch.load(pt_b, map_location="cpu", weights_only=False)
    w1 = _unwrap_student(c1["ema"] if c1.get("ema") is not None else c1["model"])
    w2 = _unwrap_student(c2["ema"] if c2.get("ema") is not None else c2["model"])
    sd1, sd2 = w1.state_dict(), w2.state_dict()
    blended = {
        k: (alpha * sd2[k].float() + (1.0 - alpha) * sd1[k].float()).to(sd2[k].dtype)
        if sd2[k].is_floating_point()
        else sd2[k]
        for k in sd2
    }
    st2 = _unwrap_student(c2["model"])
    st2.load_state_dict(blended)
    c2["model"] = st2
    c2["ema"] = None
    torch.save(c2, out_pt)
    rename_ckpt_to_m32(out_pt, out_pt)


def _train_or_resume_stage(run_name: str, init_pt: Path, train_kwargs: dict) -> Path:
    best_pt = RUNS_LITE / run_name / "weights" / "best.pt"
    last_pt = RUNS_LITE / run_name / "weights" / "last.pt"
    resume_ep = int(torch.load(last_pt, map_location="cpu", weights_only=False).get("epoch", -1)) if last_pt.exists() else -1

    if best_pt.exists() and resume_ep < 0:
        print(f"[REUSE] Completed {run_name}: {best_pt}")
        return best_pt

    if last_pt.exists() and resume_ep >= 0:
        print(f"\n=== RESUME {run_name} from epoch {resume_ep + 1} ===")
        m = YOLO(str(last_pt))
        m.train(resume=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return best_pt

    for batch_sz, wrk in [(8, 2), (6, 2), (4, 2), (4, 0)]:
        try:
            print(f"\n=== TRAINING {run_name} (batch={batch_sz}, workers={wrk}) ===")
            m = YOLO(str(init_pt))
            kw = dict(train_kwargs)
            kw.update(batch=batch_sz, workers=wrk, project=str(RUNS_LITE), name=run_name, exist_ok=True, plots=True, verbose=False)
            m.train(**kw)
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


def train_lite_variant(
    tag: str,
    base_pt: Path,
    out_pt: Path,
    s1_lr0: float,
    s1_mosaic: float,
    s1_mixup: float,
    s1_erasing: float,
    s1_scale: float,
    s2_lr0: float,
):
    """Two-stage cross-scale KD from M32_V8_best + WiSE-FT Model Soup on Val_300."""
    s1_name = f"{tag}_s1_kd"
    s1_kw = dict(
        data=str(YAML_V8_INIT),
        imgsz=960,
        epochs=22,
        patience=7,
        nbs=64,
        device=0,
        cache=False,
        seed=42,
        freeze=0,
        distill_model=str(V8_BEST_PT),
        dis=1.5,
        optimizer="MuSGD",
        lr0=s1_lr0,
        lrf=0.05,
        momentum=0.90,
        cos_lr=True,
        warmup_epochs=2.0,
        mosaic=s1_mosaic,
        close_mosaic=5,
        mixup=s1_mixup,
        erasing=s1_erasing,
        scale=s1_scale,
        fliplr=0.5,
    )
    s1_best = _train_or_resume_stage(s1_name, base_pt, s1_kw)

    s2_name = f"{tag}_s2_polish"
    s2_kw = dict(
        data=str(YAML_V8_INIT),
        imgsz=960,
        epochs=6,
        patience=4,
        nbs=64,
        device=0,
        cache=False,
        seed=42,
        freeze=0,
        distill_model=str(V8_BEST_PT),
        dis=0.8,
        optimizer="AdamW",
        lr0=s2_lr0,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=0.5,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.05,
        scale=0.25,
        fliplr=0.5,
    )
    s2_best = _train_or_resume_stage(s2_name, s1_best, s2_kw)

    s1_m32 = RUNS_LITE / f"{tag}_s1_m32.pt"
    s2_m32 = RUNS_LITE / f"{tag}_s2_m32.pt"
    rename_ckpt_to_m32(s1_best, s1_m32)
    rename_ckpt_to_m32(s2_best, s2_m32)

    cands = [(f"{tag}_s1", 0.0, s1_m32)]
    for alpha in (0.3, 0.5, 0.7):
        sp = RUNS_LITE / f"{tag}_soup{int(alpha * 100)}.pt"
        make_soup_safe(s1_m32, s2_m32, alpha, sp)
        cands.append((f"{tag}_soup{int(alpha * 100)}", alpha, sp))
    cands.append((f"{tag}_s2", 1.0, s2_m32))

    scores = {}
    best_name, best_pt, best_map = None, None, -1.0
    print(f"\n=== WiSE-FT SOUP SELECTION [{tag}] ON Val_300 ===")
    for cname, alpha, cpt in cands:
        m = YOLO(str(cpt))
        res = m.val(data=str(YAML_V8_EVAL), split="val", imgsz=960, batch=8, workers=0, device=0, plots=False, verbose=False)
        met = extract_metrics(res)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        wk = {c: met["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in WEAK_CLASSES}
        scores[cname] = {"alpha": alpha, "mAP50_95": met["mAP50_95"], "mAP50": met["mAP50"], "f1": met["f1"], "weak_per_class": wk}
        print(
            f"  {cname:<18} Val_300: mAP50-95={met['mAP50_95']:.4f} | P={met['precision']:.4f} R={met['recall']:.4f} | "
            f"rid={wk['rider']:.4f} trn={wk['train']:.4f} mot={wk['motorcycle']:.4f} bic={wk['bicycle']:.4f}"
        )
        if met["mAP50_95"] > best_map:
            best_map, best_name, best_pt = met["mAP50_95"], cname, cpt

    shutil.copy2(best_pt, out_pt)
    rename_ckpt_to_m32(out_pt, out_pt)
    print(f">>> EXPORTED {tag} WINNER ({best_name}, Val={best_map:.4f}) -> {out_pt}")
    return {"winner_name": best_name, "val_mAP50_95": best_map, "candidates": scores, "out_pt": str(out_pt)}


def benchmark_gpu_fps(ckpt_path: Path) -> dict:
    """Measure fused model params, file MB, GFLOPs, and warm GPU FP16 FPS at batch=1 & batch=8."""
    ym = YOLO(str(ckpt_path))
    ym.fuse()
    m = ym.model.cuda().eval().half()
    fused_params = sum(p.numel() for p in m.parameters())
    file_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops_640 = round(float(get_flops(ym.model, imgsz=640)), 2)
    except Exception:
        gflops_640 = None

    res = {"fused_params": int(fused_params), "params_M": round(fused_params / 1e6, 2), "file_mb": file_mb, "gflops_640": gflops_640, "profiles": {}}
    for imgsz_tag, h, w in [(960, 544, 960), (800, 480, 800), (640, 384, 640)]:
        x1 = torch.randn(1, 3, h, w, device="cuda", dtype=torch.float16)
        x8 = torch.randn(8, 3, h, w, device="cuda", dtype=torch.float16)
        for _ in range(20):
            with torch.no_grad():
                _ = m(x1)
                _ = m(x8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            with torch.no_grad():
                _ = m(x1)
        torch.cuda.synchronize()
        ms1 = (time.perf_counter() - t0) * 1000.0 / 100.0

        t0 = time.perf_counter()
        for _ in range(40):
            with torch.no_grad():
                _ = m(x8)
        torch.cuda.synchronize()
        ms8 = (time.perf_counter() - t0) * 1000.0 / (40.0 * 8.0)
        res["profiles"][str(imgsz_tag)] = {
            "b1_ms": round(ms1, 2),
            "b1_fps": round(1000.0 / ms1, 1),
            "b8_ms": round(ms8, 2),
            "b8_fps": round(1000.0 / ms8, 1),
        }
    del ym, m
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print("=== STARTUP SANITY CHECKS ===")
    verify_focaler_inner_ciou()
    prepare_and_verify_v8_data()
    if args.check_only:
        print("[CHECK-ONLY] Passed cleanly.")
        return

    install_focaler_inner_ciou()

    # 1. Train both compact students using untouched V8 data + Cross-Scale KD from V8_best
    soup_26s = train_lite_variant(
        tag="V8_lite_26s",
        base_pt=YOLO26S_PT,
        out_pt=OUT_26S_PT,
        s1_lr0=0.004,
        s1_mosaic=0.65,
        s1_mixup=0.05,
        s1_erasing=0.15,
        s1_scale=0.35,
        s2_lr0=0.00015,
    )
    soup_26n = train_lite_variant(
        tag="V8_nano_26n",
        base_pt=YOLO26N_PT,
        out_pt=OUT_26N_PT,
        s1_lr0=0.005,
        s1_mosaic=0.50,
        s1_mixup=0.0,
        s1_erasing=0.10,
        s1_scale=0.30,
        s2_lr0=0.00020,
    )

    # 2. Locked multi-resolution evaluation + per-class threshold tuning + hardware FPS benchmark
    ext_dir = None
    try:
        y_ext10, ext_dir = build_ext1000_tmp()
        splits = [
            ("val_300", YAML_V8_EVAL, "val", DS_V5 / "images" / "val", DS_V5 / "labels" / "val"),
            ("test_300", YAML_V8_EVAL, "test", DS_V5 / "images" / "test", DS_V5 / "labels" / "test"),
            ("ext1000", y_ext10, "val", ext_dir / "images", ext_dir / "labels"),
        ]
        stems_by_split, gts_by_split = {}, {}
        for sp_key, _, _, img_dir, lbl_dir in splits:
            stems = [p.stem for p in sorted(img_dir.glob("*.jpg"))]
            stems_by_split[sp_key] = stems
            gts_by_split[sp_key] = load_gt_labels(lbl_dir, stems)

        val_gt_counts = np.zeros(len(CLASSES), dtype=np.int64)
        for _, (_, gcs) in gts_by_split["val_300"].items():
            for c in gcs.tolist():
                val_gt_counts[c] += 1

        eval_jobs = [
            ("V8_best_26l@960", V8_BEST_PT, 960, True),
            ("V8_lite_26s@960", OUT_26S_PT, 960, True),
            ("V8_lite_26s@800", OUT_26S_PT, 800, False),
            ("V8_lite_26s@640", OUT_26S_PT, 640, False),
            ("V8_nano_26n@960", OUT_26N_PT, 960, True),
            ("V8_nano_26n@800", OUT_26N_PT, 800, False),
            ("V8_nano_26n@640", OUT_26N_PT, 640, False),
        ]

        eval_out = {}
        op_out = {}
        print("\n=== LOCKED MULTI-RESOLUTION EVALUATION (Val_300 / Test_300 / ext1000) ===")
        for label, wpt, sz, do_thr in eval_jobs:
            m = YOLO(str(wpt))
            eval_out[label] = {}
            preds_val, preds_test = None, None
            for sp_key, y_path, sp_arg, _, _ in splits:
                if do_thr and sp_key in ("val_300", "test_300"):
                    preds_sp, met = val_and_collect_predictions(m, y_path, sp_arg, sz, stems_by_split[sp_key], is_rtdetr=False)
                    if sp_key == "val_300":
                        preds_val = preds_sp
                    else:
                        preds_test = preds_sp
                else:
                    res = m.val(data=str(y_path), split=sp_arg, imgsz=sz, batch=8, workers=0, device=0, plots=False, verbose=False)
                    met = extract_metrics(res)
                eval_out[label][sp_key] = met
                print(
                    f"  {label:<18} | {sp_key:<8} | mAP50-95={met['mAP50_95']:.4f} | P={met['precision']:.4f} | "
                    f"R={met['recall']:.4f} | mAP50={met['mAP50']:.4f} | inf={met['speed_ms']:.2f}ms"
                )
            if do_thr and preds_val is not None and preds_test is not None:
                best_thrs = tune_per_class_thresholds(preds_val, gts_by_split["val_300"], val_gt_counts)
                op_test_025 = evaluate_operating_point(preds_test, gts_by_split["test_300"], {c: 0.25 for c in CLASSES})
                op_test_thr = evaluate_operating_point(preds_test, gts_by_split["test_300"], best_thrs)
                op_out[label] = {"tuned_thresholds": best_thrs, "test_at_025": op_test_025, "test_at_tuned_thr": op_test_thr}
                print(
                    f"    -> Threshold-tuned Test_300: F1 0.25={op_test_025['macro_f1']:.4f} -> "
                    f"tuned={op_test_thr['macro_f1']:.4f} (P={op_test_thr['macro_precision']:.4f}, R={op_test_thr['macro_recall']:.4f})"
                )
            del m
            gc.collect()
            torch.cuda.empty_cache()

        # Verify V8_best teacher sanity check wasn't hit by stale caches
        v8t_chk = eval_out["V8_best_26l@960"]["test_300"]["mAP50_95"]
        assert abs(v8t_chk - 0.6482) <= 0.002, f"V8_best sanity check mismatch: {v8t_chk} vs 0.6482"

        print("\n=== HARDWARE COMPLEXITY & WARM GPU FPS BENCHMARK (RTX 4070 FP16) ===")
        hw_bench = {}
        for mkey, wpt in [("V8_best_26l", V8_BEST_PT), ("V8_lite_26s", OUT_26S_PT), ("V8_nano_26n", OUT_26N_PT)]:
            hb = benchmark_gpu_fps(wpt)
            hw_bench[mkey] = hb
            p960 = hb["profiles"]["960"]
            p640 = hb["profiles"]["640"]
            print(
                f"  {mkey:<14} | {hb['params_M']:5.2f}M ({hb['file_mb']:5.1f}MB, {hb['gflops_640']} GFLOPs) | "
                f"@960 b1={p960['b1_fps']:5.1f} FPS / b8={p960['b8_fps']:5.1f} FPS | "
                f"@640 b1={p640['b1_fps']:5.1f} FPS / b8={p640['b8_fps']:5.1f} FPS"
            )

        report = {
            "total_elapsed_sec": round(time.time() - t0, 1),
            "dataset_v8_untouched": {"train_entries": 3506, "val_imgs": 300, "test_imgs": 300, "ext1000_imgs": 1000},
            "training_soups": {"V8_lite_26s": soup_26s, "V8_nano_26n": soup_26n},
            "hardware_benchmark": hw_bench,
            "evaluation": eval_out,
            "operating_point": op_out,
        }
        REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== ALL DONE in {report['total_elapsed_sec']}s -> {REPORT_OUT} ===")
    finally:
        if ext_dir is not None and ext_dir.exists():
            shutil.rmtree(ext_dir)
            print(f"[CLEANUP] Removed {ext_dir}")


if __name__ == "__main__":
    main()
