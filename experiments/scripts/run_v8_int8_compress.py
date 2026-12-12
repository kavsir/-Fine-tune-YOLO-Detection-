"""M32 OpenVINO + NNCF Mixed-Precision INT8 Compression & Evaluation for V8_best (26l) and V8_lite (26s)."""
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(r"D:\build phase1\yolo_pilot")
sys.path.insert(0, str(ROOT))

from run_norcal_wbf_eval import WEAK_CLASSES
from run_v5_idea1 import CLASSES, extract_metrics

OUT_DIR = ROOT / "compressed_models"
DATA_V5 = ROOT / "v5_dataset" / "m32_v5.yaml"
DATA_EXT = ROOT / "ext_bdd_val1000" / "data.yaml"
TRAIN_IMG_DIR = ROOT / "v5_dataset" / "images" / "train"
TRAIN_LBL_DIR = ROOT / "v5_dataset" / "labels" / "train"
TEST_IMG_DIR = ROOT / "v5_dataset" / "images" / "test"
REPORT_JSON = ROOT / "v8_int8_compression_report.json"

TARGETS = [
    ("V8_best_26l", ROOT / "M32_V8_best_yolo26.pt", "M32_V8_best_yolo26_int8_openvino_model"),
    ("V8_lite_26s", ROOT / "M32_V8_lite_yolo26s.pt", "M32_V8_lite_yolo26s_int8_openvino_model"),
]
IMGSZ = 960
CPU_THREADS = 10
CALIB_COUNT = 100


def dir_size_mb(path: Path) -> tuple[float, float]:
    """Return (total_folder_mb, bin_file_mb) for an OpenVINO IR directory."""
    files = [p for p in path.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    bins = sum(p.stat().st_size for p in files if p.suffix.lower() == ".bin")
    return round(total / (1024 * 1024), 2), round(bins / (1024 * 1024), 2)


def select_calibration_images(max_total: int = CALIB_COUNT) -> tuple[list[Path], dict[str, int]]:
    """Collect a class-balanced calibration set strictly from v5_dataset/images/train (no Val/Test)."""
    all_imgs = sorted(TRAIN_IMG_DIR.glob("*.jpg"))
    by_cls: dict[int, list[Path]] = {1: [], 5: [], 6: [], 7: []}
    for img_path in all_imgs:
        lbl_path = TRAIN_LBL_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        cids = set()
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                cids.add(int(parts[0]))
        for cid in by_cls:
            if cid in cids:
                by_cls[cid].append(img_path)

    chosen: list[Path] = []
    seen: set[Path] = set()

    def _add(paths: list[Path], limit: int | None = None):
        added = 0
        for p in paths:
            if p in seen:
                continue
            chosen.append(p)
            seen.add(p)
            added += 1
            if limit is not None and added >= limit:
                break

    _add(by_cls[5], None)  # all 9 train (class 5) images
    for cid in (1, 6, 7):
        step = max(1, len(by_cls[cid]) // 20) if by_cls[cid] else 1
        _add(by_cls[cid][::step], 20)

    remaining = [p for p in all_imgs if p not in seen]
    need = max(0, max_total - len(chosen))
    if need > 0 and remaining:
        idxs = np.linspace(0, len(remaining) - 1, min(need, len(remaining)), dtype=int)
        for idx in idxs:
            p = remaining[int(idx)]
            if p not in seen:
                chosen.append(p)
                seen.add(p)

    stats = {
        "total": len(chosen),
        "with_train_cls5": len(by_cls[5]),
        "pool_rider_cls1": len(by_cls[1]),
        "pool_moto_cls6": len(by_cls[6]),
        "pool_bicycle_cls7": len(by_cls[7]),
    }
    return chosen[:max_total], stats


def build_calib_yaml() -> tuple[Path, Path, dict[str, int]]:
    """Write _calib_train100.txt and _calib_train100.yaml under compressed_models/ (train-only)."""
    calib_imgs, calib_stats = select_calibration_images(CALIB_COUNT)
    calib_txt = OUT_DIR / "_calib_train100.txt"
    calib_yaml = OUT_DIR / "_calib_train100.yaml"
    calib_txt.write_text("\n".join(p.as_posix() for p in calib_imgs) + "\n", encoding="utf-8")
    calib_yaml.write_text(
        f"path: {(ROOT / 'v5_dataset').as_posix()}\n"
        f"train: {calib_txt.as_posix()}\n"
        f"val: {calib_txt.as_posix()}\n"
        "names:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        + "\n",
        encoding="utf-8",
    )
    return calib_txt, calib_yaml, calib_stats


def eval_model(model_path: Path, data_yaml: Path, split: str) -> dict:
    """Evaluate a .pt / OpenVINO / ONNX model on CPU with Ultralytics .val()."""
    res = YOLO(str(model_path), task="detect").val(
        data=str(data_yaml),
        split=split,
        imgsz=IMGSZ,
        batch=1,
        device="cpu",
        workers=0,
        plots=False,
        save=False,
        verbose=False,
        project=str(OUT_DIR / "_tmp_val"),
        exist_ok=True,
    )
    m = extract_metrics(res)
    m["weak4_mAP50_95"] = {c: m["per_class"].get(c, {}).get("mAP50_95", 0.0) for c in WEAK_CLASSES}
    m["classes_detected"] = sum(1 for v in m["per_class"].values() if v.get("mAP50_95", 0.0) > 0.0)
    return m


def benchmark_e2e_cpu(model_path: Path, test_imgs: list[Path], warmup: int = 3) -> dict:
    """Measure end-to-end Ultralytics CPU .predict() latency & FPS on real Test_300 images."""
    model = YOLO(str(model_path), task="detect")
    for p in test_imgs[:warmup]:
        model.predict(str(p), imgsz=IMGSZ, device="cpu", verbose=False)
    t0 = time.perf_counter()
    for p in test_imgs:
        model.predict(str(p), imgsz=IMGSZ, device="cpu", verbose=False)
    elapsed = time.perf_counter() - t0
    ms = (elapsed / len(test_imgs)) * 1000.0
    return {"e2e_ms": round(ms, 2), "e2e_fps": round(1000.0 / ms, 2)}


def move_exported_dir(exported_path: str | Path, dest_dir: Path) -> Path:
    src = Path(exported_path)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.move(str(src), str(dest_dir))
    return dest_dir


def main():
    torch.set_num_threads(CPU_THREADS)
    os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    calib_txt, calib_yaml, calib_stats = build_calib_yaml()
    calib_cache = OUT_DIR / "_calib_train100.cache"
    test_imgs_bench = sorted(TEST_IMG_DIR.glob("*.jpg"))[:15]
    print(f"[CALIB] Train-only balanced set: {calib_stats}")

    import openvino as ov
    import nncf

    report = {
        "config": {
            "backend": "OpenVINO + NNCF MIXED INT8 (Detect head kept in FP32 via int8_detect=True)",
            "openvino_version": ov.__version__,
            "nncf_version": nncf.__version__,
            "imgsz": IMGSZ,
            "cpu_threads": CPU_THREADS,
            "calibration": calib_stats,
        },
        "models": {},
    }

    for tag, pt_path, ov_int8_dirname in TARGETS:
        print(f"\n==================== {tag} ====================")
        assert pt_path.exists(), f"Missing checkpoint: {pt_path}"
        pt_mb = round(pt_path.stat().st_size / (1024 * 1024), 2)

        fp16_dir = OUT_DIR / f"{tag}_fp16_openvino_model"
        int8_dir = OUT_DIR / ov_int8_dirname

        if not (fp16_dir.exists() and any(fp16_dir.glob("*.xml"))):
            print(f"[EXPORT] {tag} -> OpenVINO FP16 reference...")
            fp16_exported = YOLO(str(pt_path), task="detect").export(
                format="openvino", imgsz=IMGSZ, half=True, dynamic=False, verbose=False
            )
            move_exported_dir(fp16_exported, fp16_dir)
        else:
            print(f"[REUSE] {fp16_dir.name}")
        fp16_total_mb, fp16_bin_mb = dir_size_mb(fp16_dir)

        if not (int8_dir.exists() and any(int8_dir.glob("*.xml"))):
            print(f"[EXPORT] {tag} -> OpenVINO NNCF INT8 (100 train images)...")
            int8_exported = YOLO(str(pt_path), task="detect").export(
                format="openvino",
                imgsz=IMGSZ,
                int8=True,
                data=str(calib_yaml),
                fraction=1.0,
                dynamic=False,
                verbose=False,
            )
            move_exported_dir(int8_exported, int8_dir)
        else:
            print(f"[REUSE] {int8_dir.name}")
        int8_total_mb, int8_bin_mb = dir_size_mb(int8_dir)
        print(
            f"[SIZE] {pt_path.name}: {pt_mb:.2f} MB (.pt FP16) | OV FP16: {fp16_total_mb:.2f} MB "
            f"| OV INT8: {int8_total_mb:.2f} MB (weights .bin={int8_bin_mb:.2f} MB, -{round((1 - int8_total_mb / pt_mb) * 100, 1)}%)"
        )

        print(f"[EVAL] {tag} OpenVINO FP16 on Test_300...")
        ov_fp16_test = eval_model(fp16_dir, DATA_V5, "test")
        print(
            f"  OV FP16 Test_300: mAP50-95={ov_fp16_test['mAP50_95']:.4f} | P={ov_fp16_test['precision']:.4f} "
            f"| R={ov_fp16_test['recall']:.4f} | train={ov_fp16_test['weak4_mAP50_95'].get('train', 0):.4f}"
        )

        print(f"[EVAL] {tag} OpenVINO INT8 on Test_300, Val_300, ext1000...")
        ov_int8_test = eval_model(int8_dir, DATA_V5, "test")
        ov_int8_val = eval_model(int8_dir, DATA_V5, "val")
        ov_int8_ext = eval_model(int8_dir, DATA_EXT, "val")
        print(
            f"  OV INT8 Test_300: mAP50-95={ov_int8_test['mAP50_95']:.4f} | P={ov_int8_test['precision']:.4f} "
            f"| R={ov_int8_test['recall']:.4f} | weak4={ov_int8_test['weak4_mAP50_95']}"
        )

        print(f"[BENCH] Measuring CPU e2e FPS on i5-14400F (@960, batch=1, 15 imgs)...")
        pt_bench = benchmark_e2e_cpu(pt_path, test_imgs_bench)
        ov_fp16_bench = benchmark_e2e_cpu(fp16_dir, test_imgs_bench)
        ov_int8_bench = benchmark_e2e_cpu(int8_dir, test_imgs_bench)

        cpu_bench = {
            "pt_fp32_e2e": pt_bench,
            "ov_fp16_e2e": ov_fp16_bench,
            "ov_int8_e2e": ov_int8_bench,
        }
        ort_int8_path = OUT_DIR / "M32_V8_best_yolo26_int8.onnx"
        if tag == "V8_best_26l" and ort_int8_path.exists():
            cpu_bench["ort_int8_e2e"] = benchmark_e2e_cpu(ort_int8_path, test_imgs_bench)

        # Clean FP16 temp OpenVINO dir
        if fp16_dir.exists():
            shutil.rmtree(fp16_dir, ignore_errors=True)

        report["models"][tag] = {
            "pt_path": str(pt_path),
            "ov_int8_dir": str(int8_dir),
            "size_mb": {
                "pt_fp16": pt_mb,
                "ov_fp16_total": fp16_total_mb,
                "ov_fp16_bin": fp16_bin_mb,
                "ov_int8_total": int8_total_mb,
                "ov_int8_bin": int8_bin_mb,
                "ratio_vs_pt": round(pt_mb / int8_total_mb, 2),
                "reduction_vs_pt_pct": round((1.0 - int8_total_mb / pt_mb) * 100.0, 1),
            },
            "eval": {
                "ov_fp16_test_300": ov_fp16_test,
                "ov_int8_test_300": ov_int8_test,
                "ov_int8_val_300": ov_int8_val,
                "ov_int8_ext1000": ov_int8_ext,
                "delta_test_map_vs_ov_fp16": round(ov_int8_test["mAP50_95"] - ov_fp16_test["mAP50_95"], 4),
            },
            "cpu_benchmark": cpu_bench,
        }
        gc.collect()

    for tmp in (calib_txt, calib_yaml, calib_cache):
        if tmp.exists():
            tmp.unlink()
    tmp_val = OUT_DIR / "_tmp_val"
    if tmp_val.exists():
        shutil.rmtree(tmp_val, ignore_errors=True)
    for stray in list(ROOT.glob("*_openvino_model")):
        if stray.is_dir():
            shutil.rmtree(stray, ignore_errors=True)

    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== OPENVINO INT8 SUMMARY ===")
    for tag, md in report["models"].items():
        sz = md["size_mb"]
        ef = md["eval"]["ov_fp16_test_300"]
        ei = md["eval"]["ov_int8_test_300"]
        ev = md["eval"]["ov_int8_val_300"]
        ee = md["eval"]["ov_int8_ext1000"]
        cb = md["cpu_benchmark"]
        print(
            f"{tag:12s} | Size: {sz['pt_fp16']:.2f}MB -> {sz['ov_int8_total']:.2f}MB (-{sz['reduction_vs_pt_pct']}%) | "
            f"Test: {ef['mAP50_95']:.4f} -> {ei['mAP50_95']:.4f} ({md['eval']['delta_test_map_vs_ov_fp16']:+.4f}) "
            f"| P={ei['precision']:.4f} R={ei['recall']:.4f} train={ei['weak4_mAP50_95'].get('train', 0):.4f} "
            f"| Val={ev['mAP50_95']:.4f} | ext1k={ee['mAP50_95']:.4f} "
            f"| CPU FPS: PT={cb['pt_fp32_e2e']['e2e_fps']} -> OV_FP16={cb['ov_fp16_e2e']['e2e_fps']} -> OV_INT8={cb['ov_int8_e2e']['e2e_fps']}"
        )
    print(f"\nSaved report -> {REPORT_JSON}")


if __name__ == "__main__":
    main()
