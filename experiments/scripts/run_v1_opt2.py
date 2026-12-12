"""Fast, VRAM-safe multi-stage YOLO26m & YOLO26l optimization on audited 120-image M32 team dataset."""
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

from run_v1 import CLASSES, M32_TO_COCO, ROOT, OUT, RUNS_DIR, extract_metrics
from run_v1_exp import EXT_DIR, EXT_V0_DIR, common8_avg
from run_v1_opt import AUDITED_DIR, AUDITED_V0_DIR, fix_ckpt_names_to_m32, eval_ckpt

EXT1000_DIR = OUT / "ext_bdd_val1000"
EXT1000_V0_DIR = OUT / "ext_bdd_val1000_v0"


def build_external_bdd_val1000(coco_names):
    if (EXT1000_DIR / "data.yaml").exists() and (EXT1000_V0_DIR / "v0_coco_val.yaml").exists():
        return EXT1000_DIR / "data.yaml", EXT1000_V0_DIR / "v0_coco_val.yaml"
    for d in (EXT1000_DIR, EXT1000_V0_DIR):
        if d.exists():
            shutil.rmtree(d)
        (d / "images" / "val").mkdir(parents=True, exist_ok=True)
        (d / "labels" / "val").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ROOT / "M32_BDD100K_5000_YOLO.zip") as z:
        val_imgs = sorted(n for n in z.namelist() if n.startswith("bdd100k-m32-5k/images/val/") and n.endswith(".jpg"))
        assert len(val_imgs) == 1000
        for img_entry in val_imgs:
            name = Path(img_entry).name
            stem = Path(name).stem
            img_bytes = z.read(img_entry)
            raw_lines = z.read(f"bdd100k-m32-5k/labels/val/{stem}.txt").decode("utf-8").splitlines()
            m32_lines, coco_lines = [], []
            for line in raw_lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                if bw * 1280.0 < 20.0 or bh * 720.0 < 20.0:
                    continue
                m32_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if cid in M32_TO_COCO:
                    coco_lines.append(f"{M32_TO_COCO[cid]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            for d, lines in ((EXT1000_DIR, m32_lines), (EXT1000_V0_DIR, coco_lines)):
                (d / "images" / "val" / name).write_bytes(img_bytes)
                (d / "labels" / "val" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    ext_yaml = EXT1000_DIR / "data.yaml"
    ext_yaml.write_text(yaml.safe_dump({"path": str(EXT1000_DIR), "train": "images/val", "val": "images/val", "names": {i: n for i, n in enumerate(CLASSES)}}, sort_keys=False), encoding="utf-8")
    ext_v0_yaml = EXT1000_V0_DIR / "v0_coco_val.yaml"
    ext_v0_yaml.write_text(yaml.safe_dump({"path": str(EXT1000_V0_DIR), "train": "images/val", "val": "images/val", "names": {int(k): v for k, v in coco_names.items()}}, sort_keys=False), encoding="utf-8")
    return ext_yaml, ext_v0_yaml


def eval_pair(weight_path, eval_yaml, ext_yaml, imgsz, tag):
    m32_map = {i: n for i, n in enumerate(CLASSES)}
    tm = eval_ckpt(weight_path, eval_yaml, imgsz, 4, f"{tag}_eval_team", m32_map)
    em = eval_ckpt(weight_path, ext_yaml, imgsz, 4, f"{tag}_eval_ext", m32_map)
    print(f"  [{tag}] team10={tm['mAP50_95']} (mAP50={tm['mAP50']}, P={tm['precision']}, R={tm['recall']}) | ext200_10={em['mAP50_95']} (mAP50={em['mAP50']}, 8com={common8_avg(em)['mAP50_95']})")
    return {
        "weights": str(weight_path),
        "imgsz": imgsz,
        "team_val_all10": tm,
        "team_val_8common_avg": common8_avg(tm),
        "ext200_val_all10": em,
        "ext200_val_8common_avg": common8_avg(em),
    }


def main():
    train_yaml = AUDITED_DIR / "data_remap8.yaml"
    eval_yaml = AUDITED_DIR / "data.yaml"
    v0_yaml = AUDITED_V0_DIR / "v0_coco_val.yaml"
    ext_yaml = EXT_DIR / "data.yaml"
    ext_v0_yaml = EXT_V0_DIR / "v0_coco_val.yaml"
    assert train_yaml.exists() and eval_yaml.exists() and v0_yaml.exists()

    y26m = ROOT / "yolo26m.pt"
    y26l = ROOT / "yolo26l.pt"
    base_m = YOLO(str(y26m))
    coco_to_m32 = {coco_id: CLASSES[m32_id] for m32_id, coco_id in M32_TO_COCO.items()}
    m32_map = {i: n for i, n in enumerate(CLASSES)}

    report = {"baselines": {}, "candidates": {}}

    # 1. Re-record V0 baselines on audited 24 val + ext200
    for tag, wpath, sz in (
        ("V0_y26m_640", y26m, 640),
        ("V0_y26m_960", y26m, 960),
        ("V0_y26l_960", y26l, 960),
    ):
        tm = eval_ckpt(wpath, v0_yaml, sz, 4, f"opt2_{tag}_team", coco_to_m32)
        em = eval_ckpt(wpath, ext_v0_yaml, sz, 4, f"opt2_{tag}_ext", coco_to_m32)
        report["baselines"][tag] = {"imgsz": sz, "team_val_8common": tm, "ext200_val_8common": em}
        print(f"Baseline {tag}: team8={tm['mAP50_95']} (mAP50={tm['mAP50']}) | ext200_8={em['mAP50_95']} (mAP50={em['mAP50']})")

    # 2. Keep already-completed Opt_y26m_960_s1
    s1_m = RUNS_DIR / "Opt_y26m_960_s1" / "weights" / "best_m32.pt"
    s1_m_raw = RUNS_DIR / "Opt_y26m_960_s1" / "weights" / "best.pt"
    assert s1_m.exists() and s1_m_raw.exists()
    report["candidates"]["Opt_y26m_960_s1"] = eval_pair(s1_m, eval_yaml, ext_yaml, 960, "Opt_y26m_960_s1")

    # 3. Stage 2 for YOLO26m@960 (VRAM-safe batch=4, freeze=6, warmup_epochs=0.0, warmup_bias_lr=0.0001)
    print("\n=== [Opt_y26m_960_s2] gentle unfreeze freeze=6 batch=4 lr0=0.0001 ===")
    YOLO(str(s1_m_raw)).train(
        data=str(train_yaml), epochs=30, patience=12, imgsz=960, batch=4, device=0, workers=0, cache="ram",
        optimizer="AdamW", lr0=0.0001, warmup_epochs=0.0, warmup_bias_lr=0.0001, cos_lr=True,
        freeze=6, erasing=0.15, mixup=0.05, close_mosaic=5, seed=42,
        project=str(RUNS_DIR), name="Opt_y26m_960_s2", exist_ok=True, plots=True, verbose=False,
    )
    s2_m = fix_ckpt_names_to_m32(RUNS_DIR / "Opt_y26m_960_s2" / "weights" / "best.pt", RUNS_DIR / "Opt_y26m_960_s2" / "weights" / "best_m32.pt")
    report["candidates"]["Opt_y26m_960_s2"] = eval_pair(s2_m, eval_yaml, ext_yaml, 960, "Opt_y26m_960_s2")

    # 4. YOLO26m@1280 Stage 1 (freeze=10, batch=4, close_mosaic=5)
    print("\n=== [Opt_y26m_1280_s1] yolo26m.pt imgsz=1280 batch=4 freeze=10 lr0=0.001 ===")
    YOLO(str(y26m)).train(
        data=str(train_yaml), epochs=45, patience=15, imgsz=1280, batch=4, device=0, workers=0, cache="ram",
        optimizer="AdamW", lr0=0.001, cos_lr=True, freeze=10, erasing=0.2, mixup=0.1, close_mosaic=5, seed=42,
        project=str(RUNS_DIR), name="Opt_y26m_1280_s1", exist_ok=True, plots=True, verbose=False,
    )
    s1_m1280 = fix_ckpt_names_to_m32(RUNS_DIR / "Opt_y26m_1280_s1" / "weights" / "best.pt", RUNS_DIR / "Opt_y26m_1280_s1" / "weights" / "best_m32.pt")
    report["candidates"]["Opt_y26m_1280_s1"] = eval_pair(s1_m1280, eval_yaml, ext_yaml, 1280, "Opt_y26m_1280_s1")

    # 5. YOLO26l@960 Stage 1 (freeze=10, batch=4) + Stage 2 (freeze=6, lr0=0.0001, no warmup shock)
    print("\n=== [Opt_y26l_960_s1] yolo26l.pt imgsz=960 batch=4 freeze=10 lr0=0.001 ===")
    YOLO(str(y26l)).train(
        data=str(train_yaml), epochs=55, patience=18, imgsz=960, batch=4, device=0, workers=0, cache="ram",
        optimizer="AdamW", lr0=0.001, cos_lr=True, freeze=10, erasing=0.2, mixup=0.1, close_mosaic=5, seed=42,
        project=str(RUNS_DIR), name="Opt_y26l_960_s1", exist_ok=True, plots=True, verbose=False,
    )
    s1_l_raw = RUNS_DIR / "Opt_y26l_960_s1" / "weights" / "best.pt"
    s1_l = fix_ckpt_names_to_m32(s1_l_raw, RUNS_DIR / "Opt_y26l_960_s1" / "weights" / "best_m32.pt")
    report["candidates"]["Opt_y26l_960_s1"] = eval_pair(s1_l, eval_yaml, ext_yaml, 960, "Opt_y26l_960_s1")

    print("\n=== [Opt_y26l_960_s2] gentle unfreeze freeze=6 batch=4 lr0=0.0001 ===")
    YOLO(str(s1_l_raw)).train(
        data=str(train_yaml), epochs=25, patience=12, imgsz=960, batch=4, device=0, workers=0, cache="ram",
        optimizer="AdamW", lr0=0.0001, warmup_epochs=0.0, warmup_bias_lr=0.0001, cos_lr=True,
        freeze=6, erasing=0.15, mixup=0.05, close_mosaic=5, seed=42,
        project=str(RUNS_DIR), name="Opt_y26l_960_s2", exist_ok=True, plots=True, verbose=False,
    )
    s2_l = fix_ckpt_names_to_m32(RUNS_DIR / "Opt_y26l_960_s2" / "weights" / "best.pt", RUNS_DIR / "Opt_y26l_960_s2" / "weights" / "best_m32.pt")
    report["candidates"]["Opt_y26l_960_s2"] = eval_pair(s2_l, eval_yaml, ext_yaml, 960, "Opt_y26l_960_s2")

    # Pick overall best & best YOLO26m (slide's chosen scale)
    def score_fn(kv):
        return 0.5 * kv[1]["team_val_all10"]["mAP50_95"] + 0.5 * kv[1]["ext200_val_all10"]["mAP50_95"]

    best_name, best_info = max(report["candidates"].items(), key=score_fn)
    best_m_name, best_m_info = max((kv for kv in report["candidates"].items() if "y26m" in kv[0]), key=score_fn)

    final_best_pt = OUT / "M32_best_yolo26.pt"
    final_m_pt = OUT / "M32_best_yolo26m.pt"
    shutil.copy2(best_info["weights"], final_best_pt)
    shutil.copy2(best_m_info["weights"], final_m_pt)

    # Full 1,000-image independent BDD100K val evaluation for V0 vs best YOLO26m vs overall best
    print("\n=== Evaluating on ALL 1,000 unseen BDD100K val images (>=20px) ===")
    ext1000_yaml, ext1000_v0_yaml = build_external_bdd_val1000(base_m.names)
    v0m_1000 = eval_ckpt(y26m, ext1000_v0_yaml, 960, 8, "ext1000_v0_y26m_960", coco_to_m32)
    v0l_1000 = eval_ckpt(y26l, ext1000_v0_yaml, 960, 8, "ext1000_v0_y26l_960", coco_to_m32)
    best_1000 = eval_ckpt(final_best_pt, ext1000_yaml, best_info["imgsz"], 8, "ext1000_winner", m32_map)
    best_m_1000 = eval_ckpt(final_m_pt, ext1000_yaml, best_m_info["imgsz"], 8, "ext1000_best_y26m", m32_map)

    # TTA check on winner
    tta_team = eval_ckpt(final_best_pt, eval_yaml, best_info["imgsz"], 4, "winner_tta_team", m32_map, augment=True)
    tta_ext200 = eval_ckpt(final_best_pt, ext_yaml, best_info["imgsz"], 4, "winner_tta_ext200", m32_map, augment=True)

    report["winner"] = {
        "name": best_name,
        "imgsz": best_info["imgsz"],
        "weights": str(final_best_pt),
        "team_val_all10": best_info["team_val_all10"],
        "ext200_val_all10": best_info["ext200_val_all10"],
        "ext1000_val_all10": best_1000,
        "ext1000_val_8common_avg": common8_avg(best_1000),
        "tta_team_val_all10": tta_team,
        "tta_ext200_val_all10": tta_ext200,
    }
    report["best_yolo26m"] = {
        "name": best_m_name,
        "imgsz": best_m_info["imgsz"],
        "weights": str(final_m_pt),
        "ext1000_val_all10": best_m_1000,
        "ext1000_val_8common_avg": common8_avg(best_m_1000),
    }
    report["ext1000_baselines"] = {
        "V0_y26m_960": v0m_1000,
        "V0_y26l_960": v0l_1000,
    }

    (OUT / "v1_opt_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FINAL SUMMARY ===")
    print(f"Overall Winner: {best_name} ({final_best_pt})")
    print(f"  Team Val (24, 10 cls): mAP50-95={best_info['team_val_all10']['mAP50_95']} | mAP50={best_info['team_val_all10']['mAP50']} | P={best_info['team_val_all10']['precision']} | R={best_info['team_val_all10']['recall']}")
    print(f"  TTA Team Val (24, 10): mAP50-95={tta_team['mAP50_95']} | mAP50={tta_team['mAP50']}")
    print(f"  Ext1000 (1000, 10 cls): mAP50-95={best_1000['mAP50_95']} | mAP50={best_1000['mAP50']} | 8com={common8_avg(best_1000)['mAP50_95']}")
    print(f"Best YOLO26m: {best_m_name} ({final_m_pt}) -> Ext1000 10cls={best_m_1000['mAP50_95']} | 8com={common8_avg(best_m_1000)['mAP50_95']}")
    print(f"Ext1000 V0 baselines (8com): y26m@960={v0m_1000['mAP50_95']}, y26l@960={v0l_1000['mAP50_95']}")


if __name__ == "__main__":
    main()
