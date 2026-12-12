"""Test S1+S2 weight soup on YOLO26l@960, select final M32_best_yolo26.pt, and generate side-by-side demo visuals."""
import copy
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from run_v1 import CLASSES, M32_TO_COCO, ROOT, OUT, RUNS_DIR, extract_metrics
from run_v1_exp import EXT_DIR, common8_avg
from run_v1_opt import AUDITED_DIR, eval_ckpt
from run_v1_opt2 import EXT1000_DIR

DEMO_OUT = OUT / "final_demo"
COCO_TO_M32_NAME = {coco_id: CLASSES[m32_id] for m32_id, coco_id in M32_TO_COCO.items()}
PALETTE = [
    (255, 107, 116), (244, 156, 220), (103, 225, 250), (255, 174, 109), (206, 235, 107),
    (242, 172, 255), (255, 162, 130), (181, 177, 255), (255, 214, 73), (105, 237, 167),
]


def make_soup(pt_a, pt_b, alpha, out_pt):
    """Linear weight interpolation: alpha * pt_a + (1 - alpha) * pt_b."""
    ca = torch.load(pt_a, map_location="cpu", weights_only=False)
    cb = torch.load(pt_b, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        ma, mb = ca.get(key), cb.get(key)
        if ma is None or mb is None:
            continue
        sa, sb = ma.state_dict(), mb.state_dict()
        merged = {}
        for k in sa:
            if sa[k].is_floating_point():
                merged[k] = alpha * sa[k].float() + (1.0 - alpha) * sb[k].float()
                merged[k] = merged[k].to(sa[k].dtype)
            else:
                merged[k] = sa[k]
        ma.load_state_dict(merged)
    torch.save(ca, out_pt)
    return out_pt


def draw_boxes(img_rgb, boxes_list, header):
    im = img_rgb.copy()
    dr = ImageDraw.Draw(im)
    for cid, xy, txt in boxes_list:
        color = PALETTE[cid % len(PALETTE)]
        x1, y1, x2, y2 = xy
        dr.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tw = len(txt) * 6 + 6
        ty = max(24, y1 - 14)
        dr.rectangle([x1, ty, min(im.width, x1 + tw), ty + 14], fill=(15, 20, 26))
        dr.text((x1 + 3, ty + 1), txt, fill=color)
    dr.rectangle([0, 0, im.width, 24], fill=(14, 20, 28))
    dr.text((8, 5), header, fill=(240, 248, 255))
    return im


def main():
    opt_report = json.loads((OUT / "v1_opt_report.json").read_text(encoding="utf-8"))
    eval_yaml = AUDITED_DIR / "data.yaml"
    ext200_yaml = EXT_DIR / "data.yaml"
    ext1000_yaml = EXT1000_DIR / "data.yaml"
    m32_map = {i: n for i, n in enumerate(CLASSES)}

    s1_pt = RUNS_DIR / "Opt_y26l_960_s1" / "weights" / "best_m32.pt"
    s2_pt = RUNS_DIR / "Opt_y26l_960_s2" / "weights" / "best_m32.pt"

    soup_results = {}
    best_pt = s2_pt
    best_name = "Opt_y26l_960_s2"
    best_score = (
        0.5 * opt_report["candidates"]["Opt_y26l_960_s2"]["team_val_all10"]["mAP50_95"]
        + 0.5 * opt_report["candidates"]["Opt_y26l_960_s2"]["ext200_val_all10"]["mAP50_95"]
    )

    for alpha in (0.5, 0.7):
        tag = f"Opt_y26l_960_soup{int(alpha*100)}"
        sp = OUT / f"{tag}.pt"
        make_soup(s2_pt, s1_pt, alpha, sp)
        tm = eval_ckpt(sp, eval_yaml, 960, 4, f"{tag}_team", m32_map)
        e2 = eval_ckpt(sp, ext200_yaml, 960, 4, f"{tag}_ext200", m32_map)
        sc = 0.5 * tm["mAP50_95"] + 0.5 * e2["mAP50_95"]
        soup_results[tag] = {
            "alpha_s2": alpha,
            "team_val_all10": tm,
            "team_val_8common_avg": common8_avg(tm),
            "ext200_val_all10": e2,
            "ext200_val_8common_avg": common8_avg(e2),
            "combined_score": round(sc, 4),
        }
        print(f"Soup {tag}: team10={tm['mAP50_95']} (50={tm['mAP50']}, P={tm['precision']}, R={tm['recall']}) | ext200_10={e2['mAP50_95']} (50={e2['mAP50']}) | score={sc:.4f}")
        if sc > best_score:
            best_score = sc
            best_pt = sp
            best_name = tag

    final_pt = OUT / "M32_best_yolo26.pt"
    if best_pt != final_pt:
        shutil.copy2(best_pt, final_pt)

    # Verify final_pt on ext1000 & team_val (standard + TTA)
    final_team = eval_ckpt(final_pt, eval_yaml, 960, 4, "final_winner_team", m32_map)
    final_team_tta = eval_ckpt(final_pt, eval_yaml, 960, 4, "final_winner_team_tta", m32_map, augment=True)
    final_ext1000 = eval_ckpt(final_pt, ext1000_yaml, 960, 8, "final_winner_ext1000", m32_map)

    # Clean up temporary soup .pt files that did not win
    for alpha in (0.5, 0.7):
        sp = OUT / f"Opt_y26l_960_soup{int(alpha*100)}.pt"
        if sp.exists() and sp != best_pt:
            sp.unlink()

    # Generate 6 side-by-side comparison panels (GT | V0 Pretrained | Final Best Model) on diverse val images
    if DEMO_OUT.exists():
        shutil.rmtree(DEMO_OUT)
    DEMO_OUT.mkdir(parents=True, exist_ok=True)

    v0_model = YOLO(str(ROOT / "yolo26l.pt"))
    best_model = YOLO(str(final_pt))

    val_imgs = sorted((AUDITED_DIR / "images" / "val").glob("*.jpg"))
    # Pick 6 diverse images covering rare classes & dense traffic
    scored_imgs = []
    for p in val_imgs:
        lbl_p = AUDITED_DIR / "labels" / "val" / f"{p.stem}.txt"
        cids = [int(l.split()[0]) for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        diversity = len(set(cids)) * 3 + sum(1 for c in cids if c in (1, 3, 4, 5, 6, 7, 8, 9))
        scored_imgs.append((diversity, p))
    picked = [p for _, p in sorted(scored_imgs, key=lambda x: -x[0])[:6]]

    demo_files = []
    for p in picked:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        # GT boxes
        gt_boxes = []
        lbl_p = AUDITED_DIR / "labels" / "val" / f"{p.stem}.txt"
        for l in lbl_p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            cid, cx, cy, bw, bh = int(l.split()[0]), *map(float, l.split()[1:])
            gt_boxes.append((cid, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], CLASSES[cid]))

        # V0 predictions (mapped to M32 8 common classes)
        v0_res = v0_model.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
        v0_boxes = []
        for b in v0_res.boxes:
            cc = int(b.cls.item())
            if cc not in COCO_TO_M32_NAME:
                continue
            m32_name = COCO_TO_M32_NAME[cc]
            cid = CLASSES.index(m32_name)
            v0_boxes.append((cid, b.xyxy[0].tolist(), f"{m32_name} {float(b.conf.item()):.2f}"))

        # Best fine-tuned predictions (all 10 M32 classes)
        b_res = best_model.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
        b_boxes = []
        for b in b_res.boxes:
            cid = int(b.cls.item())
            b_boxes.append((cid, b.xyxy[0].tolist(), f"{CLASSES[cid]} {float(b.conf.item()):.2f}"))

        p_gt = draw_boxes(im, gt_boxes, f"Team GT ({len(gt_boxes)} boxes) - {p.name}").resize((640, 360))
        p_v0 = draw_boxes(im, v0_boxes, f"V0 Pretrained YOLO26l ({len(v0_boxes)} boxes, no sign/rider)").resize((640, 360))
        p_ft = draw_boxes(im, b_boxes, f"{best_name} Fine-tuned ({len(b_boxes)} boxes, 10 classes)").resize((640, 360))

        panel = Image.new("RGB", (640 * 3, 360), (10, 14, 18))
        panel.paste(p_gt, (0, 0))
        panel.paste(p_v0, (640, 0))
        panel.paste(p_ft, (1280, 0))
        out_img = DEMO_OUT / f"compare_{p.stem}.jpg"
        panel.save(out_img, quality=92)
        demo_files.append(str(out_img))

    opt_report["soup_experiments"] = soup_results
    opt_report["final_selected"] = {
        "name": best_name,
        "weights": str(final_pt),
        "imgsz": 960,
        "team_val_all10": final_team,
        "team_val_8common_avg": common8_avg(final_team),
        "team_val_all10_tta": final_team_tta,
        "ext1000_val_all10": final_ext1000,
        "ext1000_val_8common_avg": common8_avg(final_ext1000),
        "demo_panels": demo_files,
    }
    (OUT / "v1_opt_report.json").write_text(json.dumps(opt_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFINAL SELECTED: {best_name} -> {final_pt}")
    print(f"  Team Val (24, 10 cls): mAP50-95={final_team['mAP50_95']} | mAP50={final_team['mAP50']} | P={final_team['precision']} | R={final_team['recall']}")
    print(f"  Team Val TTA (10 cls): mAP50-95={final_team_tta['mAP50_95']} | mAP50={final_team_tta['mAP50']}")
    print(f"  Ext1000 (1000, 10 cls): mAP50-95={final_ext1000['mAP50_95']} | mAP50={final_ext1000['mAP50']} | 8com={common8_avg(final_ext1000)['mAP50_95']}")
    print(f"  Saved {len(demo_files)} comparison demo panels in {DEMO_OUT}")


if __name__ == "__main__":
    main()
