"""Apply visually verified M32 guideline fixes to the 4 Review/*.zip annotations and export cleaned CVAT XML + audit log."""
import copy
import glob
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
CLEAN_XML_DIR = OUT / "cleaned_annotations"
sys.path.insert(0, str(ROOT / "M32 Reviewer"))
from guideline_checks import inspect_frame

# Visually audited box fixes on Review/*.zip (0-based box indices in original annotations.xml).
DELETE_BOXES = {
    ("an", "02f95a54-6494531c.jpg", 20): "Cross-class duplicate (IoU 0.976) of #15 truck",
    ("an", "80658610-e01c1287.jpg", 13): "Cross-class duplicate (IoU 0.951) of #20 pedestrian; walking person, no motorcycle",
    ("an", "84328be4-05a85368.jpg", 5): "Cross-class duplicate (IoU 0.983) of #4 box delivery truck",
    ("an", "33883f58-f8a15c83.jpg", 16): "Same-class duplicate (IoU 0.95) of #14",
    ("an", "aaf01276-2e28db75.jpg", 4): "Ego-vehicle hood/dashboard across bottom edge (1275x217)",
}

RELABEL_BOXES = {
    ("an", "84328be4-05a85368.jpg", 4): ("truck", "White box delivery truck with cargo door, no passenger bus windows"),
    ("an", "02f95a54-6494531c.jpg", 18): ("pedestrian", "Person on sidewalk wheelchair, not riding bicycle/motorcycle"),
}

OUTSIDE_FRAME_FIXES = {
    ("Lonh", "6b08751f-a29dcf6a.jpg", 1): ("true", "Front bumper cut by right frame edge"),
    ("THuy", "599e5ecf-b4f774b9.jpg", 3): ("false", "Occluded by taxi in center of frame, not cut by frame edge"),
    ("Thanh", "782d1ce7-55350b97.jpg", 0): ("true", "Right rear bumper cut by right frame edge"),
    ("an", "014b8fc3-532a0660.jpg", 1): ("true", "Bus cut by right frame edge"),
    ("an", "014b8fc3-532a0660.jpg", 23): ("true", "Car cut by left frame edge"),
    ("an", "02f95a54-6494531c.jpg", 15): ("true", "Truck cut by left frame edge"),
    ("an", "164df305-23530701.jpg", 5): ("true", "Car cut by right frame edge"),
    ("an", "52d031ce-ba3df41b.jpg", 20): ("true", "Car cut by right frame edge"),
    ("an", "59991f70-b32d4192.jpg", 10): ("true", "Car cut by left frame edge"),
    ("an", "59991f70-b32d4192.jpg", 11): ("true", "Car cut by right frame edge"),
    ("an", "908545b7-8ea3ec3c.jpg", 1): ("true", "Traffic light housing cut by right frame edge"),
    ("an", "908545b7-8ea3ec3c.jpg", 18): ("true", "Car wheel/fender cut by right frame edge"),
    ("an", "908545b7-8ea3ec3c.jpg", 26): ("true", "Pedestrian cut by right frame edge"),
    ("an", "b1c3f50d-b655989e.jpg", 2): ("true", "Car cut by right frame edge"),
    ("an", "b1c3f50d-b655989e.jpg", 20): ("true", "Car cut by left frame edge"),
}


def set_attr(box_el, name, value):
    for a in box_el.findall("attribute"):
        if a.get("name") == name:
            a.text = value
            return
    a = ET.SubElement(box_el, "attribute", {"name": name})
    a.text = value


def clean_all():
    CLEAN_XML_DIR.mkdir(parents=True, exist_ok=True)
    labels = json.loads((ROOT / "M32_CVAT_Labels_Phase1.json").read_text(encoding="utf-8-sig"))
    schema = {l["name"]: l for l in labels}

    changelog = []
    summary = Counter()
    post_rules = Counter()
    post_hints = Counter()
    cls_after = Counter()

    for zp in sorted((ROOT / "Review").glob("*.zip")):
        rev = zp.stem
        with zipfile.ZipFile(zp) as z:
            xml_p, = [p for p in z.namelist() if Path(p).name == "annotations.xml"]
            root = ET.fromstring(z.read(xml_p))

        for img in root.findall("image"):
            name = Path(img.attrib["name"]).name
            w, h = int(img.attrib["width"]), int(img.attrib["height"])
            orig_boxes = list(img.findall("box"))
            to_remove = []

            for idx, b in enumerate(orig_boxes):
                k = (rev, name, idx)
                x1, y1, x2, y2 = (float(b.attrib[c]) for c in ("xtl", "ytl", "xbr", "ybr"))
                bw, bh = round(x2 - x1, 5), round(y2 - y1, 5)

                if k in DELETE_BOXES:
                    to_remove.append(b)
                    summary["deleted_audited_invalid"] += 1
                    changelog.append({"reviewer": rev, "image": name, "orig_idx": idx, "action": "delete", "label": b.attrib["label"], "reason": DELETE_BOXES[k]})
                    continue

                if min(bw, bh) < 20.0:
                    to_remove.append(b)
                    summary["deleted_lt20px"] += 1
                    changelog.append({"reviewer": rev, "image": name, "orig_idx": idx, "action": "delete_lt20px", "label": b.attrib["label"], "size": [round(bw, 1), round(bh, 1)]})
                    continue

                if k in RELABEL_BOXES:
                    new_lbl, reason = RELABEL_BOXES[k]
                    old_lbl = b.attrib["label"]
                    b.attrib["label"] = new_lbl
                    summary["relabeled"] += 1
                    changelog.append({"reviewer": rev, "image": name, "orig_idx": idx, "action": "relabel", "from": old_lbl, "to": new_lbl, "reason": reason})

                if k in OUTSIDE_FRAME_FIXES:
                    new_val, reason = OUTSIDE_FRAME_FIXES[k]
                    set_attr(b, "outside_frame", new_val)
                    summary["outside_frame_fixed"] += 1
                    changelog.append({"reviewer": rev, "image": name, "orig_idx": idx, "action": "outside_frame", "value": new_val, "reason": reason})

            for b in to_remove:
                img.remove(b)

            # Verify cleaned frame against guideline_checks.py
            kept_boxes = [dict(
                label=b.attrib["label"],
                xy=[float(b.attrib[c]) for c in ("xtl", "ytl", "xbr", "ybr")],
                occluded=b.get("occluded") == "1",
                attrs={a.get("name"): a.text or "" for a in b.findall("attribute")},
                source=b.get("source", ""),
            ) for b in img.findall("box")]
            tags = [dict(label=t.attrib["label"], attrs={a.get("name"): a.text or "" for a in t.findall("attribute")}) for t in img.findall("tag")]
            for bx in kept_boxes:
                cls_after[bx["label"]] += 1
            for iss in inspect_frame(dict(name=name, w=w, h=h, team=kept_boxes, tags=tags), schema):
                if iss["level"] == "rule":
                    post_rules[(rev, iss["rule"])] += 1
                else:
                    post_hints[(rev, iss["rule"])] += 1

        out_xml = CLEAN_XML_DIR / f"{rev}_cleaned_annotations.xml"
        ET.indent(root, space="  ")
        out_xml.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode"), encoding="utf-8")

    assert not post_rules, f"Remaining rule violations after cleanup: {dict(post_rules)}"
    report = {
        "summary": dict(summary),
        "total_boxes_after": sum(cls_after.values()),
        "classes_after": dict(cls_after),
        "post_cleanup_rules": {f"{k[0]}:{k[1]}": v for k, v in post_rules.items()},
        "post_cleanup_hints": {f"{k[0]}:{k[1]}": v for k, v in post_hints.items()},
        "changes": changelog,
    }
    (OUT / "label_audit_changelog.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Cleanup summary:", dict(summary))
    print("Total boxes after cleanup:", sum(cls_after.values()), "| classes:", dict(cls_after))
    print("Post-cleanup rules:", dict(post_rules))
    print("Post-cleanup hints:", dict(post_hints))


if __name__ == "__main__":
    clean_all()
