"""Assemble unified Drive-ready Phase 4 package in D:\build phase1\M32_Phase4_ChiaViec_Drive\
with zero cross-review, comprehensive AGENT_INSTRUCTIONS_PHASE4.md + HUONG_DAN_TONG_PHASE4.md +
per-member DOC_TRUOC_KHI_LAM + Goi_Can_Luu_Y CSVs, and perform deep byte-level & XML/guideline
integrity verification across all 16 ZIPs (1,648 images).
"""
import csv
import hashlib
import io
import json
import shutil
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\build phase1")
PILOT = ROOT / "yolo_pilot"
SRC_P4 = ROOT / "Phase4_Audit_And_AddData"
DRIVE_DIR = ROOT / "M32_Phase4_ChiaViec_Drive"
SHARED_DIR = DRIVE_DIR / "00_Chung_BaoCao_Va_HuongDan"

DATASET_ZIP = ROOT / "M32_BDD100K_5000_YOLO.zip"
LABELS_JSON = ROOT / "M32_CVAT_Labels_Phase1.json"
V3_DS = PILOT / "v3_dataset"
V5_PSEUDO_IMGS = PILOT / "v5_dataset" / "images" / "train_pseudo"
EXT1000_DIR = PILOT / "ext_bdd_val1000"
TEST_ZIPS_DIR = ROOT / "Phase2_Submissions" / "clean" / "Test_300"

sys.path.insert(0, str(ROOT / "M32 Reviewer"))
from guideline_checks import area, inspect_frame, overlap

MEMBERS = [
    ("01", "An", "An"),
    ("02", "Long", "Long"),
    ("03", "Thanh", "Thành"),
    ("04", "Thuy", "Thúy"),
]

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def iou_xyxy(a, b) -> float:
    inter = overlap(a, b)
    if inter <= 0.0:
        return 0.0
    u = area(a) + area(b) - inter
    return inter / u if u > 0.0 else 0.0


def find_single_zip(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    assert len(hits) == 1, f"Expected 1 zip matching {pattern} in {folder}, got {hits}"
    return hits[0]


def count_zip_stats(zp: Path) -> tuple[int, int, float]:
    with zipfile.ZipFile(zp) as zf:
        root = ET.fromstring(zf.read("annotations.xml"))
        imgs = root.findall("image")
        boxes = sum(len(im.findall("box")) for im in imgs)
    return len(imgs), boxes, round(zp.stat().st_size / 1e6, 2)


def build_agent_instructions_md(pack_info: dict) -> str:
    rows_md = []
    for mid, mcode, mdisp in MEMBERS:
        p = pack_info[mcode]
        z1, z2, z3, z4 = p["zips"]
        inp_col = (
            f"**1.** `{z1['name']}` *({z1['imgs']} ảnh · {z1['boxes']} box)*<br>"
            f"**2.** `{z2['name']}` *({z2['imgs']} ảnh · {z2['boxes']} box)*<br>"
            f"**3.** `{z3['name']}` *({z3['imgs']} ảnh · {z3['boxes']} box)*<br>"
            f"**4.** `{z4['name']}` *({z4['imgs']} ảnh · {z4['boxes']} box · CHỈ SỬA TEST)*"
        )
        out_col = (
            f"`P4_AuditGT_{mid}_{mcode}_done.zip`<br>"
            f"`P4_Rare400_{mid}_{mcode}_done.zip`<br>"
            f"`P4_Add845_{mid}_{mcode}_done.zip`<br>"
            f"`P4_Test300v2_{mid}_{mcode}_done.zip`"
        )
        rows_md.append(f"| **{mdisp} (`{mid}`)** | `{mid}_{mcode}/` | {inp_col} | {out_col} |")

    table_str = "\n".join(rows_md)

    return f"""# M32 Phase 4 — Hướng dẫn Bắt buộc cho Agent của Team (Tự làm, Tự kiểm kỹ — KHÔNG review chéo)

> **Dành cho AI Agent của từng thành viên (`An`, `Long`, `Thành`, `Thúy`).**  
> Đọc kỹ toàn bộ file này trước khi mở bất kỳ gói `.zip` hay thao tác trên CVAT / Google Drive nào.  
> **Quy định Phase 4:** **KHÔNG cần review chéo.** Mỗi thành viên tự hoàn thành đúng 4 gói trong thư mục của mình và chịu trách nhiệm chạy QA đạt `PASS: 0 errors` trước khi nộp.

---

## 1. Xác định đúng danh tính & Phạm vi công việc

Nếu chưa biết mình đang hỗ trợ thành viên nào, **hỏi người dùng 1 câu duy nhất**: *"Bạn là ai trong 4 thành viên: An, Long, Thành, Thúy?"* — sau đó chỉ xử lý đúng thư mục của người đó (`01_An/`, `02_Long/`, `03_Thanh/`, hoặc `04_Thuy/`).

> **Lưu ý vai trò:** **Phong** không gán nhãn — phụ trách lọc data lỗi, khai thác thêm data lớp yếu, kiểm định QA tự động và huấn luyện V6.

### Bảng định tuyến chuẩn (Input → Thứ tự làm → Tên file nộp)

| Thành viên | Thư mục Input | Thứ tự làm BẮT BUỘC (xong gói nào nộp ngay gói đó) | Tên file nộp CHUẨN (CVAT 1.1 `.zip`) |
|---|---|---|---|
{table_str}

### Nội dung & mức độ ưu tiên của 4 gói
1. **Gói 1 (`1_SuaDataYeu_320GT_*`, 80 ảnh/người):** Các ảnh GT cũ bị nghi có lỗi (xung đột `rider`/`pedestrian`, lệch lớp, thiếu lớp yếu hoặc bỏ sót high-conf). Mở kèm file `Goi_Can_Luu_Y_<Ten>.csv` để kiểm tra đúng các ca được đánh dấu trong cột `ly_do_goi_y`.
2. **Gói 2 (`2_BoSungLopYeu_BDD70k_*`, 100 ảnh/người):** Ảnh mới lấy từ BDD100K 70k gốc (đã pre-label sạch bằng `WBF V5+RT-DETR`, `0%` trùng `Val/Test/ext1000`). Chứa nhiều `train`, `motorcycle`, `rider`, `bicycle`. **Đặc biệt lưu ý:** Xem cột `ly_do_goi_y` (`BDD co: train:1...`) để vẽ bổ sung đầy đủ khung `train` / `motorcycle` / `rider` nếu model pre-label bỏ sót, và ôm khung thật sát mép bánh xe/xe máy.
3. **Gói 3 (`3_BoSungData_845WBF_*`, 211–212 ảnh/người):** Ảnh mới hoàn toàn trong kho 5.000 ảnh (đã pre-label lại bằng `WBF V5+RT-DETR`, thay thế nhãn lỗi cũ). Duyệt chuẩn toàn ảnh, kiểm tra `Occluded`, xóa false positive nếu có.
4. **Gói 4 (`4_SuaTest300_KHONG_TRAIN_*`, 14–30 ảnh/người):** Chỉ gồm các ảnh `Test_300` do **chính bạn** đã gán ở Phase 2 nhưng bị nghi có lỗi sót/lệch lớp/dính capo (An `19`, Long `20`, Thành `14`, Thúy `30`).
   - **CẢNH BÁO CỨNG:** Tuyệt đối **KHÔNG** gộp Gói 4 vào bất kỳ gói train nào (`1`, `2`, `3`). Gói 4 chỉ dùng để dựng benchmark sạch `Test_300_v2` chấm đồng loạt `V0 → V6`.

---

## 2. 6 Bất biến kỹ thuật TUYỆT ĐỐI KHÔNG ĐƯỢC VI PHẠM

1. **Thứ tự XML & Tên ảnh chuẩn A→Z (Chống lỗi lệch frame CVAT):**
   - Trong `annotations.xml`, mọi thẻ `<image>` **BẮT BUỘC** được sắp xếp tăng dần theo bảng chữ cái (`A→Z`) theo tên file gốc (`name="0145b233-ee9c5b63.jpg"` — **KHÔNG** ghi tiền tố `images/` trong `name`), và đánh `id="0"` đến `id="N-1"` liên tục.
   - Khi nạp lên CVAT: khuyên dùng **Project → Actions → Import dataset → `CVAT 1.1`** (1 bước).
2. **Không bao giờ trộn nhãn gốc BDD100K:**
   - **CẤM** sao chép nhãn từ BDD100K gốc vào file nộp. Mọi box nộp phải là nhãn đã được người review kiểm duyệt và chuyển về `source="manual"`.
3. **Khớp 100% tập ảnh của gói được giao:**
   - Không gộp 2 gói vào 1 file nộp, không làm rớt ảnh, giữ đúng số ảnh và danh sách ảnh của gói input.
4. **Đặt đúng tên file nộp:**
   - Phải khớp **chính xác 100%** tên ở cột `Tên file nộp CHUẨN` (ví dụ `P4_AuditGT_01_An_done.zip`, `P4_Rare400_01_An_done.zip`, `P4_Add845_01_An_done.zip`, `P4_Test300v2_01_An_done.zip`).
5. **Tuân thủ cứng Guideline M32 (Bắt buộc đạt `0` lỗi rule trước khi nộp):**
   - **10 lớp hợp lệ duy nhất:** `pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign` (theo `00_Chung_BaoCao_Va_HuongDan/M32_CVAT_Labels_Phase1.json`).
   - **Ngưỡng kích thước cứng:** `width >= 20.0 px` **VÀ** `height >= 20.0 px` trên ảnh gốc `1280×720`. Xóa hoặc chỉnh mọi box có cạnh ngắn `< 20.0 px`.
   - **Không trùng box:** Mỗi vật chỉ có đúng `1` box (kiểm tra cả cùng lớp lẫn chéo lớp `IoU >= 0.80`).
   - **Loại trừ ngoài phạm vi:** Không vẽ nắp capo/taplo/gương xe ego (box sát mép đáy `ybr >= h - 25`, rộng `>= 400`, cao `<= 250`), phản chiếu, hình quảng cáo, mặt lưng biển báo.
   - **3 cặp lớp chuẩn:**
     - `car` vs `truck`: Sedan, SUV, MPV, **van thân liền** → **`car`**; chỉ **xe tải thùng, xe ben, đầu kéo, pickup thùng hở** → **`truck`**.
     - `pedestrian` vs `rider`: Người ngồi trên xe máy/xe đạp → **`rider`** (+ box xe riêng nếu xe `>= 20 px`); người đi bộ, đứng, **dắt xe**, **ngồi xe lăn** → **`pedestrian`**. Không để box `pedestrian` chồng lên box `motorcycle`/`bicycle` (`IoU > 0.15`) nếu đó thực chất là `rider`.
     - `bus` vs `truck`: Xe chở khách có cửa kính hành khách / xe buýt / school bus → **`bus`**; xe tải thùng kín giao hàng → **`truck`**.
   - **Cờ & Tag đầy đủ:**
     - `occluded="1"` khi bị che khuất một phần.
     - `outside_frame="true"` **chỉ khi** cạnh box chạm sát mép ảnh `<= 2 px` và vật bị mép ảnh cắt mất một phần.
     - Đủ 2 tag `timeofday` và `weather` cho mỗi ảnh; chuyển toàn bộ box sang `source="manual"`.
6. **Chạy QA tự kiểm trước khi upload lên Drive `T008`:**
   - Không upload file `.zip` khi script tự kiểm bên dưới còn lỗi hoặc vẫn còn `source="auto"`.

---

## 3. Script Tự kiểm bắt buộc trước khi nộp (Phải báo `PASS: 0 errors`)

Trước khi báo hoàn thành hoặc upload lên Google Drive `T008`, Agent **BẮT BUỘC** chạy script Python sau để đối chiếu file nộp (`DONE_ZIP`) với file input gốc (`INPUT_ZIP`):

```python
import sys, zipfile, xml.etree.ElementTree as ET
from pathlib import Path

INPUT_ZIP = Path(sys.argv[1])   # vd: 01_An/1_SuaDataYeu_320GT_An_80imgs.zip
DONE_ZIP  = Path(sys.argv[2])   # vd: P4_AuditGT_01_An_done.zip
CLASSES = {"pedestrian","rider","car","truck","bus","train","motorcycle","bicycle","traffic light","traffic sign"}

def read_xml(zp):
    with zipfile.ZipFile(zp) as z:
        x = [n for n in z.namelist() if n.lower().endswith(".xml")]
        assert len(x) == 1, f"Expected 1 XML in {{zp.name}}, found {{x}}"
        return ET.fromstring(z.read(x[0]))

def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0

r_in, r_out = read_xml(INPUT_ZIP), read_xml(DONE_ZIP)
in_names = sorted(Path(e.attrib["name"]).name for e in r_in.findall("image"))
out_els = r_out.findall("image")
out_names = [e.attrib["name"] for e in out_els]

errors, warnings = [], []
if any("/" in n or "\\\\" in n for n in out_names):
    errors.append("Image name contains folder prefix (e.g. 'images/'). Strip to bare filename.")
if out_names != sorted(out_names):
    errors.append("Images in XML are NOT sorted alphabetically A->Z.")
if [int(e.attrib["id"]) for e in out_els] != list(range(len(out_els))):
    errors.append("Image ids are not sequential 0..N-1.")
if sorted(Path(n).name for n in out_names) != in_names:
    errors.append(f"Image set mismatch: expected {{len(in_names)}}, got {{len(out_names)}}.")

auto_cnt = 0
for el in out_els:
    im, w, h = el.attrib["name"], float(el.attrib["width"]), float(el.attrib["height"])
    tags = {{t.attrib["label"] for t in el.findall("tag")}}
    if not {{"timeofday", "weather"}}.issubset(tags):
        errors.append(f"{{im}}: missing timeofday/weather tag")
    boxes = []
    for idx, b in enumerate(el.findall("box"), 1):
        lbl = b.attrib["label"]
        if lbl not in CLASSES:
            errors.append(f"{{im}} #{{idx}}: invalid class '{{lbl}}'")
        xy = [float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
        x1, y1, x2, y2 = xy
        bw, bh = x2 - x1, y2 - y1
        if min(round(bw, 2), round(bh, 2)) < 20.0:
            errors.append(f"{{im}} #{{idx}} ({{lbl}}): box {{bw:.2f}}x{{bh:.2f}} < 20 px")
        if x1 < -0.5 or y1 < -0.5 or x2 > w + 0.5 or y2 > h + 0.5:
            errors.append(f"{{im}} #{{idx}}: out of image bounds")
        if y2 >= h - 25 and bw >= 400 and bh <= 250:
            warnings.append(f"{{im}} #{{idx}} ({{lbl}}): possible ego-hood box at bottom edge {{bw:.0f}}x{{bh:.0f}}")
        if b.get("source") == "auto":
            auto_cnt += 1
        boxes.append((idx, lbl, xy))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            _, l1, xy1 = boxes[i]
            _, l2, xy2 = boxes[j]
            ov = box_iou(xy1, xy2)
            if ov >= 0.80:
                errors.append(f"{{im}}: duplicate overlap #{{boxes[i][0]}}({{l1}}) vs #{{boxes[j][0]}}({{l2}}) IoU={{ov:.2f}}")
            if {{l1, l2}} in [{{"pedestrian", "motorcycle"}}, {{"pedestrian", "bicycle"}}] and ov > 0.15:
                warnings.append(f"{{im}}: pedestrian overlaps {{l1 if l1!='pedestrian' else l2}} (IoU={{ov:.2f}}) — check if should be rider!")

print(f"Checked {{DONE_ZIP.name}}: {{len(out_els)}} imgs | auto_boxes={{auto_cnt}} | errors={{len(errors)}} | warnings={{len(warnings)}}")
for e in errors[:20]:
    print("  [ERR]", e)
for w_msg in warnings[:20]:
    print("  [WARN]", w_msg)
assert not errors, "FAILED QA — fix errors above before uploading!"
if auto_cnt > 0:
    print("WARNING: still has source='auto' boxes — verify you actually reviewed every image!")
print("PASS: 0 errors — safe to upload to Google Drive T008.")
```

---

## 4. Checklist nhanh trước khi bấm Nộp (Upload Drive `T008`)

- [ ] Đã kiểm tra **đủ 4 gói**, không nhầm Gói 4 (`Test_300_v2`) vào tập train.
- [ ] Export từ CVAT định dạng **`CVAT for images 1.1`** (tắt *Save images* cho nhẹ).
- [ ] Đặt đúng tên file nộp (`P4_AuditGT_*`, `P4_Rare400_*`, `P4_Add845_*`, `P4_Test300v2_*`).
- [ ] Script tự kiểm Mục 3 báo **`PASS: 0 errors`**, `auto_boxes=0`, và không còn `[WARN]` chưa xử lý.
"""


def build_human_guide_md(pack_info: dict, integrity_stats: dict) -> str:
    return f"""# M32 Phase 4 — Hướng dẫn Tổng hợp Dọn Data Yếu, Bổ sung Data & Sửa Test_300

- **Tổng quy mô gói Phase 4:** **{integrity_stats['total_images_across_16_zips']} ảnh** trong **16 file `.zip`** (chia cho 4 bạn: An, Long, Thành, Thúy; **không cần review chéo**).
- **Trạng thái kiểm định kỹ thuật trước khi giao:** `{integrity_stats['total_rule_violations']}` lỗi rule CVAT · `{integrity_stats['corrupt_images']}` ảnh hỏng · `100%` chống rò rỉ SHA-256.

## Cấu trúc thư mục
- `AGENT_INSTRUCTIONS_PHASE4.md` — Đưa file này cho AI Agent của bạn đọc trước khi bắt đầu.
- `00_Chung_BaoCao_Va_HuongDan/` — Báo cáo trực quan (`phase4_audit_report.html`), ảnh ví dụ Top 12 lỗi (`top12_weak_gt_examples.png`, `rare400_preview_top12.png`, `test300_top12_suspects.png`), danh sách CSV tổng hợp, schema `M32_CVAT_Labels_Phase1.json`, và báo cáo kiểm định `DATA_INTEGRITY_VERIFICATION_REPORT.json`.
- `01_An/`, `02_Long/`, `03_Thanh/`, `04_Thuy/` — Mỗi thư mục chứa:
  - 4 file `.zip` đánh số `1_` → `4_` để làm lần lượt.
  - `DOC_TRUOC_KHI_LAM_<Ten>.txt` — Hướng dẫn rút gọn.
  - `Goi_Can_Luu_Y_<Ten>.csv` — Danh sách các ảnh có cảnh báo/gợi ý cụ thể của riêng bạn (mở bằng Excel).

## Lưu ý cực kỳ quan trọng cho 4 gói
1. **Gói 1 (`1_SuaDataYeu_320GT_*`, 80 ảnh/người):** Mở `Goi_Can_Luu_Y_<Ten>.csv` lọc theo `Goi 1`, sửa các lỗi xung đột `rider/pedestrian`, thiếu lớp yếu, lệch lớp, bỏ sót rõ.
2. **Gói 2 (`2_BoSungLopYeu_BDD70k_*`, 100 ảnh/người):** Ảnh mới từ BDD100K 70k gốc chứa `train`, `motorcycle`, `rider`, `bicycle`. Xem cột `ly_do_goi_y` trong `Goi_Can_Luu_Y_<Ten>.csv` để biết ảnh đó có bao nhiêu `train`/`motorcycle`/`rider`/`bicycle` mà vẽ cho đủ và ôm thật sát mép bánh xe.
3. **Gói 3 (`3_BoSungData_845WBF_*`, 211–212 ảnh/người):** Ảnh mới hoàn toàn đã pre-label lại bằng `WBF V5+RT-DETR` (`6.904` box). Duyệt chuẩn, bật `Occluded` khi bị che khuất.
4. **Gói 4 (`4_SuaTest300_KHONG_TRAIN_*`, 14–30 ảnh/người):** Chỉ gồm ảnh `Test_300` của chính bạn để sửa thành `Test_300_v2`. **Tuyệt đối không trộn gói này vào train.**
"""


def build_member_doc_txt(mid: str, mcode: str, mdisp: str, zips: list[dict]) -> str:
    z1, z2, z3, z4 = zips
    return f"""=================================================================
M32 PHASE 4 — VIỆC CẦN LÀM CỦA {mdisp.upper()} (KHÔNG CẦN REVIEW CHÉO)
=================================================================

1. 4 GÓI CÔNG VIỆC CỦA BẠN (Làm lần lượt 1 -> 2 -> 3 -> 4):
   - Gói 1 (Sửa GT yếu cũ - {z1['imgs']} ảnh, {z1['boxes']} box):
     + File mở  : {z1['name']}
     + Gợi ý lỗi: Xem mục '1_SuaDataYeu' trong Goi_Can_Luu_Y_{mcode}.csv
     + Nộp thành: P4_AuditGT_{mid}_{mcode}_done.zip

   - Gói 2 (Bổ sung lớp yếu BDD70k - {z2['imgs']} ảnh, {z2['boxes']} box WBF):
     + File mở  : {z2['name']}
     + Lưu ý    : Ảnh chứa train/motorcycle/rider/bicycle. Xem cột ly_do_goi_y trong
                  Goi_Can_Luu_Y_{mcode}.csv để vẽ đủ các box lớp yếu (đặc biệt là 'train')
                  và kéo box ôm sát mép xe máy/xe đạp.
     + Nộp thành: P4_Rare400_{mid}_{mcode}_done.zip

   - Gói 3 (Bổ sung 845 ảnh sạch pre-label WBF - {z3['imgs']} ảnh, {z3['boxes']} box):
     + File mở  : {z3['name']}
     + Lưu ý    : Duyệt chuẩn toàn ảnh, xóa box sai nếu có, bật Occluded khi bị che khuất.
     + Nộp thành: P4_Add845_{mid}_{mcode}_done.zip

   - Gói 4 (Sửa Test_300 thành Test_300_v2 - {z4['imgs']} ảnh, {z4['boxes']} box):
     + File mở  : {z4['name']}
     + CẢNH BÁO : ĐÂY LÀ ẢNH TEST_300 DO CHÍNH BẠN GÁN Ở PHASE 2.
                  TUYỆT ĐỐI KHÔNG TRỘN GÓI NÀY VÀO TẬP TRAIN!
                  Xem mục '4_SuaTest300' trong Goi_Can_Luu_Y_{mcode}.csv để sửa đúng lỗi.
     + Nộp thành: P4_Test300v2_{mid}_{mcode}_done.zip

2. QUY TRÌNH MỚI PHASE 4:
   - KHÔNG cần review chéo với bạn khác.
   - Tự kiểm kỹ bằng guideline M32 (hoặc chạy script QA trong AGENT_INSTRUCTIONS_PHASE4.md)
     trước khi nộp lên Google Drive T008.

3. CÁCH NẠP VÀ XUẤT CVAT CHUẨN:
   - Nạp 1 bước: Project M32 -> Actions -> Import dataset -> CVAT 1.1 -> chọn file .zip.
   - Duyệt xong chuyển source='manual', bấm Save -> Actions -> Export task dataset
     -> CVAT for images 1.1 (tắt Save images cho nhẹ) -> đặt đúng tên nộp ở mục 1.

4. 5 QUY TẮC CỨNG CẦN NHỚ:
   - Chỉ giữ box >= 20 px CẢ chiều rộng lẫn chiều cao.
   - Không vẽ 2 box chồng lên 1 vật; không vẽ nắp capo xe gắn camera.
   - Van thân liền -> car; tải thùng/ben/đầu kéo/pickup thùng hở -> truck.
   - Ngồi trên xe 2 bánh -> rider (+ box xe riêng); đi bộ/dắt xe/xe lăn -> pedestrian.
   - Bật Occluded=1 khi vật bị che một phần; outside_frame=true chỉ khi chạm mép <= 2 px.
"""


def main():
    # Rebuild unified folder cleanly
    if DRIVE_DIR.exists():
        shutil.rmtree(DRIVE_DIR)
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    # Copy shared files into 00_Chung_BaoCao_Va_HuongDan
    shared_copies = [
        (ROOT / "M32_CVAT_Labels_Phase1.json", SHARED_DIR / "M32_CVAT_Labels_Phase1.json"),
        (SRC_P4 / "phase4_audit_report.html", SHARED_DIR / "phase4_audit_report.html"),
        (SRC_P4 / "top12_weak_gt_examples.png", SHARED_DIR / "top12_weak_gt_examples.png"),
        (SRC_P4 / "03_Data_BoSung_400_LopYeu_BDD70k" / "rare400_preview_top12.png", SHARED_DIR / "rare400_preview_top12.png"),
        (SRC_P4 / "04_Test_300_v2_CanSua" / "test300_top12_suspects.png", SHARED_DIR / "test300_top12_suspects.png"),
        (SRC_P4 / "weak_data_selected_320.csv", SHARED_DIR / "weak_data_selected_320.csv"),
        (SRC_P4 / "03_Data_BoSung_400_LopYeu_BDD70k" / "rare400_manifest.csv", SHARED_DIR / "rare400_manifest.csv"),
        (SRC_P4 / "add_data_845_manifest.csv", SHARED_DIR / "add_data_845_manifest.csv"),
        (SRC_P4 / "04_Test_300_v2_CanSua" / "test300_audit_selected.csv", SHARED_DIR / "test300_audit_selected.csv"),
    ]
    for src, dst in shared_copies:
        assert src.exists(), f"Missing shared source: {src}"
        shutil.copy2(src, dst)

    # Load CSV hints per member
    weak_rows = list(csv.DictReader((SRC_P4 / "weak_data_selected_320.csv").open(encoding="utf-8-sig")))
    rare_rows = list(csv.DictReader((SRC_P4 / "03_Data_BoSung_400_LopYeu_BDD70k" / "rare400_manifest.csv").open(encoding="utf-8-sig")))
    test_rows = list(csv.DictReader((SRC_P4 / "04_Test_300_v2_CanSua" / "test300_audit_selected.csv").open(encoding="utf-8-sig")))

    pack_info = {}
    all_target_zips = []

    for mid, mcode, mdisp in MEMBERS:
        mdir = DRIVE_DIR / f"{mid}_{mcode}"
        mdir.mkdir(parents=True, exist_ok=True)

        src1 = find_single_zip(SRC_P4 / "01_Data_Yeu_NghiLoi_3155GT", f"M32_P4_Audit_{mid}_{mcode}_*.zip")
        src2 = find_single_zip(SRC_P4 / "03_Data_BoSung_400_LopYeu_BDD70k", f"M32_P4_Rare400_{mid}_{mcode}_*.zip")
        src3 = find_single_zip(SRC_P4 / "02_Data_BoSung_845_WBF", f"M32_P4_AddData_{mid}_{mcode}_*.zip")
        src4 = find_single_zip(SRC_P4 / "04_Test_300_v2_CanSua", f"M32_P4_Test300Fix_{mid}_{mcode}_*.zip")

        n1, b1, _ = count_zip_stats(src1)
        n2, b2, _ = count_zip_stats(src2)
        n3, b3, _ = count_zip_stats(src3)
        n4, b4, _ = count_zip_stats(src4)

        specs = [
            ("1_SuaDataYeu", src1, mdir / f"1_SuaDataYeu_320GT_{mcode}_{n1}imgs.zip", n1, b1),
            ("2_BoSungLopYeu", src2, mdir / f"2_BoSungLopYeu_BDD70k_{mcode}_{n2}imgs.zip", n2, b2),
            ("3_BoSung845", src3, mdir / f"3_BoSungData_845WBF_{mcode}_{n3}imgs.zip", n3, b3),
            ("4_SuaTest300", src4, mdir / f"4_SuaTest300_KHONG_TRAIN_{mcode}_{n4}imgs.zip", n4, b4),
        ]
        z_entries = []
        for ptag, s_zp, d_zp, ni, nb in specs:
            shutil.copy2(s_zp, d_zp)
            sz = round(d_zp.stat().st_size / 1e6, 2)
            ent = {"tag": ptag, "name": d_zp.name, "path": d_zp, "imgs": ni, "boxes": nb, "size_mb": sz, "member": mcode}
            z_entries.append(ent)
            all_target_zips.append(ent)

        pack_info[mcode] = {"id": mid, "disp": mdisp, "dir": mdir, "zips": z_entries}

        # Personalized DOC_TRUOC_KHI_LAM
        (mdir / f"DOC_TRUOC_KHI_LAM_{mcode}.txt").write_text(
            build_member_doc_txt(mid, mcode, mdisp, z_entries), encoding="utf-8"
        )

        # Personalized Goi_Can_Luu_Y_<Name>.csv
        notes_rows = []
        for r in weak_rows:
            if r["assignee"] == mcode:
                notes_rows.append({
                    "goi": "1_SuaDataYeu_320GT",
                    "muc_uu_tien": r["weakness_score"],
                    "anh": r["image"],
                    "so_box_hien_tai": r["n_gt"],
                    "ly_do_goi_y": r["reasons"],
                })
        for r in rare_rows:
            if r["assignee"] == mcode:
                notes_rows.append({
                    "goi": "2_BoSungLopYeu_BDD70k",
                    "muc_uu_tien": r["primary_quota"],
                    "anh": r["image"],
                    "so_box_hien_tai": r["wbf_n_boxes"],
                    "ly_do_goi_y": f"BDD co: {r['bdd_rare_hint']} (WBF da gan san {r['wbf_weak_boxes']} box lop yeu)",
                })
        for r in test_rows:
            if r["assignee"] == mcode:
                notes_rows.append({
                    "goi": "4_SuaTest300_KHONG_TRAIN",
                    "muc_uu_tien": r["weakness_score"],
                    "anh": r["image"],
                    "so_box_hien_tai": r["n_gt"],
                    "ly_do_goi_y": r["reasons"],
                })
        with (mdir / f"Goi_Can_Luu_Y_{mcode}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["goi", "muc_uu_tien", "anh", "so_box_hien_tai", "ly_do_goi_y"])
            w.writeheader()
            w.writerows(notes_rows)

    # =========================================================================
    # DEEP AUTOMATED DATA INTEGRITY VERIFICATION ON ALL 16 ZIPS IN DRIVE_DIR
    # =========================================================================
    print("Running deep verification across all 16 ZIPs in M32_Phase4_ChiaViec_Drive...")
    labels_schema = json.loads(LABELS_JSON.read_text(encoding="utf-8-sig"))
    schema_map = {l["name"]: l for l in labels_schema}

    # Build reference sets for anti-leakage & Test_300 owner checks
    zip5k_names, zip5k_shas = set(), set()
    with zipfile.ZipFile(DATASET_ZIP) as dz:
        for r in csv.DictReader(io.StringIO(dz.read("bdd100k-m32-5k/metadata/images.csv").decode("utf-8-sig"))):
            zip5k_names.add(r["image"])
            zip5k_shas.add(r["sha256"])

    def folder_stems_shas(folder: Path):
        ns, shs = set(), set()
        for p in folder.rglob("*.jpg"):
            ns.add(p.name)
            shs.add(sha256_bytes(p.read_bytes()))
        return ns, shs

    train_ref_n, train_ref_s = folder_stems_shas(V3_DS / "images" / "train")
    val_ref_n, val_ref_s = folder_stems_shas(V3_DS / "images" / "val")
    test_ref_n, test_ref_s = folder_stems_shas(V3_DS / "images" / "test")
    ext_ref_n, ext_ref_s = folder_stems_shas(EXT1000_DIR)

    # Original Test_300 author ownership
    orig_test_owners = {}
    for _, mcode, _ in MEMBERS:
        with zipfile.ZipFile(TEST_ZIPS_DIR / f"Test_{pack_info[mcode]['id']}_{mcode}_done.zip") as tz:
            tr = ET.fromstring(tz.read("annotations.xml"))
            for el in tr.findall("image"):
                orig_test_owners[Path(el.attrib["name"]).name] = mcode

    tag_sets_names = {"1_SuaDataYeu": set(), "2_BoSungLopYeu": set(), "3_BoSung845": set(), "4_SuaTest300": set()}
    tag_sets_shas = {"1_SuaDataYeu": set(), "2_BoSungLopYeu": set(), "3_BoSung845": set(), "4_SuaTest300": set()}

    total_imgs = 0
    total_boxes = 0
    total_rules = 0
    total_hints = 0
    total_dups = 0
    corrupt_imgs = 0
    zip_reports = []

    for ent in all_target_zips:
        zp: Path = ent["path"]
        assert zp.exists(), f"Missing output zip: {zp}"
        with zipfile.ZipFile(zp) as zf:
            bad = zf.testzip()
            assert bad is None, f"Corrupt zip member {bad} in {zp.name}"
            names_in_zip = set(zf.namelist())
            assert "annotations.xml" in names_in_zip, f"Missing annotations.xml in {zp.name}"
            jpg_entries = sorted(n for n in names_in_zip if n.startswith("images/") and n.endswith(".jpg"))
            root = ET.fromstring(zf.read("annotations.xml"))
            img_els = root.findall("image")
            xml_names = [e.attrib["name"] for e in img_els]

            # Structural XML checks
            assert not any("/" in n or "\\" in n for n in xml_names), f"Folder prefix in XML name: {zp.name}"
            assert xml_names == sorted(xml_names), f"XML not sorted A->Z in {zp.name}"
            assert [int(e.attrib["id"]) for e in img_els] == list(range(len(img_els))), f"Bad image IDs in {zp.name}"
            assert [f"images/{n}" for n in xml_names] == jpg_entries, f"XML <-> images/ mismatch in {zp.name}"

            z_rules, z_hints, z_dups, z_boxes = 0, 0, 0, 0
            z_cls = Counter()
            for el in img_els:
                fn = el.attrib["name"]
                w, h = int(el.attrib["width"]), int(el.attrib["height"])
                raw_jpg = zf.read(f"images/{fn}")
                assert len(raw_jpg) > 1000, f"Tiny/empty JPG {fn} in {zp.name}"
                try:
                    with Image.open(io.BytesIO(raw_jpg)) as im:
                        im.verify()
                    with Image.open(io.BytesIO(raw_jpg)) as im:
                        assert im.size == (w, h), f"Dim mismatch {fn}: {im.size} vs {(w, h)}"
                except Exception as e:
                    corrupt_imgs += 1
                    raise AssertionError(f"Corrupt JPEG {fn} in {zp.name}: {e}")

                sha = sha256_bytes(raw_jpg)
                # Ensure no duplicate image within same pack
                assert fn not in tag_sets_names[ent["tag"]], f"Duplicate image {fn} in {ent['tag']}"
                assert sha not in tag_sets_shas[ent["tag"]], f"Duplicate SHA {fn} in {ent['tag']}"
                tag_sets_names[ent["tag"]].add(fn)
                tag_sets_shas[ent["tag"]].add(sha)

                if ent["tag"] == "4_SuaTest300":
                    assert orig_test_owners.get(fn) == ent["member"], f"Wrong Test_300 owner for {fn}: {orig_test_owners.get(fn)} vs {ent['member']}"

                boxes = [
                    dict(
                        label=b.attrib["label"],
                        xy=[float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")],
                        occluded=b.get("occluded") == "1",
                        attrs={a.get("name"): a.text or "" for a in b.findall("attribute")},
                        source=b.get("source", ""),
                    )
                    for b in el.findall("box")
                ]
                tags = [
                    dict(label=t.attrib["label"], attrs={a.get("name"): a.text or "" for a in t.findall("attribute")})
                    for t in el.findall("tag")
                ]
                z_boxes += len(boxes)
                for b in boxes:
                    z_cls[b["label"]] += 1

                # Guideline checks
                for iss in inspect_frame(dict(name=fn, w=w, h=h, team=boxes, tags=tags), schema_map):
                    if iss["level"] == "rule":
                        z_rules += 1
                    else:
                        z_hints += 1

                # Class-agnostic duplicate IoU >= 0.85 check
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        if iou_xyxy(boxes[i]["xy"], boxes[j]["xy"]) >= 0.85:
                            z_dups += 1

            assert z_rules == 0, f"Guideline rule hits ({z_rules}) in {zp.name}"
            assert z_dups == 0, f"Class-agnostic duplicate IoU>=0.85 ({z_dups}) in {zp.name}"
            total_imgs += len(img_els)
            total_boxes += z_boxes
            total_rules += z_rules
            total_hints += z_hints
            total_dups += z_dups
            zip_reports.append({
                "member": ent["member"], "zip": zp.name, "tag": ent["tag"],
                "images": len(img_els), "boxes": z_boxes, "size_mb": ent["size_mb"],
                "rule_violations": z_rules, "hints": z_hints, "class_agnostic_dups": z_dups,
                "classes": dict(z_cls),
            })

    # Global cross-pack & anti-leakage assertions
    assert len(all_target_zips) == 16
    assert total_imgs == 320 + 400 + 845 + 83 == 1648, f"Expected 1648 imgs, got {total_imgs}"
    assert corrupt_imgs == 0

    n1, s1 = tag_sets_names["1_SuaDataYeu"], tag_sets_shas["1_SuaDataYeu"]
    n2, s2 = tag_sets_names["2_BoSungLopYeu"], tag_sets_shas["2_BoSungLopYeu"]
    n3, s3 = tag_sets_names["3_BoSung845"], tag_sets_shas["3_BoSung845"]
    n4, s4 = tag_sets_names["4_SuaTest300"], tag_sets_shas["4_SuaTest300"]

    assert len(n1) == 320 and n1.issubset(train_ref_n)
    assert len(n2) == 400 and len(n2 & zip5k_names) == 0 and len(s2 & zip5k_shas) == 0
    assert len(n3) == 845 and len(n3 & train_ref_n) == 0 and len(s3 & train_ref_s) == 0
    assert len(n4) == 83 and n4.issubset(test_ref_n)

    # Disjoint across all 4 packs
    for a_name, a_set, a_sha in [("p1", n1, s1), ("p2", n2, s2), ("p3", n3, s3), ("p4", n4, s4)]:
        for b_name, b_set, b_sha in [("p1", n1, s1), ("p2", n2, s2), ("p3", n3, s3), ("p4", n4, s4)]:
            if a_name < b_name:
                assert len(a_set & b_set) == 0, f"Filename overlap {a_name} vs {b_name}"
                assert len(a_sha & b_sha) == 0, f"SHA-256 overlap {a_name} vs {b_name}"

    # Train packs (1,2,3) MUST have 0 overlap with Val_300, Test_300, ext1000
    train_packs_n = n1 | n2 | n3
    train_packs_s = s1 | s2 | s3
    guard_n = val_ref_n | test_ref_n | ext_ref_n
    guard_s = val_ref_s | test_ref_s | ext_ref_s
    assert len(train_packs_n & guard_n) == 0, "Train packs overlap Val/Test/ext1000 by filename!"
    assert len(train_packs_s & guard_s) == 0, "Train packs overlap Val/Test/ext1000 by SHA-256!"

    integrity_stats = {
        "verified": True,
        "total_zips": len(all_target_zips),
        "total_images_across_16_zips": total_imgs,
        "total_boxes_across_16_zips": total_boxes,
        "corrupt_images": corrupt_imgs,
        "total_rule_violations": total_rules,
        "total_class_agnostic_dups_iou85": total_dups,
        "total_soft_hints": total_hints,
        "anti_leakage_checks": {
            "pack1_subset_of_v3_train": True,
            "pack2_zero_overlap_with_5000_zip_and_ext1000_sha256": True,
            "pack3_zero_overlap_with_train_val_test_ext1000_sha256": True,
            "pack4_subset_of_test300_and_100pct_original_author_matched": True,
            "all_4_packs_mutually_disjoint_sha256": True,
        },
        "zips": zip_reports,
    }
    (SHARED_DIR / "DATA_INTEGRITY_VERIFICATION_REPORT.json").write_text(
        json.dumps(integrity_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write root AGENT_INSTRUCTIONS_PHASE4.md & shared HUONG_DAN_TONG_PHASE4.md
    agent_md = build_agent_instructions_md(pack_info)
    (DRIVE_DIR / "AGENT_INSTRUCTIONS_PHASE4.md").write_text(agent_md, encoding="utf-8")
    (SHARED_DIR / "HUONG_DAN_TONG_PHASE4.md").write_text(build_human_guide_md(pack_info, integrity_stats), encoding="utf-8")

    # Verify every .zip filename mentioned in AGENT_INSTRUCTIONS_PHASE4.md & DOC_TRUOC_KHI_LAM_*.txt exists in the target member folder
    for mid, mcode, _ in MEMBERS:
        doc_txt = (DRIVE_DIR / f"{mid}_{mcode}" / f"DOC_TRUOC_KHI_LAM_{mcode}.txt").read_text(encoding="utf-8")
        for ent in pack_info[mcode]["zips"]:
            assert ent["name"] in agent_md, f"Missing {ent['name']} in AGENT_INSTRUCTIONS_PHASE4.md"
            assert ent["name"] in doc_txt, f"Missing {ent['name']} in DOC_TRUOC_KHI_LAM_{mcode}.txt"
            assert ent["path"].exists()

    print("\n=== UNIFIED PHASE 4 DRIVE PACKAGE & DEEP VERIFICATION PASS ===")
    print(f"Folder: {DRIVE_DIR}")
    print(f"Verified {integrity_stats['total_zips']} ZIPs | {total_imgs} JPEGs | {total_boxes} boxes | rules={total_rules} | dups={total_dups} | corrupt={corrupt_imgs}")
    for mid, mcode, _ in MEMBERS:
        zs = pack_info[mcode]["zips"]
        tot_i = sum(z["imgs"] for z in zs)
        tot_b = sum(z["boxes"] for z in zs)
        tot_mb = round(sum(z["size_mb"] for z in zs), 2)
        print(f"  {mid}_{mcode}: {tot_i} imgs, {tot_b} boxes, {tot_mb} MB -> {[z['name'] for z in zs]}")


if __name__ == "__main__":
    main()
