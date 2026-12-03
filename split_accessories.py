"""Tách bộ phụ kiện (4 hàng x 5 món) thành accessories/*.webp và viết accessories.json.

Đồ đeo cổ được cắt bỏ vòng sau gáy và lớp lót, chỉ giữ phần trước ngực.

python split_accessories.py   rồi   python preview_anchors.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).parent
SHEET = "Bộ phụ kiện cổ áo pastel kawaii đa dạng.png"
OUT = ROOT / "accessories"

# Dưới ngưỡng này là quầng mờ quanh món đồ
HAZE = 40

# Đồ đội đầu: (id, tên, giá, scale so với bề rộng đầu)
CROWNS = [
    ("royal_crown", "Royal Crown", 60, 0.52),
    ("heart_tiara", "Heart Tiara", 60, 0.52),
    ("paw_crown", "Paw Crown", 80, 0.52),
    ("ice_tiara", "Ice Tiara", 80, 0.52),
    ("ribbon_crown", "Ribbon Crown", 70, 0.50),
]
# Đồ đeo cổ: (id, tên, giá, y của mép trên vòng trước tính từ đỉnh món đồ trong ảnh gốc)
COLLARS = [
    ("pink_bell", "Pink Bell", 25, 55),
    ("blue_fish", "Blue Fish", 25, 54),
    ("purple_star", "Purple Star", 25, 55),
    ("heart_lace", "Heart Lace", 35, 45),
    ("mint_daisy", "Mint Daisy", 25, 55),
]
BANDANAS = [
    ("pink_bandana", "Gingham Bandana", 30, 61),
    ("fish_bandana", "Fish Bandana", 30, 62),
    ("teddy_bandana", "Teddy Bandana", 30, 62),
    ("star_bandana", "Star Bandana", 30, 68),
    ("clover_bandana", "Clover Bandana", 30, 63),
]
RIBBONS = [
    ("sunny_bow", "Sunny Bow", 40, 54),
    ("sailor_ribbon", "Sailor Ribbon", 40, 62),
    ("bell_lace", "Bell Lace", 45, 54),
    ("sage_daisy", "Sage Daisy", 40, 46),
    ("lilac_pompom", "Lilac Pompom", 45, 52),
]
# Hàng trên ảnh gốc, theo thứ tự từ trên xuống
ROWS = [COLLARS, CROWNS, BANDANAS, RIBBONS]
# Thứ tự bán trong chợ
SHOP = [CROWNS, COLLARS, BANDANAS, RIBBONS]

# Mép lót đi từ đầu nhọn bên trái xuống giữa: (vị trí ngang, độ sâu), đối xứng
EDGE = [(0.0, 0.0), (0.05, 0.48), (0.12, 0.75), (0.22, 0.90), (0.35, 0.98), (0.5, 1.0)]
# Độ rộng giữa hai đầu nhọn so với bề rộng cổ mèo
FIT = 0.92
# Khăn nơ có hai đầu nhọn gần nhau nên thu lại cho khỏi quá khổ
RIBBON_FIT = 0.84


def pieces(sheet):
    """20 món theo từng hàng, trái sang phải; mỗi món chỉ chứa pixel của chính nó."""
    pixels = np.array(sheet)
    pixels[pixels[:, :, 3] < HAZE] = 0
    labels, _ = ndimage.label(pixels[:, :, 3] > 0, structure=np.ones((3, 3)))
    found = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        own = labels[box] == index
        if own.sum() <= 500:
            continue
        cut = pixels[box].copy()
        cut[~own] = 0
        found.append((box[0].start, box[1].start, Image.fromarray(cut)))
    assert len(found) == 20, f"tìm thấy {len(found)} món, cần 20"
    found.sort(key=lambda p: p[0])
    return [[p[2] for p in sorted(found[i:i + 5], key=lambda p: p[1])] for i in range(0, 20, 5)]


def front_only(image, depth):
    """Xóa phần nằm trên mép lót. Trả về (ảnh, khoảng cách hai đầu nhọn, tâm mép trên)."""
    alpha = np.array(image)[:, :, 3] > 128
    half = image.width // 2

    def tip(columns):
        tops = [(int(np.argmax(alpha[:, x])), x) for x in columns if alpha[:, x].any()]
        y = min(tops)[0]
        xs = [x for top, x in tops if top <= y + 1]
        return sum(xs) / len(xs), y

    (left, ly), (right, ry) = tip(range(half)), tip(range(half, image.width))
    curve = EDGE + [(1 - t, d) for t, d in reversed(EDGE[:-1])]
    outline = []
    for t, d in curve:
        top = ly + (ry - ly) * t
        outline.append((left + (right - left) * t, top + (depth - top) * d))
    k = 4
    mask = Image.new("L", (image.width * k, image.height * k), 255)
    ImageDraw.Draw(mask).polygon([(x * k, y * k) for x, y in [(left, -9)] + outline + [(right, -9)]], fill=0)
    mask = np.array(mask.resize(image.size, Image.LANCZOS)) / 255
    pixels = np.array(image)
    pixels[:, :, 3] = (pixels[:, :, 3] * mask).astype(np.uint8)
    cut = Image.fromarray(pixels)
    box = cut.getbbox()
    middle = ((left + right) / 2 - box[0], depth - box[1])
    return cut.crop(box), right - left, middle


def main():
    OUT.mkdir(exist_ok=True)
    sheet = Image.open(ROOT / SHEET).convert("RGBA")
    entries = {}
    for row, images in zip(ROWS, pieces(sheet)):
        for spec, image in zip(row, images):
            key, name, price = spec[:3]
            if row is CROWNS:
                slot, pivot, scale = "head", (0.5, 0.86), spec[3]
            else:
                image, span, (x, y) = front_only(image, spec[3])
                slot, scale = "neck", (RIBBON_FIT if row is RIBBONS else FIT) * image.width / span
                # Mép trên chui nhẹ xuống dưới cằm
                pivot = (x / image.width, (y + 5) / image.height)
            image.save(OUT / f"{key}.webp", quality=95, method=6)
            entries[key] = {
                "id": key, "name": name, "slot": slot, "price": price, "image": f"accessories/{key}.webp",
                "pivot": {"x": round(pivot[0], 3), "y": round(pivot[1], 3)}, "scale": round(scale, 3),
            }
    body = ",\n".join("    " + json.dumps(entries[spec[0]]) for row in SHOP for spec in row)
    (OUT / "accessories.json").write_text(
        '{\n  "schema_version": 1,\n  "accessories": [\n' + body + "\n  ]\n}\n", encoding="utf-8", newline="\n")
    print(f"Đã tách {len(entries)} món vào", OUT)


if __name__ == "__main__":
    main()
