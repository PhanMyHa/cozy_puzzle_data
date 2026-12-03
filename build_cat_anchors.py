"""Tạo cat_funiture/cat_anchors.json: chỗ đội đầu và đeo cổ trên từng ảnh mèo trong phòng.

Toạ độ là tỉ lệ 0..1 theo ảnh, góc tính bằng độ, chiều kim đồng hồ.
Sửa số ở bảng dưới rồi chạy:  python build_cat_anchors.py  và  python preview_anchors.py
"""
import json
import math
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).parent

# Ảnh tĩnh: (đầu x, đầu y, cằm x, cằm y, bề rộng cổ)
STATIC = {
    "item_001": (0.47, 0.145, 0.465, 0.515, 0.46),
    "item_002": (0.465, 0.145, 0.455, 0.52, 0.48),
    "item_003": (0.48, 0.135, 0.475, 0.505, 0.47),
    "item_004": (0.46, 0.135, 0.46, 0.525, 0.54),
    "item_005": (0.475, 0.14, 0.475, 0.51, 0.45),
    "item_006": (0.475, 0.135, 0.47, 0.50, 0.52),
    "item_007": (0.455, 0.14, 0.45, 0.515, 0.41),
    "item_008": (0.475, 0.15, 0.47, 0.53, 0.46),
    "item_009": (0.455, 0.15, 0.45, 0.505, 0.47),
    "item_010": (0.47, 0.125, 0.47, 0.50, 0.56),
}

# Frame: (đầu x, đầu y, góc đầu, cằm x, cằm y, bề rộng cổ, [chân che cổ: (x, y, rx, ry)])
# cằm = None: tư thế này giấu cổ nên không vẽ đồ ở cổ.
FRAMES = {
    "liem_chan": [
        (0.435, 0.205, 0, (0.43, 0.49), 0.34, []),
        (0.435, 0.205, 0, (0.43, 0.49), 0.34, [(0.53, 0.635, 0.10, 0.058)]),
        (0.43, 0.205, 0, (0.425, 0.49), 0.34, [(0.385, 0.535, 0.088, 0.075)]),
        (0.425, 0.21, 2, (0.42, 0.50), 0.34, [(0.378, 0.545, 0.09, 0.075)]),
        (0.41, 0.205, 0, (0.405, 0.495), 0.34, [(0.37, 0.543, 0.09, 0.073)]),
        (0.415, 0.205, 0, (0.41, 0.495), 0.34, [(0.35, 0.592, 0.077, 0.055)]),
        (0.41, 0.205, 0, (0.40, 0.495), 0.34, [(0.385, 0.635, 0.075, 0.062)]),
        (0.395, 0.205, 0, (0.39, 0.49), 0.34, []),
    ],
    "nhay_vui": [
        (0.45, 0.41, 0, (0.44, 0.69), 0.33, []),
        (0.41, 0.45, 0, (0.375, 0.74), 0.33, []),
        (0.38, 0.55, -9, (0.375, 0.825), 0.30, [(0.555, 0.865, 0.062, 0.055)]),
        (0.33, 0.29, -16, (0.40, 0.53), 0.30, []),
        (0.38, 0.215, -5, (0.39, 0.455), 0.30, []),
        (0.40, 0.405, -10, (0.43, 0.675), 0.30, []),
        (0.40, 0.56, -3, (0.40, 0.815), 0.30, []),
        (0.41, 0.41, 0, (0.41, 0.695), 0.33, []),
    ],
    "vay_duoi": [
        (0.415, 0.315, 0, (0.41, 0.595), 0.33, []),
        (0.42, 0.315, 0, (0.415, 0.595), 0.33, []),
        (0.42, 0.315, 0, (0.415, 0.595), 0.33, []),
        (0.41, 0.315, 0, (0.405, 0.595), 0.33, []),
        (0.40, 0.315, 0, (0.395, 0.595), 0.33, []),
        (0.40, 0.315, 0, (0.395, 0.595), 0.33, []),
        (0.40, 0.315, 0, (0.395, 0.595), 0.33, []),
        (0.385, 0.315, 0, (0.38, 0.595), 0.33, []),
    ],
    "vuon_nguoi": [
        (0.42, 0.115, 0, (0.415, 0.40), 0.33, []),
        (0.37, 0.25, 4, (0.33, 0.515), 0.30, []),
        (0.355, 0.30, -6, (0.35, 0.57), 0.28, [(0.175, 0.665, 0.12, 0.03), (0.40, 0.665, 0.11, 0.03)]),
        (0.405, 0.40, -8, None, 0, []),
        (0.38, 0.29, -3, (0.37, 0.555), 0.28, [(0.30, 0.66, 0.09, 0.03), (0.51, 0.665, 0.09, 0.03)]),
        (0.45, 0.175, 8, (0.395, 0.43), 0.31, []),
        (0.43, 0.135, 0, (0.38, 0.40), 0.31, []),
        (0.415, 0.115, 0, (0.41, 0.40), 0.33, []),
    ],
}


def r(value):
    return round(value, 4)


def chin_cover(size, chin, half, rise, angle):
    """Phần đầu phía trên đường cằm, vẽ đè lên đồ đeo cổ."""
    width, height = size
    cx, cy = chin[0] * width, chin[1] * height
    points = [(half * t / 5, -rise * (t / 5) ** 2) for t in range(-5, 6)]
    points += [(half, -0.2), (-half, -0.2)]
    out = []
    sin, cos = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    for dx, dy in points:
        px, py = dx * width, dy * height
        out.append([r((cx + px * cos - py * sin) / width), r((cy + px * sin + py * cos) / height)])
    return out


def oval(x, y, rx, ry):
    steps = 12
    return [[r(x + rx * math.cos(2 * math.pi * i / steps)), r(y + ry * math.sin(2 * math.pi * i / steps))]
            for i in range(steps)]


def entry(path, head, head_w, head_angle, chin, neck_w, rise, paws):
    size = Image.open(ROOT / path).size
    data = {"head": {"x": r(head[0]), "y": r(head[1]), "w": head_w, "angle": head_angle}}
    if chin:
        data["neck"] = {"x": r(chin[0]), "y": r(chin[1]), "w": neck_w, "angle": head_angle}
        data["cover"] = [chin_cover(size, chin, head_w * 0.46, rise, head_angle)] + [oval(*p) for p in paws]
    return data


def main():
    cats = {}
    for name, (hx, hy, cx, cy, neck_w) in STATIC.items():
        path = f"cat_funiture/cat/{name}.webp"
        cats[path] = entry(path, (hx, hy), 0.76, 0, (cx, cy), neck_w, 0.07, [])
    for clip, frames in FRAMES.items():
        for index, (hx, hy, angle, chin, neck_w, paws) in enumerate(frames, 1):
            path = f"cat_funiture/cat_action_002/{clip}/{clip}_{index:03d}.webp"
            cats[path] = entry(path, (hx, hy), 0.54, angle, chin, neck_w, 0.05, paws)
    body = ",\n".join(f"    {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in cats.items())
    (ROOT / "cat_funiture" / "cat_anchors.json").write_text(
        '{\n  "schema_version": 1,\n  "cats": {\n' + body + "\n  }\n}\n", encoding="utf-8", newline="\n")
    print(f"Đã ghi anchor cho {len(cats)} ảnh")


if __name__ == "__main__":
    main()
