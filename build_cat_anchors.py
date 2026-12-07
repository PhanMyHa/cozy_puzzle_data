"""Tạo cat_funiture/cat_anchors.json: chỗ đội đầu và đeo cổ trên từng ảnh mèo trong phòng.

Toạ độ là tỉ lệ 0..1 theo ảnh, góc tính bằng độ, chiều kim đồng hồ.
Sửa số ở bảng dưới rồi chạy:  python build_cat_anchors.py  và  python preview_anchors.py
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import build_idle_frames as idle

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

# Các mèo còn lại: chỉ đánh dấu frame 001 của mỗi hành động, các frame sau được dò theo.
# Toạ độ pixel đọc trên lưới 2x: x = pixel/2, y = pixel/2 + 60.
# (đầu), góc đầu, (cằm) hoặc None khi tư thế giấu cổ, [chân che cổ: (x, y, rx, ry)]
def at(x, y):
    return (x / 2, y / 2 + 60)


def pose(head, chin=None, angle=0, paw=None):
    paws = [(*at(paw[0], paw[1]), paw[2] / 2, paw[3] / 2)] if paw else []
    return (at(*head), angle, at(*chin) if chin else None, paws)


TRACKED = {
    "001": {
        "vay_duoi": pose((143, 108), (118, 260)),
        "di_bo": pose((126, 96), (96, 246)),
        "an": pose((140, 135), (122, 283), paw=(112, 294, 28, 30)),
        "nhay_vui": pose((143, 92), (138, 212)),
        "ngu": pose((125, 232)),
        "vuon_nguoi": pose((156, 228)),
    },
    "002": {
        "di_bo": pose((141, 108), (112, 262)),
        "an": pose((157, 205)),
        "ngu": pose((135, 250)),
        "lan_loc": pose((112, 232), angle=-50),
    },
    "003": {
        "vay_duoi": pose((130, 100), (115, 256)),
        "di_bo": pose((126, 96), (96, 255)),
        "an": pose((132, 128), (120, 283), paw=(104, 296, 30, 35)),
        "nhay_vui": pose((128, 85), (126, 205)),
        "ngu": pose((120, 232)),
        "vuon_nguoi": pose((156, 228)),
    },
    "004": {
        "vay_duoi": pose((148, 154), (122, 296)),
        "di_bo": pose((171, 102), (130, 255)),
        "an": pose((185, 114), (150, 262), paw=(128, 304, 28, 34)),
        "nhay_vui": pose((186, 118), (146, 234)),
        "ngu": pose((135, 240)),
        "vuon_nguoi": pose((160, 222)),
        "lan_loc": pose((68, 282), angle=-60),
    },
    "005": {
        "vay_duoi": pose((140, 112), (120, 258)),
        "di_bo": pose((126, 92), (96, 250)),
        "an": pose((147, 128), (127, 270), paw=(112, 300, 32, 34)),
        "nhay_vui": pose((148, 95), (148, 222)),
        "ngu": pose((128, 232)),
        "vuon_nguoi": pose((158, 215)),
    },
    "006": {
        "vay_duoi": pose((135, 98), (112, 254)),
        "di_bo": pose((126, 96), (96, 256)),
        "an": pose((137, 128), (122, 276), paw=(100, 296, 30, 34)),
        "nhay_vui": pose((143, 84), (143, 210)),
        "ngu": pose((130, 232)),
        "vuon_nguoi": pose((161, 222)),
    },
    "007": {
        "vay_duoi": pose((130, 100), (115, 242)),
        "di_bo": pose((121, 94), (96, 245)),
        "an": pose((130, 125), (117, 270), paw=(90, 292, 28, 34)),
        "nhay_vui": pose((156, 92), (143, 224)),
        "ngu": pose((120, 230)),
        "vuon_nguoi": pose((166, 222)),
    },
    "008": {
        "vay_duoi": pose((142, 135), (122, 283)),
        "di_bo": pose((141, 115), (104, 272)),
        "an": pose((147, 128), (142, 274), paw=(134, 298, 34, 30)),
        "nhay_vui": pose((156, 102), (143, 235)),
        "ngu": pose((130, 218)),
        "vuon_nguoi": pose((164, 212)),
    },
    "010": {
        "vay_duoi": pose((135, 118), (112, 255)),
        "di_bo": pose((140, 116), (100, 256)),
        "an": pose((142, 135), (127, 272), paw=(112, 298, 34, 34)),
        "nhay_vui": pose((170, 94), (160, 218)),
        "ngu": pose((130, 232)),
        "vuon_nguoi": pose((148, 228)),
    },
}


def gray(path):
    """Ảnh xám trên nền trung tính để so khớp."""
    image = Image.open(path).convert("RGBA")
    back = Image.new("RGBA", image.size, (128, 128, 128, 255))
    return np.array(Image.alpha_composite(back, image).convert("L"))


def track(first, frame, head, chin, turn):
    """Độ dời (dx, dy) và góc quay của đầu trong [frame] so với [first]."""
    height, width = first.shape
    x, y = head
    bottom = chin[1] if chin else y + 55
    left, right = max(int(x - 45), 0), min(int(x + 45), width)
    top, bottom = max(int(y - 22), 0), min(int(bottom), height)
    template = first[top:bottom, left:right]
    pad = 40
    best = None
    for angle in range(-turn, turn + 1, 3):
        matrix = cv2.getRotationMatrix2D((x, y), angle, 1)
        turned = cv2.warpAffine(frame, matrix, (width, height), borderValue=128)
        turned = cv2.copyMakeBorder(turned, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=128)
        area = turned[top:bottom + 2 * pad, left:right + 2 * pad]
        score = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        _, value, _, (px, py) = cv2.minMaxLoc(score)
        value -= abs(angle) * 0.001   # hoà điểm thì chọn góc nhỏ
        if best is None or value > best[0]:
            best = (value, px - pad, py - pad, angle)
    return best[1], best[2], best[3]


def tracked_entries(code, clip, head, angle, chin, paws):
    folder = ROOT / "cat_funiture" / f"cat_action_{code}" / clip
    frames = sorted(folder.glob("*.webp"))
    first = gray(frames[0])
    height, width = first.shape
    turn = 30 if clip in ("lan_loc", "nhay_vui") else 12
    for index, path in enumerate(frames):
        dx, dy, spin = track(first, gray(path), head, chin, turn) if index else (0, 0, 0)
        sin, cos = math.sin(math.radians(spin)), math.cos(math.radians(spin))

        def move(point):
            ox, oy = point[0] - head[0] + dx, point[1] - head[1] + dy
            return (head[0] + ox * cos - oy * sin, head[1] + ox * sin + oy * cos)

        new_head = move(head)
        new_chin = move(chin) if chin else None
        ovals = [(*move((px, py)), rx, ry) for px, py, rx, ry in paws]
        key = path.relative_to(ROOT).as_posix()
        yield key, entry(
            key,
            (new_head[0] / width, new_head[1] / height), 0.54, angle + spin,
            (new_chin[0] / width, new_chin[1] / height) if new_chin else None, 0.33, 0.05,
            [(px / width, py / height, rx / width, ry / height) for px, py, rx, ry in ovals],
        )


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


def idle_entry(code, static):
    """Anchor của frame đứng yên: anchor ảnh tĩnh, dời và co theo cách đặt ảnh vào frame."""
    image, box, scale, left, top = idle.placement(code)

    def x(value):
        return r((left + (value * image.width - box[0]) * scale) / idle.WIDTH)

    def y(value):
        return r((top + (value * image.height - box[1]) * scale) / idle.HEIGHT)

    def anchor(a):
        return {"x": x(a["x"]), "y": y(a["y"]), "w": r(a["w"] * image.width * scale / idle.WIDTH),
                "angle": a["angle"]}

    return {"head": anchor(static["head"]), "neck": anchor(static["neck"]),
            "cover": [[[x(px), y(py)] for px, py in polygon] for polygon in static["cover"]]}


def main():
    cats = {}
    for name, (hx, hy, cx, cy, neck_w) in STATIC.items():
        path = f"cat_funiture/cat/{name}.webp"
        cats[path] = entry(path, (hx, hy), 0.76, 0, (cx, cy), neck_w, 0.07, [])
    for clip, frames in FRAMES.items():
        for index, (hx, hy, angle, chin, neck_w, paws) in enumerate(frames, 1):
            path = f"cat_funiture/cat_action_002/{clip}/{clip}_{index:03d}.webp"
            cats[path] = entry(path, (hx, hy), 0.54, angle, chin, neck_w, 0.05, paws)
    for code in idle.CODES:
        key = f"cat_funiture/cat_action_{code}/dung_yen/dung_yen_001.webp"
        cats[key] = idle_entry(code, cats[f"cat_funiture/cat/item_{code}.webp"])
    for code, clips in TRACKED.items():
        for clip, marks in clips.items():
            cats.update(tracked_entries(code, clip, *marks))
    body = ",\n".join(f"    {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in cats.items())
    (ROOT / "cat_funiture" / "cat_anchors.json").write_text(
        '{\n  "schema_version": 1,\n  "cats": {\n' + body + "\n  }\n}\n", encoding="utf-8", newline="\n")
    print(f"Đã ghi anchor cho {len(cats)} ảnh")


if __name__ == "__main__":
    main()
