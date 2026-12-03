"""Hình phụ kiện TẠM, vẽ bằng code. Khi có ảnh thật hãy lưu bằng TÊN FILE MỚI và sửa "image"
trong accessories.json (máy đã cài giữ mãi ảnh cũ theo tên file).
Sửa json xong thì chạy preview_anchors.py và tăng data_version trong manifest.json.
"""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent / "accessories"
K = 4  # vẽ lớn rồi thu nhỏ cho mịn
LINE = (92, 56, 48, 255)


def canvas(w, h):
    image = Image.new("RGBA", (w * K, h * K))
    return image, ImageDraw.Draw(image)


def pts(*points):
    return [(x * K, y * K) for x, y in points]


def shape(draw, points, fill, width=9):
    draw.polygon(pts(*points), fill=fill)
    draw.line(pts(*points, points[0], points[1]), fill=LINE, width=width * K, joint="curve")


def dot(draw, x, y, radius, fill, width=7):
    draw.ellipse([(x - radius) * K, (y - radius) * K, (x + radius) * K, (y + radius) * K],
                 fill=fill, outline=LINE, width=width * K)


def curve(x0, y0, cx, cy, x1, y1, steps=24):
    out = []
    for i in range(steps + 1):
        t = i / steps
        out.append(((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t * t * x1,
                    (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t * t * y1))
    return out


def save(image, name, w, h):
    image.resize((w, h), Image.LANCZOS).save(ROOT / f"{name}.webp", lossless=True)


def crown():
    image, d = canvas(400, 280)
    base = curve(340, 232, 200, 285, 60, 232)
    shape(d, [(60, 232), (26, 70), (122, 140), (200, 34), (278, 140), (374, 70), (340, 232)] + base[1:-1],
          (255, 205, 74, 255))
    band = curve(66, 198, 200, 250, 334, 198)
    d.line(pts(*band), fill=LINE, width=7 * K)
    for x, y in [(26, 66), (200, 32), (374, 66)]:
        dot(d, x, y, 22, (255, 150, 170, 255))
    dot(d, 200, 184, 24, (120, 200, 235, 255))
    save(image, "crown", 400, 280)


def red_scarf():
    image, d = canvas(400, 280)
    red, dark = (232, 86, 90, 255), (205, 62, 72, 255)
    shape(d, [(232, 118), (300, 112), (326, 258), (254, 268)], dark)
    for x in (264, 286, 308):
        d.line(pts((x, 262), (x + 3, 278)), fill=LINE, width=7 * K)
    top = curve(14, 34, 200, 108, 386, 34)
    bottom = curve(368, 112, 200, 214, 32, 112)
    shape(d, top + bottom, red)
    d.line(pts(*curve(30, 76, 200, 164, 370, 76)), fill=(255, 190, 190, 255), width=12 * K)
    dot(d, 262, 132, 30, dark)
    save(image, "red_scarf", 400, 280)


def bell_collar():
    image, d = canvas(400, 190)
    top = curve(18, 22, 200, 96, 382, 22)
    bottom = curve(374, 60, 200, 144, 26, 60)
    shape(d, top + bottom, (110, 170, 224, 255))
    dot(d, 200, 132, 44, (255, 208, 80, 255), 9)
    d.line(pts((164, 134), (236, 134)), fill=LINE, width=7 * K)
    dot(d, 200, 152, 9, LINE, 1)
    save(image, "bell_collar", 400, 190)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    crown()
    red_scarf()
    bell_collar()
    print("Đã vẽ hình tạm vào", ROOT)
