"""Ghép phụ kiện lên mọi ảnh mèo theo cat_anchors.json, giống cách app vẽ.

python preview_anchors.py [thư mục xuất] [id món đồ ...]   (mặc định: vương miện + khăn tam giác)
"""
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def place(canvas, item, anchor, size, origin):
    art = Image.open(ROOT / item["image"]).convert("RGBA")
    width = anchor["w"] * size[0] * item["scale"]
    height = width * art.height / art.width
    art = art.resize((max(1, round(width)), max(1, round(height))), Image.LANCZOS)
    ax, ay = origin[0] + anchor["x"] * size[0], origin[1] + anchor["y"] * size[1]
    layer = Image.new("RGBA", canvas.size)
    layer.paste(art, (round(ax - item["pivot"]["x"] * width), round(ay - item["pivot"]["y"] * height)))
    layer = layer.rotate(-anchor.get("angle", 0), resample=Image.BICUBIC, center=(ax, ay))
    canvas.alpha_composite(layer)


def dress(path, anchors, worn):
    cat = Image.open(ROOT / path).convert("RGBA")
    scale = 400 / cat.height
    cat = cat.resize((round(cat.width * scale), 400), Image.LANCZOS)
    pad = 60
    canvas = Image.new("RGBA", (cat.width + 2 * pad, cat.height + 2 * pad), "white")
    canvas.alpha_composite(cat, (pad, pad))
    by_slot = {item["slot"]: item for item in worn}
    if "neck" in by_slot and "neck" in anchors:
        place(canvas, by_slot["neck"], anchors["neck"], cat.size, (pad, pad))
        mask = Image.new("L", cat.size)
        for polygon in anchors.get("cover", []):
            ImageDraw.Draw(mask).polygon([(x * cat.width, y * cat.height) for x, y in polygon], fill=255)
        covered = Image.new("RGBA", cat.size)
        covered.paste(cat, (0, 0), mask)
        canvas.alpha_composite(covered, (pad, pad))
    if "head" in by_slot and "head" in anchors:
        place(canvas, by_slot["head"], anchors["head"], cat.size, (pad, pad))
    ImageDraw.Draw(canvas).text((4, 4), Path(path).stem, fill="red")
    return canvas.convert("RGB")


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    wanted = sys.argv[2:] or ["royal_crown", "pink_bandana"]
    items = {item["id"]: item for item in load("accessories/accessories.json")["accessories"]}
    worn = [items[key] for key in wanted]
    cats = load("cat_funiture/cat_anchors.json")["cats"]
    sheets = {}
    for path, anchors in cats.items():
        sheets.setdefault(Path(path).parent.name, []).append(dress(path, anchors, worn))
    for name, cells in sheets.items():
        columns = 5 if name == "cat" else 4
        w, h = max(c.width for c in cells), max(c.height for c in cells)
        sheet = Image.new("RGB", (w * columns, h * ((len(cells) + columns - 1) // columns)), "white")
        for i, cell in enumerate(cells):
            sheet.paste(cell, ((i % columns) * w, (i // columns) * h))
        sheet.save(out / f"preview_{name}.png")
        print(out / f"preview_{name}.png")


if __name__ == "__main__":
    main()
