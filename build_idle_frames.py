"""Tạo cat_action_<mã>/dung_yen: tư thế đứng yên nhìn thẳng, lấy từ ảnh tĩnh cat/item_<mã>.

Mèo 002 không cần vì vay_duoi của nó đã nhìn thẳng. Chạy xong thì chạy tiếp
build_cat_anchors.py và build_room_index.py.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent / "cat_funiture"
CODES = ["001", "003", "004", "005", "006", "007", "008", "010"]
WIDTH, HEIGHT = 207, 300
GROUND, SIT_HEIGHT = 268, 202   # như mèo ngồi trong cat_action_002


def placement(code):
    """(ảnh tĩnh, khung bao mèo, tỉ lệ, x, y) để đặt mèo vào frame."""
    image = Image.open(ROOT / "cat" / f"item_{code}.webp").convert("RGBA")
    box = image.getchannel("A").point(lambda a: 255 if a > 20 else 0).getbbox()
    scale = SIT_HEIGHT / (box[3] - box[1])
    x = (WIDTH - (box[2] - box[0]) * scale) / 2
    return image, box, scale, x, GROUND - SIT_HEIGHT


def main():
    for code in CODES:
        image, box, scale, x, y = placement(code)
        cat = image.crop(box).convert("RGBa")
        size = (round(cat.width * scale), SIT_HEIGHT)
        frame = Image.new("RGBA", (WIDTH, HEIGHT))
        frame.paste(cat.resize(size, Image.LANCZOS).convert("RGBA"), (round(x), y))
        folder = ROOT / f"cat_action_{code}" / "dung_yen"
        folder.mkdir(parents=True, exist_ok=True)
        frame.save(folder / "dung_yen_001.webp", quality=90, method=6)
    print(f"Đã tạo frame đứng yên cho {len(CODES)} mèo")


if __name__ == "__main__":
    main()
