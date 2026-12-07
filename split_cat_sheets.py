"""Tách các sheet trong cat_image_full_action thành cat_funiture/cat_action_<mã mèo>/<hành động>/.

Mỗi hàng của sheet là một hành động (cột nhãn bên trái được bỏ). Frame cùng cỡ với
cat_action_002 (207x300), mỗi mèo dùng một tỉ lệ chung để không đổi cỡ giữa các hành động.

    pip install pillow numpy scipy opencv-python
    python split_cat_sheets.py            # tách tất cả
    python split_cat_sheets.py 002 006    # chỉ một số mèo
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).parent
SOURCE = ROOT / "cat_image_full_action"

SIX = ["di_bo", "ngu", "an", "nhay_vui", "vay_duoi", "vuon_nguoi"]
SEVEN = ["di_bo", "ngu", "an", "lan_loc", "nhay_vui", "vay_duoi", "vuon_nguoi"]

# mã mèo (cat_funiture/cat/item_XXX): (tên sheet, các hàng, số cột)
SHEETS = {
    "001": ("Bảng sprite mèo mướp hoạt hình đáng yêu", SIX, 7),
    "002": ("Bảng hoạt ảnh mèo tam thể đáng yêu", ["di_bo", "ngu", "an", "lan_loc"], 8),
    "003": ("Bảng sprite mèo mướp đáng yêu", SIX, 7),
    "004": ("Bảng sprite mèo hoạt hình đáng yêu", SEVEN, 8),
    "005": ("Bảng sprite mèo con hoạt hình đáng yêu", SIX, 7),
    "006": ("Bảng sprite mèo chibi đáng yêu", SIX, 7),
    "007": ("Bảng sprite mèo Xiêm đáng yêu", SIX, 7),
    "008": ("Bảng sprite mèo tuxedo chibi đáng yêu", SIX, 7),
    "010": ("Bảng động tác mèo trắng đáng yêu", SIX, 7),
}

# vùng nền kín giữa chân, vòng đuôi (toạ độ trên sheet)
HOLES = {
    "004": [(649, 648)],
    "005": [(1480, 891), (705, 893)],
    "008": [(687, 981)],
}
# mảng thân bị tách nền nhầm, giữ lại (đa giác trên sheet)
KEEP = {
    "002": [[(1442, 478), (1475, 465), (1500, 482), (1488, 495), (1468, 500), (1445, 500)]],
}

WIDTH, HEIGHT = 207, 300
GROUND = 268          # đáy mèo ngồi trong cat_action_002/vay_duoi
SIT_HEIGHT = 202      # chiều cao mèo ngồi trong cat_action_002/vay_duoi
FIXED_SCALE = {"002": 1.18}   # sheet này không có tư thế ngồi: khớp theo bề rộng đầu
# mép phải của cột nhãn bên trái: (nền đen, nền mờ)
LABEL_RIGHT = (170, 150)


def black_background(rgb, holes):
    """Mask mèo trên nền đen. holes: điểm nằm trong vùng nền bị mèo bao kín."""
    dark = rgb.max(axis=2) <= 14
    lab, _ = ndimage.label(dark)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    background = np.isin(lab, edge[edge != 0])
    # không tự đoán: mí mắt và con ngươi cũng đen tuyệt đối như nền
    for x, y in holes:
        background |= lab == lab[y, x]
    return ~background


def soft_background(rgb):
    """Mask mèo trên nền mờ chuyển màu: nền trơn, mèo có viền nét."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 100)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    solid = ndimage.binary_fill_holes(edges > 0)
    solid = ndimage.binary_opening(solid, np.ones((3, 3)))
    rough = ndimage.binary_fill_holes(solid)

    mask = np.full(gray.shape, cv2.GC_BGD, np.uint8)
    mask[ndimage.binary_dilation(rough, iterations=6)] = cv2.GC_PR_BGD
    mask[rough] = cv2.GC_PR_FGD
    mask[ndimage.binary_erosion(rough, iterations=8)] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    found = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    # GrabCut đôi khi khoét mất mảng thân sẫm: giữ lại phần nằm sâu trong nét viền
    return found | ndimage.binary_erosion(rough, iterations=3)


def cut_cells(path, rows, cols, code):
    """Trả về lưới rows x cols, mỗi ô là (ảnh RGBA, đáy thân mèo trên sheet)."""
    rgb = np.array(Image.open(path).convert("RGB"))
    black = rgb[:8, :8].max() <= 14
    fg = black_background(rgb, HOLES.get(code, [])) if black else soft_background(rgb)
    for polygon in KEEP.get(code, []):
        patch = np.zeros(fg.shape, np.uint8)
        cv2.fillPoly(patch, [np.array(polygon)], 1)
        fg |= patch.astype(bool)
    fg[:, :LABEL_RIGHT[0 if black else 1]] = False

    lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
    areas = np.bincount(lab.ravel())
    boxes = ndimage.find_objects(lab)
    cats = [i for i in range(1, n + 1) if areas[i] >= 3000]
    if len(cats) != rows * cols:
        raise SystemExit(f"{path.name}: thấy {len(cats)} mèo, cần {rows * cols}")

    center = {i: ((boxes[i - 1][0].start + boxes[i - 1][0].stop) / 2,
                  (boxes[i - 1][1].start + boxes[i - 1][1].stop) / 2) for i in cats}
    cats.sort(key=lambda i: center[i][0])
    grid = [sorted(cats[r * cols:(r + 1) * cols], key=lambda i: center[i][1]) for r in range(rows)]

    # vạch chuyển động, Zzz: ghép vào mèo gần nhất
    _, (iy, ix) = ndimage.distance_transform_edt(~np.isin(lab, cats), return_indices=True)
    owner = lab[iy, ix]
    parts = {i: [i] for i in cats}
    for j in range(1, n + 1):
        if j in parts or areas[j] < 8:
            continue
        ys, xs = np.nonzero(lab[boxes[j - 1]] == j)
        y, x = ys + boxes[j - 1][0].start, xs + boxes[j - 1][1].start
        k = np.argmin((iy[y, x] - y) ** 2 + (ix[y, x] - x) ** 2)
        if (iy[y[k], x[k]] - y[k]) ** 2 + (ix[y[k], x[k]] - x[k]) ** 2 <= 40 ** 2:
            parts[owner[y[k], x[k]]].append(j)

    cells = []
    for row in grid:
        cells.append([])
        for i in row:
            keep = np.isin(lab, parts[i])
            ys, xs = np.nonzero(keep)
            box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            alpha = cv2.GaussianBlur(keep[box].astype(np.float32), (3, 3), 0.7)
            alpha = (np.clip(alpha * 1.6 - 0.6, 0, 1) * 255).astype(np.uint8)
            rgba = np.dstack([rgb[box], alpha])
            rgba[alpha == 0] = 0
            body = boxes[i - 1]
            cells[-1].append({"image": rgba, "top": ys.min(), "left": xs.min(),
                              "body": lab[body] == i, "body_top": body[0].start,
                              "body_left": body[1].start, "bottom": body[0].stop})
    return cells


def align(row):
    """Toạ độ (x, y) góc trên trái của từng frame trong hệ chung của hành động.

    Ngang: dịch sao cho thân trùng nhiều nhất với frame đầu (đỡ rung).
    Dọc: giữ độ cao tương đối trên sheet (giữ được cú nhảy).
    """
    ground = max(c["bottom"] for c in row)
    size = max(max(c["body"].shape) for c in row) * 2

    def stamp(c):
        canvas = np.zeros((size, size), np.float32)
        h, w = c["body"].shape
        y = size - 10 - (ground - c["body_top"])
        x = (size - w) // 2
        canvas[y:y + h, x:x + w] = c["body"]
        return canvas, x

    first, _ = stamp(row[0])
    spectrum = np.fft.rfft2(first)
    places = []
    for c in row:
        canvas, x = stamp(c)
        score = np.fft.irfft2(spectrum * np.conj(np.fft.rfft2(canvas)), canvas.shape)[0]
        shifts = np.arange(-40, 41)
        dx = int(shifts[np.argmax(score[shifts % size])])
        body_x = x + dx
        places.append((body_x - (c["body_left"] - c["left"]), c["top"] - ground))
    return places


def build(code):
    name, actions, cols = SHEETS[code]
    cells = cut_cells(SOURCE / f"{name}.png", len(actions), cols, code)

    layouts = []
    for row in cells:
        places = align(row)
        left = min(x for x, _ in places)
        right = max(x + c["image"].shape[1] for c, (x, _) in zip(row, places))
        top = min(y for _, y in places)
        bottom = max(y + c["image"].shape[0] for c, (_, y) in zip(row, places))
        layouts.append((places, left, right, top, bottom))

    if code in FIXED_SCALE:
        wanted = FIXED_SCALE[code]
    else:
        sitting = cells[actions.index("vay_duoi")]
        wanted = SIT_HEIGHT / np.median([c["body"].shape[0] for c in sitting])
    scale = min([wanted] + [(WIDTH - 4) / (r - l) for _, l, r, _, _ in layouts]
                + [(GROUND - 2) / -t for _, _, _, t, _ in layouts])

    for action, row, (places, left, right, _, bottom) in zip(actions, cells, layouts):
        folder = ROOT / "cat_funiture" / f"cat_action_{code}" / action
        folder.mkdir(parents=True, exist_ok=True)
        x0 = WIDTH / 2 - (left + right) / 2 * scale
        y0 = GROUND - max(bottom, 0) * scale
        for index, (cell, (x, y)) in enumerate(zip(row, places), 1):
            image = Image.fromarray(cell["image"], "RGBA").convert("RGBa")
            # affine nghịch: toạ độ ảnh ra -> toạ độ ảnh nguồn (giữ được vị trí lẻ pixel)
            frame = image.transform(
                (WIDTH * 4, HEIGHT * 4), Image.AFFINE,
                (1 / (4 * scale), 0, -(x0 / scale + x), 0, 1 / (4 * scale), -(y0 / scale + y)),
                resample=Image.BICUBIC,
            ).resize((WIDTH, HEIGHT), Image.LANCZOS).convert("RGBA")
            frame.save(folder / f"{action}_{index:03d}.webp", quality=90, method=6)
    print(f"cat_action_{code}: {len(actions)} hành động x {cols} frame, tỉ lệ {scale:.3f}")


def preview(code, out):
    """Ghép mọi frame của một mèo thành một ảnh để soát bằng mắt."""
    folder = ROOT / "cat_funiture" / f"cat_action_{code}"
    actions = SHEETS[code][1]
    sheet = Image.new("RGB", (WIDTH * SHEETS[code][2], HEIGHT * len(actions)), (90, 160, 110))
    for r, action in enumerate(actions):
        for c, path in enumerate(sorted((folder / action).glob("*.webp"))):
            frame = Image.open(path).convert("RGBA")
            sheet.paste(frame, (c * WIDTH, r * HEIGHT), frame)
    sheet.save(out)


if __name__ == "__main__":
    for code in sys.argv[1:] or SHEETS:
        build(code)
