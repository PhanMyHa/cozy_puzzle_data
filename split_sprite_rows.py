"""
Tách sprite sheet (lưới cột x hàng) thành các frame riêng, mỗi HÀNG = 1 hành động = 1 folder.

Cài thư viện:  pip install pillow numpy scipy

Cách dùng:
    python split_sprite_rows.py sheet.png -o cat_actions
    python split_sprite_rows.py sheet.png -o cat_actions --cols 8 --rows 4 \
        --names nhay_vui,vay_duoi,liem_chan,vuon_nguoi --height 300 --format webp

Kết quả:
    cat_actions/
    ├── nhay_vui/   nhay_vui_001.png ... nhay_vui_008.png
    ├── vay_duoi/   ...
    ├── liem_chan/  ...
    ├── vuon_nguoi/ ...
    └── meta.json   (kích thước frame, số frame mỗi hành động)

Cách hoạt động:
  1. Xóa nền trắng (chỉ phần trắng nối với mép ảnh, nên lông trắng của mèo được giữ).
  2. Gán từng cụm hình (mèo + vạch chuyển động) vào ô lưới theo tâm của cụm,
     nên đuôi/tay vươn ra ngoài ô vẫn không bị cắt.
  3. Cắt TẤT CẢ frame theo cùng một khung, giữ nguyên vị trí tương đối
     -> khi phát animation mèo không bị rung/lệch.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

DEFAULT_NAMES = ["nhay_vui", "vay_duoi", "liem_chan", "vuon_nguoi"]


def remove_background(rgb, white_thresh):
    """Trả về mask foreground: pixel không phải nền trắng nối với mép ảnh."""
    near_white = rgb.min(axis=2) >= white_thresh
    lab, _ = ndimage.label(near_white)
    border = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    border = border[border != 0]
    background = np.isin(lab, border)
    return ~background


def split(inp, out_dir, cols, rows, names, white_thresh, merge_gap, min_area,
          margin, height, fmt):
    img = Image.open(inp).convert("RGBA")
    arr = np.array(img)
    H, W = arr.shape[:2]
    rgb = arr[:, :, :3]

    if (arr[:, :, 3] < 250).mean() > 0.05:
        print("Ảnh đã có nền trong suốt -> dùng kênh alpha")
        fg = arr[:, :, 3] > 10
    else:
        print("Ảnh nền đặc -> xóa nền trắng")
        fg = remove_background(rgb, white_thresh)
    # xóa bụi nhỏ
    if min_area > 0:
        lab0, n0 = ndimage.label(fg, structure=np.ones((3, 3)))
        areas = np.bincount(lab0.ravel())
        fg &= areas[lab0] >= min_area

    # Gộp các mảnh gần nhau (mèo + vạch chuyển động) để gán vào ô
    grouped = ndimage.binary_dilation(fg, structure=np.ones((3, 3), bool),
                                      iterations=merge_gap) if merge_gap > 0 else fg
    lab, n = ndimage.label(grouped, structure=np.ones((3, 3)))
    print(f"Ảnh {W}x{H}, tìm thấy {n} cụm hình, lưới {cols}x{rows}")

    cell_w, cell_h = W / cols, H / rows
    cell_of = {}                     # (r, c) -> [label ids]
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        cy = (sl[0].start + sl[0].stop) / 2
        cx = (sl[1].start + sl[1].stop) / 2
        r = min(int(cy // cell_h), rows - 1)
        c = min(int(cx // cell_w), cols - 1)
        cell_of.setdefault((r, c), []).append(i)

    # Dựng canvas cho mỗi frame: vùng ô + lề, chỉ giữ cụm thuộc ô đó
    cw, ch = int(round(cell_w)) + 2 * margin, int(round(cell_h)) + 2 * margin
    frames = {}
    for (r, c), ids in cell_of.items():
        x0 = int(round(c * cell_w)) - margin
        y0 = int(round(r * cell_h)) - margin
        keep = np.isin(lab, ids) & fg

        canvas = np.zeros((ch, cw, 4), np.uint8)
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + cw, W), min(y0 + ch, H)
        dx0, dy0 = sx0 - x0, sy0 - y0
        region = arr[sy0:sy1, sx0:sx1].copy()
        region[~keep[sy0:sy1, sx0:sx1]] = 0
        canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = region
        frames[(r, c)] = canvas

    if not frames:
        raise SystemExit("Không tìm thấy hình nào. Thử giảm --white-thresh.")

    # Khung cắt chung cho mọi frame (giữ vị trí tương đối)
    ys, xs = [], []
    for cv in frames.values():
        yy, xx = np.nonzero(cv[:, :, 3] > 0)
        if len(yy):
            ys += [yy.min(), yy.max()]
            xs += [xx.min(), xx.max()]
    pad = 2
    cy0, cy1 = max(min(ys) - pad, 0), min(max(ys) + pad + 1, ch)
    cx0, cx1 = max(min(xs) - pad, 0), min(max(xs) + pad + 1, cw)
    fw, fh = cx1 - cx0, cy1 - cy0

    scale = height / fh if height else 1.0
    out_w, out_h = max(1, round(fw * scale)), max(1, round(fh * scale))

    os.makedirs(out_dir, exist_ok=True)
    meta = {"frame_width": out_w, "frame_height": out_h, "actions": {}}

    for r in range(rows):
        name = names[r] if r < len(names) else f"action_{r + 1}"
        folder = os.path.join(out_dir, name)
        os.makedirs(folder, exist_ok=True)
        count = 0
        for c in range(cols):
            cv = frames.get((r, c))
            if cv is None:
                print(f"  ! Ô hàng {r + 1} cột {c + 1} trống, bỏ qua")
                continue
            im = Image.fromarray(cv[cy0:cy1, cx0:cx1], "RGBA")
            if scale != 1.0:
                im = im.convert("RGBa").resize((out_w, out_h), Image.LANCZOS).convert("RGBA")
            count += 1
            path = os.path.join(folder, f"{name}_{count:03d}.{fmt}")
            if fmt == "webp":
                im.save(path, quality=90, method=6)
            else:
                im.save(path)
        meta["actions"][name] = {"frames": count}
        print(f"Hàng {r + 1} -> {folder}  ({count} frame)")

    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\nKích thước mỗi frame: {out_w}x{out_h}. Xong -> '{out_dir}'")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tách sprite sheet theo hàng")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="cat_actions")
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--names", default=",".join(DEFAULT_NAMES),
                   help="tên folder từng hàng, cách nhau bằng dấu phẩy")
    p.add_argument("--white-thresh", type=int, default=240,
                   help="pixel có R,G,B đều >= giá trị này coi là nền trắng")
    p.add_argument("--merge-gap", type=int, default=6,
                   help="gộp mảnh gần nhau (vạch chuyển động) vào cùng mèo")
    p.add_argument("--min-area", type=int, default=6,
                   help="bỏ cụm nhỏ hơn N pixel (bụi)")
    p.add_argument("--margin", type=int, default=40,
                   help="lề thêm quanh ô để không cắt đuôi/tay vươn ra ngoài")
    p.add_argument("--height", type=int, default=0,
                   help="resize frame về chiều cao N pixel (0 = giữ nguyên)")
    p.add_argument("--format", choices=["png", "webp"], default="png")
    a = p.parse_args()

    split(a.input, a.output, a.cols, a.rows,
          [s.strip() for s in a.names.split(",")],
          a.white_thresh, a.merge_gap, a.min_area, a.margin, a.height, a.format)