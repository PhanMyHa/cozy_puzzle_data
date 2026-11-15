
from pathlib import Path
from PIL import Image

ROOT_DIR = Path(r"D:\Android\Puzzle_Cat\CozyPuzzle_Data\cat_funiture")

WEBP_QUALITY = 90
DELETE_ORIGINAL = True

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def convert_folder(root: Path):
    image_files = sorted(
        (
            path for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: str(path).lower()
    )

    if not image_files:
        print("Không tìm thấy ảnh.")
        return

    print(f"Tìm thấy {len(image_files)} ảnh")

    success = 0
    failed = 0

    for source in image_files:
        destination = source.with_suffix(".webp")

        try:
            with Image.open(source) as image:
                if image.mode not in ("RGB", "RGBA"):
                    image = image.convert(
                        "RGBA" if "A" in image.getbands() else "RGB"
                    )

                image.save(
                    destination,
                    format="WEBP",
                    quality=WEBP_QUALITY,
                    method=6
                )

            if DELETE_ORIGINAL:
                source.unlink()

            print(f"OK: {source.relative_to(root)}")
            success += 1

        except Exception as error:
            print(f"LỖI: {source}: {error}")
            failed += 1

    print("\n===== KẾT QUẢ =====")
    print(f"Thành công: {success}")
    print(f"Thất bại: {failed}")


if __name__ == "__main__":
    if ROOT_DIR.exists():
        convert_folder(ROOT_DIR)
    else:
        print(f"Không tìm thấy: {ROOT_DIR}")
