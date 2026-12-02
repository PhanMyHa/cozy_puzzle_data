"""Liệt kê ảnh trong cat_funiture/ vào cat_funiture/index.json.

App đọc file này để biết phòng có những đồ vật và chuyển động nào.
Chạy lại mỗi khi thêm, xóa hoặc đổi tên ảnh:  python build_room_index.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent

files = sorted(
    p.relative_to(ROOT).as_posix()
    for p in (ROOT / "cat_funiture").rglob("*")
    if p.suffix.lower() in (".webp", ".png")
)
body = ",\n".join("    " + json.dumps(f) for f in files)
(ROOT / "cat_funiture" / "index.json").write_text(
    '{\n  "schema_version": 1,\n  "files": [\n' + body + "\n  ]\n}\n",
    encoding="utf-8", newline="\n",
)
print(f"Đã ghi {len(files)} ảnh vào cat_funiture/index.json")
