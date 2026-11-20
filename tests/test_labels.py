import base64
import struct

from slim.data.labels import last_heading, page_kind


def _img(w: int, h: int) -> str:
    png = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + struct.pack(">II", w, h)
        + b"\x08\x06\x00\x00\x00"
    )
    return f"![Image](data:image/png;base64,{base64.b64encode(png).decode()})"


TABLE = "| a | b |\n|---|---|\n| 1 | 2 |"


def test_logo_does_not_make_a_chart():
    assert page_kind(f"{_img(140, 50)}\n\nsome text", 2000, 0.01) == ("text", False)


def test_chart_beats_table():
    assert page_kind(f"{_img(738, 257)}\n{TABLE}", 3000, 0.2) == ("chart", True)


def test_table_and_text():
    assert page_kind(TABLE, 2000, 0.0) == ("table", True)
    assert page_kind("just prose", 2000, 0.0) == ("text", False)


def test_scanned_page_is_image_only():
    assert page_kind("", 0, 1.0)[0] == "image-only"


def test_blank_page():
    assert page_kind("", 0, 0.0) == ("blank", False)


def test_last_heading_skips_images():
    assert last_heading(f"## first\ntext\n## second\n{_img(10, 10)}") == "second"
    assert last_heading("no heading") is None
