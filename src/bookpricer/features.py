"""Bước 3 - Feature engineering cho các baseline ML cổ điển.

Model ML cổ điển (Linear Regression, Gradient Boosting) không đọc được văn bản thô:
ta phải TỰ trích ra các con số (feature) mà ta đoán là liên quan tới giá.
Đây chính là điểm khác lớn nhất so với Deep Learning / LLM, vốn tự học đặc trưng từ văn bản.
"""
from __future__ import annotations

import re

from .items import parse_details

FORMATS = ["Hardcover", "Paperback", "Mass Market Paperback", "Spiral-bound", "Board book",
           "Library Binding", "Loose Leaf", "Kindle", "Audio CD"]

_UNIT_TO_POUNDS = {"pounds": 1.0, "pound": 1.0, "ounces": 1 / 16, "ounce": 1 / 16,
                   "grams": 1 / 453.592, "kilograms": 2.20462}


def weight_pounds(d: dict) -> float | None:
    """'10.1 ounces' -> 0.63 ; '1.2 pounds' -> 1.2"""
    m = re.match(r"([\d.]+)\s+(\w+)", str(d.get("Item Weight", "")))
    if not m:
        return None
    try:
        return float(m.group(1)) * _UNIT_TO_POUNDS.get(m.group(2).lower(), float("nan"))
    except ValueError:
        return None


def pages(d: dict) -> int | None:
    """Số trang nằm ở 'Print length' hoặc ở chính khoá định dạng: {'Hardcover': '196 pages'}."""
    for key in ["Print length", *FORMATS]:
        m = re.search(r"(\d+)\s*pages", str(d.get(key, "")))
        if m:
            return int(m.group(1))
    return None


def book_format(d: dict) -> str:
    for f in FORMATS:
        if f in d:
            return f
    return "other"


def publication_year(d: dict) -> int | None:
    text = str(d.get("Publication date", "")) + " " + str(d.get("Publisher", ""))
    m = re.search(r"\b(19|20)\d{2}\b", text)
    return int(m.group()) if m else None


def publisher(d: dict) -> str:
    raw = str(d.get("Publisher", "")).strip()
    return re.split(r"[(;]", raw)[0].strip().lower() if raw else "unknown"


def grade_level(d: dict) -> float | None:
    g = str(d.get("Grade level", "")).lower()
    if not g:
        return None
    if "kindergarten" in g or "preschool" in g:
        return 0
    nums = [int(n) for n in re.findall(r"\d+", g)]
    return sum(nums) / len(nums) if nums else None


def get_features(item: dict) -> dict:
    """item: 1 mẫu của dataset đã làm sạch (có 'details' và 'text')."""
    d = parse_details(item["details"])
    return {
        "weight": weight_pounds(d),
        "pages": pages(d),
        "year": publication_year(d),
        "grade": grade_level(d),
        "text_length": len(item["text"]),
        "format": book_format(d),
        "publisher": publisher(d),
    }
