"""Bước 2 - Làm sạch: biến 1 dòng dữ liệu thô thành 1 mẫu huấn luyện (prompt + completion).

Viết lại từ BookItems.py của repo gốc, nhưng dùng hàm thay vì class để chạy được với
`datasets.Dataset.map(...)` (song song, có cache), và sửa vài điểm:
  * author trong dataset là chuỗi dạng dict Python (có cả avatar URL, tiểu sử) -> chỉ lấy tên.
  * bỏ các khoá ISBN/ASIN trong details (là mã định danh, không giúp đoán giá).
  * (v2) đưa thông tin có cấu trúc (định dạng, số trang, cân nặng, NXB, năm...) LÊN ĐẦU văn bản.
    Bản v1 ghép mô tả trước nên ~90% sách bị cắt mất cân nặng/số trang khi giới hạn token.
"""
from __future__ import annotations

import ast
import json
import re

from .config import (CEILING_CHARS, MAX_PRICE, MAX_TOKENS, MIN_CHARS, MIN_PRICE,
                     MIN_TOKENS, PREFIX, QUESTION)

_JUNK = re.compile(r'[:\[\]"{}【】\s]+')
_ID_KEYS = {"ISBN 10", "ISBN 13", "ISBN-10", "ISBN-13", "ASIN"}


def clean_text(text) -> str:
    """Bỏ ký tự đặc biệt, gộp khoảng trắng, bỏ các 'từ' trông như mã sản phẩm
    (dài >= 7 ký tự và có chữ số, vd 978-0701169855)."""
    if not text:
        return ""
    text = _JUNK.sub(" ", str(text)).strip()
    text = text.replace(" ,", ",").replace(",,,", ",").replace(",,", ",")
    words = [w for w in text.split(" ") if len(w) < 7 or not any(c.isdigit() for c in w)]
    return " ".join(words)


def parse_price(raw) -> float | None:
    """'8.23' -> 8.23 ; None / '' / 'from 3.99' -> None ; ngoài khoảng cho phép -> None."""
    try:
        price = float(raw)
    except (TypeError, ValueError):
        return None
    return price if MIN_PRICE <= price <= MAX_PRICE else None


def parse_details(raw) -> dict:
    """details là chuỗi JSON: '{"Publisher": "...", "Item Weight": "10.1 ounces", ...}'."""
    if not raw:
        return {}
    try:
        d = json.loads(raw)
        return d if isinstance(d, dict) else {}
    except (TypeError, ValueError):
        return {}


def author_name(raw) -> str:
    """author là chuỗi kiểu "{'avatar': ..., 'name': 'Peter Ackroyd', 'about': [...]}"."""
    if not raw:
        return ""
    try:
        d = ast.literal_eval(raw)
        if isinstance(d, dict):
            return str(d.get("name") or "")
    except (ValueError, SyntaxError):
        pass
    return str(raw)[:100]


# Các thông tin có cấu trúc liên quan nhiều tới giá (cũng là thứ baseline Gradient Boosting dùng).
# Đặt chúng LÊN ĐẦU văn bản để không bao giờ bị cắt khi giới hạn số token.
_HEADER_KEYS = ["Hardcover", "Paperback", "Mass Market Paperback", "Spiral-bound", "Board book",
                "Library Binding", "Loose Leaf", "Print length", "Item Weight", "Dimensions",
                "Publisher", "Publication date", "Edition", "Reading age", "Grade level", "Language"]
_INVISIBLE = dict.fromkeys(map(ord, "‎‏‪‬﻿"), None)


def structured_header(row: dict) -> str:
    """Định dạng, số trang, cân nặng, NXB, năm..., danh mục, tác giả -> vài dòng ngắn (~40-60 token)."""
    d = parse_details(row.get("details"))
    fields = [f"{k}: {str(d[k]).translate(_INVISIBLE).strip()}" for k in _HEADER_KEYS if d.get(k)]
    lines = [" | ".join(fields)] if fields else []
    cats = row.get("categories") or []
    if cats:
        lines.append("Categories: " + ", ".join(cats[1:] or cats))   # bỏ "Books" ở đầu
    name = author_name(row.get("author"))
    if name:
        lines.append("Author: " + name)
    return "\n".join(lines)


def description(row: dict) -> str:
    """description + features; nhiều sách lặp lại y nguyên một câu 2 lần -> bỏ trùng."""
    sentences = []
    for key in ("description", "features"):
        value = row.get(key) or []
        sentences.extend(value if isinstance(value, list) else [str(value)])
    return "\n".join(dict.fromkeys(s.strip() for s in sentences if s and s.strip()))


def build_contents(row: dict) -> str:
    """Thông tin có cấu trúc TRƯỚC, mô tả tự do SAU (mô tả dài sẽ bị cắt, thông tin quan trọng thì không)."""
    return structured_header(row) + "\n" + description(row)


def make_prompt(text: str) -> str:
    """Phần đầu vào cho model. Kết thúc bằng 'Price is $' -> model chỉ cần viết tiếp con số."""
    return f"{QUESTION}\n\n{text}\n\n{PREFIX}"


def make_completion(price: float) -> str:
    """Phần model phải học cách sinh ra (nhãn). Làm tròn tới đô la như câu hỏi yêu cầu."""
    return f"{round(price)}.00"


def process_row(row: dict, tokenizer) -> dict:
    """Xử lý 1 dòng. Luôn trả về đủ các cột; keep=False nghĩa là mẫu bị loại."""
    out = {"keep": False, "title": row.get("title") or "", "price": 0.0,
           "text": "", "prompt": "", "completion": "", "details": row.get("details") or "",
           "n_tokens": 0}
    price = parse_price(row.get("price"))
    if price is None or not out["title"]:
        return out
    header, desc = structured_header(row), description(row)
    if len(header) + len(desc) <= MIN_CHARS:
        return out
    # header giữ nguyên (đã sạch, cần dấu ':' để dễ đọc); chỉ làm sạch phần mô tả tự do
    text = f"{clean_text(out['title'])}\n{header}\n{clean_text(desc[:CEILING_CHARS])}"
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= MIN_TOKENS:
        return out
    text = tokenizer.decode(tokens[:MAX_TOKENS])
    out.update(keep=True, price=price, text=text, prompt=make_prompt(text),
               completion=make_completion(price), n_tokens=min(len(tokens), MAX_TOKENS))
    return out
