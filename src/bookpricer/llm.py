"""Bước 4-6 - Tiện ích cho LLM: load model 4-bit, sinh giá, đọc số từ text."""
from __future__ import annotations

import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def compute_dtype() -> torch.dtype:
    """bfloat16 chỉ được hỗ trợ THẬT trên GPU compute capability >= 8.0 (A100, L4, RTX 30xx...).
    T4 có capability 7.5: torch.cuda.is_bf16_supported() vẫn trả True (vì giả lập), nhưng nhiều phép
    nhân ma trận bf16 sẽ lỗi -> dùng float16."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def bnb_4bit_config(skip_modules: list[str] | None = None) -> BitsAndBytesConfig:
    """Cấu hình lượng tử hóa của QLoRA (xem notebook 00, phần 7).
    skip_modules: các lớp giữ nguyên độ chính xác, không nén 4-bit (vd. đầu hồi quy "score")."""
    return BitsAndBytesConfig(
        llm_int8_skip_modules=skip_modules,
        load_in_4bit=True,                  # lưu trọng số bằng 4 bit
        bnb_4bit_quant_type="nf4",          # NormalFloat4: 16 mức theo phân phối chuẩn
        bnb_4bit_use_double_quant=True,     # lượng tử hóa luôn cả các hệ số scale -> tiết kiệm thêm
        bnb_4bit_compute_dtype=compute_dtype(),  # khi nhân ma trận thì giải nén về 16 bit
    )


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_4bit_model(name: str):
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=bnb_4bit_config(), device_map="auto", dtype=compute_dtype())
    return model


_NUMBER = re.compile(r"[-+]?\d*\.?\d+")


def extract_price(text: str) -> float:
    """'14.00<|endoftext|>' -> 14.0 ; '1,299.99' -> 1299.99 ; không có số -> 0."""
    m = _NUMBER.search(text.replace("$", "").replace(",", ""))
    return float(m.group()) if m else 0.0


@torch.no_grad()
def predict_price(model, tokenizer, prompt: str, max_new_tokens: int = 5) -> float:
    """Đưa prompt (kết thúc bằng 'Price is $') vào model, sinh tối đa vài token rồi đọc con số."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,  # greedy
                         pad_token_id=tokenizer.pad_token_id)
    new_tokens = out[0, inputs["input_ids"].shape[1]:]          # chỉ lấy phần model mới sinh
    return extract_price(tokenizer.decode(new_tokens, skip_special_tokens=True))


# ---------------------------------------------------------------------------
# Bản HỒI QUY (notebook 05b/06b): Qwen + một lớp Linear "score" -> 1 con số = log(1+giá) đã chuẩn hóa
# ---------------------------------------------------------------------------

def load_4bit_regressor(name: str, pad_token_id: int):
    """Qwen2ForSequenceClassification với num_labels=1 = Transformer + Linear(896 -> 1) trên token cuối."""
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=1, problem_type="regression",
        quantization_config=bnb_4bit_config(skip_modules=["score"]),
        device_map="auto", dtype=compute_dtype())
    model.config.pad_token_id = pad_token_id   # để model tìm đúng token cuối (không phải padding)
    return model


@torch.no_grad()
def predict_price_regression(model, tokenizer, text: str, mu: float, sigma: float, max_length: int = 320) -> float:
    """Một lần forward (không sinh token): đầu ra z -> log1p(giá) = z*sigma + mu -> giá."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
    z = model(**inputs).logits[0, 0].float().item()
    return float(torch.expm1(torch.tensor(z * sigma + mu)).clamp(min=0).item())
