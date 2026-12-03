# Book Pricer: học fine-tuning LLM (QLoRA) qua bài toán đoán giá sách

Làm lại từ đầu dự án [tam1511/llmprojects/fine-tuning project](https://github.com/tam1511/llmprojects/tree/main/fine-tuning%20project), theo hướng **học hiểu**: mỗi bước một notebook, giải thích chi tiết bằng tiếng Việt. Bản gốc (Llama-3.1-8B) được đổi sang **Qwen2.5-0.5B** để train nhanh trên Colab T4 miễn phí, còn các bước thì giữ nguyên.

**Bài toán**: đọc mô tả một cuốn sách trên Amazon, đoán giá (đô la).

## Lộ trình

| Bước | Notebook | Chạy trên | Thời gian | Học được gì |
|---|---|---|---|---|
| 0 | `00_ly_thuyet_tu_dau.ipynb` | CPU | ~1 phút | đạo hàm, chain rule, hàm loss, gradient descent, Adam, cross-entropy, Transformer tự viết, LoRA tự viết, lượng tử hóa NF4 |
| 1 | `01_tai_du_lieu.ipynb` | CPU | ~3 phút | tải dataset HF, khám phá phân bố giá/độ dài |
| 2 | `02_lam_sach.ipynb` | CPU | ~5–10 phút | làm sạch, tokenizer, lọc theo token, cân bằng, chia train/test, định dạng prompt/completion |
| 3 | `03_baseline.ipynb` | CPU | ~5–10 phút | random, hằng số, feature engineering + Linear Regression / Gradient Boosting, TF-IDF, Word2Vec |
| 4 | `04_model_goc.ipynb` | **T4 GPU** | ~5 phút | lượng tử hóa 4-bit, kiến trúc Qwen/Llama, logits, generate, đo model chưa fine-tune |
| 5 | `05_finetune_qlora.ipynb` | **T4 GPU** | ~30–40 phút | LoRA config, **tự tay làm 1 bước train** (mask nhãn, forward, loss, backward, update), SFTTrainer, siêu tham số |
| 6 | `06_danh_gia.ipynb` | **T4 GPU** | ~5 phút | đánh giá, so sánh với baseline, phân tích lỗi, ML/DL/RL |
| 5b | `05b_finetune_regression.ipynb` | **T4 GPU** | ~40–60 phút | QLoRA + **đầu hồi quy** (Linear 896→1), MSE trên log-giá: tối ưu đúng thước đo thay vì cross-entropy trên chữ số |
| 6b | `06b_danh_gia_regression.ipynb` | **T4 GPU** | ~3 phút | đánh giá bản hồi quy, so sánh với tất cả model |

Đọc thêm: [`docs/TONG_QUAN.md`](docs/TONG_QUAN.md) (bức tranh tổng thể, thư viện, thuật ngữ).

## Cấu trúc

```
book-pricer/
├── notebooks/            # 00 → 06, chạy theo thứ tự
├── src/bookpricer/
│   ├── config.py         # hằng số: model, ngưỡng token, prompt
│   ├── items.py          # bước 2: làm sạch 1 dòng thành (prompt, completion)
│   ├── features.py       # bước 3: trích feature cho ML cổ điển
│   ├── tester.py         # thước đo chung cho mọi model
│   └── llm.py            # bước 4-6: load 4-bit, generate, đọc số
├── docs/TONG_QUAN.md
├── data/                 # (tự sinh) dataset đã xử lý
├── models/               # (tự sinh) adapter LoRA
└── results/results.json  # (tự sinh) kết quả mọi model để so sánh
```

## Chạy trên Google Colab

1. **Upload** cả thư mục `book-pricer` lên Google Drive, đặt đúng đường dẫn `My Drive/book-pricer`. Nếu để chỗ khác thì sửa `PROJECT_DIR` trong ô thiết lập của mỗi notebook.
2. Trong Drive, nhấp đúp vào `notebooks/00_ly_thuyet_tu_dau.ipynb` và chọn *Open with → Google Colaboratory*.
3. Chạy lần lượt 00 → 06. Notebook 01–03 dùng CPU; **04–06 cần GPU**: *Runtime → Change runtime type → T4 GPU*.
4. Mỗi notebook tự `pip install` thư viện cần thiết và tự mount Drive (Colab sẽ hỏi quyền truy cập Drive).

**Hugging Face token**: *không bắt buộc*. Dataset và Qwen2.5 đều công khai. Chỉ cần token nếu muốn đẩy dataset/adapter lên HF Hub (các ô "Tùy chọn"):
- Tạo token tại https://huggingface.co/settings/tokens (quyền *Write*).
- Trong Colab: biểu tượng 🔑 *Secrets* ở thanh bên trái, thêm `HF_TOKEN` và bật *Notebook access*.
- **Không** dán token hay mật khẩu thẳng vào notebook.

## Khác gì so với repo gốc

| | Repo gốc | Bản này |
|---|---|---|
| Model | Llama-3.1-8B (cần xin quyền, train lâu) | Qwen2.5-0.5B (công khai, train ~30 phút trên T4) |
| Code fine-tune | chỉ có link Colab riêng tư | đầy đủ trong notebook 04–06 |
| Dữ liệu | duyệt tuần tự toàn bộ 7.8GB | tải 2/28 shard, xử lý song song bằng `Dataset.map` |
| Làm sạch | `author` giữ cả avatar URL/tiểu sử; mô tả đặt trước details nên ~90% sách bị cắt mất cân nặng/số trang | chỉ lấy tên tác giả, bỏ ISBN, bỏ câu trùng; **(v2) thông tin có cấu trúc lên đầu**, giữ được 100% |
| Baseline | OneHotEncoder fit trên cả test (**data leakage**) | mọi thống kê chỉ học từ train; thêm baseline hằng số, TF-IDF; train trên log(giá) |
| Ngưỡng "hit" | sai < $40 (quá dễ, giá TB chỉ ~$25) | sai < $5 hoặc < 20% |
| Loss | (không rõ) | completion-only: chỉ tính loss trên token giá |

## Kết quả baseline tham khảo (chạy thử 1 shard)

| Model | Avg Error | RMSLE | Hit rate |
|---|---|---|---|
| Random | $38.94 | 1.41 | 12.3% |
| Constant Median | $18.69 | 0.92 | 27.0% |
| Linear Regression (feature) | $19.10 | 0.94 | 26.0% |
| TF-IDF + Ridge | $18.15 | 0.88 | 28.7% |
| Word2Vec + LR | $17.34 | 0.85 | 33.0% |
| Features + Gradient Boosting | $16.67 | 0.81 | 39.0% |

Kết quả của bạn sẽ hơi khác (mặc định dùng 2 shard). Thêm hàng của Qwen gốc và Qwen + QLoRA sau khi chạy notebook 04–06.
