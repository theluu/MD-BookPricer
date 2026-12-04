# 📚 MD-BookPricer: Fine-tune LLM (QLoRA) để định giá sách từ mô tả

> Dự án ML end-to-end: đọc **mô tả một cuốn sách trên Amazon** rồi **dự đoán giá bán (USD)**.
> Đi từ dữ liệu thô 7.8 GB → làm sạch → baseline ML cổ điển → **fine-tune Qwen2.5-0.5B bằng QLoRA** → đánh giá và phân tích lỗi.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗-Transformers%20·%20PEFT%20·%20TRL-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

---

## 🎯 Tóm tắt

| | |
|---|---|
| **Bài toán** | Hồi quy có giám sát: văn bản (tiêu đề, tác giả, NXB, số trang, cân nặng, mô tả) → giá |
| **Dữ liệu** | [Amazon Reviews 2023: Books Meta](https://huggingface.co/datasets/cogsci13/Amazon-Reviews-2023-Books-Meta) (28 shard parquet, ~7.8 GB) |
| **Mô hình chính** | `Qwen/Qwen2.5-0.5B` nén 4-bit NF4 + LoRA (r=16), train trên **1 GPU T4 miễn phí** |
| **So sánh với** | 8 baseline: Random, Hằng số, Linear Regression, TF-IDF + Ridge, Word2Vec, Gradient Boosting |
| **Kết quả chính** | Fine-tune giúp sai số giảm từ **$102.5 → $21.7** (sinh chữ số) → **ngang Gradient Boosting** khi đổi sang đầu hồi quy. Trên toàn bộ 2.580 sách test, **ensemble Qwen + GB thắng GB có ý nghĩa thống kê** ($15.48 so với $15.65, CI95% của chênh lệch [−0.32, −0.03]) |

---

## 📊 Kết quả cuối (v2): hồi quy + toàn bộ test + ensemble

Notebook **05b** thay cách sinh chữ số bằng **đầu hồi quy** (1 con số, loss MSE trên log-giá chuẩn hóa). Notebook **07** chấm trên **toàn bộ 2.580 sách test**, kèm khoảng tin cậy 95% (bootstrap) và **so sánh theo cặp**:

| Model | Avg Error [CI 95%] ↓ | RMSLE ↓ | Hit rate ↑ |
|---|---:|---:|---:|
| Features + Gradient Boosting | $15.65 [14.15 – 17.28] | 0.78 | 41.0% |
| Qwen2.5-0.5B + QLoRA **hồi quy** | $15.89 [14.42 – 17.50] | 0.78 | 40.5% |
| **Ensemble 50/50 (Qwen + GB)** | **$15.48** [14.01 – 17.11] | **0.77** | **41.7%** |

| So sánh theo cặp (cùng từng cuốn sách) | Chênh lệch Avg Error | CI 95% | Kết luận |
|---|---:|---:|---|
| Qwen − GB | +$0.24 | [−0.03, +0.51] | hòa |
| Ensemble − GB | −$0.17 | [−0.32, −0.03] | **ensemble thắng** |
| Ensemble − Qwen | −$0.41 | [−0.55, −0.27] | **ensemble thắng** |

**Điều rút ra:**
- **Đổi hàm loss quan trọng hơn đổi model:** cùng Qwen 0.5B, chuyển từ cross-entropy trên chữ số sang hồi quy MSE trên log-giá kéo sai số từ $21.7 xuống ngang GB.
- **Tương quan sai số log giữa Qwen và GB là ρ = 0.93:** hai model rất khác nhau nhưng sai trên cùng những cuốn sách. Đó là dấu hiệu đã chạm **trần của dữ liệu** (sách hiếm, sách sưu tầm do người bán đặt giá). Lý thuyết dự đoán ensemble chỉ giảm RMSLE theo hệ số √((1+ρ)/2) ≈ 0.98, khớp với thực tế (0.777 → 0.767).
- **300 mẫu test là quá ít:** cùng một model cho $18.09 trên 300 sách đầu và $16.80 trên 300 sách khác. Khoảng tin cậy của từng model rộng ±$1.6, chỉ so sánh theo cặp mới phát hiện được chênh lệch $0.17.
- **Quyết định production:** dùng **Gradient Boosting** (CPU, < 1 ms, gần như miễn phí). Thêm một GPU để giảm $0.17 qua ensemble là không đáng.

![Bảng tổng kết 07](note/07-08.png)

<details>
<summary>📈 Train hồi quy (05b), tương quan sai số (07)</summary>

![Train hồi quy](note/Fine-tune-05b.png)
![Tương quan sai số](note/07-06.png)

</details>

## 📊 Kết quả v1: sinh chữ số (notebook 05/06)

Đánh giá trên cùng **300 mẫu test** cho mọi model. Thước đo được định nghĩa trong [`src/bookpricer/tester.py`](src/bookpricer/tester.py):

| Model | Avg Error ↓ | RMSLE ↓ | Hit rate ↑ |
|---|---:|---:|---:|
| Random Pricer | $37.65 | 1.333 | 13.3% |
| Constant Mean | $25.34 | 1.059 | 15.3% |
| Linear Regression (features) | $22.56 | 0.958 | 18.7% |
| Constant Median | $22.31 | 0.954 | 21.3% |
| TF-IDF + Ridge | $20.82 | 0.873 | 30.7% |
| Word2Vec + Gradient Boosting | $20.29 | 0.876 | 32.7% |
| Word2Vec + Linear Regression | $20.15 | 0.878 | 34.7% |
| **Features + Gradient Boosting** | **$17.53** | **0.751** | **42.3%** |
| Qwen2.5-0.5B gốc (chưa fine-tune) | $102.53 | 1.526 | 19.0% |
| **Qwen2.5-0.5B + QLoRA (của tôi)** | **$21.73** | 1.162 | **34.7%** |

*Hit = sai lệch < $5 **hoặc** < 20% giá thật. Repo gốc dùng ngưỡng < $40, nhưng giá sách trung bình chỉ khoảng $25 nên ngưỡng đó gần như vô nghĩa.*

![So sánh các model](note/Danhgia-0301.png)

### Nhận xét

- **Fine-tuning hiệu quả rõ rệt:** model gốc sinh ra con số nhưng không hiểu "giá sách Amazon trông thế nào" (có lúc đoán ~$1000). Sau 1 epoch QLoRA, sai số giảm từ $102 xuống $22 và hit rate ngang mức Word2Vec.
- **Gradient Boosting trên feature thủ công vẫn thắng.** Với LLM chỉ 0.5B tham số, các tín hiệu có cấu trúc (định dạng bìa, số trang, cân nặng, NXB) mạnh hơn hiểu biết ngôn ngữ của model. Đây là kết luận trung thực của dự án: **LLM không phải lúc nào cũng là lời giải tốt nhất**.
- **Phân tích lỗi theo khoảng giá:** model đoán tốt sách dưới $40 (sai số trung vị khoảng $5–7) nhưng thất bại với sách trên $80 (sai số trung bình khoảng $104). Nguyên nhân là loss cross-entropy trên từng chữ số không phạt theo độ lớn sai số, và sách đắt hiếm trong dữ liệu. Notebook **05b** thử khắc phục bằng **đầu hồi quy + MSE trên log-giá**.

<details>
<summary>📈 Đường loss khi train và biểu đồ dự đoán/thực tế</summary>

![Training loss](note/Fine-tune0201.png)
![Dự đoán vs thực tế](note/Danhgia-02.png)
![Phân tích lỗi](note/Danhgia-04.png)

</details>

---

## 🧠 Kỹ năng thể hiện qua dự án

- **Data engineering:** tải có chọn lọc (2/28 shard), xử lý song song bằng `datasets.map`, parse JSON/dict lồng nhau, lọc theo số token, cân bằng phân phối giá.
- **Feature engineering:** trích cân nặng (đổi đơn vị), số trang, định dạng bìa, năm xuất bản, NXB, độ tuổi đọc từ dữ liệu bán cấu trúc.
- **ML cổ điển:** Linear Regression, Ridge, Gradient Boosting, TF-IDF, Word2Vec; train trên `log(giá)`.
- **LLM fine-tuning:** lượng tử hóa 4-bit NF4 (bitsandbytes), LoRA (PEFT), `SFTTrainer` (TRL), completion-only loss, warmup + cosine LR.
- **Hiểu tận gốc:** notebook 00 tự viết gradient descent, Adam, self-attention, Transformer block, LoRA và NF4 bằng PyTorch thuần; notebook 05 **tự làm 1 bước train thủ công** (mask nhãn → forward → loss → backward → update) trước khi dùng `SFTTrainer`.
- **Đánh giá nghiêm túc:** một `Tester` chung cho mọi model, nhiều thước đo (MAE, RMSLE, hit rate), phân tích lỗi theo khoảng giá.
- **Debug trên GPU thật:** xử lý lỗi bf16 trên T4 (compute capability 7.5), tự chọn `float16`/`bfloat16` theo phần cứng ([`llm.py`](src/bookpricer/llm.py)).

---

## 🔧 Cải tiến so với dự án tham khảo

Dự án dựa trên ý tưởng của [tam1511/llmprojects](https://github.com/tam1511/llmprojects/tree/main/fine-tuning%20project) và đã sửa một số lỗi phương pháp:

| Vấn đề ở bản gốc | Cách xử lý ở đây |
|---|---|
| **Data leakage:** `OneHotEncoder` fit trên cả tập test | Mọi thống kê chỉ học từ train |
| ~90% sách **mất thông tin cân nặng/số trang** do bị cắt khi giới hạn token (mô tả đặt trước details) | Đưa thông tin có cấu trúc **lên đầu** prompt, giữ được 100% |
| Trường `author` chứa cả avatar URL và tiểu sử (gây nhiễu) | Chỉ lấy tên tác giả, bỏ ISBN/ASIN, bỏ câu trùng |
| Ngưỡng "đoán đúng" < $40, quá dễ | Ngưỡng < $5 hoặc < 20% |
| Llama-3.1-8B: cần xin quyền, code fine-tune để ở Colab riêng | Qwen2.5-0.5B công khai, **toàn bộ code nằm trong repo**, chạy được trên T4 miễn phí |
| Duyệt tuần tự toàn bộ 7.8 GB | Tải 2 shard, xử lý song song |

---

## 🏗️ Pipeline

```
 Dữ liệu thô (Amazon)        Làm sạch (02)                Mô hình                        Đánh giá (06)
┌───────────────────┐   ┌─────────────────────────┐   ┌───────────────────────────┐   ┌────────────────┐
│ title, author     │   │ header có cấu trúc lên  │   │ Baseline ML cổ điển  (03) │   │ Tester chung:  │
│ details (JSON)    │──►│ đầu, bỏ ISBN, lọc 150–  │──►│ Qwen gốc 4-bit       (04) │──►│ Avg Error      │
│ description       │   │ 256 token, cân bằng giá │   │ Qwen + QLoRA (SFT)   (05) │   │ RMSLE          │
│ price ← nhãn      │   │ → prompt / completion   │   │ Qwen + đầu hồi quy  (05b) │   │ Hit rate       │
└───────────────────┘   └─────────────────────────┘   └───────────────────────────┘   └────────────────┘
```

**Cấu hình fine-tune (notebook 05):**

| Tham số | Giá trị |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B`, 4-bit NF4 + double quant |
| LoRA | r=16, α=32, dropout=0.05, áp vào `q_proj, k_proj, v_proj, o_proj` |
| Dữ liệu train | 20.000 mẫu, 1 epoch, batch 16 (~1.250 step) |
| Optimizer | AdamW, lr=2e-4, warmup + cosine |
| Loss | Cross-entropy, **chỉ tính trên token giá** (completion-only) |
| Thời gian | ~30–40 phút trên Colab T4 |
| Kích thước adapter | ~8 MB |

---

## 📁 Cấu trúc thư mục

```
MD-BookPricer/
├── notebooks/
│   ├── 00_ly_thuyet_tu_dau.ipynb       # nền tảng toán + tự viết Transformer, LoRA, NF4
│   ├── 01_tai_du_lieu.ipynb            # tải và khám phá dữ liệu
│   ├── 02_lam_sach.ipynb               # làm sạch, tokenize, tạo prompt/completion
│   ├── 03_baseline.ipynb               # 8 baseline ML cổ điển
│   ├── 04_model_goc.ipynb              # đo Qwen chưa fine-tune
│   ├── 05_finetune_qlora.ipynb         # fine-tune QLoRA (SFT)
│   ├── 05b_finetune_regression.ipynb   # biến thể: đầu hồi quy + MSE trên log-giá
│   ├── 06_danh_gia.ipynb               # đánh giá và phân tích lỗi
│   ├── 06b_danh_gia_regression.ipynb
│   └── 07_so_sanh_va_ensemble.ipynb    # toàn bộ test + khoảng tin cậy + so sánh cặp + ensemble Qwen/GB
├── src/bookpricer/
│   ├── config.py      # hằng số: model, ngưỡng token, prompt
│   ├── items.py       # làm sạch 1 bản ghi → (prompt, completion)
│   ├── features.py    # trích feature cho ML cổ điển
│   ├── tester.py      # thước đo chung cho mọi model
│   └── llm.py         # load 4-bit, generate, đọc số từ text
├── docs/TONG_QUAN.md  # giải thích khái niệm, thư viện, thuật ngữ
└── note/              # ảnh chụp kết quả khi chạy
```

---

## 🚀 Cách chạy

### Google Colab (khuyến nghị)

1. Upload thư mục dự án lên Google Drive tại `My Drive/book-pricer` (nếu để chỗ khác thì sửa `PROJECT_DIR` ở ô đầu mỗi notebook).
2. Mở `notebooks/00_ly_thuyet_tu_dau.ipynb` bằng Google Colaboratory.
3. Chạy lần lượt **00 → 07**. Notebook 00–03 chạy trên CPU; **04–07 cần GPU** (*Runtime → Change runtime type → T4 GPU*).
4. Mỗi notebook tự cài thư viện và mount Drive.

| Bước | Notebook | Phần cứng | Thời gian |
|---|---|---|---|
| 0–3 | lý thuyết, dữ liệu, làm sạch, baseline | CPU | ~15–25 phút |
| 4 | model gốc | T4 | ~5 phút |
| 5 | fine-tune QLoRA | T4 | ~30–40 phút |
| 5b | fine-tune hồi quy | T4 | ~40–60 phút |
| 6 / 6b | đánh giá | T4 | ~5 phút |
| 7 | toàn bộ test, so sánh cặp, ensemble | T4 lần đầu, sau đó CPU | ~10 phút |

### Chạy local

```bash
git clone https://github.com/theluu/MD-BookPricer.git
cd MD-BookPricer
pip install -r requirements.txt   # notebook 04–06 cần GPU NVIDIA
jupyter notebook notebooks/
```

> **Hugging Face token: không bắt buộc**, vì dataset và Qwen2.5 đều công khai. Chỉ cần token khi muốn đẩy adapter lên HF Hub; khi đó lưu trong *Colab Secrets* với tên `HF_TOKEN`, **không** dán thẳng vào notebook.

---

## 🔭 Hướng phát triển

- [x] Hoàn thành đánh giá biến thể **hồi quy (05b)**: $18.09 so với GB $17.82 trên 300 sách (hòa trong nhiễu)
- [x] Chạy **07**: chấm toàn bộ test, so sánh cặp, ensemble Qwen + GB (ensemble thắng GB $0.17, có ý nghĩa thống kê)
- [ ] Train Qwen **chỉ trên phần mô tả** để giảm tương quan sai số với GB, rồi ensemble lại
- [ ] Đo xu hướng scaling (0.5B → 1.5B) trước khi thử model 7–8B; kiểm tra data contamination trên sách xuất bản gần đây
- [ ] Thử model lớn hơn (`Qwen2.5-1.5B` / `3B`), LoRA r=32/64, gắn thêm vào các lớp MLP
- [ ] Train trên toàn bộ dữ liệu, 2–3 epoch; xử lý mất cân bằng ở nhóm sách > $80
- [ ] Đóng gói thành API/demo (FastAPI hoặc Gradio) và đẩy adapter lên Hugging Face Hub

---

## 📚 Tài liệu tham khảo

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*: [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*: [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Vaswani et al., *Attention Is All You Need*: [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Giải thích chi tiết khái niệm và thuật ngữ: [`docs/TONG_QUAN.md`](docs/TONG_QUAN.md)
