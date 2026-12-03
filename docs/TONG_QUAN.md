# Tổng quan: dự án này là gì, dùng gì, hoạt động ra sao

## 1. Bức tranh lớn

```
 Dữ liệu thô (Amazon)           Làm sạch                    Mô hình                       Đánh giá
┌────────────────────┐   ┌──────────────────────┐   ┌──────────────────────────┐   ┌────────────────┐
│ title, description │   │ clean_text, bỏ ISBN  │   │ Baseline ML cổ điển (03) │   │ Tester:        │
│ details (JSON)     │ ─►│ tokenize, 150-256 tok│ ─►│ LLM gốc 4-bit      (04)  │ ─►│ Avg Error      │
│ price  ← NHÃN      │   │ cân bằng giá         │   │ LLM + QLoRA        (05)  │   │ RMSLE, Hit rate│
└────────────────────┘   │ prompt / completion  │   └──────────────────────────┘   └────────────────┘
                         └──────────────────────┘
```

## 2. ML, DL hay RL?

- **Machine Learning (ML)**: máy học quy luật từ dữ liệu thay vì lập trình luật bằng tay. Bao trùm cả DL.
  - *ML cổ điển* (notebook 03): Linear Regression, cây quyết định, Gradient Boosting… **Con người** phải tự thiết kế feature (cân nặng, số trang…).
- **Deep Learning (DL)**: ML với mạng nơ-ron nhiều tầng, **tự học** feature từ dữ liệu thô. Transformer/LLM là DL. Đây là trọng tâm của notebook 04–06.
- **Reinforcement Learning (RL)**: agent hành động trong môi trường, nhận **phần thưởng**, học chính sách tối đa phần thưởng. **Không dùng** trong dự án này.

Dự án này là **học có giám sát** (supervised learning: có nhãn đúng là giá), bài toán **hồi quy**, giải bằng:
1. ML cổ điển (baseline), và
2. **Supervised Fine-Tuning** một LLM pre-trained (**transfer learning**) bằng **QLoRA** (một kỹ thuật **PEFT**, tức Parameter-Efficient Fine-Tuning).

### Vòng đời một LLM (để thấy fine-tuning nằm ở đâu)

```
Pre-training           →   SFT (fine-tuning)            →   RLHF / DPO / GRPO (RL)
đọc hàng nghìn tỷ token     học từ cặp (prompt, đáp án)     học từ "câu A tốt hơn câu B"
(Qwen đã làm sẵn)           ← DỰ ÁN NÀY Ở ĐÂY               (không dùng ở đây)
```

## 3. Thư viện

| Thư viện | Vai trò | Dùng ở |
|---|---|---|
| **PyTorch** (`torch`) | tensor, autograd (tự tính đạo hàm), GPU, optimizer | mọi nơi; notebook 00 dùng trực tiếp |
| **datasets** (HF) | tải dataset từ Hub, `map`/`filter` song song, lưu/đọc đĩa | 01, 02, 05 |
| **transformers** (HF) | tokenizer, model pre-trained (`AutoModelForCausalLM`), `generate`, `Trainer` | 02, 04–06 |
| **bitsandbytes** | lượng tử hóa 4-bit NF4 (`Linear4bit`), paged AdamW | 04–06 |
| **peft** (HF) | LoRA: `LoraConfig`, `get_peft_model`, `PeftModel.from_pretrained` | 05, 06 |
| **trl** (HF) | `SFTTrainer`: train SFT, tự mask prompt (completion-only loss) | 05 |
| **accelerate** (HF) | đặt model lên GPU (`device_map="auto"`), mixed precision | ngầm định |
| **scikit-learn** | Linear Regression, Ridge, Gradient Boosting, TF-IDF, OneHotEncoder | 03 |
| **gensim** | Word2Vec | 03 |
| **pandas / numpy / matplotlib** | bảng, tính toán, vẽ biểu đồ | mọi nơi |

## 4. Quá trình train, từng bước (xem code thật ở notebook 05, mục 3)

```
for batch in dataloader:                       # 16 mẫu (prompt + completion)
    logits = model(batch.input_ids)            # 1. FORWARD qua 24 tầng Transformer
    loss = cross_entropy(logits[:, :-1],       # 2. LOSS: dự đoán token i+1 từ vị trí i,
                         labels[:, 1:],        #    bỏ qua prompt (label = -100)
                         ignore_index=-100)
    loss.backward()                            # 3. BACKWARD: chain rule → gradient của lora_A, lora_B
    optimizer.step()                           # 4. UPDATE: AdamW cập nhật lora_A, lora_B
    scheduler.step(); optimizer.zero_grad()    #    chỉnh lr (warmup + cosine), xoá gradient
```

## 5. Thuật ngữ

| Thuật ngữ | Giải thích ngắn |
|---|---|
| **Token / tokenizer** | mảnh văn bản và bộ cắt văn bản thành số nguyên. Qwen: ~151k token, mỗi chữ số là 1 token |
| **Logits** | điểm thô cho từng token trong từ vựng; softmax biến thành xác suất |
| **Loss (hàm mất mát)** | một con số đo model sai bao nhiêu. Train = làm nó nhỏ đi |
| **MSE** | `mean((ŷ-y)²)`, loss cho hồi quy (notebook 00, 03) |
| **Cross-entropy** | `-log p(đáp án đúng)`, loss cho phân loại, và cho LLM (phân loại token tiếp theo) |
| **Gradient / đạo hàm** | hướng và độ lớn mà loss thay đổi khi tham số thay đổi |
| **Backpropagation** | tính gradient cho mọi tham số bằng chain rule, đi ngược từ loss |
| **Optimizer** | quy tắc cập nhật tham số từ gradient (SGD, Adam, AdamW) |
| **Learning rate** | độ dài mỗi bước cập nhật |
| **Epoch / batch / step** | 1 lượt qua toàn bộ dữ liệu / nhóm mẫu xử lý cùng lúc / 1 lần cập nhật |
| **Gradient accumulation** | cộng dồn gradient nhiều batch nhỏ rồi mới update, giả lập batch lớn |
| **Gradient checkpointing** | không lưu activation, tính lại khi backward, nên tiết kiệm VRAM |
| **Mixed precision (fp16/bf16)** | tính bằng 16-bit cho nhanh và nhẹ, giữ bản chính ở 32-bit |
| **Overfitting** | model học thuộc dữ liệu train, kém trên dữ liệu mới (train loss ↓, eval loss ↑) |
| **Attention (Q, K, V)** | mỗi token "hỏi" (Q) các token khác (K) để lấy thông tin (V) |
| **Causal mask** | token chỉ nhìn được các token phía trước |
| **RMSNorm, residual** | chuẩn hóa và đường tắt, giúp mạng sâu train ổn định |
| **RoPE** | mã hóa vị trí bằng phép xoay vector Q, K |
| **GQA** | nhiều đầu Query dùng chung một đầu Key/Value, nên tiết kiệm bộ nhớ |
| **Fine-tuning / SFT** | train tiếp model đã pre-train trên dữ liệu (prompt, đáp án) của bài toán |
| **PEFT** | fine-tune chỉ một phần nhỏ tham số |
| **LoRA** | đóng băng `W`, học `ΔW = (α/r)·B·A` hạng thấp (r=16), nên train ~0.2–1% tham số |
| **QLoRA** | LoRA trên model gốc nén 4-bit NF4 + double quant + paged optimizer |
| **NF4** | 4-bit "NormalFloat": 16 mức đặt theo phân phối chuẩn của trọng số |
| **Adapter** | phần LoRA đã train (vài MB), gắn lên model gốc khi dùng |
| **Completion-only loss** | chỉ tính loss trên phần đáp án (giá), không trên prompt |
| **Greedy decoding** | khi sinh, luôn chọn token xác suất cao nhất |
| **Data leakage** | thông tin từ tập test lọt vào lúc train, làm kết quả đẹp giả tạo |
| **RMSLE** | sai số trên thang log, công bằng giữa sách rẻ và sách đắt |

## 6. Tài liệu đọc thêm

- LoRA paper: https://arxiv.org/abs/2106.09685
- QLoRA paper: https://arxiv.org/abs/2305.14314
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- PEFT LoRA guide: https://huggingface.co/docs/peft/main/en/conceptual_guides/lora
- TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Andrej Karpathy, "Let's build GPT from scratch" (YouTube): bổ trợ rất tốt cho notebook 00
