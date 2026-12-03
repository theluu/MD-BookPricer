"""Các hằng số dùng chung cho toàn bộ dự án."""

# Dataset gốc trên Hugging Face (28 file parquet, ~7.8GB). Ta chỉ tải vài file để chạy nhanh.
RAW_DATASET = "cogsci13/Amazon-Reviews-2023-Books-Meta"
TOTAL_SHARDS = 28

# Mô hình nền. Qwen2.5-0.5B: nhỏ, không cần xin quyền (khác Llama), QLoRA trên Colab T4 ~20-30 phút.
# Muốn mạnh hơn: "Qwen/Qwen2.5-1.5B" (chậm hơn ~3 lần).
BASE_MODEL = "Qwen/Qwen2.5-0.5B"

# Lọc dữ liệu (giống repo gốc)
MIN_PRICE = 0.5
MAX_PRICE = 999.49
MIN_CHARS = 300          # mô tả quá ngắn -> bỏ
MIN_TOKENS = 150         # ít hơn -> không đủ thông tin để đoán giá
MAX_TOKENS = 256         # cắt bớt (v1 dùng 160); header có cấu trúc ~50 token + mô tả
CEILING_CHARS = MAX_TOKENS * 7   # cắt thô theo ký tự trước khi tokenize (1 token ~ 4-7 ký tự)

# Prompt chuẩn hóa
QUESTION = "How much does this book cost to the nearest dollar?"
PREFIX = "Price is $"
