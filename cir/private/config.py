"""Hằng số của bản nộp. Đổi thiết lập ở đây, không sửa trong các module khác."""
MODELS = {
    "rrA": ("Qwen/Qwen3-VL-Reranker-2B", "official"),        # (model, kiểu câu hỏi)
    "rrB": ("Qwen/Qwen3-VL-2B-Instruct", "pinpoint"),
    "core": ("Alibaba-NLP/core-reranker-2b", "official"),
}
CORE_PROCESSOR = "Qwen/Qwen3-VL-Reranker-2B"   # core-reranker dùng chung processor với rrA

# Stage 1: trọng số các không gian embedding (BGE được đưa về cùng thang điểm trước khi nhân)
W_OFF, W_ZS, W_FT, W_TXT, W_BGE = 0.288, 0.252, 0.18, 0.08, 0.2
QE_M, QE_A, QE_W = 4, 3.0, 0.45                # query expansion

# Stage 2: hai judge chấm sâu, mỗi nhóm câu chỉ chấm một lần cho mỗi ảnh ngoài top 15
FIRST_K = 15
DEPTH_STEPS = (25, 50, 75, 100)
W_JUDGE, W_JUDGE_MULTI = 0.65, 0.5             # trọng số judge với câu 1 ảnh / 2 ảnh
SMOOTH = 0.5                                   # làm mượt điểm giữa các cách diễn đạt

# Stage 3: Core-Reranker chấm lại các ảnh đầu
CORE_M, CORE_REPS, W_CORE = 30, 2, 0.35      # bản ghép đang thử; xem README để tái tạo bản 0.2708

# Số tham số (M) của các thành phần không tự đếm được từ file delta
LORA_STAGE1, BGE_PARAMS, LIMIT = 17_432_576, 427_616_513, 4e9
SKIP = -999.0                                  # đánh dấu cặp không cần chấm
