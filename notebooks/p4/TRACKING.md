# P4 (Thành): theo dõi tiến độ

Cập nhật: 2026-12-11. Nhánh: `exp/p4-ensemble-rerank` (không mở PR vào `main`). Đang làm: **giai đoạn A**.

## Đã chốt

| Mục | Quyết định |
|---|---|
| Encoder | SigLIP2 SO400M, `timm/ViT-SO400M-16-SigLIP2-384` (1152 chiều, ~1.14B tham số), đóng băng |
| Môi trường | Colab Pro, GPU **L4** (24 GB); Kaggle qua Secrets `KAGGLE_USERNAME` / `KAGGLE_KEY` |
| Drive | Shortcut `CIR_Project` trong My Drive, notebook 00 tự tạo |
| Dataset train | CIRR train + MagicBrush (8.8K) + IP2P (25K) + **LaSCo** (`ldthinhder/lasco-cir-triplets-50k`, 50K triplet, ~20 GB) |
| Cách train | Một run chính trên cả 4 dataset (`main_4ds`). Run bỏ LaSCo chỉ là ablation tuỳ chọn |
| Notebook | Tách theo bước `00`–`05` trong `notebooks/p4/` |
| Git | Code ở nhánh `exp/p4-ensemble-rerank`, không mở PR vào `main` |

## 1. Các bước

### Giai đoạn A: chỉ cần P4

- [x] Code: trích feature, train Combiner, export, ensemble, tạo submission, merge LoRA (24 test qua)
- [x] Notebook Colab `00`–`05`, đã thêm LaSCo vào run chính
- [ ] `00_setup_drive_kaggle`: tạo shortcut Drive, kiểm tra Kaggle
- [ ] `01_extract_features`: tải ~37 GB; trích feature CIRR train/val/test1, MagicBrush, IP2P, LaSCo (~1–1.5 giờ)
- [ ] `02_train_combiner`: run chính `main_4ds`; ablation bỏ LaSCo nếu cần cho báo cáo
- [ ] `03_export_p4_outputs`: output theo Quy tắc 2 cùng `profile.json` (Quy tắc 4)
- [ ] `04_ensemble_submission`: chạy với P4 (và P3 nếu đã có) để kiểm tra trọn đường ra file nộp CodaBench
- [ ] Ghi kết quả P4 (R@K, Rsub@K, Avg, VRAM, ms/query) vào bảng bên dưới và gửi nhóm

### Giai đoạn B: khi có P1/P2/P3

- [ ] `05_merge_lora_p1p2`: merge linear + TIES, xuất output GME merged, so với P1/P2 riêng
- [ ] `04` chạy chính thức: grid search trọng số + QB-Norm trên CIRR dev với P4 + P3 + GME merged
- [ ] Đo hiệu năng toàn hệ thống, kiểm tra tổng tham số < 4B
- [ ] File nộp CodaBench (+ PinPoint) đưa vào `CIR_Project/submissions/`

## 2. Còn thiếu

| # | Thiếu | Ảnh hưởng | Giai đoạn |
|---|---|---|---|
| 1 | Chưa chạy SO400M thật trên Colab L4 (mới thử ViT-B trên CPU) | Có thể phải chỉnh batch size | A |
| 2 | Chưa rõ phase CodaBench cuối (`public-inputs` hiện là CIRR dev, 4181 query) | Có thể cần export thêm split | A |
| 3 | `export_gme_outputs.py` chưa test (cần GPU và adapter thật) | Rủi ro ở bước 05 | B |
| 4 | Chưa có số hiệu năng cho cả hệ thống ensemble, mới đo từng member | Thiếu số cho Quy tắc 4 | B |
| 5 | Ngân sách tham số ≈ 3.82B, sát giới hạn 4B | Cần chốt cách tính | B |
| 6 | Output P3 chưa theo quy ước (ID theo split, file bank QB-Norm) | Member đó không bật được QB-Norm | B |
| 7 | Dữ liệu và định dạng nộp PinPoint | Chưa nộp được PinPoint | Sau |

## 3. Cần Thành trả lời (giai đoạn A)

1. **IP2P:** lấy 25K ngẫu nhiên (seed 42) hay **dùng đúng tập con của Kiên** (P3)?
2. **LaSCo:** dùng cả 50K hay giới hạn (ví dụ 25K) cho cân với các dataset khác?
3. **CodaBench:** phase chấm điểm cuối là phase nào, dùng file input nào, có query 2 ảnh không?
4. **CIRR test1:** có cần nộp lên server CIRR chính thức không?
5. **Hyperparameter Combiner:** giữ 30 epoch, bs 512, lr 1e-4, hidden 2048, dropout 0.5?
6. **Colab:** đã thêm `KAGGLE_USERNAME` / `KAGGLE_KEY` vào Secrets chưa? Tài khoản Google trên Colab đã được share `CIR_Project` chưa?
7. **Deadline** nộp bài là khi nào?

Để giai đoạn B mới hỏi: BGE-VL zero-shot làm placeholder cho P3; cách tính ngân sách 4B; ai export GME merged.

## 4. Báo cáo cho nhóm

**Thịnh (P1), Gia (P2)**

- Config LoRA phải giống hệt nhau (Quy tắc 1): `r=16`, `alpha=32`, `use_rslora=False`, cùng `target_modules` và base `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`. Nếu lệch, `merge_lora.py` sẽ báo lỗi.
- Lưu adapter bằng `save_pretrained` vào `checkpoints/p1_gme_mb/` và `checkpoints/p2_gme_lasco/`.
- Gia: LaSCo đã có trên Kaggle (`ldthinhder/lasco-cir-triplets-50k`). Ảnh ở `coco/train2014/`, triplet ở `train_triplets_50k.json`.

**Kiên (P3)**

- `sim_cirr_dev.npy` và `sim_cirr_test1.npy`: float32, cosine thô trên toàn gallery. Không xoá cột, không đặt -inf cho ảnh reference.
- `query_ids.json` và `gallery_ids.json` dạng dict theo split: `{"cirr_dev": [...], "cirr_test1": [...]}`.
- Để bật QB-Norm: thêm `sim_qbank_<split>.npy` (fp16, ~5000 query CIRR train × gallery).
- Gửi kèm `metrics_dev.json` và số đo theo Quy tắc 4.
- Hỏi Kiên: tập con IP2P dùng seed hay danh sách nào?

**Cả nhóm**

- Ngân sách ≈ 3.82B: đề xuất chỉ đưa GME merged vào hệ thống cuối, không đưa P1/P2 riêng.
- Mọi trọng số và tham số chỉ chọn trên CIRR dev. `group_ids` chỉ dùng để báo Recall_subset.
- Code P4 ở nhánh `exp/p4-ensemble-rerank`; checkpoint và file `.npy` chỉ để trên Drive (Quy tắc 3).
- Cần chốt chung: phase CodaBench cuối, deadline.

## Kết quả P4 (điền sau khi chạy)

| Run | R@1 | R@5 | R@10 | R@50 | Rsub@1 | Avg | Peak VRAM | ms/query | Precision |
|---|---|---|---|---|---|---|---|---|---|
| `main_4ds` | | | | | | | | | |
| `ablation_no_lasco` | | | | | | | | | |
