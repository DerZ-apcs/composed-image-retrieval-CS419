# P4 (Thành): theo dõi tiến độ

Cập nhật: 2026-12-11. Nhánh: `exp/p4-ensemble-rerank` (không mở PR vào `main`). **Deadline: tối 2026-12-11.** Đang làm: **giai đoạn A**.

## Đã chốt

| Mục | Quyết định | Nguồn |
|---|---|---|
| Encoder | SigLIP2 SO400M, `timm/ViT-SO400M-16-SigLIP2-384` (1152 chiều, ~1.14B tham số), đóng băng | Thành |
| Môi trường | Colab Pro, GPU **L4** (24 GB). Kaggle đọc qua Secrets `KAGGLE_USERNAME` / `KAGGLE_KEY` | Thành |
| Drive | Shortcut `CIR_Project` trong My Drive, notebook 00 tự tạo | Thành |
| Dataset train | CIRR train + MagicBrush (8.8K) + IP2P (25K ngẫu nhiên, seed 42) + LaSCo (`ldthinhder/lasco-cir-triplets-50k`, 50K) | Thành / mặc định |
| Cách train | Một run chính trên cả 4 dataset (`main_4ds`). Run bỏ LaSCo là ablation, tắt mặc định | Claude đề xuất |
| Cấu hình Combiner | 35 epoch, bs 256, lr 1e-4, AdamW wd 1e-2, cosine, hidden 2048, dropout 0.5, margin 0.05, symmetric 0.2, tối đa 6 hard negative | Mặc định của `scripts/train_combiner.py` trong repo, **không có trong bảng task** |
| Nộp CIRR server chính thức | Không cần. Vẫn xuất `sim_cirr_test1.npy` theo Quy tắc 2 | Thành |
| Git | Không mở PR vào `main` | Thành |

## Lịch chạy tối nay (ước tính trên L4)

| Bước | Notebook | Thời gian | Có thể bỏ nếu thiếu giờ |
|---|---|---|---|
| 0 | Thêm Secrets + được share `CIR_Project` (xem mục 3) | 5 phút | Không |
| 1 | `00_setup_drive_kaggle` | 5 phút | Không |
| 2 | `01_extract_features`: tải ~37 GB + trích feature | 1–1.5 giờ | Không |
| 3 | `02_train_combiner` (run chính) | 15–40 phút | Không. Ablation bỏ LaSCo: có |
| 4 | `03_export_p4_outputs` | ~10 phút | Không |
| 5 | `04_ensemble_submission` → zip CodaBench | ~10 phút | Không |
| 6 | Giai đoạn B: merge P1+P2, ensemble đầy đủ | 1–2 giờ | Tuỳ P1/P2/P3 có kịp không |

Tổng giai đoạn A: khoảng **2–2.5 giờ**. Nên bắt đầu ngay.

## 1. Các bước

### Giai đoạn A: chỉ cần P4

- [x] Code: trích feature, train Combiner, export, ensemble, tạo submission, merge LoRA (24 test qua)
- [x] Notebook Colab `00`–`05`, đã có LaSCo trong run chính
- [ ] Thêm Colab Secrets và xin quyền folder `CIR_Project`
- [ ] `00_setup_drive_kaggle`
- [ ] `01_extract_features`
- [ ] `02_train_combiner`: run `main_4ds`
- [ ] `03_export_p4_outputs`
- [ ] `04_ensemble_submission`: P4 (và P3 nếu có) → file nộp CodaBench
- [ ] Điền bảng kết quả bên dưới và gửi nhóm

### Giai đoạn B: khi có P1/P2/P3

- [ ] `05_merge_lora_p1p2`: merge linear + TIES, xuất output GME merged
- [ ] `04` chạy chính thức với P4 + P3 + GME merged, grid search + QB-Norm trên CIRR dev
- [ ] Đo hiệu năng toàn hệ thống, kiểm tra tổng tham số < 4B
- [ ] Đưa file nộp vào `CIR_Project/submissions/`

## 2. Còn thiếu

| # | Thiếu | Ảnh hưởng | Giai đoạn |
|---|---|---|---|
| 1 | Chưa chạy SO400M thật trên Colab L4 | Có thể phải chỉnh batch size trích feature | A |
| 2 | Chưa rõ phase CodaBench cuối (`public-inputs` hiện là CIRR dev, 4181 query) | Có thể cần export thêm split | A |
| 3 | Chưa có Colab Secrets và quyền folder `CIR_Project` | **Chặn mọi notebook** | A |
| 4 | Chưa biết tập con IP2P của Kiên. Đang dùng 25K ngẫu nhiên seed 42 | Chỉ ảnh hưởng tính nhất quán khi báo cáo, không ảnh hưởng ensemble | A |
| 5 | Nhánh `exp/p2-gme-lasco` của Gia chưa xuất `sim_*.npy` / `*_ids.json` theo Quy tắc 2, và có sửa `cir/data/triplets.py` | Có thể xung đột khi gộp code; GME chưa vào ensemble được | B |
| 6 | `export_gme_outputs.py` chưa test (cần GPU và adapter thật) | Rủi ro ở bước 05 | B |
| 7 | Chưa có số hiệu năng cho cả hệ thống ensemble | Thiếu số cho Quy tắc 4 | B |
| 8 | Ngân sách tham số ≈ 3.82B, sát 4B | Cần chốt cách tính | B |
| 9 | PinPoint: nhánh P2 tải từ `github.com/pinterest/pinpoint-dataset`; định dạng nộp chưa rõ | Chưa nộp được PinPoint | Sau |

## 3. Việc Thành cần làm / trả lời

**Làm ngay (đang chặn):**

1. **Kaggle token:** vào kaggle.com → Settings → API → *Create New Token*, file `kaggle.json` tải về có `username` và `key`.
2. **Colab Secrets:** trong notebook bấm biểu tượng chìa khoá bên trái → *Add new secret*:
   - `KAGGLE_USERNAME` = giá trị `username`
   - `KAGGLE_KEY` = giá trị `key`
   - Bật *Notebook access* cho cả hai.
3. **Drive:** nhờ người sở hữu folder `CIR_Project` share quyền **Editor** cho tài khoản Google bạn dùng trên Colab. Notebook 00 sẽ tự tạo shortcut.

**Cần trả lời:**

4. **LaSCo:** dùng cả 50K (mặc định hiện tại) hay giới hạn 25K để trích feature nhanh hơn khoảng 20 phút?
5. **CodaBench:** phase chấm điểm cuối là phase nào, dùng file input nào, có query 2 ảnh không?

Để giai đoạn B mới hỏi: BGE-VL zero-shot làm placeholder cho P3; cách tính ngân sách 4B; ai export GME merged.

## 4. Báo cáo cho nhóm

**Thịnh (P1), Gia (P2)**

- Config LoRA phải giống hệt nhau (Quy tắc 1): `r=16`, `alpha=32`, `use_rslora=False`, cùng `target_modules` và base `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`. Nếu lệch, `merge_lora.py` sẽ báo lỗi.
- Lưu adapter bằng `save_pretrained` vào `checkpoints/p1_gme_mb/` và `checkpoints/p2_gme_lasco/`. Báo P4 ngay khi có, vì deadline là tối nay.
- Gia: nhánh `exp/p2-gme-lasco` có sửa `cir/data/triplets.py`, file mà P4 cũng dùng. Cần kiểm tra trước khi gộp. Nếu P2 tự xuất output, phải theo Quy tắc 2 (xem dưới).

**Kiên (P3)**

- **Hỏi:** tập con IP2P 25–30K của P3 lấy theo seed hay danh sách nào? P4 đang dùng 25K ngẫu nhiên, seed 42.
- `sim_cirr_dev.npy` và `sim_cirr_test1.npy`: float32, cosine thô trên toàn gallery. Không xoá cột, không đặt -inf cho ảnh reference.
- `query_ids.json` và `gallery_ids.json` dạng dict theo split: `{"cirr_dev": [...], "cirr_test1": [...]}`.
- Để bật QB-Norm: thêm `sim_qbank_<split>.npy` (fp16, ~5000 query CIRR train × gallery).
- Gửi kèm `metrics_dev.json` và số đo theo Quy tắc 4. Đưa lên `CIR_Project/outputs/p3_bge_ip2p/`.

**Cả nhóm**

- Deadline tối nay: ai xong output trước thì đưa lên Drive trước. P4 sẽ ensemble với những member đã có.
- Ngân sách ≈ 3.82B: đề xuất chỉ đưa GME merged vào hệ thống cuối, không đưa P1/P2 riêng.
- Mọi trọng số và tham số chỉ chọn trên CIRR dev. `group_ids` chỉ dùng để báo Recall_subset.
- Không nộp lên server CIRR chính thức. Chỉ nộp CodaBench (và PinPoint nếu kịp).
- Cần chốt chung: phase CodaBench cuối.

## Kết quả P4 (điền sau khi chạy)

| Run | R@1 | R@5 | R@10 | R@50 | Rsub@1 | Avg | Peak VRAM | ms/query | Precision |
|---|---|---|---|---|---|---|---|---|---|
| `main_4ds` | | | | | | | | | |
| `ablation_no_lasco` | | | | | | | | | |
