# P4 (Thành): theo dõi tiến độ

Cập nhật: 2026-12-11. Nhánh: `exp/p4-ensemble-rerank` (không mở PR vào `main`). **Deadline: tối 2026-12-11.** Đang làm: **giai đoạn A**.

## Đã chốt

| Mục | Quyết định | Nguồn |
|---|---|---|
| Môi trường | Colab Pro, GPU **L4** (24 GB). Secrets `KAGGLE_USERNAME` / `KAGGLE_KEY` **đã tạo** | Thành |
| Drive | Đã có quyền Editor `CIR_Project`. Notebook 00 tự tạo shortcut | Thành |
| Dataset train | CIRR train 28,225 (toàn bộ) + MagicBrush 8,807 (toàn bộ) + IP2P 25K (ngẫu nhiên seed 42 trong 50K) + LaSCo 50K (toàn bộ `train_triplets_50k.json`) | Sheet: P4 "trích feature trên cả 4 dataset", LaSCo "Full 50K". IP2P sheet ghi 25–30K, **không quy định seed** |
| Cách train | Một run chính trên cả 4 dataset (`main_4ds`). Ablation bỏ LaSCo: tuỳ chọn, tắt mặc định | Claude đề xuất |
| Cấu hình Combiner | **Mặc định repo** (`scripts/train_combiner.py`): 35 epoch, bs 256, lr 1e-4, AdamW wd 1e-2, cosine, hidden 2048, dropout 0.5, margin 0.05, symmetric 0.2, tối đa 6 hard negative | Thành |
| Nộp bài | Chỉ CodaBench (+ PinPoint nếu kịp). **Không** nộp lên server CIRR chính thức. Vẫn xuất `sim_cirr_test1.npy` theo Quy tắc 2 | Thành |
| Git | Không mở PR vào `main` | Thành |

## 1. Các bước

### Giai đoạn A: chỉ cần P4 (~2–2.5 giờ trên L4)

- [x] Code: trích feature, train Combiner, export, ensemble, tạo submission, merge LoRA (24 test qua)
- [x] Notebook Colab `00`–`05`, đã có LaSCo trong run chính
- [x] Colab Secrets + quyền Editor `CIR_Project`
- [ ] **Chốt encoder** (câu hỏi 1, chặn bước 01)
- [ ] `00_setup_drive_kaggle`: shortcut Drive, kiểm tra Kaggle (~5 phút)
- [ ] `01_extract_features`: tải ~37 GB, trích feature 6 split (~1–1.5 giờ)
- [ ] `02_train_combiner`: run `main_4ds` (~15–40 phút)
- [ ] `03_export_p4_outputs`: output Quy tắc 2 + `profile.json` Quy tắc 4 (~10 phút)
- [ ] `04_ensemble_submission`: P4 (+ P3 nếu có) → zip CodaBench (~10 phút)
- [ ] Điền bảng kết quả bên dưới, gửi nhóm

### Giai đoạn B: khi có P1/P2/P3

- [ ] `05_merge_lora_p1p2`: merge linear + TIES, xuất output GME merged, so với P1/P2 riêng
- [ ] `04` chạy chính thức với P4 + P3 + GME merged: grid search trọng số + QB-Norm trên CIRR dev
- [ ] Đo hiệu năng toàn hệ thống, kiểm tra tổng tham số < 4B
- [ ] Đưa file nộp vào `CIR_Project/submissions/`

## 2. Còn thiếu

| # | Thiếu | Ảnh hưởng | Giai đoạn |
|---|---|---|---|
| 1 | Ngân sách: sheet ghi P4 ~0.45–0.88B (tổng 3.09–3.52B). SigLIP2 SO400M thực tế ~1.14B → tổng ≈ 3.82B, vẫn < 4B nhưng **lệch sheet** | Phải chốt encoder trước bước 01 | A |
| 2 | Chưa chạy SO400M thật trên Colab L4 | Có thể phải chỉnh batch size trích feature | A |
| 3 | Chưa rõ phase CodaBench cuối (`public-inputs` hiện là CIRR dev, 4,181 query) | Có thể phải trích feature cho bộ input khác | A |
| 4 | Chưa biết tập con IP2P của Kiên | Chỉ ảnh hưởng tính nhất quán khi báo cáo | A |
| 5 | Sheet ước tính P1 train ~11–12 giờ, P2 ~12–13 giờ; deadline tối nay | GME merged có thể không kịp vào ensemble | B |
| 6 | Nhánh `exp/p2-gme-lasco` sửa `cir/data/triplets.py` (P4 cũng dùng) | Có thể xung đột khi gộp code | B |
| 7 | `export_gme_outputs.py` chưa test (cần GPU + adapter thật) | Rủi ro ở bước 05 | B |
| 8 | Chưa có số hiệu năng cho cả hệ thống ensemble | Thiếu số cho Quy tắc 4 | B |
| 9 | Sheet nhắc "BLIP-ITM Reranker" như phương án khác của P4; hiện chỉ làm Combiner | Chỉ cần nếu nhóm muốn thêm reranker | B |
| 10 | PinPoint: nhánh P2 tải từ `github.com/pinterest/pinpoint-dataset`; định dạng nộp chưa rõ | Chưa nộp được PinPoint | Sau |

## 3. Cần Thành trả lời

**Giai đoạn A:**

1. **Encoder (chặn bước 01):**
   - Giữ **SigLIP2** SO400M (~1.14B, tổng ≈ 3.82B, cần báo nhóm sửa sheet). Claude đề xuất phương án này.
   - Hoặc đổi sang **SigLIP đời 1** `ViT-SO400M-14-SigLIP-384` (~0.88B, khớp sheet).
2. **CodaBench:** phase chấm điểm cuối là phase nào, dùng file input nào, có query 2 ảnh (`reference_image_id_2`) không? Xem tab *Phases* trên trang cuộc thi hoặc hỏi người tổ chức. Chưa có câu trả lời thì vẫn nộp `public-inputs` (CIRR dev).

**Giai đoạn B (hỏi sau):**

3. Nếu P3 chưa xong: dùng BGE-VL zero-shot làm placeholder không?
4. Ai export output GME merged: Thành (notebook 05) hay P1/P2?
5. Có thêm BLIP-ITM reranker như sheet nhắc không?

## 4. Báo cáo cho nhóm

**Thịnh (P1), Gia (P2)**

- Config LoRA phải giống hệt nhau (Quy tắc 1): `r=16`, `alpha=32`, `use_rslora=False`, cùng `target_modules` và base `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`. Nếu lệch, `merge_lora.py` sẽ báo lỗi.
- Lưu adapter bằng `save_pretrained` vào `checkpoints/p1_gme_mb/` và `checkpoints/p2_gme_lasco/`. Báo ngay khi có, vì deadline là tối nay.
- Gia: nhánh `exp/p2-gme-lasco` sửa `cir/data/triplets.py`, file P4 cũng dùng. Cần kiểm tra trước khi gộp.

**Kiên (P3)**

- **Hỏi:** tập con IP2P 25–30K lấy theo seed hay danh sách nào? Sheet không quy định; P4 đang dùng 25K ngẫu nhiên seed 42.
- `sim_cirr_dev.npy` và `sim_cirr_test1.npy`: float32, cosine thô trên toàn gallery. Không xoá cột, không đặt -inf cho ảnh reference.
- `query_ids.json` và `gallery_ids.json` dạng dict theo split: `{"cirr_dev": [...], "cirr_test1": [...]}`.
- Để bật QB-Norm: thêm `sim_qbank_<split>.npy` (fp16, ~5000 query CIRR train × gallery).
- Gửi kèm `metrics_dev.json` và số đo Quy tắc 4, đưa lên `CIR_Project/outputs/p3_bge_ip2p/`.

**Cả nhóm**

- **Ngân sách:** nếu giữ SigLIP2, P4 là ~1.14B chứ không phải 0.45–0.88B như sheet; tổng ≈ 3.82B (< 4B). Cần sửa sheet.
- Deadline tối nay: ai xong output trước thì đưa lên Drive trước. P4 ensemble với những member đã có.
- Mọi trọng số và tham số chỉ chọn trên CIRR dev. `group_ids` chỉ dùng để báo Recall_subset.
- Không nộp lên server CIRR chính thức. Chỉ nộp CodaBench (+ PinPoint nếu kịp).
- Cần chốt chung: phase CodaBench cuối.

## Kết quả P4 (điền sau khi chạy)

| Run | R@1 | R@5 | R@10 | R@50 | Rsub@1 | Avg | Peak VRAM | ms/query | Precision |
|---|---|---|---|---|---|---|---|---|---|
| `main_4ds` | | | | | | | | | |
| `ablation_no_lasco` | | | | | | | | | |
