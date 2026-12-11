# P4 (Thành): theo dõi tiến độ

Cập nhật: 2026-12-11. Nhánh: `exp/p4-ensemble-rerank` (không mở PR vào `main`). Deadline nhóm: **tối 2026-12-11**. CodaBench đóng: **2026-12-30 23:59**. Đang làm: **giai đoạn A**.

## Đã chốt

| Mục | Quyết định | Nguồn |
|---|---|---|
| Encoder | **SigLIP2** SO400M (~1.14B) là bản chính. Có thêm **SigLIP1** `ViT-SO400M-14-SigLIP-384` (~0.88B) để so sánh: đặt `ENCODER = "siglip1"` trong notebook, cache/checkpoint/output tách riêng (`p4_siglip1_combiner`) | Thành |
| Môi trường | Colab Pro, GPU **L4**. Secrets `KAGGLE_USERNAME` / `KAGGLE_KEY` đã tạo | Thành |
| Drive | Đã có quyền Editor `CIR_Project`. Notebook 00 tự tạo shortcut | Thành |
| Dataset train | CIRR train 28,225 + MagicBrush 8,807 + **IP2P 30K đã lọc** (`train_triplets_30k.json`, nhóm cung cấp; tập con của file 50K trên Kaggle, ảnh đủ) + LaSCo 50K | Sheet + nhóm |
| Cấu hình Combiner | Mặc định repo (`scripts/train_combiner.py`): 35 epoch, bs 256, lr 1e-4, AdamW wd 1e-2, cosine, hidden 2048, dropout 0.5, margin 0.05, symmetric 0.2, tối đa 6 hard negative | Thành |
| Server CIRR chính thức | Không nộp | Thành |
| Đánh giá chéo | 2-fold trên CIRR dev theo ảnh reference (`cv_results.json`, dòng riêng trong `ablation.md`); chỉ để báo cáo, không đổi file nộp | Thành |
| Ablation dataset | Bỏ lần lượt từng dataset (4 run) + chỉ CIRR (1 run), cùng cấu hình, chọn trên CIRR dev → `ablation_datasets.md` (notebook 02) | Thành |
| Merge LoRA | Quét 6 tổ hợp: linear (P1/P2 = 0.5/0.5, 0.7/0.3, 0.3/0.7) + TIES (density 0.3, 0.5, 0.7) trên CIRR dev → `ablation_merge.md`; bản tốt nhất lưu `gme_merged_p1_p2` (notebook 05) | Thành |
| BGE-VL placeholder | Không làm, đợi Kiên | Thành |
| Export GME merged | Đợi Thịnh (P1) và Gia (P2) train xong adapter, sau đó Thành merge + export bằng notebook 05 | Thành |
| Phụ thuộc | A, B, D chỉ dùng model của Thành, chạy ngay được. Notebook 05, notebook 04 (ensemble) và F cần output P1/P2/P3 | Thành |
| Reranker | **BLIP-ITM base** (`Salesforce/blip-itm-base-coco`, ~0.22B) chấm lại top-50, điểm cuối = z(tầng 1) + λ·z(ITM), λ chọn trên CIRR dev + đánh giá chéo 2-fold. Notebook 06: D (tầng 1 = P4) và F (tầng 1 = ensemble) | Thành |
| Định dạng nộp CodaBench | `submission.csv` cột `input_id,image_ids` (list JSON 50 ảnh `cirr:img:*`) + ZIP. Trùng với file P1 đã nộp thử (`p1_outputs/submission.csv`) | Drive + repo |
| Định dạng nộp PinPoint | JSON chuẩn của `pinpoint-dataset/evaluate.py`: `{"00001": {"retrieved_items": [signature, ... top-50]}}` → `submissions/<tag>/pinpoint/pinpoint_results.json` | README PinPoint |
| Git | Không mở PR vào `main` | Thành |

## Tình trạng Drive (kiểm tra 2026-12-11 trưa)

| Thành viên | Adapter / checkpoint | Output | Ghi chú |
|---|---|---|---|
| P1 Thịnh | **Có**: `checkpoints/gme_qwen2vl_cirr_mb/` (`adapter_config.json` + `adapter_model.safetensors`, 09:59; thư mục con `epoch_1_resumed`, `checkpoint_1000…4000_resumed`). Config đúng Quy tắc 1: r=16, alpha=32, dropout 0.05, 7 module, rslora tắt, base `gme-Qwen2-VL-2B-Instruct` | Có ở `p1_outputs/` nhưng sai tên/chỗ theo Quy tắc 2 | Tên thư mục khác sheet (`p1_gme_mb`). Chưa rõ đã đủ 2 epoch (chỉ thấy `epoch_1_resumed`) |
| P2 Gia | **Chưa có**: `checkpoints/` có 4 thư mục trùng tên `p2_gme_lasco` + `p2_gme_lasco_v1`, **cả 5 đều trống** | `outputs/p2_gme_lasco/` trống | Hỏi Gia lưu adapter ở đâu; nên xoá các thư mục trùng tên |
| P3 Kiên | Chưa có | Chưa có | |

## Cần thống nhất lại

| Mục | Hiện tại | Ghi chú |
|---|---|---|
| Cách train | Một run trên cả 4 dataset (`main_4ds`) | Sheet: P4 "trích feature trên cả 4 dataset" |
| Chọn checkpoint Combiner | Epoch có Avg cao nhất trên CIRR dev | Đã đọc lại sheet (11/12): **sheet không quy định** cách chọn checkpoint (chỉ ghi `--save-steps 1000`). Đang theo script repo. Chưa biết CodaBench chấm metric nào |
| Nộp bài | CodaBench + PinPoint | Sheet yêu cầu cả hai. Định dạng đã rõ (bảng trên). Trên Drive và sheet **không có hướng dẫn nộp PinPoint ở đâu** (không có server/phase PinPoint): cần hỏi nhóm nộp file JSON cho ai |
| CodaBench | Một phase "Training - Public Test", đóng 2026-12-30 23:59 | "Chấm trên CIRR dev" là suy ra từ ID `cirr:val:q:*` trong `public-inputs`; nên xác nhận với người tổ chức |

## 1. Các bước

### Giai đoạn A: chỉ cần P4 (~2–2.5 giờ trên L4)

- [x] Code + notebook `00`–`06` (28 test qua)
- [x] Colab Secrets + quyền Editor `CIR_Project`
- [x] Chốt encoder SigLIP2; config dùng IP2P 30K đã lọc
- [x] `train_triplets_30k.json` đã có ở gốc `CIR_Project/` (notebook 01 tìm ở gốc hoặc `data/ip2p/`)
- [ ] `00_setup_drive_kaggle` (~5 phút)
- [ ] `01_extract_features`: tải ~37 GB, trích feature 6 split (~1–1.5 giờ)
- [ ] `02_train_combiner`: run `main_4ds` (~15–40 phút) + 5 run ablation dataset (~1–2 giờ, có thể chạy sau)
- [ ] (Tuỳ chọn) Lặp 01–03 với `ENCODER = "siglip1"` để so sánh (~1.5–2 giờ)
- [ ] `03_export_p4_outputs` (~10 phút)
- [ ] `06` phần **D**: BLIP-ITM rerank top-50 của P4 (~15–25 phút; dùng `ENCODER = "siglip1"` để nằm trong 4B)
- [ ] `04_ensemble_submission`: P4 (+ P3 nếu có) → zip CodaBench (~10 phút)
- [ ] Điền bảng kết quả bên dưới, gửi nhóm

### Chạy được ngay nhờ có P1

- [ ] `05` phần 0: xuất GME = P1 một mình → `outputs/gme_p1_only/` (~1–1.5 giờ)
- [ ] `04` với P4 + GME(P1) (notebook 04 tự dùng `gme_p1_only` khi chưa có merged)
- [ ] `06` phần F trên ensemble P4 + GME(P1) (bản tạm)

### Giai đoạn B: khi có P2 và P3

- [ ] `05_merge_lora_p1p2`: quét 6 tổ hợp merge (~1.5 giờ), xuất output đầy đủ cho bản tốt nhất
- [ ] `04` chạy chính thức với P4 + P3 + GME merged
- [ ] `06` phần **F**: BLIP-ITM rerank top-50 của ensemble (~15–25 phút)
- [ ] Đo hiệu năng toàn hệ thống, kiểm tra tổng tham số < 4B
- [ ] Đưa file nộp vào `CIR_Project/submissions/`

## 2. Còn thiếu

| # | Thiếu | Ảnh hưởng | Giai đoạn |
|---|---|---|---|
| 1 | ~~File IP2P 30K chưa có trên Drive~~ Đã có ở gốc `CIR_Project/` | – | A |
| 2 | Chưa chạy SO400M thật trên L4 | Có thể phải chỉnh batch size trích feature | A |
| 3 | Tune và chấm cùng trên CIRR dev → điểm CodaBench lạc quan | Đã có đánh giá chéo cho báo cáo; chọn checkpoint vẫn dùng dev | A |
| 4 | Sheet ghi P4 ~0.45–0.88B; SigLIP2 thực tế ~1.14B → tổng ≈ 3.82B (< 4B) | Cần sửa sheet | A |
| 5 | Sheet ước tính P1 ~11–12 giờ, P2 ~12–13 giờ | GME merged có thể không kịp tối nay (CodaBench thì còn tới 30/12) | B |
| 6 | Nhánh `exp/p2-gme-lasco` sửa `cir/data/triplets.py` | Có thể xung đột khi gộp code | B |
| 7 | `export_gme_outputs.py` chưa test | Rủi ro ở bước 05 | B |
| 8 | Chưa có số hiệu năng cho cả hệ thống ensemble | Thiếu số cho Quy tắc 4 | B |
| 9 | BLIP-ITM đã có code (đã so khớp với forward gốc của HF trên model nhỏ), **chưa chạy với weights thật** | Rủi ro nhỏ ở notebook 06 | A |
| 10 | PinPoint: định dạng đã rõ, nhưng không biết nộp ở đâu; notebook 01 chưa bật phần trích feature PinPoint | Chưa có file PinPoint | Sau |
| 11 | P1 đã có output trên Drive nhưng ở `CIR_Project/p1_outputs/` với tên `sim_p1_dev.npy`, `cirr_dev_ids.json`… (không đúng Quy tắc 2: `outputs/p1_gme_mb/sim_cirr_dev.npy`, `query_ids.json`, `gallery_ids.json`) | Script ensemble không đọc được trực tiếp; ensemble dùng GME merged nên không chặn | B |

## 3. Cần Thành trả lời / làm

**Giai đoạn A:**

1. Thống nhất 4 mục ở bảng "Cần thống nhất lại".

**Giai đoạn B (hỏi sau):**

2. ~~Chọn tổ hợp~~ Chạy A, B, D hôm nay; F khi có P1/P2/P3.
3. Hỏi nhóm: nộp file PinPoint cho ai / ở đâu?

### Tổ hợp P4 (ngân sách còn lại cho P4 = 4.0 − GME 2.21 − BGE 0.43 = **1.36B**)

| # | Tổ hợp | Tham số P4 | Tổng | Hợp lệ | Trạng thái |
|---|---|---|---|---|---|
| A | SigLIP2 + Combiner | ~1.18B | ~3.82B | Có | Có code |
| B | SigLIP1 + Combiner | ~0.92B | ~3.56B | Có | Có code |
| C | SigLIP2 + Combiner + BLIP-ITM base rerank top-50 | ~1.40B | ~4.04B | **Vượt** | – |
| D | SigLIP1 + Combiner + BLIP-ITM base rerank top-50 | ~1.14B | ~3.78B | Có | Có code (notebook 06) |
| E | SigLIP1 + Combiner + BLIP-ITM large rerank | ~1.39B | ~4.03B | **Vượt** | – |
| F | Ensemble (GME + BGE + P4-SigLIP1) + BLIP-ITM base rerank top-50 của ensemble | như D | ~3.78B | Có | Có code (notebook 06), chờ P1/P2/P3 |

BLIP-ITM base ~0.22B, large ~0.47B. Reranker cần một bước truy xuất đứng trước (Combiner hoặc ensemble) và chỉ chấm lại top-50.

## 4. Báo cáo cho nhóm

**Thịnh (P1), Gia (P2)**

- Config LoRA giống hệt nhau (Quy tắc 1): `r=16`, `alpha=32`, `use_rslora=False`, cùng `target_modules` và base `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`.
- Lưu adapter bằng `save_pretrained` vào `checkpoints/p1_gme_mb/` và `checkpoints/p2_gme_lasco/`, báo ngay khi có.
- Gia: nhánh `exp/p2-gme-lasco` sửa `cir/data/triplets.py`, file P4 cũng dùng. Cần kiểm tra trước khi gộp.

- Thịnh: output P1 đang ở `CIR_Project/p1_outputs/` với tên `sim_p1_dev.npy`, `cirr_dev_ids.json`. Theo Quy tắc 2 cần đặt ở `outputs/p1_gme_mb/` với `sim_cirr_dev.npy`, `sim_cirr_test1.npy`, `query_ids.json`, `gallery_ids.json`, `metrics_dev.json`.

**Kiên (P3)**

- P4 dùng đúng file IP2P đã lọc `train_triplets_30k.json`. Xác nhận P3 cũng dùng file này.
- `sim_cirr_dev.npy` và `sim_cirr_test1.npy`: float32, cosine thô trên toàn gallery. Không xoá cột, không đặt -inf cho ảnh reference.
- `query_ids.json` và `gallery_ids.json` dạng dict theo split: `{"cirr_dev": [...], "cirr_test1": [...]}`.
- Để bật QB-Norm: thêm `sim_qbank_<split>.npy` (fp16, ~5000 query CIRR train × gallery).
- Gửi kèm `metrics_dev.json` và số đo Quy tắc 4, đưa lên `CIR_Project/outputs/p3_bge_ip2p/`.

**Cả nhóm**

- **CodaBench chỉ có một phase**, chấm trên CIRR dev, đóng 30/12 23:59. File nộp = dự đoán cho 4,181 query dev.
- **Không train trên CIRR dev.** Dev chỉ dùng để chọn checkpoint, trọng số ensemble và nhiệt độ QB-Norm. Điểm leaderboard vì vậy lạc quan hơn thực tế; báo cáo nên kèm số đánh giá chéo.
- **Ngân sách:** P4 dùng SigLIP2 ~1.14B (không phải 0.45–0.88B như sheet); tổng ≈ 3.82B (< 4B). Cần sửa sheet.
- Ai xong output trước thì đưa lên Drive trước; P4 ensemble với những member đã có.

## Kết quả P4 (điền sau khi chạy)

| Run | R@1 | R@5 | R@10 | R@50 | Rsub@1 | Avg | Peak VRAM | ms/query | Precision |
|---|---|---|---|---|---|---|---|---|---|
| `main_4ds` | | | | | | | | | |
| `ablation_no_cirr` | | | | | | | | | |
| `ablation_no_magicbrush` | | | | | | | | | |
| `ablation_no_ip2p` | | | | | | | | | |
| `ablation_no_lasco` | | | | | | | | | |
| `ablation_cirr_only` | | | | | | | | | |
| SigLIP1 `main_4ds` | | | | | | | | | |
| D: SigLIP1 + BLIP-ITM (λ in-sample / CV) | | | | | | | | | |
| F: ensemble + BLIP-ITM (λ in-sample / CV) | | | | | | | | | |
