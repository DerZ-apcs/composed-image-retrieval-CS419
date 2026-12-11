# P4 – SigLIP2-SO400M + Combiner, LoRA merge, Ensemble & Submission (Thành)

Chạy trên **Colab L4**, theo thứ tự. Mỗi notebook tự clone nhánh `exp/p4-ensemble-rerank`, gắn Drive `CIR_Project`
(tự tạo shortcut trong My Drive nếu chưa có) và đọc `KAGGLE_USERNAME` / `KAGGLE_KEY` từ Colab Secrets.

| Notebook | Việc | Thời gian (L4) | Ghi vào Drive |
|---|---|---|---|
| `00_setup_drive_kaggle` | Shortcut Drive, kiểm tra Kaggle, tải thử CIRR | ~5 phút | – |
| `01_extract_features` | Tải ~37 GB + feature SigLIP2 cho CIRR, MagicBrush, IP2P 25K, LaSCo 50K (resume được) | ~1–1.5 giờ | `checkpoints/p4_siglip2_combiner/features/` |
| `02_train_combiner` | Run chính CIRR+MB+IP2P+LaSCo; ablation bỏ LaSCo (tuỳ chọn) | ~15–40 phút | `checkpoints/p4_siglip2_combiner/main_4ds/` |
| `03_export_p4_outputs` | Output Quy tắc 2 + `profile.json` (Quy tắc 4) | ~10 phút | `outputs/p4_siglip2_combiner/` |
| `04_ensemble_submission` | Grid search trọng số + QB-Norm trên CIRR dev, ablation, submission | ~5–15 phút | `outputs/ensemble/`, `submissions/` |
| `05_merge_lora_p1p2` | (Giai đoạn B) merge LoRA P1+P2, xuất output GME merged | ~1–2 giờ | `checkpoints/gme_merged_p1_p2/`, `outputs/gme_merged_p1_p2/` |
| `06_rerank_blip_itm` | BLIP-ITM base chấm lại top-50: D (tầng 1 = P4), F (tầng 1 = ensemble); λ chọn trên dev + CV 2-fold | ~15–25 phút / lần | `outputs/rerank_{D,F}_<encoder>/`, `submissions/rerank_*` |

## Quy ước output (Quy tắc 2) – các member khác cần khớp

- `sim_cirr_dev.npy`, `sim_cirr_test1.npy`: float32, cosine thô trên **toàn bộ** gallery, không che ảnh reference.
- `query_ids.json`, `gallery_ids.json`: **dict theo split** `{"cirr_dev": [...], "cirr_test1": [...], "pinpoint": [...]}`.
  ID dạng CIRR (`12060`, `dev-244-0-img0`) hay CodaBench (`cirr:val:q:12060`, `cirr:img:dev-244-0-img0`) đều được, script tự căn hàng.
- Tuỳ chọn, để bật QB-Norm: `sim_qbank_cirr_dev.npy`, `sim_qbank_cirr_test1.npy` (float16, query **train** × gallery)
  và `qbank_embs_pinpoint.npy`. Member nào thiếu thì grid search tự tắt QB-Norm.

## Lưu ý

- CodaBench `public-inputs` hiện là CIRR **dev**: tune trên dev rồi nộp dev sẽ cho điểm lạc quan.
- Ngân sách tham số: GME merged 2.21B + BGE-VL 0.43B + SigLIP2-SO400M 1.14B + Combiner 0.04B ≈ **3.82B** (< 4B).
  Số chính xác của P4 nằm trong `outputs/p4_siglip2_combiner/profile.json`.
