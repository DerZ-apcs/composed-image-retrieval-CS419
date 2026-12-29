# Pipeline PinPoint (private test)

Bản tốt nhất đã nộp: **0.2766** (dòng U trong report), 2.903B tham số.

1. **Stage 1** (`cir/private/stage1.py`): trộn 5 điểm tương đồng từ Qwen3-VL-Embedding-2B (official, plain, fine-tuned, chỉ chữ) và BGE-VL-large.
2. **Stage 2** (`cir/private/rerank.py`): Qwen3-VL-Reranker-2B và Qwen3-VL-2B-Instruct chấm yes/no. Ngoài top 15, mỗi nhóm câu cùng ý chỉ chấm một lần cho mỗi ảnh.
3. **Stage 3** (`cir/private/rerank.py`): Core-Reranker-2B chấm lại các ảnh đầu.

Ba reranker dùng chung backbone, mỗi model chỉ lưu phần chênh lệch hạng thấp (`cir/private/workers/delta.py`).

## Cài đặt (môi trường riêng)

```bash
python -m venv .venv-private && .venv-private/bin/pip install -r requirements-private.txt
```

Không dùng chung `.venv` cũ: `pyproject.toml` giữ `huggingface-hub <2.0`, còn bản transformers dùng khi nộp (5.27.1) đi với huggingface-hub 2.x.

## Dữ liệu

| Tham số | Nội dung |
|---|---|
| `--data` | (Kaggle: `ldthinhder/private-test-paraphrase`) `queries.csv`, `images.csv`, `para_neighbors.npz` |
| `--images` | (Kaggle: `ldthinhder/pinpoint-cir-cs419`) ảnh PinPoint, tên `<mã ảnh>.jpg` |
| `--embs` | `zs/` (plain) và `ft/` (fine-tuned): `chunks_gallery/chunk_*.npy` và embedding của câu |

## Tái tạo bản 0.2766

```bash
.venv-private/bin/python scripts/predict_private.py --data DATA --images IMAGES --embs EMBS --work work \
  --depth 100 --core-top 30 --core-reps 2 --core-weight 0.35 --out submission.zip
```

Các cờ trên cũng là giá trị mặc định. Bản 0.2753 (dòng T) dùng `--depth 75`, các cờ khác giữ nguyên. Bản 0.2708 (dòng Q) dùng `--depth 50 --core-top 20 --core-reps 1 --core-weight 0.2166667`. Thêm `--hours 10.5` để dừng trước khi hết phiên Kaggle, chạy lại đúng lệnh để tiếp tục.

## Tạo các file đầu vào

LoRA Stage 1 (`p5_qwen3_v2_multidomain`, Kaggle: `ldthinhder/p5-qwen3-v2-multidomain`) được train bằng `notebooks/03_train_lora_multidomain.ipynb`.

```bash
python cir/private/workers/encode_zs_ft.py --space zs --data DATA --images IMAGES --out EMBS
python cir/private/workers/encode_zs_ft.py --space ft --data DATA --images IMAGES --out EMBS --lora p5_qwen3_v2_multidomain
python scripts/build_para_neighbors.py --data DATA --embs EMBS
```

Thêm `--check` để so với file gốc. `para_neighbors.npz` của bản đã nộp có trung bình 4.29 láng giềng mỗi câu, 4.4% câu không có láng giềng.

## Notebook gốc

Đánh số theo thứ tự thời gian. Cột cuối cho biết kết quả có dùng trong bản 0.2766 không.

| Notebook | Ngày | Nội dung | Dùng |
|---|---|---|---|
| 01_train_lora_cirr | 13/12 | Train LoRA embedding trên CIRR | |
| 02_train_rr144 | 14/12 | Train reranker RR-144 | |
| 03_train_lora_multidomain | 16/12 | Train LoRA nhánh `ft/` | có |
| 04_wiseft_sweep | 17/12 | Chọn hệ số LoRA 0.65 trên CIRR; chẩn đoán có nhãn trên PinPoint | có |
| 05_private_encode_zs_ft | 19/12 | Encode ảnh và câu `zs/`, `ft/` | có |
| 06_private_v4_paraphrase | 20/12 | Encode lại câu `ft/`, tạo `para_neighbors.npz` | có |
| 07_dual_rerank | 21/12 | Chấm bằng RR-144 và RR-224 | |
| 08_train_reranker_v3 | 21/12 | Train reranker thứ ba | |
| 09_stage1_official_format | 21/12 | Nhánh official | có |
| 10_stage1_blend_dual_rerank | 22/12 | Trộn ba nhánh, chấm lại | |
| 11_stage1_mix_ratios | 22/12 | Thử tỉ lệ trộn | |
| 12_stage1_text_only | 22/12 | Nhánh chỉ dùng chữ | có |
| 13_stage1_bge_vl | 23/12 | Nhánh BGE-VL-large | có |
| 14_target_captions | 26/12 | Sinh mô tả ảnh đích (làm giảm điểm) | |
| 15_judge_depth_25_50 | 26/12 | Hai judge chấm đến top 50 | có |
| 16_judge_depth_75_100 | 27/12 | Hai judge chấm đến top 75, 100 | có |
| 17_core_reranker | 27/12 | Core-Reranker và hai judge phụ | có |
| 18_merge | 28-29/12 | Ghép top 75 rồi top 100 với Core-Reranker trên top 30 | có |
| 19_benchmark | 29/12 | Đo độ trễ và bộ nhớ | |
| 20_examples | 29/12 | Vẽ 40 ví dụ ngẫu nhiên của bản 0.2766 | |

Không còn lưu: log train của notebook 03, và notebook chạy hai judge lần đầu ở top 15 (bản 0.2621). Phần chấm top 15 đã có trong `cir/private/rerank.py`.

## Đo độ trễ và bộ nhớ

```bash
.venv-private/bin/python scripts/benchmark_private.py --data DATA --images IMAGES --submission submission.zip --n 30
```

Trên Kaggle: `notebooks/19_benchmark.ipynb`.

Kết quả đo ngày 29/12 (một Tesla T4, fp16, 30 câu ngẫu nhiên, không tính nạp model): trung bình khoảng 39 giây/câu nhờ chia sẻ điểm (ước tính 104 cặp/câu), 86 giây với câu không có câu cùng ý, bộ nhớ GPU cao nhất 8.1 GiB.

## Kiểm tra

```bash
.venv/bin/pytest tests/test_private.py
```
