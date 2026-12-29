# Composed Image Retrieval — CS419 (Fall 2026)

Hệ thống **Composed Image Retrieval (CIR)** cho đồ án môn **CS419 - Introduction to Information Retrieval (24APCS)**.

## Quy định & Ràng buộc (CS419)
- **Open-source & Open-weight**: Chỉ sử dụng mô hình công khai có license hợp lệ; **cấm gọi API dịch vụ AI thương mại**.
- **Giới hạn tham số**: Tổng số tham số của tất cả neural models trong pipeline cuối cùng **$\le 4\text{B}$** (tự động kiểm tra bởi `cir.eval.profiler`).
- **Dữ liệu**:
  - **CIRR**: Dùng cho Train + Dev + Public Test.
  - **PinPoint**: Chỉ dùng cho Private Test (**tuyệt đối không train/fine-tune trên PinPoint**).

---

## Bản nộp cuối (private test PinPoint: 0.2766)

Tổng 2.903B tham số: ba reranker dùng chung backbone Qwen3-VL-Embedding-2B, mỗi model chỉ thêm phần chênh lệch hạng thấp. Code ở `cir/private/`. Chi tiết từng bước, cách tạo file đầu vào và danh sách notebook: [`PRIVATE_PIPELINE.md`](PRIVATE_PIPELINE.md).

```bash
python -m venv .venv-private && .venv-private/bin/pip install -r requirements-private.txt
.venv-private/bin/python scripts/predict_private.py --data DATA --images IMAGES --embs EMBS --work work \
  --depth 100 --core-top 30 --core-reps 2 --core-weight 0.35 --out submission.zip
```

Các mục 1 đến 3.6 bên dưới là các hệ thống cho CIRR (public test), không dùng trong bản nộp cuối.

---

## 1. Cài đặt môi trường

Yêu cầu Python $\ge 3.10$ và [`uv`](https://docs.astral.sh/uv/) (hoặc `pip`).

```bash
# Cài đặt dependencies + pytest
uv sync --extra dev

# (Tuỳ chọn) Nếu chạy trên GPU NVIDIA, cài bản PyTorch CUDA tương ứng trong .venv
```

Kiểm tra cài đặt bằng unit tests:

```bash
.venv/bin/pytest -v
```

---

## 2. Chuẩn bị dữ liệu

Thư mục `data/` đã được thêm vào `.gitignore`.

### A. CIRR Dataset (`data/cirr/`)
1. Clone annotations:
   ```bash
   mkdir -p data && cd data
   git clone -b cirr_dataset https://github.com/Cuberick-Orion/CIRR.git cirr
   cd ..
   ```
2. Tải raw images từ NLVR2 (theo hướng dẫn trong repo CIRR) và giải nén vào `data/cirr/` để có cấu trúc:
   ```text
   data/cirr/
   ├── image_splits/   # split.rc2.{train,val,test1}.json
   ├── captions/       # cap.rc2.{train,val,test1}.json
   ├── train/
   ├── dev/
   └── test1/
   ```

### B. PinPoint Dataset (`data/pinpoint/`) — *Chỉ dùng inference*
```bash
git clone https://github.com/pinterest/pinpoint-dataset.git data/pinpoint
.venv/bin/python scripts/download_pinpoint_images.py --pinpoint-root data/pinpoint --workers 16
```

---

## 3. Chạy Pipeline

Cấu hình mặc định nằm tại `configs/baseline.yaml` (có thể copy ra `configs/local.yaml` để override cục bộ).

### 1) Build Offline Vector Index
```bash
.venv/bin/python scripts/build_index.py --config configs/baseline.yaml --dataset cirr --split val
```

### 2) Đánh giá & Đo hiệu năng (mAP@K, Recall@K, RAM/VRAM, Latency)
```bash
.venv/bin/python scripts/evaluate.py --config configs/baseline.yaml --split val --profile-out artifacts/profile.json
```

### 3) Train Combiner trên CIRR
```bash
.venv/bin/python scripts/train_combiner.py --config configs/baseline.yaml --epochs 30 --output artifacts/combiner/best.pt
```
Sau khi train xong, cập nhật `fusion.method: combiner` và `fusion.combiner_checkpoint: artifacts/combiner/best.pt` trong config để đánh giá hoặc dự đoán.

### 4) Xuất file Submission cho Codabench ($1 \le K \le 50$)
```bash
# CIRR public test1
.venv/bin/python scripts/predict.py --config configs/baseline.yaml --dataset cirr --split test1 --output artifacts/submission_cirr.json

# PinPoint private test
.venv/bin/python scripts/predict.py --config configs/baseline.yaml --dataset pinpoint --output artifacts/submission_pinpoint.json
```

---

## 3.5. Reproduce kết quả Codabench 0.679 (Phase 1 Ensemble)

Cấu hình hiện tại (`configs/ensemble.yaml`, **1.77B params <= 4B**, chạy được trên **GPU 4GB VRAM** như RTX 2050) đạt **`overall_score = 0.6790`** (`Recall@1 = 0.5090`, `Recall@10 = 0.8943`, `Recall@50 = 0.9778`) trên Codabench Public Test.

1. Đặt 2 thư mục tải từ Codabench vào gốc repo: `public-inputs/` và `train-data/` (cả hai đã được `.gitignore`).
2. Chạy một lệnh để train + build index + xuất `submission_phase1_ensemble.zip` (~1.5 giờ trên RTX 2050 4GB):
   ```bash
   bash scripts/reproduce_phase1.sh
   ```
   *(Hoặc nếu đã tải sẵn weights `best_hn.pt` và `bge_vl_finetuned/` từ HuggingFace Hub về `artifacts/`, chỉ cần chạy thẳng `scripts/predict_codabench.py --config configs/ensemble.yaml --phase-dir public-inputs --train-phase-dir train-data --output-dir artifacts/codabench --zip-name submission_phase1_ensemble.zip`).*

---

## 3.6. Bản public tốt nhất: 0.7921 (3.76B)

Hệ thống này khác bản nộp private. Điểm trên Codabench: R@1 0.6594, R@10 0.9483, mAP@10 0.7646. Public test là tập CIRR validation, cũng là tập dùng để chọn checkpoint và trọng số.

| Bước | Thành phần | Code |
|---|---|---|
| 1 | P5: Qwen3-VL-Embedding-2B + LoRA train trên CIRR | `notebooks/01_train_lora_cirr.ipynb` |
| 2 | P4: SigLIP2 + combiner | nhánh `exp/p4-ensemble-rerank` (`notebooks/p4/00` đến `03`) |
| 3 | P3: BGE-VL-large fine-tune + combiner | nhánh `exp/p3-bge-ip2p` (`configs/bge_vl_p3.yaml`, `scripts/export_p3_outputs.py`) |
| 4 | Ghép P5 + P4, được 0.7439 | cell 6 của notebook 01 |
| 5 | Train và chạy RR-144 | `notebooks/02_train_rr144.ipynb` |
| 6 | Train RR-224 | bản dựng lại: `notebooks/reconstructed/train_rr224.ipynb` |
| 7 | Ghép P5 + P4 + P3 với hai reranker, xuất file nộp | bản dựng lại: `notebooks/reconstructed/ensemble_3arch_v1v2.ipynb` |

**Lưu ý về bước 6 và 7:** notebook gốc không còn. Hai file trên được viết lại ngày 29/12/2026 từ mô tả và checkpoint, **chưa chạy với dữ liệu thật**, nên không đảm bảo ra đúng 0.7921. Cấu hình LoRA của RR-224 đã đối chiếu khớp với checkpoint; learning rate và thứ tự mẫu thì không kiểm chứng được. Notebook ghép Stage 1 (P5 + P4 + P3, 3.70B) không còn. Cách chạy suy luận gốc với cả hai reranker trên PinPoint có trong `notebooks/07_dual_rerank.ipynb`.

Trong bản nộp dạng zip, hai nhánh trên nằm ở `public_test_branches/`.

---

## 4. Cấu trúc Repo

```text
├── configs/baseline.yaml             # Cấu hình encoder, fusion, retrieval, rerank
├── cir/
│   ├── data/                         # CIRQuery, ImageCatalog, CIRR & PinPoint loaders
│   ├── encoders/                     # Multimodal encoders (OpenCLIP, SigLIP2, FG-CLIP2, MexMA)
│   ├── fusion/                       # Explicit fusion (SLERP, weighted_sum), Combiner, RRF
│   ├── index/                        # NumpyIndex (exact cosine search + persistence)
│   ├── rerank/                       # Stage-2 rerankers (BLIP-2 ITC/ITM)
│   ├── eval/                         # mAP@K, Recall@K, SystemProfiler (<= 4B check), Codabench export
│   ├── private/                      # Bản nộp cuối trên PinPoint (0.2766)
│   └── pipeline.py                   # End-to-end CIRPipeline
├── notebooks/                        # Notebook Kaggle/Colab gốc, đánh số theo thời gian
├── scripts/                          # CLI: predict_private, benchmark_private, build_para_neighbors, build_index, evaluate, ...
└── tests/                            # Unit tests
```
