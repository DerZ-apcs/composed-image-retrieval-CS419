# Baseline CIR — SigLIP2 + SLERP (zero-shot)

Owner: Gia (Model) · Ngày chốt: 09/12/2026 · Config: [`configs/baseline.yaml`](../configs/baseline.yaml)

## 1. Model đã chốt

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Encoder ảnh + text | **SigLIP2 ViT-L/16-256** (`timm/ViT-L-16-SigLIP2-256`, open_clip) | Open-weight, license Apache-2.0; ảnh và text cùng một không gian vector; chạy được trên GPU 8GB |
| Số tham số | **881.5M** (≈0.88B / giới hạn 4B) | Còn dư ≈3.1B cho Combiner, re-ranker (BLIP-2 ITM) ở các bước sau |
| Fusion | **SLERP, α = 0.1** (α = trọng số ảnh tham chiếu, 1−α = text) | Không cần train; α chọn bằng sweep trên CIRR val (mục 4) |
| Search | Cosine chính xác trên ma trận NumPy, top-50, loại ảnh tham chiếu | Gallery CIRR nhỏ (≈2.3k ảnh) nên exact search đủ nhanh |

Không dùng API thương mại; không train trên PinPoint.

## 2. Sơ đồ pipeline

```mermaid
flowchart LR
    subgraph OFF["Offline (1 lần / gallery)"]
        G[Ảnh gallery] --> EI1[SigLIP2 image encoder] --> IDX[(NumpyIndex<br/>embeddings.npy + image_ids.json)]
    end
    subgraph ON["Online (mỗi query)"]
        R["Ảnh tham chiếu (1 hoặc nhiều)"] --> LK[Lấy vector từ index<br/>nếu thiếu: encode ảnh] --> PL[Mean-pool + L2 norm]
        T[Câu mô tả thay đổi] --> ET[SigLIP2 text encoder]
        PL --> F["SLERP(img, text, α=0.1)"]
        ET --> F
        F --> S[Cosine top-50<br/>loại ảnh tham chiếu]
        IDX --> S
        S --> O["Ranked image IDs → submission.csv (ZIP)"]
    end
```

Code tương ứng: `scripts/build_index.py` (offline) → `cir/pipeline.py::CIRPipeline.retrieve` (online) → `cir/eval/submission.py` (xuất CSV/ZIP).

## 3. Kết quả trên CIRR val (dev) — 4181 query, gallery 2297 ảnh

| mAP@1 | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
|---|---|---|---|---|
| 0.3762 | 0.4777 | 0.4920 | 0.4987 | 0.5003 |

| R@1 | R@5 | R@10 | R@25 | R@50 |
|---|---|---|---|---|
| 0.3762 | 0.6448 | 0.7520 | 0.8543 | 0.9098 |

**Overall (CS419):** weighted mAP A, weighted Recall R (trọng số 30/20/20/15/15), score = 2AR/(A+R) = **0.5387**.

**Hiệu năng** (RTX 4060 Laptop 8GB, fp16, batch 1 query, Python 3.12, torch 2.15):

| Chỉ số | Giá trị |
|---|---|
| Latency trung bình / query | 12.4 ms (gồm encode text + fusion + search) |
| Peak VRAM | 1.68 GB |
| Peak RAM (process) | 7.5 GB (chủ yếu do load checkpoint, chưa tối ưu) |
| Indexing offline | 62 s cho 2297 ảnh (encode từng ảnh, chưa batch) |

## 4. Sweep α (vì sao chọn α = 0.1)

Overall score trên CIRR val ([`artifacts/sweeps/`](../artifacts/sweeps), chạy lại bằng `scripts/sweep_alpha.py`):

| α (trọng số ảnh) | 0 (chỉ text) | 0.05 | 0.1 | 0.12 | 0.15 | 0.2 | 0.3 | 0.5 | 1.0 (chỉ ảnh) |
|---|---|---|---|---|---|---|---|---|---|
| SLERP | 0.4853 | 0.5153 | **0.5387** | 0.5412 | 0.5389 | 0.5213 | 0.4653 | 0.3387 | 0.1807 |
| Weighted sum | 0.4853 | – | 0.5275 | – | – | 0.5354 | 0.4907 | 0.3387 | 0.1807 |

Nhận xét (đưa vào report):
- **Text mang phần lớn thông tin**: chỉ dùng text đã đạt 0.485, chỉ dùng ảnh chỉ 0.181. Lý do: với SigLIP, cosine ảnh–ảnh (~0.6) lớn hơn nhiều text–ảnh (~0.1), nên α lớn làm query bị “kéo” về ảnh tham chiếu và trả về ảnh giống ảnh gốc thay vì ảnh đã thay đổi.
- α mặc định 0.5 chỉ đạt 0.339 — tune α tăng **+0.20** overall.
- Vùng 0.10–0.15 gần như phẳng (chênh < 0.003); chọn 0.1 để không overfit vào val.

## 5. Chạy lại

```bash
uv sync --extra dev
.venv/bin/python scripts/build_index.py --dataset cirr --split val --output artifacts/index/cirr_val
.venv/bin/python scripts/sweep_alpha.py --index-dir artifacts/index/cirr_val --output artifacts/sweeps/cirr_val_alpha.csv
.venv/bin/python scripts/evaluate.py --split val --index-dir artifacts/index/cirr_val --profile-out artifacts/profile_cirr_val.json
.venv/bin/python scripts/predict.py --dataset cirr --split val --index-dir artifacts/index/cirr_val --output artifacts/submission_cirr_val.zip
```

Deterministic: không có thành phần ngẫu nhiên ở inference (exact search, tie-break theo row id).

## 6. Bước tiếp theo

1. Train Combiner trên CIRR train (`scripts/train_combiner.py`) khi có `train_img.zip`; so với baseline này.
2. Thử re-rank top-100 bằng BLIP-2 ITM (`rerank.enabled: true`) — kiểm tra tổng tham số ≤ 4B và latency.
3. Batch hoá encode ảnh trong `build_index.py` để giảm thời gian indexing (cần cho gallery PinPoint lớn).
4. Xác nhận format `image_ids` (JSON list) với file mẫu trên Codabench trước khi nộp.
