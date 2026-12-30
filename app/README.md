# Demo web

Giao diện của nhánh `feat/demo-ui-mockup`, nối với pipeline của bản 0.2766 để trả lời một câu hỏi trực tiếp.

- `static/index.html`: giao diện
- `server.py`: API (FastAPI). Kết quả Stage 1 trả ngay, các bước sau được cập nhật dần
- `engine.py`: nạp model, tìm kiếm, viết lại câu, chấm lại
- `fake.py`: engine giả để sửa giao diện khi không có GPU

## Chạy

Trên Kaggle (T4 x2): `notebooks/21_demo.ipynb`.

Thử giao diện trên máy cá nhân, kết quả là số ngẫu nhiên:

```bash
pip install -r requirements-private.txt fastapi uvicorn
python -m app.server --fake        # mở http://127.0.0.1:8000
```

Mở ở localhost, tính trên Kaggle (chỉ cần Python 3.9+):

```bash
python3 app/local.py LINK1 LINK2   # các link do Cell 6 của notebook in ra
```

Mỗi câu chạy xong được lưu vào `app/recorded/`. Chạy `python3 app/local.py` không kèm link để phát lại các câu đó khi Kaggle đã tắt; trang ghi rõ đây là kết quả đã lưu.

## Khác với bản nộp

| | Bản nộp 0.2766 | Demo |
|---|---|---|
| Câu cùng ý | Có sẵn trong bộ test | Qwen3-VL-2B-Instruct tự viết 3 câu |
| Hai judge chấm | Top 100 | Top 15 (chỉnh được 5-30) |
| Core-Reranker | Top 30, tối đa 2 câu mỗi nhóm | Top 10, tắt mặc định |
| Bản sao của ảnh gốc | Chỉ bỏ ảnh cùng mã | Bỏ cả ảnh giống hệt, bị cắt lại hoặc chụp màn hình |
| Nghiêng về một trong hai ảnh gốc | Không có | Có, tắt mặc định |

Các phần chỉ có trong demo chưa được đo điểm.
