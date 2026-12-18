# Chương 3: Quy trình Huấn luyện `LayoutLMv3-base` trên `DocLayNet-base`

Toàn bộ mã nguồn huấn luyện trên Kaggle T4 nằm tại [`training/notebooks/`](../training/notebooks/). Quy trình chia rạch ròi 3 bước không nhảy cóc: **Inspect Schema (`00`) → Chuẩn hóa Dữ liệu (`01_process`) → Fine-tune (`01_train`)**.

---

## 3.1. Giải quyết Hai Lỗi Thực tế khi Nạp & Chuẩn hóa `DocLayNet-base`

### 1. Truy cập Parquet trực tiếp qua nhánh `refs/convert/parquet` ([`00_inspect_doclaynet.py`](../training/notebooks/00_inspect_doclaynet.py))
- Bộ dữ liệu `pierreguillou/DocLayNet-base` trên Hugging Face vẫn lưu loading script cũ (`DocLayNet-base.py`), vốn bị các phiên bản `datasets` mới chặn thực thi vì lý do bảo mật.
- **Giải pháp:** Dùng `HfApi().list_repo_files(..., revision="refs/convert/parquet")` để liệt kê trực tiếp các tệp `.parquet` do Hugging Face Datasets Server tự chuyển đổi sẵn theo đúng 3 tập `train`, `validation`, `test`.

### 2. Khắc phục Lỗi Sai Hệ Tọa độ `original_width/height` vs COCO `1025×1025` ([`01_process_doclaynet.py`](../training/notebooks/01_process_doclaynet.py))
Đây là phát hiện kỹ thuật then chốt xác nhận trực tiếp từ dữ liệu thật:
- Trong mỗi mẫu `DocLayNet-base`, ảnh `image` đã bị resize sẵn về kích thước COCO cố định `1025 × 1025`, nhưng tọa độ `bboxes_line` và `bboxes_block` lại lưu theo kích thước trang PDF gốc **`(original_width, original_height)`** (ví dụ `original_height = 793`).
- Nếu chia nhầm cho `image.size` (`1025`), toàn bộ bounding box bị co lệch khỏi chữ trên ảnh. Do đó, hàm `normalize_box` bắt buộc quy đổi `(x, y, w, h) → (x0, y0, x1, y1)` rồi chuẩn hóa theo **`original_width` và `original_height`** về thang **`[0, 1000]`**.
- Đồng thời chọn cột **`bboxes_line`** (cấp độ dòng) thay cho `bboxes_block` để bám sát từng dòng chữ, khớp hoàn toàn với bước `_extract_lines` lúc suy luận trong `tool_layoutlmv3.py`.

---

## 3.2. Phòng thủ Kép Tọa độ (`Double-Defense Clamping`)

Bảng tra cứu vị trí 2D bên trong embedding layer của `LayoutLMv3` có kích thước cố định **`1024`** (`0..1023`). Chỉ một hộp bao có giá trị âm hoặc $\ge 1024$ (ví dụ do làm tròn hoặc sau bước `processor`) sẽ gây ra lỗi chết cứng trên GPU: `CUDA device-side assert (ScatterGatherKernel out of bounds)`.

Trong [`01_train_layoutlmv3.py`](../training/notebooks/01_train_layoutlmv3.py), hàm `build_encode_fn` áp dụng **phòng thủ kép**:
1. Clamp `bboxes_normalized` bằng `clamp_bbox(box)` về `[0, 1000]` (đồng thời đảo nếu `x1 < x0` hoặc `y1 < y0`) **trước** khi truyền vào `LayoutLMv3Processor`.
2. Clamp `encoding["bbox"]` một lần nữa **sau** khi `processor` chạy xong để bảo đảm 100% không có tọa độ vượt biên nào lọt vào GPU.

---

## 3.3. Kiến trúc Huấn luyện, Siêu tham số T4 16GB & Độ đo

| Tham số / Thiết lập | Giá trị trong `01_train_layoutlmv3.py` | Lý do tối ưu cho Kaggle Tesla T4 (16 GB VRAM) |
| :--- | :--- | :--- |
| **Base model & Task** | `microsoft/layoutlmv3-base` (`LayoutLMv3ForTokenClassification`) | Mô hình đa phương thức (Ảnh + Text + Bbox 2D), **11 nhãn DocLayNet** (`Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title`). |
| **`apply_ocr`** | `False` (`LayoutLMv3Processor.from_pretrained(..., apply_ocr=False)`) | Dataset đã có sẵn `words` và `bboxes_normalized` chuẩn hóa; tắt OCR nội bộ của processor giúp encode nhanh hơn nhiều lần. |
| **`MAX_LENGTH`** | `512` | Độ dài ngữ cảnh tối đa cho mỗi cửa sổ token của LayoutLMv3. |
| **Batch & Accumulation** | `PER_DEVICE_BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 4` | Batch hiệu dụng = **`16`** (1 T4) hoặc **`32`** (2 T4); batch 4 tận dụng Tensor Cores của T4 mà không bị OOM. |
| **`NUM_EPOCHS` & `LR`** | `NUM_EPOCHS = 5`, `LEARNING_RATE = 2e-5` | Điểm hội tụ tối ưu cho transfer learning pretrained LayoutLMv3, tránh overfit và giảm ~3 lần thời gian so với 15 epochs. |
| **Warmup & Precision** | `warmup_steps = int(0.1 * total_train_steps)`, **`fp16 = True`** | `fp16` bắt buộc trên T4 16GB để tránh tràn VRAM; dùng `warmup_steps` tường minh (10% tổng bước) tương thích với `transformers 4.41+`. |
| **Độ đo & Chọn Checkpoint** | `compute_metrics_fn`: `accuracy`, macro `precision`, `recall`, `f1` (bỏ `-100`); `metric_for_best_model = "f1"`, `save_total_limit = 1` | Chọn checkpoint có **Macro F1** cao nhất trên `validation`, tiết kiệm ổ đĩa Kaggle và đánh giá lại trên `test`. |
| **Đóng gói di động** | Lưu `model`, `processor` và `label_map.json` vào cùng thư mục `layoutlmv3_doclaynet_model` | Giúp `tool_layoutlmv3.py` suy luận độc lập qua `utils_zip_and_download.py`, không phụ thuộc thư mục dữ liệu train. |

---

⬅️ [Chương 2: Thuật toán Trích xuất & Guardrails](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | ➡️ [Chương 4: Điều phối Chính sách Gemini API & Cơ chế Dự phòng](./04_dieu_phoi_chinh_sach_va_du_phong.md)
