# Chương 3: Quy trình Huấn luyện `LayoutLMv3-base` trên `DocLayNet-base`

> [!IMPORTANT]
> **3 phát hiện kỹ thuật đắt giá nhất trong quá trình huấn luyện:**
> 1. **Mẹo tải dữ liệu Hugging Face:** Dùng nhánh `refs/convert/parquet` thay cho script cũ bị chặn để nạp sạch bộ `pierreguillou/DocLayNet-base`.
> 2. **Sửa lỗi lệch hệ tọa độ (rất dễ chết nếu không để ý):** Ảnh trong dataset bị nén về `1025 × 1025`, nhưng tọa độ `bboxes_line` lại đo theo **kích thước trang gốc (`original_width`, `original_height`)**!
> 3. **Phòng thủ kép `[0, 1000]`:** Kẹp tọa độ cả **trước** và **sau** tokenizer để triệt tiêu hoàn toàn lỗi văng GPU `CUDA ScatterGatherKernel out of bounds`.

---

## 1. Quy trình Chuẩn bị Dữ liệu 2 Bước (`training/notebooks/`)

### Bước 1 — Soi cấu trúc thật của dữ liệu ([`00_inspect_doclaynet.py`](../training/notebooks/00_inspect_doclaynet.py))
- Nhiều tài liệu mô tả bộ `DocLayNet-base` viết theo bản COCO gốc chứ không khớp với cột thực tế trên Hugging Face, hơn nữa Hugging Face đã chặn loading script `.py` cũ (`DocLayNet-base.py`).
- Script giải quyết bằng cách truy vấn thẳng vào nhánh tự động chuyển đổi **`refs/convert/parquet`** qua `HfApi().list_repo_files(...)` để lấy danh sách file `.parquet` cho 3 tập `train`, `validation`, `test` và in ra tên cột thực tế trước khi xử lý.

### Bước 2 — Chuyển đổi Tọa độ Chuẩn Xác ([`01_process_doclaynet.py`](../training/notebooks/01_process_doclaynet.py))

```text
[Sai lầm thường gặp]  bbox theo (original_width=612, original_height=793)  chia cho  image.size (1025x1025)
                       --> Tọa độ bị bóp méo, lệch hẳn khỏi vị trí chữ trên ảnh!

[Cách làm chuẩn]     (x, y, w, h) -> (x0, y0, x1, y1)  chia cho  (original_width, original_height) * 1000
                       --> Dòng tiêu đề ở y=30/793 (~4% từ trên xuống) khớp khít nhãn Page-header!
```

- Script chọn cột **`bboxes_line`** (từng dòng chữ riêng biệt) thay cho `bboxes_block` (cả đoạn to) để khớp đúng với lúc chạy thực tế ở `tool_layoutlmv3.py`, đồng thời lưu file `label_map.json` gồm 11 nhãn DocLayNet (`Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Text`, `Title`).

---

## 2. "Phòng thủ Kép" Chống Lỗi Tràn Bảng Tọa độ GPU

> [!WARNING]
> **Vì sao GPU hay bị văng lỗi giữa chừng khi train LayoutLMv3?**
> Bảng tra cứu tọa độ 2D bên trong `LayoutLMv3` chỉ có kích thước cố định **`1024`** (chỉ số hợp lệ `0..1023`). Chỉ cần **1 tọa độ** bị âm hoặc lớn hơn `1023` (do lỗi làm tròn hay dữ liệu bẩn) rơi vào GPU, PyTorch sẽ sập ngay lập tức với lỗi `CUDA device-side assert (ScatterGatherKernel out of bounds)`.

Trong [`01_train_layoutlmv3.py`](../training/notebooks/01_train_layoutlmv3.py), hàm `build_encode_fn` kẹp tọa độ bằng `clamp_bbox` (`0 ≤ x0 ≤ x1 ≤ 1000`, `0 ≤ y0 ≤ y1 ≤ 1000`) **hai lần liên tiếp**:
1. Kẹp **trước** khi đưa vào `LayoutLMv3Processor`.
2. Kẹp **lại một lần nữa** trên `encoding["bbox"]` sau khi `LayoutLMv3Processor` chạy xong.

---

## 3. Cấu hình Huấn luyện Tối ưu Cho Kaggle Tesla T4 (16 GB VRAM)

| Tham số | Giá trị cài đặt | Lý do chọn thông số này |
| :--- | :--- | :--- |
| **Mô hình nền** | `microsoft/layoutlmv3-base` | Cân bằng tốt giữa tốc độ, VRAM (vừa T4 16GB) và khả năng đọc ảnh + chữ + tọa độ. |
| **`apply_ocr = False`** | Tắt OCR nội bộ của processor | Vì dữ liệu đã tách sẵn từng dòng chữ và tọa độ chuẩn, tắt đi giúp encode nhanh hơn nhiều lần. |
| **Batch & Tích lũy** | `batch = 4`, `grad_accum = 4` | Batch hiệu dụng = **`16`** (1 GPU) hoặc **`32`** (2 GPU); dùng batch 4 thay cho 2 để tận dụng Tensor Cores trên T4 mà không tràn VRAM. |
| **Số vòng & Tốc độ học** | `epochs = 5`, `lr = 2e-5`, `warmup = 10%` tổng bước | `5 epochs` là điểm hội tụ đẹp cho transfer learning mà không bị học vẹt (overfit) và nhanh gấp 3 lần so với `15 epochs`. |
| **Độ chính xác `fp16 = True`** | Bật tính toán nửa chính xác | Bắt buộc trên T4 16GB để tránh hết bộ nhớ khi nạp ảnh + văn bản 512 token. |
| **Tiêu chí chọn model** | `metric_for_best_model = "f1"` (`Macro F1`), `save_total_limit = 1` | Dùng **Macro F1** (tính đều cho cả 11 lớp, bỏ qua padding `-100`) và chỉ giữ 1 checkpoint tốt nhất để tiết kiệm ổ đĩa Kaggle. |
| **Đóng gói di động** | Lưu chung `model`, `processor` và `label_map.json` | Giúp [`tool_layoutlmv3.py`](../src/train_agent2_reader/tools/tool_layoutlmv3.py) chạy suy luận độc lập qua `utils_zip_and_download.py`. |

---

⬅️ [Chương 2: Thuật toán Trích xuất & Guardrails](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | ➡️ [Chương 4: Chính sách API & Cơ chế Dự phòng](./04_dieu_phoi_chinh_sach_va_du_phong.md)
