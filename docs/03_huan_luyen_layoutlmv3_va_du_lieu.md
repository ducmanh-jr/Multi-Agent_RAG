# Chương 3: So sánh Sâu Pipeline Huấn luyện `LayoutLMv3`, Dữ liệu & Suy luận Chuỗi Dài

⬅️ [Chương 2: Đọc PDF 2 Cột & Bóc tách Bảng](./02_doc_pdf_2_cot_va_boc_tach_bang.md) | ➡️ [Chương 4: Độ tin cậy, Kiểm thử & Vận hành](./04_do_tin_cay_kiem_thu_va_van_hanh.md)

---

> [!IMPORTANT]
> **Bức tranh cân bằng ở Chương 3:**
> - **Nhánh `ims` thắng về kỹ nghệ phần mềm huấn luyện & thiết kế Loss:** đóng gói thành package Python 6 module, tích hợp **Multi-Class Focal Loss ($\gamma = 2.0$)**, tự vá xung đột hạ tầng Kaggle (`triton.ops`, `bitsandbytes`, `torchvision`), chọn checkpoint theo `Macro F1` và có sẵn manifest trọng số. Tuy nhiên, lượt chạy đầu trên tập nhỏ `144` trang bị nghẽn do `warmup_steps = 10/12` làm `Macro F1` mới đạt **`8.46%`**.
> - **Nhánh `tng` thắng ở 2 kỹ thuật xử lý dữ liệu & suy luận thực chiến:** phát hiện và sửa **bẫy tọa độ `original_width/height` vs `1025×1025`** của `pierreguillou/DocLayNet-base` kèm kẹp kép `[0, 1000]`, đồng thời cài **cửa sổ trượt `512 / 64` + `seen_word_idx`** lúc suy luận. Ngược lại, `tng` mới dừng ở 4 notebook rời và **chưa công bố trọng số hay kết quả đo F1 thực tế**.

---

## 1. Đối chiếu Hai Đường ống Huấn luyện & Suy luận

![So sánh pipeline training LayoutLMv3 giữa ims và tng](./assets/fig03_ult_training_pipeline_diff.png)
*Hình 3.1: Cấu trúc package modular + Focal Loss của `ims` đối chiếu với bộ 4 notebook script + cửa sổ trượt `512/64` của `tng`.*

---

## 2. Bảng So sánh Từng Tham số & Kỹ thuật

| Hạng mục | Nhánh `ims` (`training/layoutlmv3/`) | Nhánh `tng` (`training/notebooks/` + `tool_layoutlmv3.py`) | Đánh giá |
| :--- | :--- | :--- | :--- |
| **Tổ chức mã nguồn** | Package chuẩn 6 module (`config`, `data_loader`, `model_builder`, `trainer`, `evaluator`, `train_agent2_t4x2.py`) | 4 file script rời (`00_inspect`, `01_process`, `01_train`, `utils_zip_and_download.py`) | **`ims` gọn và dễ tái sử dụng hơn hẳn** |
| **Dữ liệu huấn luyện** | `layout_doclaynet_144.jsonl` (`144` trang / `53,896` tokens tự sinh từ PyMuPDF; `Text=61.12%`, `Picture=0%`) | `pierreguillou/DocLayNet-base` (`refs/convert/parquet`) — có đầy đủ cả `11` nhãn người thật gán | **`tng` dùng nguồn dữ liệu chuẩn hơn** |
| **Vá lỗi tọa độ & CUDA OOB** | Chuẩn hóa bbox `[0, 1000]` trên dữ liệu tự sinh | Phát hiện `bboxes_line` chuẩn theo `(original_width, original_height)` thay vì `image.size` (`1025×1025`), cộng kẹp kép `[0, 1000]` ở `build_encode_fn` chống `CUDA device-side assert` | **`tng` xử lý rất tinh tế bẫy DocLayNet** |
| **Hàm mất mát (Loss)** | **Multi-Class Focal Loss ($\gamma = 2.0$)** giảm trọng số lớp dễ `Text` bằng hệ số $(1 - p_t)^2$ | Cross-Entropy mặc định trong HuggingFace `Trainer` (không xử lý lệch lớp ở hàm loss) | **`ims` có công thức loss bài bản hơn** |
| **Siêu tham số & Độ ổn định môi trường** | `epochs=5`, `lr=3e-5`, `batch=16`, `grad_accum=2`, `cosine`, tự động vá `triton.ops` / `bitsandbytes` / `torchvision`, chọn checkpoint theo **`macro_f1`** *(nhưng vướng `warmup_steps=10` cứng trong `trainer.py`)* | `epochs=5`, `lr=2e-5`, `batch=4`, `grad_accum=4`, `fp16`, chọn checkpoint theo **`f1`** *(yêu cầu chỉnh tay `eval_strategy` nếu đổi phiên bản `transformers`)* | **`ims` bền môi trường hơn; `tng` hợp lý về nhịp warmup** |
| **Độ dài chuỗi lúc Suy luận** | Cắt theo ngưỡng `512` token chuẩn | **Cửa sổ trượt `max_length=512`, `stride=64`** + gom dòng `(block_no, line_no)` + `seen_word_idx` | **`tng` giải quyết tốt bài toán mất chữ cuối trang dài** |
| **Kết quả thực nghiệm công bố** | Công bố trung thực log vòng 1: `179s`, `12` steps, `Accuracy=59.92%`, `f1_text=0.7494`, `Macro F1=8.46%` | **Chưa công bố số đo Accuracy / Macro F1 hay file trọng số `.safetensors` trong Git** | **`ims` minh bạch và có artifact phát hành** |

---

## 3. Phân tích Chuyên sâu: Vì sao hai Điểm yếu của Hai Nhánh lại Bù trừ Cho Nhau Hoàn hảo?

### 3.1. Nhìn thẳng vào con số `Macro F1 = 8.46%` của `ims`
Kết quả `Macro F1 = 8.46%` ở lượt chạy đầu tiên của `ims` **không phải lỗi của kiến trúc Focal Loss**, mà đến từ 3 nguyên nhân đo đếm được ngay trong mã nguồn:
1. **Lệch nhịp `warmup_steps = 10`:** Tệp `ims: training/layoutlmv3/src/trainer.py` gán cứng `warmup_steps=10` trong khi tập `130` trang train chỉ tạo ra **`12` bước cập nhật** — đồng nghĩa **83.3% thời gian học** mô hình chỉ chạy bước khởi động với Learning Rate quá nhỏ.
2. **Dữ liệu thiếu mẫu lớp hiếm:** Trong `144` trang tự sinh, `Text` chiếm **`32,939` từ (`61.12%`)**, `Formula` chỉ có `38` từ (`0.07%`), còn **`Picture` hoàn toàn bằng `0`**.
3. **Thiếu hệ số trọng số lớp $\alpha_c$:** Focal Loss đã có $(1 - p_t)^2$, nhưng khi mới học qua `12` bước, gradient của `32,939` từ `Text` vẫn áp đảo toàn bộ 10 lớp thiểu số.

### 3.2. Nhìn thẳng vào khoảng trống của `tng`
Ngược lại, dù `tng` giải quyết rất hay bài toán **dữ liệu đầu vào DocLayNet-base (`bboxes_line` + kẹp `[0, 1000]`)** và **cửa sổ trượt `512/64`**, nhưng:
- Thiếu hẳn lớp chống mất cân bằng trong `Trainer` (Cross-Entropy thuần sẽ dễ bị lớp `Paragraph/Text` lấn át `Formula`/`Footnote` khi train lâu trên DocLayNet).
- Chưa có pipeline đóng gói `safe_build_config` tự thích nghi phiên bản `transformers` hay vá `triton.ops` như `ims`.
- Chưa phát hành artifact `.safetensors` hay nhật ký đánh giá định lượng cuối cùng.

> [!TIP]
> **Gợi ý trả lời hội đồng:** Khi được hỏi *"Vì sao `ims` có `Macro F1 = 8.46%` mà vẫn đánh giá là tốt hơn?"*, bạn có thể trả lời dứt khoát: **`ims` công bố số liệu thật vòng pilot (12 steps), tìm ra đúng nguyên nhân (`warmup_steps=10`, dữ liệu `144` trang thiếu `Picture`), có hệ thống Focal Loss + Dual-T4 serving hoàn chỉnh và dự phòng Booktabs hoạt động thực tế; trong khi nhánh `tng` chưa có trọng số và số liệu benchmark GPU để đối chứng.**
