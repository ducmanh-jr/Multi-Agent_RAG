# Chương 5: Kết quả Thực nghiệm, Kiểm chứng & Hướng Nâng cấp

> [!IMPORTANT]
> **Tóm tắt trung thực trong 30 giây:**
> - **Kết quả huấn luyện LayoutLMv3 vòng đầu:** Đạt `Accuracy = 59.92%` nhưng **`Macro F1 = 8.46%`** do mô hình chỉ đoán mỗi lớp đa số `Text`.
> - **Vì sao vẫn chạy ổn định ở thực tế?** Vì hệ thống đặt `is_mandatory = false` và dùng **LaTeX Booktabs + PyMuPDF** làm đường chạy bảo chứng chất lượng bảng biểu.
> - **Kết quả kiểm thử phần mềm:** **`19/19` bài test tự động đạt PASSED** ở chế độ ngoại tuyến.

---

## 1. Phân tích Kết quả Huấn luyện Vòng đầu & 3 Nguyên nhân Gốc

Trên tập thử nghiệm `144` trang (`130` trang học / `14` trang kiểm tra), nhật ký chạy thực tế ghi nhận:

| Chỉ số đo được | Giá trị thực tế | Ý nghĩa |
| :--- | :---: | :--- |
| Thời gian & số bước cập nhật | `179s`, **`12` steps** (`2.67` epochs) | Tổng số bước quá ít để một mạng Transformer hội tụ đủ 11 lớp. |
| `eval_accuracy` | `59.92%` | Gần bằng đúng tỷ lệ của riêng lớp `Text` (`61.12%`). |
| `eval_f1_text` | `0.7494` | Chỉ lớp `Text` có F1 cao tại các mốc log chi tiết. |
| **Best `eval_macro_f1`** | **`0.0846` (`8.46%`)** | 10 lớp còn lại chưa học được (`F1 ≈ 0` tại mốc Epoch 2.0 và 2.67). |

### Chẩn đoán thẳng thắn 3 nguyên nhân gốc
1. **Lỗi cấu hình `warmup_steps = 10` trên tổng `12` steps:** Trong `trainer.py`, tham số `warmup_steps = 10` được gán cứng. Điều này khiến **83.3% toàn bộ quá trình học** chỉ dùng để khởi động tăng dần Learning Rate — chưa kịp học ở tốc độ tối đa thì đã kết thúc.
2. **Dữ liệu quá ít và lệch lớp nặng:** Chỉ có `130` trang train, trong đó `Text` chiếm `61.12%`, `Formula` chỉ có `38` từ (`0.07%`), còn **`Picture` hoàn toàn bằng `0%`**.
3. **Focal Loss thiếu trọng số lớp ($\alpha_c$):** Trong 12 bước đầu khi xác suất dự đoán còn nhiễu, tổng gradient từ `32,939` token `Text` vẫn áp đảo 10 lớp thiểu số.

---

## 2. Kết quả Kiểm thử Tự động (`19/19 PASSED`)

Chạy độc lập hoàn toàn ngoại tuyến bằng lệnh:

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest tests -v
```

| Nhóm kiểm thử | Số bài test | Điều gì đã được chứng minh? | Kết quả |
| :--- | :---: | :--- | :---: |
| [`test_gpu_finetune_reader.py`](../tests/test_gpu_finetune_reader.py) | `4` | Cắt đúng ngưỡng `14` chunks, tự động fallback bóc bảng cục bộ khi mất server, và nhận bảng từ API `/api/reader/layout` khi server hoạt động | **4/4 PASSED** |
| [`test_pdf_parser_and_columns.py`](../tests/test_pdf_parser_and_columns.py) | `5` | Đọc đúng thứ tự bài báo 2 cột (không trộn dòng), lọc sạch cookie/URL, phân biệt trang scan có ảnh với trang trắng | **5/5 PASSED** |
| [`test_reader_provenance_resilience.py`](../tests/test_reader_provenance_resilience.py) | `4` | Khử trùng đoạn trích nhưng giữ đủ tên tất cả file gốc, cô lập file hỏng (`PARTIAL_EXTRACTION_FAILURE` vs `EXTRACTION_FAILED`), báo `PARSING_FAILED` khi PDF lỗi | **4/4 PASSED** |
| [`test_booktabs_and_tables.py`](../tests/test_booktabs_and_tables.py) | `2` | Bóc chính xác bảng Booktabs chỉ có đường kẻ ngang (không cần đường kẻ dọc) và bảng Markdown | **2/2 PASSED** |
| [`test_doclaynet_schema.py`](../tests/test_doclaynet_schema.py) | `4` | Tập `144` trang có đủ `53,896` tokens, bbox nằm trong `[0, 1000]`, kiểm tra 10 luật gán nhãn và hàm tính `Macro F1` *(dùng shim pure-Python cho `sklearn.metrics` khi môi trường lệch ABI `numpy`/`scipy`)* | **4/4 PASSED** |

---

## 3. Bốn Hạn chế Còn Tồn tại & Kế hoạch Khắc phục (P0–P2)

| Mức độ | Hạn chế hiện tại | Cách sửa dứt điểm |
| :---: | :--- | :--- |
| **P0** | Mô hình LayoutLMv3 bị sụp đổ về lớp `Text` (`Macro F1 = 8.46%`) | Bỏ `warmup_steps = 10` cố định, dùng `warmup_ratio = 0.08`; train trên bộ **IBM DocLayNet chuẩn** (2.000–5.000 trang cân bằng đủ `Picture` và `Formula`); bổ sung trọng số lớp nghịch đảo $\alpha_c$ vào Focal Loss. |
| **P1** | API `/api/reader/layout` mới gửi tên file (`basename`) | Đổi sang gửi trực tiếp ảnh PNG/base64 của tối đa 3 trang trọng tâm để GPU 1 đọc được cả các file PDF người dùng mới tải lên ở máy local. |
| **P1** | Lệch kiểu báo lỗi giữa `pdf_parser.py` và `node.py` | `parse_pdf_document()` bắt lỗi nội bộ và trả `parse_status = "PARSING_FAILED"`, trong khi `ReaderAgent.run()` chỉ bắt `Exception`. Cần kiểm tra thêm `schema.get("parse_status") == "PARSING_FAILED"` trong `node.py`. |
| **P2** | Giới hạn `512` token & trang scan chưa OCR trực tiếp trong `pdf_parser` | Bật cửa sổ trượt (`stride = 128`) khi tokenize các trang dài và gắn OCR fallback trực tiếp cho trang `scanned_image`. |

---

⬅️ [Chương 4: Triển khai Kaggle Dual T4](./04_trien_khai_kaggle_dual_t4.md) | ➡️ [Chương 6: Sổ tay Vấn đáp & Ánh xạ Báo cáo](./06_so_tay_van_dap_va_anh_xa_bao_cao.md)
