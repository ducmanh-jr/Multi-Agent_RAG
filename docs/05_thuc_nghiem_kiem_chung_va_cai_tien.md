# Chương 5: Thực nghiệm, Kiểm chứng, Chẩn đoán & Hướng Phát triển

---

## 5.1. Đánh giá Kết quả Huấn luyện Vòng đầu của `02_agent2_reader`

Trên tập dữ liệu thực nghiệm `layout_doclaynet_144.jsonl` (`130` trang train / `14` trang validation), nhật ký huấn luyện của mô hình `microsoft/layoutlmv3-base` ghi nhận:

| Chỉ số đo | Giá trị thực tế | Ý nghĩa phân tích |
| :--- | :--- | :--- |
| Thời gian & số bước | `179.036s`, `12` steps (`2.67` epochs) | Do `130` mẫu / `effective_batch=32` chỉ tạo ra ~4–5 steps mỗi epoch. |
| `train_loss` / `eval_loss` | `1.2329` / `0.8334 → 0.7143` | Hàm mất mát có giảm nhưng quá trình học bị cắt ngắn sớm. |
| `eval_accuracy` | **`0.5992` (`59.92%`)** | Gần bằng tỷ lệ lớp đa số `Text` (`61.12%` trong dataset). |
| `eval_f1_text` (Epoch 2.0 & 2.67) | `0.7494` | Chỉ lớp `Text` hội tụ được ở các mốc log chi tiết. |
| **Best `eval_macro_f1`** | **`0.0846` (`8.46%`)** | 10 lớp còn lại chưa hội tụ (`F1 ≈ 0` tại mốc Epoch 2.0 & 2.67). |

### Chẩn đoán 3 Nguyên nhân Gốc rễ (Root Cause Analysis)
1. **Lỗi tỷ lệ `warmup_steps` (`10 / 12` steps):** Trong `trainer.py`, tham số `warmup_steps = 10` được truyền cứng (khiến `safe_build_config` bỏ qua `warmup_ratio = 0.06`). Với tổng cộng chỉ `12` bước tối ưu, tới **83.3% thời gian huấn luyện** mô hình vẫn đang ở pha tăng dần Learning Rate và chưa kịp học với Learning Rate đầy đủ.
2. **Quy mô mẫu nhỏ + Mất cân bằng cực đoan:** `Text` chiếm `61.12%` (`32,939` tokens), trong khi `Formula` chỉ có `38` tokens (`0.07%`), `Caption` có `206` tokens (`0.38%`), và **`Picture` có `0` tokens (`0.00%`)** do bộ sinh heuristic chỉ đọc `block_type == 0` (văn bản).
3. **Focal Loss chưa có trọng số lớp ($\alpha_c$):** Ở 12 bước đầu khi xác suất $p_t$ còn nhiễu, Focal Loss thuần $(1 - p_t)^2 \text{CE}$ vẫn bị lấn át bởi số lượng token khổng lồ của lớp `Text`.

---

## 5.2. Kiểm chứng Độc lập Hệ thống (`tests/` — `19/19 PASSED`)

Bộ kiểm thử tự động tại [`tests/`](../tests/) chạy hoàn toàn **ngoại tuyến** (không cần GPU, mạng hay API key) bằng lệnh:

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest tests -v
```

| Module kiểm thử | Số test | Phạm vi xác minh thực tế | Kết quả |
| :--- | :---: | :--- | :---: |
| [`test_gpu_finetune_reader.py`](../tests/test_gpu_finetune_reader.py) | `4` | `build_source_units_from_chunks`, giới hạn `14` chunk trong `GPUFinetuneReaderAgent`, fallback trích bảng cục bộ khi tắt remote, và luồng `POST /api/reader/layout` giả lập trả bảng từ worker | **4/4 PASSED** |
| [`test_pdf_parser_and_columns.py`](../tests/test_pdf_parser_and_columns.py) | `5` | `sort_blocks_column_aware` (2 cột có header/footer & 1 cột), `is_boilerplate`, đọc `.md`/file thiếu, PDF 2 cột tổng hợp, phân biệt trang scan (`scanned_image`) vs trang trống (`simple`) | **5/5 PASSED** |
| [`test_reader_provenance_resilience.py`](../tests/test_reader_provenance_resilience.py) | `4` | Hợp nhất PDF + `retrieved_docs` và khử trùng giữ full `provenance`, `PARTIAL_EXTRACTION_FAILURE`, `EXTRACTION_FAILED`, và `parse_pdf_document` trả `PARSING_FAILED` khi PDF hỏng | **4/4 PASSED** |
| [`test_booktabs_and_tables.py`](../tests/test_booktabs_and_tables.py) | `2` | Trích bảng LaTeX Booktabs không kẻ dọc từ PDF tổng hợp (`extract_booktabs_tables_from_page` + `extract_table_or_equations_tool`), bảng Markdown `.md`, kiểm tra trang ngoài phạm vi | **2/2 PASSED** |
| [`test_doclaynet_schema.py`](../tests/test_doclaynet_schema.py) | `4` | Toàn vẹn `layout_doclaynet_144.jsonl` (144 trang, `53,896` tokens, bbox `[0, 1000]`), phân bố lớp (`Text=32,939`, `Picture=0`), heuristic `classify_block` 10 lớp văn bản, và `compute_layout_metrics` bỏ qua pad `-100` *(dùng shim pure-Python cho `sklearn.metrics` khi môi trường gặp lệch ABI `numpy`/`scipy`)* | **4/4 PASSED** |

---

## 5.3. Bốn Hạn chế Hiện hữu & Lộ trình Cải tiến (P0–P2)

| Ưu tiên | Hạn chế kỹ thuật đã xác định | Giải pháp khắc phục cụ thể | Tiêu chí Nghiệm thu |
| :---: | :--- | :--- | :--- |
| **P0** | Sụp đổ về lớp đa số `Text` (`Macro F1 = 8.46%`) | Thay `warmup_steps=10` bằng `warmup_ratio=0.08`; huấn luyện trên bộ **IBM DocLayNet chuẩn** (2.000–5.000 trang cân bằng cả `Picture`, `Formula`, `Caption`); bổ sung trọng số lớp nghịch đảo $\alpha_c \propto 1/\sqrt{f_c}$ vào Focal Loss. | `eval_macro_f1 >= 0.70`, không có lớp nào `F1 = 0.0`. |
| **P1** | Endpoint `/api/reader/layout` chỉ nhận `basename(pdf_path)` | Cập nhật giao thức gửi trực tiếp ảnh render PNG/base64 của tối đa 3 trang trọng tâm để worker GPU 1 suy luận LayoutLMv3 độc lập với hệ thống tệp cục bộ. | `POST /api/reader/layout` trả danh sách vùng `Table`/`Formula`/`Caption` thật cho PDF mới tải lên. |
| **P1** | Lệch báo lỗi giữa `parse_pdf_document()` và `ReaderAgent.run()` | `parse_pdf_document()` bắt lỗi nội bộ và trả `parse_status="PARSING_FAILED"`, trong khi `ReaderAgent.run()` mới kiểm tra `except Exception`. Cần bổ sung kiểm tra `if schema.get("parse_status") == "PARSING_FAILED"` vào `node.py`. | Truyền tệp PDF hỏng trực tiếp vào `ReaderAgent.run()` trả đúng `EXTRACTION_FAILED` / `PARTIAL_EXTRACTION_FAILURE`. |
| **P2** | Cắt cụt ở `max_seq_length = 512` & trang scan chưa OCR trực tiếp trong `pdf_parser` | Bật cửa sổ trượt (`return_overflowing_tokens=True, stride=128`) trong `data_loader.py` và gắn hook OCR fallback khi `layout_type == "scanned_image"`. | Không mất token cuối cột phải trên trang dày đặc và trang scan trả text đầy đủ. |

---

⬅️ [Chương 4: Triển khai Kaggle Dual T4](./04_trien_khai_kaggle_dual_t4.md) | ➡️ [Chương 6: Sổ tay Vấn đáp & Ánh xạ Báo cáo](./06_so_tay_van_dap_va_anh_xa_bao_cao.md)
