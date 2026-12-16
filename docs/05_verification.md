# Chương 5: Kiểm thử Độc lập & Xác minh Chức năng Agent 2

Bộ kiểm thử tại [`tests/`](../tests/) cho phép xác minh độc lập toàn bộ thành phần của Agent 2 ở chế độ **ngoại tuyến 100%** (không cần GPU, không cần kết nối mạng, không cần API key).

---

## 5.1. Lệnh Thực thi

Chạy từ thư mục gốc của nhánh với `PYTHONPATH=src`:

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest tests -v
```

---

## 5.2. Ma trận Kiểm thử (5 Modules — 19 Test Cases)

| Tệp kiểm thử | Số test | Nội dung xác minh | Kết quả |
| :--- | :---: | :--- | :---: |
| [`tests/test_pdf_parser_and_columns.py`](../tests/test_pdf_parser_and_columns.py) | `5` | `sort_blocks_column_aware` (2 cột có header/footer & 1 cột), `is_boilerplate`, đọc `.md`/file thiếu, phân tích PDF 2 cột tổng hợp, nhận diện trang scan có ảnh (`scanned_image`) vs trang trống (`simple`) | **5 passed** |
| [`tests/test_reader_provenance_resilience.py`](../tests/test_reader_provenance_resilience.py) | `4` | Hợp nhất PDF + `retrieved_docs` và khử trùng giữ toàn bộ `provenance`, xử lý lỗi cục bộ (`PARTIAL_EXTRACTION_FAILURE`), lỗi toàn bộ (`EXTRACTION_FAILED`), và `parse_pdf_document` trả `PARSING_FAILED` khi gặp PDF hỏng | **4 passed** |
| [`tests/test_modes_and_sanitization.py`](../tests/test_modes_and_sanitization.py) | `4` | `clean_source_text` (tách `ThủĐô`, `trênĐường`, `báoĐiện`, giữ `proxy_pass`, `generateHosts`, `nginx.conf`, URL), `sanitize_unit_text`, `build_source_units_from_chunks`, chạy ngoại tuyến `CPUMin`, `CPUMax`, `Gemini`, `GPUMax` & fallback `GPUFinetuneReaderAgent` | **4 passed** |
| [`tests/test_booktabs_and_tables.py`](../tests/test_booktabs_and_tables.py) | `2` | Trích bảng LaTeX booktabs không kẻ dọc từ PDF tổng hợp (`extract_booktabs_tables_from_page` + `extract_table_or_equations_tool`), bảng Markdown trong `.md` và kiểm tra số trang ngoài phạm vi | **2 passed** |
| [`tests/test_doclaynet_schema.py`](../tests/test_doclaynet_schema.py) | `4` | Toàn vẹn `layout_doclaynet_144.jsonl` (144 trang, khớp độ dài `tokens/bboxes/ner_tags`, bbox trong `[0, 1000]`), phân bố `53,896` tokens (`Text=32,939`, `Picture=0`), heuristic `classify_block` 10 lớp văn bản, và `compute_layout_metrics` bỏ qua pad `-100` *(dùng shim pure-Python cho `sklearn.metrics` khi môi trường gặp lệch ABI `numpy`/`scipy`)* | **4 passed** |

**Tổng hợp kết quả chạy kiểm chứng:** `19 passed` (`0 failed`, `0 errors`, `0 skipped`).

---

⬅️ [Chương 4: Huấn luyện LayoutLMv3 & Triển khai](./04_model_training_and_serving.md) | 📑 [Trang chủ Agent 2](../README.md)
