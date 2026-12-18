# Chương 4: Kiểm thử Độc lập cho Agent 2 (`gpu_finetune`)

Bộ kiểm thử tại [`tests/`](../tests/) xác minh độc lập toàn bộ thành phần của `gpu_finetune` ở chế độ **ngoại tuyến 100%** (không cần GPU, không cần mạng, không cần API key).

---

## 4.1. Lệnh Thực thi

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest tests -v
```

---

## 4.2. Danh mục Kiểm thử (5 Modules)

| Tệp kiểm thử | Nội dung xác minh |
| :--- | :--- |
| [`tests/test_gpu_finetune_reader.py`](../tests/test_gpu_finetune_reader.py) | `build_source_units_from_chunks`, giới hạn `14` chunk trong `GPUFinetuneReaderAgent`, fallback trích bảng cục bộ khi tắt remote, và luồng gọi `POST /api/reader/layout` trả bảng từ worker |
| [`tests/test_pdf_parser_and_columns.py`](../tests/test_pdf_parser_and_columns.py) | `sort_blocks_column_aware` (2 cột có header/footer & 1 cột), `is_boilerplate`, đọc `.md`/file thiếu, PDF 2 cột tổng hợp, phân biệt trang scan (`scanned_image`) vs trang trống (`simple`) |
| [`tests/test_reader_provenance_resilience.py`](../tests/test_reader_provenance_resilience.py) | Hợp nhất PDF + `retrieved_docs` và khử trùng giữ full `provenance`, `PARTIAL_EXTRACTION_FAILURE`, `EXTRACTION_FAILED`, và `parse_pdf_document` trả `PARSING_FAILED` khi PDF hỏng |
| [`tests/test_booktabs_and_tables.py`](../tests/test_booktabs_and_tables.py) | Trích bảng LaTeX booktabs không kẻ dọc từ PDF tổng hợp (`extract_booktabs_tables_from_page` + `extract_table_or_equations_tool`), bảng Markdown trong `.md`, kiểm tra số trang ngoài phạm vi |
| [`tests/test_doclaynet_schema.py`](../tests/test_doclaynet_schema.py) | Toàn vẹn `layout_doclaynet_144.jsonl` (144 trang, `53,896` tokens, bbox `[0, 1000]`), phân bố lớp (`Text=32,939`, `Picture=0`), heuristic `classify_block` 10 lớp văn bản, và `compute_layout_metrics` bỏ qua pad `-100` *(dùng shim pure-Python cho `sklearn.metrics` khi môi trường gặp lệch ABI `numpy`/`scipy`)* |

---

⬅️ [Chương 3: Huấn luyện LayoutLMv3 & Triển khai](./03_layoutlmv3_training_and_serving.md) | 📑 [Trang chủ Agent 2](../README.md)
