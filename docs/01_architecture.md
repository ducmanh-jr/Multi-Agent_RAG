# Chương 1: Kiến trúc `GPUFinetuneReaderAgent` & Hợp đồng Dữ liệu

---

## 1.1. Vai trò trong Chế độ `gpu_finetune`

Trong hệ thống Multi-Agent RAG 7 mô hình chuyên biệt trên hạ tầng **Kaggle Dual Tesla T4**, **`GPUFinetuneReaderAgent`** ([`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py)) đóng vai trò chuẩn hóa tri thức tài liệu ở bước trung gian giữa `Agent 1 (Retrieval)` và `Agent 3 (Summarizer)`.

Thay vì truyền các đoạn văn bản rời rạc dễ mất cấu trúc bảng biểu và sai vị trí trang, Agent 2 kết hợp suy luận bố cục 2D từ mô hình **`02_agent2_reader` (`microsoft/layoutlmv3-base`)** trên **GPU 1** với bộ trích bảng LaTeX Booktabs cục bộ, tạo ra danh sách **`SourceUnit`** có tọa độ không gian, offset ký tự, mã băm SHA-256 (`context_hash`) và dấu vết xuất xứ đa nguồn (`provenance`).

---

## 1.2. Quy trình Xử lý 4 Bước của `GPUFinetuneReaderAgent`

```mermaid
flowchart TD
    S1["1. build_source_units_from_chunks(retrieved_docs, limit=14)"] --> S2{"2. Có pdf_path & REMOTE_INFERENCE_URL?"}
    S2 -->|"Có"| REM["POST /api/reader/layout (top 3 pages) -> lấy extracted_tables & document_schema"]
    S2 -->|"Không"| CHK{"extracted_tables rỗng?"}
    REM --> CHK
    CHK -->|"Có"| FB["3. Fallback cục bộ: ưu tiên trang có 'table'/'bảng'/'bleu' -> extract_table_or_equations_tool (tối đa 6 trang)"]
    CHK -->|"Không"| AUG["Gắn tối đa 4 bảng thành SourceUnit (id: table_layoutlmv3_*)"]
    FB --> AUG
    AUG --> S4["4. deduplicate_and_merge_source_units() -> SourceUnit[]"]
```

1. **Xây dựng `SourceUnit` từ chunk truy xuất:** Gọi `build_source_units_from_chunks(retrieved_docs, limit=14)` để chuẩn hóa tối đa `14` đoạn văn bản xếp hạng cao nhất, thu thập tập `pages_covered` và tính `character_offset` tích lũy.
2. **Truy vấn worker `LayoutLMv3` từ xa:** Khi `REMOTE_INFERENCE_URL` được cấu hình và `pdf_path` tồn tại, gửi `POST /api/reader/layout` với `{"pdf_path": basename(pdf_path), "pages": list(pages_covered)[:3]}` (timeout `REMOTE_TIMEOUT_SECONDS * 2`) để nhận `extracted_tables` và `document_schema`.
3. **Fallback trích bảng cục bộ (*Graceful Fallback*):** Nếu worker chưa nạp `02_agent2_reader`, gặp lỗi kết nối, hoặc trả về `extracted_tables` rỗng, agent tự động sắp xếp ưu tiên các trang có chứa từ khóa `table`, `bảng`, `bleu` lên đầu rồi quét tối đa `6` trang qua `extract_table_or_equations_tool(pdf_path, p)`. Các bảng hợp lệ (tối đa `4` bảng) được đóng gói thành `SourceUnit` có tiền tố `[LayoutLMv3 Extracted Table]:`.
4. **Khử trùng bảo toàn xuất xứ:** Áp dụng `deduplicate_and_merge_source_units` (dựa trên `compute_content_hash`) để loại bỏ đoạn trùng lặp nội dung nhưng vẫn giữ toàn bộ bản ghi `provenance`.

---

## 1.3. Hợp đồng Dữ liệu `SourceUnit` & Cô lập Lỗi (`ReaderAgent`)

Định nghĩa tại [`src/core/state.py`](../src/core/state.py) và [`src/agents/agent2_reader/node.py`](../src/agents/agent2_reader/node.py):

| Trường của `SourceUnit` | Kiểu dữ liệu | Ý nghĩa kỹ thuật |
| :--- | :--- | :--- |
| `id` | `str` | Mã định danh duy nhất của đơn vị bằng chứng (`doc_p3_b12`, `table_layoutlmv3_1`...). |
| `text` | `str` | Nội dung văn bản hoặc bảng Markdown đã trích xuất. |
| `doc_id` | `str` | Định danh tài liệu nguồn. |
| `page_no` | `int` | Số trang gốc (số nguyên không âm). |
| `bbox` | `Optional[list[float]]` | Tọa độ hộp bao `[x0, y0, x1, y1]` làm tròn 2 chữ số thập phân (khi trích từ PDF). |
| `character_offset` | `int` | Vị trí ký tự tích lũy trong dòng nội dung đọc được. |
| `context_hash` | `str` | 16 ký tự đầu SHA-256 của `f"{doc_id}:{page_no}:{text.strip()}"` (`compute_context_hash`). |
| `provenance` | `list[dict[str, Any]]` | Danh sách xuất xứ `{"doc_id", "page_no", "unit_id", "character_offset"}` chuẩn hóa qua `normalize_provenance_entry`. |

### Hợp nhất Đa nguồn & Cô lập Lỗi trong `ReaderAgent`
- Khi đọc trực tiếp nhiều tệp PDF (`pdf_path` + `pdf_paths`) cùng `retrieved_docs`, `ReaderAgent._merge_or_append_unit` dùng `compute_content_hash(unit.text)` để gộp bản sao trùng nội dung mà vẫn lưu đủ `provenance` từ tất cả tài liệu (`existing.merge_provenance(unit)`).
- Mỗi tệp PDF chạy trong khối `try/except` độc lập: nếu 1 tệp lỗi nhưng vẫn còn dữ liệu từ các nguồn hợp lệ khác, hệ thống giữ `processing_status = "SUCCESS"` và gắn cờ `error_code = "PARTIAL_EXTRACTION_FAILURE"`; chỉ khi không còn `SourceUnit` nào mới trả `processing_status = "EXTRACTION_FAILED"` (`error_code = "PDF_EXTRACTION_FAILED"`).

---

⬅️ [Trang chủ Agent 2](../README.md) | ➡️ [Chương 2: Đọc PDF 2 Cột & Trích Bảng Booktabs](./02_pdf_and_table_parsing.md)
