# Chương 1: Kiến trúc Tổng quan & Hợp đồng Dữ liệu của Agent 2

---

## 1.1. Vai trò trong Hệ thống Multi-Agent RAG

Trong pipeline xử lý truy vấn của hệ thống (`Scout → Retrieval → Reader → Summarizer → Fact-Checker → Writer`), **Agent 2 (Reader Agent)** đứng ngay sau bước truy xuất (`Agent 1`) và ngay trước bước tổng hợp câu trả lời (`Agent 3`).

Vai trò của Agent 2 là chuyển hóa các mảnh dữ liệu thô không đồng nhất (tệp PDF nhiều cột, tệp Markdown/TXT, danh sách đoạn trích `retrieved_docs`, bảng biểu LaTeX, hình vẽ và công thức toán) thành một tập **`SourceUnit` chuẩn hóa**, kèm tọa độ bounding box, chỉ số trang, offset ký tự và danh sách **`provenance` bất biến** để tầng tổng hợp và tầng kiểm chứng trích dẫn chính xác về tận trang gốc.

---

## 1.2. Hợp đồng Dữ liệu `SourceUnit` & `AgentState`

Định nghĩa tại [`src/core/state.py`](./../src/core/state.py):

### Cấu trúc `SourceUnit`

| Trường | Kiểu dữ liệu | Ý nghĩa |
| :--- | :--- | :--- |
| `id` | `str` | Mã định danh duy nhất của đơn vị bằng chứng (ví dụ `doc_p3_b12` hoặc `table_layoutlmv3_1`). |
| `text` | `str` | Nội dung văn bản hoặc bảng Markdown đã trích xuất. |
| `doc_id` | `str` | Tên/định danh tài liệu nguồn (mặc định là tên file bỏ phần mở rộng). |
| `page_no` | `int` | Số trang chứa nội dung (mặc định `1`, kiểm tra số nguyên không âm). |
| `bbox` | `Optional[list[float]]` | Tọa độ hộp bao `[x0, y0, x1, y1]` làm tròn 2 chữ số thập phân (khi trích từ PDF). |
| `character_offset` | `int` | Vị trí ký tự tích lũy trong dòng nội dung đọc được. |
| `context_hash` | `str` | 16 ký tự đầu SHA-256 của `f"{doc_id}:{page_no}:{text.strip()}"` (`compute_context_hash`). |
| `provenance` | `list[dict[str, Any]]` | Danh sách đầy đủ các bản ghi xuất xứ `{"doc_id", "page_no", "unit_id", "character_offset"}` chuẩn hóa qua `normalize_provenance_entry`. |

### Đầu vào & Đầu ra trên `AgentState`

- **Đầu vào chính:** `pdf_path`, `pdf_paths` (hỗ trợ nhiều tài liệu đồng thời), `retrieved_docs` (các đoạn đã truy xuất/xếp hạng từ Agent 1).
- **Đầu ra chính:**
  - `source_units`: danh sách `SourceUnit` đã khử trùng nội dung nhưng giữ nguyên toàn bộ xuất xứ.
  - `document_schema`: siêu dữ liệu cấu trúc tài liệu (`pages`, `sections`, `parse_status`, `total_units`).
  - `extracted_tables`: danh sách bảng bổ sung (trong chế độ `gpu_finetune`).
  - `processing_status`: `"SUCCESS"` hoặc `"EXTRACTION_FAILED"`.
  - `error_stage`, `error_code`, `error_message`: cờ lỗi chi tiết (`"PARTIAL_EXTRACTION_FAILURE"` hoặc `"PDF_EXTRACTION_FAILED"`).
  - `reasoning_trace`: nhật ký thực thi của Agent 2.

---

## 1.3. Hợp nhất Đa nguồn, Khử trùng Giữ Xuất xứ & Cô lập Lỗi

Lớp lõi [`ReaderAgent`](../src/agents/agent2_reader/node.py) triển khai 3 cơ chế bảo vệ dữ liệu:

```mermaid
flowchart TD
    IN1["pdf_path + pdf_paths"] --> PARSE["parse_pdf_document(p) trong try/except độc lập"]
    IN2["retrieved_docs"] --> CONV["Chuyển thành SourceUnit theo trang & offset"]
    PARSE -->|"Thành công"| DEDUP["_merge_or_append_unit(compute_content_hash)"]
    PARSE -->|"Exception"| ERR["Ghi vào failed_pdfs (không làm sập file khác)"]
    CONV --> DEDUP
    DEDUP --> CHK{"Kiểm tra failed_pdfs & source_units"}
    ERR --> CHK
    CHK -->|"failed_pdfs & rỗng"| FAIL["EXTRACTION_FAILED / PDF_EXTRACTION_FAILED"]
    CHK -->|"failed_pdfs & còn unit"| PART["SUCCESS / PARTIAL_EXTRACTION_FAILURE"]
    CHK -->|"Không lỗi"| OK["SUCCESS / error_code=None"]
```

1. **Hợp nhất đa nguồn:** Luôn đọc hết danh sách `pdf_path`/`pdf_paths` hợp lệ và tiếp tục hợp nhất cùng `retrieved_docs` (không bỏ qua `retrieved_docs` ngay cả khi đã có PDF).
2. **Khử trùng thông minh (`_merge_or_append_unit` & `deduplicate_and_merge_source_units`):** Tính `compute_content_hash(text)` (16 ký tự đầu SHA-256 của nội dung). Khi nhiều tài liệu chứa đoạn trích trùng khớp, chỉ giữ **1 `SourceUnit`** để tiết kiệm cửa sổ ngữ cảnh nhưng gọi `existing.merge_provenance(unit)` để lưu **tất cả bản ghi xuất xứ** từ mọi tài liệu.
3. **Cô lập lỗi cục bộ:** Một tệp PDF hỏng không làm mất kết quả của các tệp hợp lệ khác; nếu còn ít nhất một nguồn hợp lệ, trạng thái vẫn là `"SUCCESS"` kèm cờ cảnh báo `"PARTIAL_EXTRACTION_FAILURE"`. Chỉ khi không còn bất kỳ `SourceUnit` nào mới trả `"EXTRACTION_FAILED"`.

### Helper Dùng chung (`src/agents/agent2_reader/node.py`)
- `build_source_units_from_chunks(retrieved_docs, limit=..., text_cleaner=..., preserve_offset=...)`: chuẩn hóa danh sách chunk thành `SourceUnit`, thu thập tập `pages_covered` và cập nhật `curr_offset`.
- `extract_local_tables_for_pages(pdf_paths, pages_covered, max_pages=3, start_offset=0)`: quét tối đa `max_pages` trang liên quan qua `extract_table_or_equations_tool` và đóng gói bảng Markdown thành `SourceUnit`.

---

⬅️ [Trang chủ Agent 2](../README.md) | ➡️ [Chương 2: Phân tích PDF 2 Cột & Đa phương thức](./02_pdf_and_multimodal_parsing.md)
