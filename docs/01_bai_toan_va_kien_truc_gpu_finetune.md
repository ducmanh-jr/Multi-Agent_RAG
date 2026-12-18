# Chương 1: Bài toán Nghiên cứu, Vai trò & Kiến trúc `GPUFinetuneReaderAgent`

---

## 1.1. Bối cảnh & Bài toán Cốt lõi Agent 2 Phải Giải quyết

Trong một hệ thống RAG học thuật, bộ truy xuất (`Agent 1 — Retrieval`) chỉ trả về các đoạn văn bản thô (*chunks*) rời rạc theo điểm tương đồng ngữ nghĩa/từ khóa. Nếu đưa thẳng các chunk này vào mô hình ngôn ngữ tổng hợp (`Agent 3 — Summarizer`), hệ thống đối mặt với **5 vấn đề nghiêm trọng**:

1. **Vỡ thứ tự đọc trên bài báo 2 cột:** Trích xuất PDF thô thường đọc cắt ngang từ cột trái sang cột phải theo từng dòng, làm ghép lẫn hai câu thuộc hai mục khác nhau.
2. **Hỏng bảng biểu LaTeX (Booktabs):** Các bài báo khoa học chuẩn NeurIPS/ICML/arXiv dùng gói `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) chỉ có đường kẻ ngang, **không có đường kẻ dọc**. Các bộ tách bảng dựa trên lưới truyền thống thường bỏ sót hoàn toàn hoặc làm vỡ cột (`<br>`, `|Col1|`).
3. **Trùng lặp nội dung đa nguồn làm mất xuất xứ:** Cùng một đoạn văn bản có thể xuất hiện cả trong kết quả truy xuất (`retrieved_docs`) lẫn trong một hoặc nhiều tệp PDF đầu vào. Nếu xóa trùng ngây thơ mà không gộp dấu vết nguồn, hệ thống sẽ mất khả năng trích dẫn chính xác về một trong các tài liệu gốc.
4. **Rác định dạng (Boilerplate) & Lỗi hỏng tệp cục bộ:** Chân trang, đường dẫn URL, thông báo cookie hoặc một tệp PDF bị lỗi cấu trúc có thể làm sập cả luồng đọc nếu không được cô lập.
5. **Thiếu cấu trúc ngữ nghĩa 2D:** Văn bản thuần không phân biệt được đâu là `Title`, `Section-header`, `Caption`, `Table`, `Formula` hay `Footnote`.

**Agent 2 (`GPUFinetuneReaderAgent`)** ra đời để giải quyết đồng bộ cả 5 bài toán trên, biến đầu vào thô thành tập **`SourceUnit`** chuẩn hóa có cấu trúc, tọa độ không gian và chứng thực xuất xứ SHA-256.

---

## 1.2. Vị trí trong Kiến trúc Multi-Agent RAG (`gpu_finetune`)

```mermaid
flowchart LR
    A1["Agent 1: Retrieval (BGE-M3 + Reranker)"] -->|"retrieved_docs (top chunks)"| A2
    PDF["Tài liệu đầu vào (pdf_path / pdf_paths)"] --> A2["Agent 2: GPUFinetuneReaderAgent"]
    A2 -->|"source_units + document_schema + extracted_tables"| A3["Agent 3: Summarizer (Generator + Critic)"]
    A3 --> A4["Agent 4: Fact-Checker (NLI)"]
    A4 --> A5["Agent 5: Writer"]
```

- **Tại sao tách thành một Agent độc lập?** Để tuân thủ nguyên tắc *Single Responsibility* và *Evidence Grounding*: Agent 2 **không tự suy diễn hay viết lại nội dung**, chỉ trích xuất, làm sạch cấu trúc và gắn nhãn xuất xứ nguyên bản nhằm phục vụ kiểm chứng nguyên văn ở Agent 3 và Agent 4.

---

## 1.3. Luồng Xử lý 4 Bước bên trong `GPUFinetuneReaderAgent`

Cài đặt tại [`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py):

```mermaid
flowchart TD
    S1["Bước 1: build_source_units_from_chunks(retrieved_docs, limit=14)"] --> S2{"Bước 2: Có pdf_path & REMOTE_INFERENCE_URL?"}
    S2 -->|"Có"| REM["POST /api/reader/layout (top 3 pages, timeout = 2x REMOTE_TIMEOUT_SECONDS)"]
    S2 -->|"Không"| CHK{"extracted_tables rỗng?"}
    REM -->|"HTTP 200"| CHK
    REM -->|"Lỗi / Timeout"| CHK
    CHK -->|"Có (Fallback)"| FB["Bước 3: Sắp xếp ưu tiên trang chứa 'table'/'bảng'/'bleu' -> extract_table_or_equations_tool (tối đa 6 trang)"]
    CHK -->|"Không"| AUG["Đóng gói tối đa 4 bảng thành SourceUnit (id: table_layoutlmv3_*)"]
    FB --> AUG
    AUG --> S4["Bước 4: deduplicate_and_merge_source_units() -> SourceUnit[]"]
```

### Chi tiết từng bước & Lý do thiết kế các ngưỡng tham số
1. **Bước 1 — `limit = 14` chunks:** Lấy tối đa `14` đoạn văn bản xếp hạng cao nhất từ Agent 1. Ngưỡng `14` cân bằng giữa độ bao phủ ngữ cảnh đa đoạn cho mô hình sinh 7B trên GPU 0 (`Qwen2.5-7B-Instruct`) và giới hạn độ dài prompt. Đồng thời thu thập tập hợp các trang xuất hiện (`pages_covered`).
2. **Bước 2 — `POST /api/reader/layout` (tối đa `3` trang đầu):** Chỉ gửi `list(pages_covered)[:3]` lên worker GPU 1 với timeout `REMOTE_TIMEOUT_SECONDS * 2` để tránh nghẽn mạng làm chậm toàn bộ pipeline suy luận.
3. **Bước 3 — Fallback trích bảng cục bộ (tối đa `6` trang, giữ tối đa `4` bảng):**
   - Nếu worker từ xa chưa nạp mô hình `02_agent2_reader` hoặc trả rỗng, hệ thống tự động tìm các trang có từ khóa gợi ý bảng (`"table"`, `"bảng"`, `"bleu"`), đặt lên trước các trang còn lại trong `pages_covered`, và quét tối đa **`6` trang** bằng [`extract_table_or_equations_tool`](../src/core/tools.py).
   - Mỗi bảng hợp lệ (chứa ký tự phân cột `|`, không bắt đầu bằng `"Không phát hiện"`) được gắn nhãn `[LayoutLMv3 Extracted Table]:\n{tbl_str}` với `id = f"table_layoutlmv3_{t_idx + 1}"`, giới hạn tối đa **`4` bảng** để tránh làm loãng ngữ cảnh.
4. **Bước 4 — Khử trùng & Gộp xuất xứ:** Gọi [`deduplicate_and_merge_source_units`](../src/core/state.py) đảm bảo các đoạn văn bản hoặc bảng giống hệt nhau chỉ xuất hiện 1 lần nhưng giữ đầy đủ mọi bản ghi `provenance`.

---

## 1.4. Hợp đồng Dữ liệu `SourceUnit` & Cô lập Lỗi Đa tệp

### Cấu trúc `SourceUnit` ([`src/core/state.py`](../src/core/state.py))

| Trường | Kiểu | Cơ chế khởi tạo & ý nghĩa bảo vệ bằng chứng |
| :--- | :--- | :--- |
| `id` | `str` | Định danh đơn vị bằng chứng (ví dụ `doc_p3_b12`, `table_layoutlmv3_1`). |
| `text` | `str` | Văn bản nguyên bản hoặc bảng Markdown chuẩn. |
| `doc_id` | `str` | Tên/ID tài liệu nguồn. |
| `page_no` | `int` | Số trang gốc (kiểm tra số nguyên không âm). |
| `bbox` | `Optional[list[float]]` | Tọa độ hộp bao `[x0, y0, x1, y1]` làm tròn 2 chữ số thập phân (khi trích từ PDF). |
| `character_offset` | `int` | Vị trí ký tự tích lũy trong dòng nội dung đọc được. |
| `context_hash` | `str` | **16 ký tự đầu SHA-256** của chuỗi `f"{doc_id}:{page_no}:{text.strip()}"` (`compute_context_hash`). Dùng để nhận diện bất biến một đoạn thuộc đúng tài liệu và đúng trang. |
| `provenance` | `list[dict]` | Danh sách các bản ghi `{"doc_id", "page_no", "unit_id", "character_offset"}` được kiểm tra hợp lệ qua `normalize_provenance_entry`. |

### Khử trùng Bảo toàn Xuất xứ vs `context_hash`
- **Điểm tinh tế cần nắm khi bảo vệ:** Dự án dùng **2 loại mã băm khác nhau**:
  1. `compute_context_hash(text, doc_id, page_no)`: phụ thuộc cả tên tài liệu và số trang — dùng để định danh duy nhất một trích dẫn cụ thể.
  2. `compute_content_hash(text)`: **chỉ băm nội dung `text.strip()`** (độc lập tên tài liệu) — dùng để phát hiện hai tài liệu khác nhau chứa cùng một đoạn trích giống hệt nhau. Khi trùng `content_hash`, hàm `existing.merge_provenance(unit)` gộp thêm bản ghi nguồn của tài liệu mới vào `existing.provenance` mà không tạo bản sao `SourceUnit`.

### Cơ chế Cô lập Lỗi Cục bộ trong `ReaderAgent` ([`src/agents/agent2_reader/node.py`](../src/agents/agent2_reader/node.py))
Khi chạy lõi `ReaderAgent.run(state)` trên nhiều tệp PDF (`pdf_path` + `pdf_paths`) + `retrieved_docs`:
- Mỗi tệp PDF được xử lý trong khối `try ... except` riêng; nếu một tệp hỏng, đường dẫn và lỗi được ghi vào `failed_pdfs` nhưng **các tệp hợp lệ khác và `retrieved_docs` vẫn được giữ nguyên**.
- Quy tắc gán trạng thái:
  - `failed_pdfs` có phần tử **và** `source_units` rỗng → `processing_status = "EXTRACTION_FAILED"`, `error_code = "PDF_EXTRACTION_FAILED"`.
  - `failed_pdfs` có phần tử **nhưng** vẫn có `source_units` → `processing_status = "SUCCESS"`, `error_code = "PARTIAL_EXTRACTION_FAILURE"` (cảnh báo lỗi một phần nhưng không làm sập luồng).
  - Không có lỗi → `processing_status = "SUCCESS"`, `error_code = None`.

---

⬅️ [Trang chủ Dự án](../README.md) | ➡️ [Chương 2: Thuật toán Đọc PDF 2 Cột & Trích Bảng Booktabs](./02_thuat_toan_pdf_va_booktabs.md)
