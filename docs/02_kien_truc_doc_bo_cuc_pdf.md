# Chương 2: Kiến trúc Đọc Bố cục PDF, Khử trùng & Xử lý Lỗi Cục bộ

Hai tệp trụ cột của lõi Agent 2 là [`src/agents/agent2_reader/tools/pdf_parser.py`](../src/agents/agent2_reader/tools/pdf_parser.py) và [`src/agents/agent2_reader/node.py`](../src/agents/agent2_reader/node.py).

---

## 2.1. Thuật toán Sắp xếp Theo Cột (`sort_blocks_column_aware`)

Trong các bài báo khoa học định dạng 2 cột (arXiv, NeurIPS, ICML, ACL), lệnh trích xuất thô `page.get_text("blocks")` của PyMuPDF đôi khi trả về các block xen kẽ ngang giữa cột trái và cột phải nếu thứ tự stream PDF không chuẩn. Hàm [`sort_blocks_column_aware`](../src/agents/agent2_reader/tools/pdf_parser.py#L34-L86) giải quyết triệt để bằng phân vùng hình học:

```mermaid
flowchart TD
    B["Raw PyMuPDF Blocks: (x0, y0, x1, y1, text)"] --> W{"width > 0.75 * page_width?"}
    W -->|"Có"| FS["full_span_blocks (Tiêu đề / Abstract / Footer rộng)"]
    W -->|"Không"| L{"x1 <= x_mid + 25?"}
    L -->|"Có"| LB["left_blocks (Cột trái)"]
    L -->|"Không"| R{"x0 >= x_mid - 25?"}
    R -->|"Có"| RB["right_blocks (Cột phải)"]
    R -->|"Vượt tâm nhẹ"| C{"x0 < x_mid?"}
    C -->|"Có"| LB
    C -->|"Không"| RB

    FS & LB & RB --> TWO{"Có cả left_blocks VÀ right_blocks?"}
    TWO -->|"Có (2 cột)"| SPLIT["Tính min_col_y = min(left[0].y0, right[0].y0) -> headers + left + right + footers"]
    TWO -->|"Không (1 cột)"| SINGLE["Sắp xếp thuần theo y0 tăng dần"]
```

- **Điểm giữa trang:** `x_mid = page_width / 2.0`, với dung sai biên cột `25 pt` (`x_mid ± 25`).
- **Xử lý header/footer toàn chiều ngang:** Khi tồn tại cả hai cột, các block toàn chiều ngang (`width > 0.75 * page_width`) nằm phía trên `min_col_y` được xếp làm `headers` (đọc trước cả hai cột), các block nằm từ `min_col_y` trở xuống được xếp làm `footers` (đọc sau cùng).

---

## 2.2. Lọc Rác Ngữ cảnh & Phân loại Trạng thái Trang (`parse_pdf_document`)

### Bộ lọc Boilerplate (`is_boilerplate`)
Trước khi tạo `SourceUnit`, mỗi block văn bản đi qua [`is_boilerplate`](../src/agents/agent2_reader/tools/pdf_parser.py#L18-L30) để loại bỏ:
- Thông báo cookie/quyền riêng tư (`"quyền riêng tư"` đi kèm `"cookie"` hoặc `"chúng tôi sử dụng"`).
- Nút bấm web in ra PDF (`"từ chối"`, `"đồng ý tất cả"`...).
- Đường dẫn URL đơn lẻ (`http://...`, `https://...`).
- Số trang dạng `1/12` (`\d+/\d+`) và dấu thời gian in ấn (`\d{1,2}:\d{2}\s+\d{1,2}/\d{1,2}/\d{2,4}`).

### Phân loại Bố cục Trang & Ngưỡng Nhận diện Scan
Với mỗi trang PDF (`page.get_text("blocks")` và `page.get_images(full=True)`), [`parse_pdf_document`](../src/agents/agent2_reader/tools/pdf_parser.py#L135-L201) tính:
- `has_text_layer = len(page_text) > 20`
- `image_area_ratio`: tổng diện tích các ảnh nhúng chia diện tích trang, giới hạn trong `[0.0, 1.0]`.
- `is_simple = len(raw_blocks) <= 15 and image_area_ratio < 0.1`
- Nhãn `layout_type`:
  - `"simple"`: nếu `is_simple` đúng.
  - `"complex"`: nếu không đơn giản nhưng `has_text_layer` đúng.
  - `"scanned_image"`: nếu `has_text_layer` sai (đồng thời ghi log cảnh báo cần OCR fallback).

### Gán nhãn Block Sơ bộ trong `document_schema["sections"]`
- `"section_header"`: `len(text) < 100` và (`text.isupper()` hoặc `text.endswith(":")`).
- `"table"`: chứa `\t`, `|` hoặc khoảng trắng đôi `"  "`.
- `"paragraph"`: mặc định cho văn bản thông thường.

Ngoài `.pdf`, `parse_pdf_document` hỗ trợ trực tiếp **`.txt` và `.md`** bằng cách tách đoạn theo `\n\n` ở `page_no=1` với offset ký tự chính xác.

---

## 2.3. Hợp nhất Đa nguồn, Khử trùng Giữ Xuất xứ & Chịu lỗi Cục bộ (`ReaderAgent`)

Lớp [`ReaderAgent`](../src/agents/agent2_reader/node.py#L90-L241) chuẩn hóa 3 năng lực cấp hệ thống:

1. **Hợp nhất nguồn đa dạng (`pdf_path` + `pdf_paths` + `retrieved_docs`):**
   - Thu thập toàn bộ đường dẫn PDF không trùng lặp theo thứ tự (`pdf_path` trước, tiếp đến `pdf_paths`).
   - Sau khi parse các tệp PDF, luôn tiếp tục hợp nhất thêm các chunk từ `retrieved_docs` (không bỏ sót bất kỳ nguồn nào).
2. **Khử trùng theo nội dung nhưng bảo toàn 100% xuất xứ (`_merge_or_append_unit`):**
   - Tính khóa nội dung không phụ thuộc tên file: `c_hash = compute_content_hash(unit.text)` (16 ký tự đầu SHA-256 của `text.strip()`).
   - Nếu hai tài liệu khác nhau (ví dụ `docA.pdf` trang 2 và `docB.pdf` trang 5) chứa đoạn văn bản giống hệt nhau, chỉ giữ **1 `SourceUnit`** đại diện để tiết kiệm ngữ cảnh cho LLM, nhưng gọi `existing.merge_provenance(unit)` để **lưu toàn bộ bản ghi `provenance` của cả `docA` lẫn `docB`**.
   - Tương tự, các biến thể ở 6 mode dùng chung hàm [`deduplicate_and_merge_source_units`](../src/core/state.py#L152) để đảm bảo tính nhất quán toàn hệ thống.
3. **Chính sách Chịu lỗi Cục bộ (Resilient Partial-Failure Handling):**
   - Mỗi tệp PDF được bọc trong `try/except` độc lập; một tệp lỗi hoặc hỏng cấu trúc được ghi vào `failed_pdfs` chứ **không làm sập luồng hoặc hủy dữ liệu các tệp hợp lệ khác**.
   - Quy tắc gán trạng thái cuối cùng (`node.py` dòng 202–217):
     - `failed_pdfs` khác rỗng và **không có** `source_units` nào → `processing_status = "EXTRACTION_FAILED"`, `error_code = "PDF_EXTRACTION_FAILED"`.
     - `failed_pdfs` khác rỗng nhưng **vẫn có** `source_units` hợp lệ → `processing_status = "SUCCESS"`, `error_code = "PARTIAL_EXTRACTION_FAILURE"`, đính kèm chi tiết file lỗi trong `error_message`.
     - Không có lỗi → `processing_status = "SUCCESS"`, `error_code = None`.

---

## 2.4. Helper Dùng Chung cho 6 Chế độ (`node.py`)

Hai hàm chia sẻ trong [`src/agents/agent2_reader/node.py`](../src/agents/agent2_reader/node.py#L19-L87) giúp tránh lặp lại logic giữa 6 chế độ:
- `build_source_units_from_chunks(retrieved_docs, limit=..., text_cleaner=..., preserve_offset=...)`: chuyển danh sách chunk truy xuất thành `SourceUnit` dicts, tập hợp `pages_covered`, và cập nhật `curr_offset`.
- `extract_local_tables_for_pages(pdf_paths, pages_covered, max_pages=3, start_offset=0)`: quét tối đa `max_pages` trang trúng nhiều nhất qua `extract_table_or_equations_tool` và đóng gói các bảng hợp lệ (chứa `"Bảng"` và `"|"`) thành `SourceUnit` có `id="{doc_id}_p{p_no}_table"`.

---

⬅️ [Chương 1: Tổng quan & Vai trò](./01_tong_quan_va_vai_tro.md) | ➡️ [Chương 3: Hệ sinh thái Bảng Booktabs, Hình ảnh & Công thức](./03_he_sinh_thai_bang_hinh_anh.md)
