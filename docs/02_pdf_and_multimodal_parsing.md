# Chương 2: Phân tích Bố cục PDF 2 Cột, Bảng Booktabs & Đa phương thức

---

## 2.1. Thuật toán Đọc Bố cục PDF Theo Cột (`pdf_parser.py`)

Hàm [`sort_blocks_column_aware`](../src/agents/agent2_reader/tools/pdf_parser.py) xử lý vấn đề xen kẽ ngang giữa hai cột thường gặp khi gọi `page.get_text("blocks")` trên các bài báo khoa học:

```mermaid
flowchart TD
    B["Raw PyMuPDF Blocks: (x0, y0, x1, y1, text)"] --> W{"width > 0.75 * page_width?"}
    W -->|"Có"| FS["full_span_blocks"]
    W -->|"Không"| L{"x1 <= x_mid + 25?"}
    L -->|"Có"| LB["left_blocks (Cột trái)"]
    L -->|"Không"| R{"x0 >= x_mid - 25?"}
    R -->|"Có"| RB["right_blocks (Cột phải)"]
    R -->|"Vượt tâm nhẹ"| C{"x0 < x_mid?"}
    C -->|"Có"| LB
    C -->|"Không"| RB

    FS & LB & RB --> TWO{"Có cả left_blocks & right_blocks?"}
    TWO -->|"Có (2 cột)"| SPLIT["headers (< min_col_y) + left_blocks + right_blocks + footers (>= min_col_y)"]
    TWO -->|"Không (1 cột)"| SINGLE["Sắp xếp thuần theo y0 tăng dần"]
```

- **Điểm giữa trang:** `x_mid = page_width / 2.0`, dung sai biên cột `25 pt`.
- **Lọc rác ngữ cảnh (`is_boilerplate`):** Loại bỏ thông báo cookie/quyền riêng tư, nút bấm web (`"từ chối"`, `"đồng ý tất cả"`), URL đơn lẻ (`http://`, `https://`), số trang (`\d+/\d+`), và dấu thời gian in trang.
- **Phân loại trạng thái trang:**
  - `has_text_layer = len(page_text) > 20`
  - `image_area_ratio`: tỷ lệ diện tích ảnh nhúng trên tổng diện tích trang (giới hạn `[0.0, 1.0]`).
  - `is_simple = len(raw_blocks) <= 15 and image_area_ratio < 0.1`
  - `layout_type`: `"simple"` nếu `is_simple` đúng, `"complex"` nếu không đơn giản nhưng có text layer, và `"scanned_image"` khi `not is_simple` và `not has_text_layer`.
- **Hỗ trợ đa định dạng:** Ngoài `.pdf`, [`parse_pdf_document`](../src/agents/agent2_reader/tools/pdf_parser.py) đọc trực tiếp `.txt` và `.md` bằng cách tách đoạn theo `\n\n` ở `page_no = 1`.

---

## 2.2. Trích xuất Bảng LaTeX Booktabs & Bảng Lưới (`pdf_booktabs.py` + `tools.py`)

Điểm vào thống nhất là [`extract_table_or_equations_tool`](../src/core/tools.py) kết hợp với [`src/core/pdf_booktabs.py`](../src/core/pdf_booktabs.py):

1. **Ưu tiên 1 — `extract_booktabs_tables_from_page(page, fitz.Matrix(1, 1))`:**
   - Giải quyết các bảng LaTeX học thuật dùng `\toprule`, `\midrule`, `\bottomrule` (chỉ có đường kẻ ngang, **không có đường kẻ dọc** và có thể đặt 2 bảng cạnh nhau trên 1 trang).
   - Nhóm các vector đường ngang theo chung biên `(x0, x1)` (`_group_booktabs_rules`), gom từ trong vùng thành hàng không cắt ngang đường kẻ, tách ô theo khoảng trống ngang (`_cluster_row_cells`), suy luận các cột (`_infer_column_bands`), và tái dựng ma trận ô (`_reconstruct_table_from_region`).
   - Trong `extract_table_or_equations_tool`, các bảng có header gộp 2–3 tầng được tự động làm phẳng thành dạng `Nhóm (Cột con)` trước khi xuất Markdown.
2. **Ưu tiên 2 — `page.find_tables()` Fallback & Chống trùng lặp:**
   - Quét thêm các bảng có lưới đầy đủ bằng PyMuPDF `find_tables()`, tự động bỏ qua bản bị vỡ (`<br>` hoặc `|Col\d+|`) nếu `booktabs` đã trích xuất thành công trên trang đó.
   - Chống trùng bằng chữ ký chuẩn hóa `re.sub(r"\s+", "", md)[:120]`.
3. **Tệp phi-PDF (`.txt`/`.md`):** Trích trực tiếp các khối dòng chứa `|`.

---

## 2.3. Hệ sinh thái Đọc Hình minh họa, Biểu đồ & Công thức

- **Định vị & Cắt ảnh Hình vẽ ([`src/core/pdf_figures.py`](../src/core/pdf_figures.py)):**
  - `extract_pdf_figures` trích xuất danh mục hình ảnh/vector trên trang PDF, ghép nối với caption gần nhất (`Fig.`, `Figure`, `Hình`, `Hình vẽ`, `Biểu đồ`, `Sơ đồ`), hỗ trợ nhận diện khung hình trên trang scan (`_detect_scanned_diagram_boxes`), bảo vệ đồng bộ đa luồng bằng `_FIGURE_INDEX_LOCK`.
  - `render_pdf_figure` cắt vùng hình gốc thành PNG theo tọa độ để đọc chi tiết.
- **Đo Hình học Biểu đồ Cột ([`src/core/figure_geometry.py`](../src/core/figure_geometry.py)):**
  - `read_bar_comparison(png, question)` phân tích trực tiếp pixel trên biểu đồ cột thẳng đứng không xếp chồng để xác định chiều cao tương đối theo trục.
- **Đọc Hình & Công thức ([`src/core/figure_reader.py`](../src/core/figure_reader.py)):**
  - `read_figure(png, question, mode)` điều phối đọc nội dung hình qua Vision Provider (`_resolve_vision_provider`: `gemini`, `ollama`, `kaggle_vlm`) hoặc OCR cục bộ (`RapidOCR`), và kiểm tra cấu trúc JSON phản hồi (`_parse_structured_vision`).
  - `extract_page_latex_equations` kết hợp RapidOCR và LaTeX OCR (`_get_latexocr`) để phiên âm công thức toán khi lớp text của PyMuPDF bị mất ký hiệu.

---

⬅️ [Chương 1: Kiến trúc Tổng quan](./01_architecture.md) | ➡️ [Chương 3: Ma trận 6 Chế độ Thực thi](./03_execution_modes.md)
