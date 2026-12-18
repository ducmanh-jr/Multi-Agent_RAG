# Chương 2: Đọc Bố cục PDF 2 Cột & Trích xuất Bảng Booktabs

---

## 2.1. Thuật toán Sắp xếp Cột PDF (`pdf_parser.py`)

Hàm [`sort_blocks_column_aware`](../src/agents/agent2_reader/tools/pdf_parser.py) khắc phục hiện tượng đọc xen kẽ ngang giữa cột trái và cột phải khi trích xuất các bài báo khoa học 2 cột bằng PyMuPDF:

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

- **Lọc rác ngữ cảnh (`is_boilerplate`):** Tự động loại bỏ thông báo cookie/quyền riêng tư, nút bấm web (`"từ chối"`, `"đồng ý tất cả"`), URL đứng đơn lẻ (`http://`, `https://`), số trang (`\d+/\d+`) và dấu thời gian in ấn.
- **Phân loại trạng thái trang (`parse_pdf_document`):**
  - `has_text_layer = len(page_text) > 20`
  - `image_area_ratio`: tổng diện tích ảnh nhúng chia diện tích trang, giới hạn trong `[0.0, 1.0]`.
  - `is_simple = len(raw_blocks) <= 15 and image_area_ratio < 0.1`
  - Gán `layout_type`: `"simple"` nếu `is_simple` đúng, `"complex"` nếu có lớp text nhưng nhiều block/ảnh, và `"scanned_image"` khi `not is_simple` và `not has_text_layer`.
- **Định dạng hỗ trợ:** Ngoài `.pdf`, `parse_pdf_document` đọc trực tiếp tệp `.txt` và `.md` bằng cách tách đoạn theo `\n\n` ở `page_no = 1`.

---

## 2.2. Trích xuất Bảng LaTeX Booktabs & Bảng Lưới (`pdf_booktabs.py` + `tools.py`)

Cơ chế trích bảng tại [`extract_table_or_equations_tool`](../src/core/tools.py) kết hợp với [`src/core/pdf_booktabs.py`](../src/core/pdf_booktabs.py) đóng vai trò đường xương sống khi `GPUFinetuneReaderAgent` trích bảng từ tài liệu học thuật:

1. **Ưu tiên 1 — `extract_booktabs_tables_from_page(page, fitz.Matrix(1, 1))`:**
   - Xử lý chuyên biệt cho các bảng LaTeX dùng gói `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) — vốn chỉ vẽ các đường kẻ ngang và **không có đường kẻ dọc chia cột** (kể cả hai bảng đặt cạnh nhau trên cùng trang).
   - Gom các đoạn đường ngang theo chung biên `(x0, x1)` (`_group_booktabs_rules`), phân cụm từ theo từng hàng không cắt ngang đường kẻ (`_cluster_row_cells`), suy luận dải cột (`_infer_column_bands`) và tái dựng ma trận ô (`_reconstruct_table_from_region`).
   - Tự động làm phẳng các bảng có tiêu đề gộp 2–3 tầng thành dạng `Nhóm (Cột con)` để giữ đúng ngữ nghĩa cột khi chuyển sang Markdown.
2. **Ưu tiên 2 — `page.find_tables()` Fallback & Chống trùng lặp:**
   - Quét thêm các bảng lưới thông thường bằng `page.find_tables()`, nhưng tự động bỏ qua các bảng bị lỗi vỡ dòng/cột (`<br>` hoặc `|Col\d+|`) nếu `booktabs` đã bóc tách sạch trên trang đó.
   - Chống trùng lặp bảng qua chữ ký chuẩn hóa `re.sub(r"\s+", "", md)[:120]`.
3. **Tệp phi-PDF (`.txt`/`.md`):** Trích trực tiếp các khối dòng chứa ký tự bảng Markdown `|`.

---

## 2.3. Hỗ trợ Đọc Hình & Công thức cho `gpu_finetune`

Khi cần trích xuất thêm thông tin từ hình vẽ hoặc công thức trong chế độ `gpu_finetune`, hệ thống cung cấp hai module hỗ trợ tại `src/core/`:
- [`figure_reader.py`](../src/core/figure_reader.py): `read_figure` và `extract_page_latex_equations` điều phối đọc ảnh qua Vision provider (`kaggle_vlm` / `ollama` khi được cấu hình trong `gpu_finetune`) hoặc OCR cục bộ (`RapidOCR`, `LaTeX OCR`).
- [`figure_geometry.py`](../src/core/figure_geometry.py): `read_bar_comparison` đo trực tiếp chiều cao cột theo pixel trên biểu đồ cột thẳng đứng không xếp chồng.

---

⬅️ [Chương 1: Kiến trúc GPUFinetuneReaderAgent](./01_architecture.md) | ➡️ [Chương 3: Huấn luyện LayoutLMv3 & Triển khai](./03_layoutlmv3_training_and_serving.md)
