# Chương 2: Thuật toán Đọc Bố cục PDF 2 Cột, Trích Bảng Booktabs & Đọc Hình

Chương này đi sâu vào **cơ sở hình học và thuật toán xử lý tài liệu** nằm phía dưới `GPUFinetuneReaderAgent` — giúp bạn hiểu và giải thích tường tận từng con số ngưỡng trong mã nguồn.

---

## 2.1. Thuật toán Phục hồi Thứ tự Đọc 2 Cột (`sort_blocks_column_aware`)

Cài đặt tại [`src/agents/agent2_reader/tools/pdf_parser.py`](../src/agents/agent2_reader/tools/pdf_parser.py).

### Tại sao đọc tuần tự block từ PyMuPDF bị sai?
Trong nhiều tệp PDF xuất từ LaTeX hoặc phần mềm DTP, thứ tự lưu trữ object văn bản trong stream không đảm bảo đi hết cột trái rồi mới sang cột phải; hơn nữa, tiêu đề bài báo và phần chân trang thường trải dài toàn chiều ngang trang. Nếu chỉ sort theo `y0` (từ trên xuống dưới), hệ thống sẽ **trộn dòng cột trái với dòng cột phải cùng tung độ**.

### Cơ sở Hình học của Thuật toán
Với mỗi block `(x0, y0, x1, y1, text, ...)` trên trang có bề rộng `page_width`, đặt tâm ngang `x_mid = page_width / 2.0`:

```mermaid
flowchart TD
    B["Block (x0, y0, x1, y1)"] --> W{"width = x1 - x0 > 0.75 * page_width?"}
    W -->|"Đúng"| FS["full_span_blocks (Tiêu đề / Abstract / Footer rộng)"]
    W -->|"Sai"| L{"x1 <= x_mid + 25?"}
    L -->|"Đúng"| LB["left_blocks (Cột trái)"]
    L -->|"Sai"| R{"x0 >= x_mid - 25?"}
    R -->|"Đúng"| RB["right_blocks (Cột phải)"]
    R -->|"Cắt ngang tâm nhẹ"| C{"x0 < x_mid?"}
    C -->|"Đúng"| LB
    C -->|"Sai"| RB

    FS & LB & RB --> TWO{"Cả left_blocks và right_blocks khác rỗng?"}
    TWO -->|"Đúng (Trang 2 cột)"| ORD["min_col_y = min(left[0].y0, right[0].y0) -> headers + left_blocks + right_blocks + footers"]
    TWO -->|"Sai (Trang 1 cột)"| SGL["Sort toàn bộ block thuần theo y0 tăng dần"]
```

- **Ngưỡng `0.75 * page_width`:** Một block chiếm trên 75% bề rộng trang chắc chắn không thuộc riêng một cột nào (vì mỗi cột chỉ chiếm ~45% bề rộng trang sau khi trừ lề và khoảng cách giữa 2 cột).
- **Dung sai `± 25 pt` quanh `x_mid`:** Cho phép một từ dài hoặc ký hiệu tràn nhẹ vào khoảng trống giữa hai cột (*gutter*) mà không bị phân loại nhầm sang cột đối diện.
- **Tách `headers` và `footers` bằng `min_col_y`:** Mọi block toàn chiều ngang nằm phía trên đỉnh cao nhất của hai cột (`y0 < min_col_y`) là tiêu đề/abstract (đọc đầu tiên); mọi block toàn chiều ngang từ `min_col_y` trở xuống được xếp đọc sau khi đọc hết cả cột trái và cột phải.

---

## 2.2. Lọc Boilerplate & Phân loại Trạng thái Trang (`parse_pdf_document`)

### Bộ lọc rác (`is_boilerplate`)
Loại bỏ 5 nhóm nhiễu làm bẩn ngữ cảnh RAG:
1. Thông báo cookie/quyền riêng tư (`"quyền riêng tư"` kết hợp `"cookie"` hoặc `"chúng tôi sử dụng"`).
2. Nút giao diện web in thành PDF (`"từ chối"`, `"đồng ý tất cả"`).
3. Đường dẫn URL đứng riêng (`http://...`, `https://...`).
4. Chỉ số đánh số trang dạng phân số (`\d+/\d+`, ví dụ `3/15`).
5. Dấu thời gian in tài liệu (`\d{1,2}:\d{2}\s+\d{1,2}/\d{1,2}/\d{2,4}`).

### Phân loại Trang (`simple` / `complex` / `scanned_image`)
Với mỗi trang, hệ thống tính:
- `has_text_layer = len(page_text) > 20`
- `image_area_ratio = round(min(sum(img_area) / page_area, 1.0), 3)`
- `is_simple = len(raw_blocks) <= 15 and image_area_ratio < 0.1`
- Nhãn `layout_type`:
  - `"simple"` nếu `is_simple` đúng;
  - `"complex"` nếu không đơn giản nhưng `has_text_layer` đúng;
  - `"scanned_image"` nếu không đơn giản và `has_text_layer` sai (ghi log cảnh báo cần OCR).

*(Lưu ý kỹ thuật: Do `is_simple` được kiểm tra trước `has_text_layer`, một trang trắng hoàn toàn không có ảnh lẫn chữ sẽ mang `has_text_layer = False` và `layout_type = "simple"`, còn trang PDF scan chứa ảnh phủ $\ge 10\%$ diện tích và không có text sẽ mang `layout_type = "scanned_image"`.)*

---

## 2.3. Thuật toán Bóc Bảng LaTeX Booktabs (`pdf_booktabs.py` & `tools.py`)

Cài đặt tại [`src/core/pdf_booktabs.py`](../src/core/pdf_booktabs.py) và [`src/core/tools.py`](../src/core/tools.py).

### 4 Giai đoạn trong `extract_booktabs_tables_from_page`

1. **Trích xuất đường kẻ vector (`_extract_horizontal_and_vertical_rules`):**
   - Quét toàn bộ `page.get_drawings()`, nhận diện đường kẻ ngang (độ dày theo trục Y $\le 3.5\text{ pt}$, chiều rộng $> 24\text{ pt}$) và khử trùng các nét vẽ chồng nhau trong sai số $1.5\text{ pt}$.
   - Thu thập thêm đường kẻ dọc để phân biệt bảng lưới truyền thống với bảng Booktabs.

2. **Nhóm vùng bảng Booktabs (`_group_booktabs_rules`):**
   - Nhóm các đường ngang có cùng biên trái–phải `(x0, x1)` trong sai số **`± 14.0 pt`**. Nhờ bước này, **hai bảng đặt cạnh nhau trên cùng một trang** (cột trái và cột phải) sẽ có `(x0, x1)` hoàn toàn khác nhau và được tách thành 2 bảng độc lập!
   - Nếu hai bảng đặt **xếp chồng dọc** có cùng bề rộng cột, thuật toán tách tiếp khi khoảng trống dọc giữa hai đường ngang vượt **`180.0 pt`**.
   - Yêu cầu một vùng Booktabs hợp lệ phải có tối thiểu **`3` đường ngang** (tương ứng `\toprule`, `\midrule`, `\bottomrule`), chiều cao $\ge 22.0\text{ pt}$, chiều rộng $\ge 95.0\text{ pt}$, và có **ít hơn `2` đường dọc cao** ($\ge 60\%$ chiều cao bảng — nếu có $\ge 2$ đường dọc cao thì nhường cho bộ lưới `find_tables()` xử lý).

3. **Gom hàng & Tách ô thích ứng (`_reconstruct_table_from_region`):**
   - Lấy các từ nằm trong hộp bao bảng (`[rx0 - 5, rx1 + 5] × [ry0 - 2, ry1 + 2]`), sort theo `(y_mid, x0)`.
   - Gom từ thành hàng trực quan nếu `abs(wy_mid - prev_y) <= 4.2 pt` **với điều kiện nghiêm ngặt không cắt ngang bất kỳ đường kẻ ngang `rule_ys` nào** (ngăn dòng tiêu đề dính vào dòng dữ liệu đầu tiên).
   - **Tính ngưỡng tách cột thích ứng (`gap_thr`):** Thu thập các khoảng trống giữa các từ liền kề trong khoảng `[0.4, 4.5] pt` (đặc trưng cho khoảng cách chữ trong cùng một ô), lấy trung vị `med_space`, rồi tính:
     $$\text{gap\_thr} = \max\left(3.8,\; \min\left(6.2,\; 1.75 \times \text{med\_space}\right)\right)$$
     (mặc định `4.5 pt` nếu không đủ mẫu). Các từ cách nhau $\le \text{gap\_thr}$ được ghép thành cùng một ô (`_cluster_row_cells`).

4. **Suy luận dải cột & Loại bỏ ô gộp (`_infer_column_bands`):**
   - Các ô tiêu đề gộp nhiều cột (ví dụ tiêu đề nhóm `"BLEU"` hoặc `"Training Cost"` trùm lên $\ge 2$ ô ở hàng dưới, hoặc rộng $> \max(0.58 \times \text{table\_width}, 60.0)$) bị **loại tạm thời** trước khi chiếu lên trục X để tránh làm dính 2 cột con lại với nhau.
   - Chiếu các ô đơn lên trục X và gộp các khoảng chồng lấn hoặc chạm nhau trong **`1.5 pt`** thành danh sách `bands`, sau đó ánh xạ từng ô vào cột có độ chồng lấn ngang lớn nhất (hoặc tâm gần nhất).

### Hậu xử lý trong `extract_table_or_equations_tool` (`src/core/tools.py`)
- **Làm phẳng header gộp 2–3 tầng:** Nếu hàng 0 có ô trống do ô nhóm phía trên trùm sang hoặc hàng 1 là nhãn cột con (`EN-DE`, `EN-FR` nằm dưới `BLEU`), hệ thống tự động ghép thành `"BLEU (EN-DE)"`, `"BLEU (EN-FR)"` để bảng Markdown xuất ra đầy đủ ý nghĩa từng cột.
- **Kết hợp với `page.find_tables()`:** Sau khi chạy Booktabs, hàm chạy thêm `page.find_tables()` để thu thập bảng có kẻ lưới; tuy nhiên, nếu Booktabs đã trích thành công trên trang đó và kết quả của `find_tables()` chứa dấu hiệu vỡ cấu trúc (`<br>` hoặc `|Col\d+|`), bản lỗi đó bị loại bỏ. Mọi bảng đều khử trùng theo chữ ký `re.sub(r"\s+", "", md)[:120]`.

---

## 2.4. Hỗ trợ Đọc Hình ảnh, Biểu đồ & Công thức (`figure_reader.py`, `figure_geometry.py`)

Dù trọng tâm của `GPUFinetuneReaderAgent` là cấu trúc văn bản và bảng, hai module hỗ trợ trong `src/core/` giúp hệ thống không mù thông tin trước biểu đồ và công thức toán học:
- **[`figure_reader.py`](../src/core/figure_reader.py):**
  - `_resolve_vision_provider`: Khi ở chế độ `gpu_finetune`, ưu tiên `settings.FIGURE_VISION_MODEL` (nếu cấu hình) hoặc `kaggle_vlm` (nếu có `REMOTE_INFERENCE_URL`); hỗ trợ fallback OCR cục bộ bằng **`RapidOCR`** (`_recognize_rapidocr`) và **`LaTeX OCR`** (`_get_latexocr`, `extract_page_latex_equations`) khi không gọi VLM.
  - `_parse_structured_vision`: Chuẩn hóa đầu ra VLM thành cặp quan sát + JSON có cấu trúc.
- **[`figure_geometry.py`](../src/core/figure_geometry.py):**
  - `read_bar_comparison(png, question)`: Đo trực tiếp chiều cao cột theo pixel trên biểu đồ cột đứng không xếp chồng (nhận diện trục, baseline, dò cột và so sánh độ cao thuần hình học mà không bị ảo giác từ LLM).

---

⬅️ [Chương 1: Kiến trúc GPUFinetuneReaderAgent](./01_bai_toan_va_kien_truc_gpu_finetune.md) | ➡️ [Chương 3: Mô hình LayoutLMv3 & Huấn luyện Focal Loss](./03_huan_luyen_layoutlmv3_focal_loss.md)
