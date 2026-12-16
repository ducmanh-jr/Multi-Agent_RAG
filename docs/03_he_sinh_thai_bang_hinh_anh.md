# Chương 3: Hệ sinh thái Trích xuất Bảng Booktabs, Hình ảnh & Công thức Đa phương thức

Ngoài đọc văn bản theo cột, các bài báo khoa học chứa phần lớn thông số thực nghiệm cốt lõi trong **bảng biểu LaTeX (không có đường kẻ dọc)**, **biểu đồ/sơ đồ kiến trúc**, và **công thức toán học**. Agent 2 kết hợp một hệ sinh thái gồm 5 module trong `src/core/` để xử lý toàn diện các thành phần này.

---

## 3.1. Pipeline Trích xuất Bảng: LaTeX Booktabs + PyMuPDF `find_tables()`

Điểm vào thống nhất là hàm [`extract_table_or_equations_tool`](../src/core/tools.py#L368-L470) kết hợp với bộ phân tích hình học vector [`src/core/pdf_booktabs.py`](../src/core/pdf_booktabs.py):

### Vì sao cần `pdf_booktabs.py`?
Các bài báo LaTeX (arXiv, NeurIPS, ICML, ACL) chuẩn học thuật thường dùng gói `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) — chỉ vẽ các đường kẻ ngang và **không có đường kẻ dọc chia cột**. Những bộ tách bảng dựa trên lưới vector truyền thống thường bỏ sót hoàn toàn hoặc ghép nhầm văn bản xung quanh, thậm chí khi đặt 2 bảng cạnh nhau trên cùng 1 trang (ví dụ Table 1 & Table 2 trong bài báo RAG của Lewis et al.).

### Cơ chế xử lý theo 2 bước ưu tiên
1. **Ưu tiên 1 — `extract_booktabs_tables_from_page(page, fitz.Matrix(1, 1))`:**
   - Trích xuất các đường kẻ ngang/dọc từ vector drawings (`_extract_horizontal_and_vertical_rules`).
   - Nhóm các đường ngang có chung biên ngang `(x0, x1)` thành từng vùng bảng (`_group_booktabs_rules`), nhờ đó tách bạch 2 bảng đặt cạnh nhau.
   - Gom từ trên trang thành từng hàng không vượt qua ranh giới đường kẻ, tách ô theo khoảng trống X (`_cluster_row_cells`), suy luận các dải cột (`_infer_column_bands`), rồi tái dựng ma trận ô (`_reconstruct_table_from_region`).
   - Trong `extract_table_or_equations_tool`, tiêu đề gộp 2–3 tầng (ví dụ `BLEU | EN-DE | EN-FR`) được tự động làm phẳng thành tiêu đề dạng `Nhóm (Cột con)` để xuất Markdown sạch không bị rỗng cột.
2. **Ưu tiên 2 — `page.find_tables()` Fallback & Chống trùng lặp:**
   - Tiếp tục quét thêm `page.find_tables()` cho các bảng có kẻ lưới thông thường.
   - Nếu `booktabs` đã trích xuất thành công trên trang, mọi bảng từ `find_tables()` có dấu hiệu vỡ cấu trúc (`<br>` hoặc `|Col\d+|`) sẽ bị bỏ qua.
   - Mọi bảng đều tính chữ ký `sig = re.sub(r"\s+", "", md)[:120]` để chống trùng lặp trước khi gắn tiêu đề `### Bảng trích xuất (Trang {page_number})`.
3. **Hỗ trợ tệp phi-PDF (`.txt`/`.md`):** Trích trực tiếp các dòng chứa `|` từ các chunk khớp trang.

---

## 3.2. Hệ sinh thái Hình ảnh & Công thức Toán học

Các module phụ trợ gồm:
- [`src/core/pdf_figures.py`](../src/core/pdf_figures.py): `extract_pdf_figures` định vị các vùng hình ảnh/vector trên trang PDF, gắn với caption gần nhất (`_closest_caption` nhận diện tiếng Anh `Fig./Figure` lẫn tiếng Việt `Hình/Hình vẽ/Biểu đồ/Sơ đồ`), phát hiện hình trên trang scan (`_detect_scanned_diagram_boxes`), có khóa luồng `_FIGURE_INDEX_LOCK` và cache theo phiên bản tệp. Hàm `render_pdf_figure` cắt chính xác ảnh PNG vùng hình gốc khi cần đọc sâu.
- [`src/core/figure_reader.py`](../src/core/figure_reader.py):
  - `read_figure(png, question, mode)` điều phối đọc hình từ pixel ảnh PNG, hỗ trợ fallback giữa cấu hình Vision Provider (`_resolve_vision_provider`: `gemini`, `ollama`, `kaggle_vlm`, hoặc local OCR) và đo hình học trực tiếp.
  - Hỗ trợ `RapidOCR` (`_get_rapidocr`, `_recognize_rapidocr`), `LaTeX OCR` (`_get_latexocr`, `extract_page_latex_equations`) và nhận diện JSON có cấu trúc từ VLM (`_parse_structured_vision`).
- [`src/core/figure_geometry.py`](../src/core/figure_geometry.py): `read_bar_comparison(png, question)` đo chiều cao cột theo pixel trên biểu đồ cột thẳng đứng không xếp chồng, giúp đối chiếu số liệu hình học mà không phụ thuộc hoàn toàn vào suy đoán của VLM.
- [`src/core/figure_qa.py`](../src/core/figure_qa.py): kết nối tìm kiếm hình liên quan tới truy vấn (`_select`), kiểm tra chéo hình (`cross_check_figure_reading`), gắn bằng chứng hình/công thức vào `SourceUnit` và thực hiện luồng Visual QA khi truy vấn hỏi trực tiếp về hình vẽ.

---

## 3.3. Ranh giới Trách nhiệm trong `figure_qa.py` (Agent 2 vs Agent 3/4/5)

Mặc dù nhiều hàm nằm chung trong [`src/core/figure_qa.py`](../src/core/figure_qa.py), đồ thị điều phối gốc `main/core/graph.py` (trên nhánh `final/multi`, dòng 751–824) phân định rạch ròi thời điểm gọi giữa các tác tử:

| Hàm trong `figure_qa.py` | Gọi tại Node nào | Thuộc Agent nào | Chức năng thực tế |
| :--- | :--- | :--- | :--- |
| `add_figure_evidence(state, res, norm_mode)` | `_reader_node` | **Agent 2 (Reader)** | Lập danh mục hình trong PDF, chọn hình khớp truy vấn, đọc hình (`read_figure`) khi truy vấn hỏi trực tiếp hình vẽ, và thêm `caption`/`embedded_text`/`reference` vào `source_units`. |
| `add_vision_equation_evidence(state, res, norm_mode)` | `_reader_node` | **Agent 2 (Reader)** | Nếu là truy vấn toán/công thức (`is_math_equation_query`) và chế độ có Vision (`gemini`/`ollama`/`kaggle_vlm`), phiên âm công thức LaTeX chuẩn hóa vào `source_units`. |
| `draft_visual_answer` | `_summarizer_node` | **Agent 3 (Summarizer)** | Soạn câu trả lời nháp khi `_use_visual_qa(state)` kích hoạt. |
| `check_visual_answer` | `_fact_checker_node` | **Agent 4 (Fact-Checker)** | Kiểm chứng câu trả lời trực quan so với số liệu đọc từ hình. |
| `write_visual_answer` & `attach_answer_figures` | `_writer_node` | **Agent 5 (Writer)** | Biên tập báo cáo trực quan cuối cùng và đính kèm ảnh cắt minh họa vào `reasoning_trace`. |

> **Nguyên tắc bảo toàn bằng chứng:** Theo ghi chú thiết kế trong [`src/core/figure_qa.py`](../src/core/figure_qa.py#L416), **chỉ văn bản gốc trích trực tiếp từ PDF** (`caption`, `embedded_text`, `reference`) được đưa vào luồng kiểm chứng trích dẫn nguyên văn ở Agent 4; kết quả đọc OCR hoặc VLM luôn được giữ tách biệt trong `document_schema["figure_evidence"]` để tránh lẫn lộn giữa văn bản gốc và suy diễn thị giác.

---

⬅️ [Chương 2: Kiến trúc Đọc Bố cục PDF](./02_kien_truc_doc_bo_cuc_pdf.md) | ➡️ [Chương 4: Ma trận 6 Chế độ Thực thi](./04_ma_tran_6_che_do_thuc_thi.md)
