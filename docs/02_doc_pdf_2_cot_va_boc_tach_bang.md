# Chương 2: So sánh Sâu Thuật toán Đọc PDF 2 Cột, Bóc Tách Bảng & Đa Phương thức

⬅️ [Chương 1: Kiến trúc & Phạm vi Hệ thống](./01_kien_truc_va_pham_vi_he_thong.md) | ➡️ [Chương 3: Huấn luyện LayoutLMv3 & Dữ liệu](./03_huan_luyen_layoutlmv3_va_du_lieu.md)

---

> [!IMPORTANT]
> **Lý do lớn nhất khiến `ims` vượt trội áp đảo `tng` nằm ở chương này:**
> Một hệ thống đọc bài báo khoa học sẽ thất bại ngay lập tức nếu đọc lẫn chữ giữa hai cột hoặc làm vỡ bảng số liệu LaTeX. Nhánh `ims` đã viết trọn vẹn **4 lớp xử lý PDF chuyên sâu** (xếp cột khoa học, lọc boilerplate, bóc bảng Booktabs không đường kẻ dọc + làm phẳng tiêu đề gộp, đọc biểu đồ/công thức toán), trong khi nhánh `tng` ở công cụ cơ sở `tool_alt_segmentation.py` **chỉ gọi thẳng `page.get_text("blocks")` thô của PyMuPDF** mà chưa xử lý tách cột hay làm sạch văn bản.

---

## 1. Bức tranh So sánh Từng Lớp Xử lý PDF

![So sánh sâu thuật toán đọc PDF và bảng biểu ims vs tng](./assets/fig02_ult_pdf_table_deepdive.png)
*Hình 2.1: Đối chiếu chi tiết 4 tầng xử lý PDF chuyên biệt của `ims` với các mô-đun cơ sở của `tng`.*

---

## 2. Xử lý Bài báo 2 Cột & Lọc Nhiễu Ngữ cảnh

| Vấn đề thực tế trên PDF | Cách `ims` giải quyết (`ims: pdf_parser.py`) | Cách `tng` xử lý (`tng: tool_alt_segmentation.py` & `reader_tools`) |
| :--- | :--- | :--- |
| **Bài báo khoa học chia 2 cột** | Hàm `sort_blocks_column_aware`: tách khối toàn trang rộng `> 75%`, chia nhóm Cột Trái / Cột Phải theo trục `x_mid ± 25 pt`, sắp **Tiêu đề → Hết cột trái → Hết cột phải → Chân trang**. | `extract_with_pymupdf` lặp thẳng `page.get_text("blocks")` rồi đẩy vào `ExtractedBlock` **mà không có bước sắp xếp cột** (chỉ ở luồng dự phòng khẩn cấp `adapters.py` mới dùng `blocks(sort=True)`). |
| **Rác web / PDF xuất từ trình duyệt** | Hàm `is_boilerplate`: tự động lọc thông báo cookie/quyền riêng tư, nút `"Từ chối"`, `"Đồng ý tất cả"`, URL đứng trơ trọi, số trang `3/15` và dấu giờ in trang. | **Không có bộ lọc boilerplate riêng**; chỉ dựa vào bộ đếm độ tin cậy & loại bỏ block rỗng ở Guardrails. |
| **Tài liệu scan ảnh vs trang trắng** | Kiểm tra `has_text_layer` (`> 20` ký tự) kết hợp `image_area_ratio`, phân biệt rõ 3 trạng thái `simple`, `complex`, `scanned_image` (điều kiện `is_simple` xét trước nên trang trắng không bị ép scan OCR oan). | `has_native_text_layer` kiểm tra `min_chars = 20`; nếu thiếu chữ thì đẩy sang Tesseract OCR. Tuy nhiên OCR mặc định render tới **`DEFAULT_DPI = 300`** (`tool_ocr_fallback.py`), nặng gấp `2.25×` số điểm ảnh so với `200 DPI` và timeout `60s`. |

```text
Ví dụ thực tế trên trang bài báo 2 cột:
  [  Abstract toàn trang (> 75% rộng)  ]
  [ Cột trái - Đoạn 1 ] | [ Cột phải - Đoạn 3 ]
  [ Cột trái - Đoạn 2 ] | [ Cột phải - Đoạn 4 ]

→ `ims` (`sort_blocks_column_aware`): Đọc chuẩn Abstract -> 1 -> 2 -> 3 -> 4.
→ `tng` (`tool_alt_segmentation`):   Lệ thuộc hoàn toàn vào thứ tự stream trong file PDF gốc (dễ thành 1 -> 3 -> 2 -> 4).
```

---

## 3. Cuộc đối đầu ở Tầng Bóc tách Bảng Biểu: Booktabs (`ims`) vs Ruled Table (`tng`)

Trong các bài báo AI/CS viết bằng LaTeX (NeurIPS, ACL, CVPR), **trên 80% bảng kết quả là kiểu Booktabs**: chỉ có 3 đường gạch ngang (`\toprule`, `\midrule`, `\bottomrule`) và **hoàn toàn không có nét kẻ dọc chia cột**.

### 3.1. Giải pháp bóc Booktabs tổng quát của `ims` (`ims: src/core/pdf_booktabs.py` & `src/core/tools.py`)
1. **Gom cụm đường kẻ ngang (`± 14 pt`):** Tách được **hai bảng đặt cạnh nhau** (khác tọa độ X) và **hai bảng chồng dọc** cách nhau hơn `180 pt`; yêu cầu tối thiểu `3` đường ngang và `< 2` đường dọc cao.
2. **Gom từ theo hàng không vượt ranh giới kẻ ngang (`≤ 4.2 pt`):** Bảo đảm tiêu đề không bao giờ dính với hàng dữ liệu đầu tiên.
3. **Tự phát hiện khoảng cách chia cột (không cần vạch dọc):**
   $$\text{gap\_thr} = \max\left(3.8,\; \min\left(6.2,\; 1.75 \times \text{med\_space}\right)\right)$$
4. **Làm phẳng tiêu đề gộp nhiều tầng (`_infer_column_bands` + `extract_table_or_equations_tool`):** Tạm gác ô nhóm trải ngang nhiều cột (ví dụ `"BLEU"`) khi tìm vách cột, sau đó ghép ngược xuống thành `BLEU (EN-DE)` và `BLEU (EN-FR)`.

### 3.2. Giải pháp bảng kẻ ngang của `tng` (`tng: src/research_rag/pdf_ruled_table.py`, `pdf_cell_context.py`)
- Nhánh `tng` xử lý bảng nằm sâu trong gói `research_rag/` khi câu hỏi chỉ định tới một bảng cụ thể (`Table N`).
- `pdf_ruled_table` tìm vùng bảng có đường kẻ ngang nằm gần tiêu đề `Table N` (sai số `≤ 24 pt`), tính tâm các cột số bằng **trung vị (`median`)**, dựng vách cột bằng trung điểm + **`bisect_right`**, và cung cấp ngữ cảnh từng ô qua `pdf_cell_context` / `pdf_table_registry`.
- **Điểm yếu khi so với `ims`:** Luồng lõi `ReaderAgent` của `tng` (`src/train_agent2_reader/`) **không tự động sinh sẵn bảng Markdown Booktabs** ở bước đọc PDF ban đầu như `GPUFinetuneReaderAgent` của `ims`, mà phụ thuộc mạnh vào lớp heuristic trích bằng chứng theo truy vấn bảng ở `research_rag/`.

---

## 4. Khả năng Đa phương thức (Biểu đồ & Công thức Toán)

| Hạng mục | Nhánh `ims` | Nhánh `tng` |
| :--- | :--- | :--- |
| **Đọc ảnh & Công thức LaTeX** | Có **`figure_reader.py`** (`37,129 bytes`) điều phối VLM từ xa (`kaggle_vlm`) hoặc OCR cục bộ (`RapidOCR`, `LaTeX OCR`) | Chưa có module đọc biểu đồ hoặc phiên âm công thức chuyên biệt |
| **Đo hình học biểu đồ cột** | Có **`figure_geometry.py`** (`4,467 bytes`) đo chiều cao cột bằng pixel thuần túy để kiểm chứng số liệu | Không có |

---

> [!WARNING]
> **Ranh giới đánh giá công bằng:** Ở chiều ngược lại, khi trang PDF quá dài (`> 512` token), nhánh `tng` có cơ chế cửa sổ trượt (`stride = 64`) lúc suy luận mà `ims` chưa bật. Tuy nhiên, ưu điểm cục bộ này không bù đắp được khoảng trống của `tng` ở khả năng tách báo 2 cột, lọc rác boilerplate, bóc bảng Booktabs không kẻ dọc và đọc biểu đồ — những năng lực quyết định trực tiếp chất lượng văn bản đầu vào cho hệ thống RAG.
