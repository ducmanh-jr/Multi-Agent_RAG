# Chương 2: Thuật toán Trích xuất, Cửa sổ Trượt `LayoutLMv3`, Guardrails & Bảng Biểu

Chương này đi sâu vào **cơ chế bên trong của 3 công cụ trích xuất**, **bộ lọc Guardrails**, và **tầng trích bảng / xếp hạng trang** của `PdfReader`.

---

## 2.1. Ba Công cụ Trích xuất Chuyên biệt (`src/train_agent2_reader/tools/`)

### 1. `tool_alt_segmentation.py` — Đọc trực tiếp PDF Text Layer
- Dùng `fitz` (`PyMuPDF`) gọi `page.get_text("blocks")` để trích xuất từng khối `(x0, y0, x1, y1, text)` trên các trang có lớp text sạch (`confidence = 1.0`).
- Hàm `has_native_text_layer(pdf_path, min_chars=20)` quét nhanh toàn tài liệu và dừng ngay khi tổng ký tự vượt `20`, làm cơ sở cho Guardrail nhận diện PDF scan.

### 2. `tool_ocr_fallback.py` — Tesseract OCR Gom Đoạn Bảo toàn Tọa độ
- Render trang PDF sang ảnh PNG ở **`DEFAULT_DPI = 200`** (tỉ lệ phóng `zoom = dpi / 72.0`), gọi `pytesseract.image_to_data(..., output_type=Output.DICT, timeout=60)`.
- **Gom từ thành đoạn có thể trích dẫn:** Thay vì trả từng từ rời rạc, các từ được nhóm theo khóa `(block_num, par_num)`, hợp nhất hộp bao ngoài `[min(x0), min(y0), max(x1), max(y1)]`, quy đổi ngược từ pixel ảnh về **hệ point PDF gốc** qua `scale = 72.0 / dpi`, và tính độ tin cậy trung bình của đoạn.
- Khi thiếu binary `tesseract`, hàm ném rõ `TesseractNotFoundError` để `PdfReader` ghi nhận lỗi tường minh (`ReaderBatchError`) thay vì im lặng trả rỗng.

### 3. `tool_layoutlmv3.py` — Đọc Line-Level & Cửa sổ Trượt (*Sliding Window*)
Đây là thành phần chứa hai thiết kế kỹ thuật quan trọng nhất của `tricong142`:

```mermaid
flowchart LR
    W["page.get_text('words')"] --> GRP["Gom từ theo (block_no, line_no) -> Line-Level texts + boxes"]
    IMG["Render ảnh trang (DPI=150) + Normalize bbox [0, 1000]"] --> PROC
    GRP --> PROC["LayoutLMv3Processor(max_length=512, stride=64, return_overflowing_tokens=True)"]
    PROC --> WIN["Duyệt từng window -> Softmax(logits) -> Khử trùng qua seen_word_idx"]
    WIN --> CHK{"len(seen_word_idx) == len(texts)?"}
    CHK -->|"Đúng"| RET["Xuất ExtractedBlock kèm label 11 lớp + confidence"]
    CHK -->|"Sai"| ERR["Raise RuntimeError (chống mất dòng cuối trang)"]
```

- **Đồng bộ Line-Level với dữ liệu huấn luyện (`_extract_lines`):** Do `DocLayNet-base` gán nhãn theo từng dòng, inference gom `page.get_text("words")` theo cặp `(block_no, line_no)` sắp theo `word_no`, hợp nhất thành chuỗi text của cả dòng và bounding box bao quanh dòng đó.
- **Cửa sổ trượt chống mất dòng cuối trang (`max_length=512, stride=64, return_overflowing_tokens=True`):** Một trang báo 2 cột nhiều chữ thường vượt quá 512 subword tokens. Thay vì cắt bỏ (`truncation` thông thường), `tool_layoutlmv3.py` sinh nhiều cửa sổ chồng lấn (`stride = 64`), chạy suy luận từng cửa sổ một (loại `overflow_to_sample_mapping` trước khi đưa vào `model(**model_inputs)`), lấy dự đoán sub-token đầu tiên của mỗi `word_idx` và dùng `seen_word_idx` để **chống lặp** các dòng nằm trong vùng chồng lấn, đồng thời kiểm tra `len(seen_word_idx) == len(texts)` để đảm bảo **100% dòng trên trang đều được phủ**.

---

## 2.2. Hệ thống Heuristic Guardrails trong `ReaderAgent` ([`reader_agent.py`](../src/train_agent2_reader/reader_agent.py))

1. **Đặc trưng trang (`_extract_heuristic_features`):**
   - `has_text_layer = len(page.get_text("text").strip()) > 20`
   - `avg_block_count = len(page.get_text("blocks"))`
   - `image_area_ratio`: tổng diện tích ảnh nhúng chia diện tích trang, kẹp trong `[0.0, 1.0]`.
2. **Ngưỡng định tuyến (`_decide_tool`):**
   - `SIMPLE_LAYOUT_BLOCK_THRESHOLD = 15`: nếu có text layer, `avg_block_count <= 15` và `image_area_ratio < 0.1` → chọn ngay `alt_segmentation`.
3. **Ngưỡng tự kiểm tra (`_critique`):**
   - Từ chối ngay kết quả rỗng (`not blocks`) hoặc `avg_conf < MIN_ACCEPTABLE_CONFIDENCE` (`0.15`).
   - Trong chế độ cục bộ (`allow_remote = False`), kiểm tra từng block: text phải khác rỗng, `len(box) == 4`, mọi giá trị phải hữu hạn (`math.isfinite`), nằm trong kích thước trang `(0 <= x0 < x1 <= width + 1 and 0 <= y0 < y1 <= height + 1)`, và `0 <= confidence <= 1` nếu có. Vi phạm bất kỳ điều kiện nào → từ chối và chuyển sang tool dự phòng kế tiếp.

---

## 2.3. Tầng `PdfReader` Adapter: Xếp hạng Trang IDF & Bóc Bảng (`research_rag/`)

### Xếp hạng Trang bằng Lexical Preview + IDF ([`adapters.py`](../src/research_rag/adapters.py))
Trước khi chạy `ReaderAgent` (tốn chi phí OCR/LayoutLMv3), `PdfReader._read` đọc lướt text nhẹ trên từng trang ứng viên và tính điểm ưu tiên theo thứ tự:
1. Khớp tên bảng được hỏi trực tiếp trong truy vấn (`named_tables(question)` so với caption `Table N` / `Bảng N`).
2. Khớp mục `Abstract` nếu câu hỏi hỏi về mục tiêu/mục đích (`objective`, `aim`, `goal`, `mục tiêu`).
3. Điểm ưu tiên bằng chứng trực tiếp (`corpus_annotation_page_priority`, `corroborating_page_priority`, `explanation_page_priority`).
4. Tổng trọng số **IDF** các từ khóa truy vấn xuất hiện trên trang:
   $$w(t) = 1 + \ln\left(\frac{1 + N_{\text{pages}}}{1 + \text{df}(t)}\right)$$
   *(Trang scan trống text vẫn được giữ trong danh sách ứng viên ở các lượt đọc tiếp theo chứ không bao giờ bị loại bỏ nhầm là không liên quan.)*

### Trích xuất Bảng Có Đường kẻ Ngang & Tọa độ Kiểm toán
- **[`pdf_ruled_table.py`](../src/research_rag/pdf_ruled_table.py) (`ruled_numeric_rows`):** Bóc tách các hàng số từ bảng có đường kẻ ngang không có lưới dọc: tìm vùng quy tắc gắn duy nhất với caption (khoảng cách `gap <= 24 pt`, đồng nhất chiều ngang `± 1 pt`), phát hiện cột số thưa hoặc đầy đủ, tính tâm cột bằng **`median`** và ranh giới cột bằng trung điểm các tâm liên tiếp kết hợp **`bisect_right`**, đồng thời liên kết nhãn nhóm trên cùng (`group_rules`) xuống đúng cột lá.
- **[`pdf_cell_context.py`](../src/research_rag/pdf_cell_context.py) (`coordinate_chunks`):** Đọc chính xác từng ô dữ liệu theo bảng tọa độ đã đăng ký, xác thực tên bảng (`Table N`) và tính duy nhất của header cột trước khi phát sinh `SourceChunk`.

---

⬅️ [Chương 1: Kiến trúc 3 Công cụ & Self-Critique](./01_bai_toan_va_kien_truc_reader_agent.md) | ➡️ [Chương 3: Huấn luyện LayoutLMv3 trên DocLayNet](./03_huan_luyen_layoutlmv3_doclaynet.md)
