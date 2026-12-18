# Chương 2: Thuật toán Trích xuất, Cửa sổ Trượt, Guardrails & Bảng Biểu

> [!IMPORTANT]
> **3 điểm kỹ thuật sáng giá nhất trong chương này:**
> 1. **Gom dòng + Cửa sổ trượt `stride = 64`:** Giúp `LayoutLMv3` không bị cắt mất các dòng cuối trên những trang bài báo 2 cột quá dài (> 512 tokens), và không bị nhận lặp dòng ở đoạn giao nhau.
> 2. **Gom đoạn OCR thông minh:** Thay vì trả từng từ rời rạc từ Tesseract, hệ thống gom các từ thành đoạn hoàn chỉnh và quy đổi ngược tọa độ về đúng điểm ảnh trang PDF gốc.
> 3. **Bộ lọc Guardrails nghiêm ngặt:** Chặn sạch các kết quả OCR rác (chữ rỗng, điểm tin cậy `< 0.15`, tọa độ âm/NaN/vượt khổ trang).

---

## 1. Bên trong 3 Công cụ Trích xuất (`src/train_agent2_reader/tools/`)

### Công cụ 1 — PyMuPDF ([`tool_alt_segmentation.py`](../src/train_agent2_reader/tools/tool_alt_segmentation.py))
- Đọc thẳng các khối chữ có sẵn trong lớp văn bản số của PDF (`page.get_text("blocks")`), gán luôn độ tin cậy `1.0` vì chữ lấy trực tiếp từ file gốc chứ không qua nhận dạng ảnh.
- Cung cấp hàm kiểm tra nhanh `has_native_text_layer` (đọc lướt tối đa `20` ký tự để biết ngay đây là PDF chữ số hay PDF scan).

### Công cụ 2 — Tesseract OCR ([`tool_ocr_fallback.py`](../src/train_agent2_reader/tools/tool_ocr_fallback.py))
- Render trang PDF thành ảnh PNG ở độ phân giải **`200 DPI`**, rồi gọi `pytesseract.image_to_data` với giới hạn thời gian **`60` giây**.
- **Gom từ thành đoạn:** Các từ có cùng `(block_num, par_num)` được ghép lại thành 1 đoạn văn bản có nghĩa, khung tọa độ được mở rộng để bao trọn cả đoạn và quy đổi ngược về hệ `72 DPI` của PDF gốc (`scale = 72 / dpi`), kèm điểm tin cậy trung bình.
- Nếu máy chưa cài phần mềm Tesseract, hệ thống báo thẳng lỗi `TesseractNotFoundError` thay vì im lặng trả rỗng.

### Công cụ 3 — LayoutLMv3 Cấp Dòng & Cửa sổ Trượt ([`tool_layoutlmv3.py`](../src/train_agent2_reader/tools/tool_layoutlmv3.py))

```mermaid
flowchart LR
    W["Tách từng từ trên trang PDF"] --> L["Gom thành từng dòng theo vị trí"]
    IMG["Chụp ảnh trang ở 150 DPI"] --> P["Cắt nhiều cửa sổ trượt tối đa 512 token với bước trượt 64"]
    L --> P
    P --> RUN["Chạy LayoutLMv3 lấy nhãn 11 lớp và độ tự tin"]
    RUN --> DEDUP["Lọc trùng dòng giao nhau bằng danh sách đã thấy"]
    DEDUP --> VER{"Đã phủ 100 phần trăm số dòng chưa?"}
    VER -->|"Đủ"| OUT["Trả về danh sách ExtractedBlock sạch"]
    VER -->|"Thiếu"| ERR["Báo lỗi ngay để tránh mất dữ liệu cuối trang"]

    classDef step fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    classDef check fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef out fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef err fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class W,IMG,L,P,RUN,DEDUP step
    class VER check
    class OUT out
    class ERR err
```

- **Tại sao phải gom thành từng dòng (`_extract_lines`)?** Vì tập huấn luyện `DocLayNet-base` đánh nhãn theo từng **dòng** chứ không phải từng **từ**. Gom từ trên PDF theo `(block_no, line_no)` giúp đầu vào lúc chạy khớp hoàn toàn với lúc học.
- **Tại sao cần cửa sổ trượt (`max_length = 512`, `stride = 64`)?** Nếu một trang 2 cột dài hơn 512 token mà chỉ cắt bỏ phần thừa, toàn bộ đoạn văn ở cuối cột phải sẽ biến mất. Nhờ `return_overflowing_tokens = True` kết hợp `seen_word_idx`, mô hình đọc hết nhiều cửa sổ gối đầu nhau mà mỗi dòng vẫn chỉ xuất hiện đúng 1 lần.

---

## 2. Luật Guardrails Chặn Lỗi & Rác ([`reader_agent.py`](../src/train_agent2_reader/reader_agent.py))

Trước và sau khi chạy công cụ, `ReaderAgent` kiểm tra tự động qua 3 nhóm ngưỡng:
- **Ngưỡng nhận diện trang đơn giản:** Có text layer, tổng số khối `≤ 15` (`SIMPLE_LAYOUT_BLOCK_THRESHOLD`), và diện tích ảnh chiếm dưới `10%` trang (`image_area_ratio < 0.1`).
- **Ngưỡng chặn kết quả kém (`_critique`):** Loại bỏ ngay nếu không trích được khối nào hoặc điểm tin cậy trung bình dưới **`0.15`** (`MIN_ACCEPTABLE_CONFIDENCE`).
- **Kiểm tra hình học cục bộ (`allow_remote = False`):** Từ chối bất kỳ khối nào có chữ rỗng, tọa độ không phải số hữu hạn (`NaN`/`Inf`), tọa độ ngược hoặc vọt ra ngoài kích thước trang (`x1 > width + 1` hoặc `y1 > height + 1`).

---

## 3. Xếp hạng Trang Bằng IDF & Bóc Bảng Kẻ Ngang (`research_rag/`)

### Chọn trang thông minh trong `PdfReader` ([`adapters.py`](../src/research_rag/adapters.py))
Với một tài liệu dài, đọc OCR hay LayoutLMv3 hết mọi trang sẽ rất chậm. `PdfReader` đọc lướt lớp text nhẹ trên từng trang và xếp hạng trang cần đọc trước theo 4 cấp ưu tiên:
1. Trang có tiêu đề bảng khớp tên bảng trong câu hỏi (ví dụ hỏi `Table 2` / `Bảng 2`).
2. Trang chứa mục `Abstract` nếu câu hỏi hỏi về mục tiêu bài báo.
3. Trang khớp các dấu hiệu bằng chứng trực tiếp (`corpus_annotation`, `corroborating`, `explanation`).
4. Tổng trọng số **IDF** các từ khóa truy vấn xuất hiện trên trang (những từ khóa hiếm xuất hiện ở ít trang được cộng điểm cao hơn). *(Trang scan chưa có text vẫn được giữ làm ứng viên để đọc ở các lượt tiếp theo).*

### Bóc tách bảng có đường kẻ ngang không lưới dọc ([`pdf_ruled_table.py`](../src/research_rag/pdf_ruled_table.py) & [`pdf_cell_context.py`](../src/research_rag/pdf_cell_context.py))
- Khi câu hỏi nhắc tới bảng cụ thể, `ruled_numeric_rows` tìm vùng bảng có đường kẻ ngang gắn duy nhất với tiêu đề `Table N` (khoảng cách `≤ 24 pt`), tính tâm từng cột số bằng **trung vị (`median`)**, chia ranh giới cột bằng trung điểm kết hợp tìm kiếm nhị phân **`bisect_right`**, và nối nhãn tiêu đề nhóm phía trên xuống đúng cột số bên dưới.
- Ngoài ra, `coordinate_chunks` cho phép đọc trực tiếp từng ô dữ liệu theo tọa độ đã đăng ký và kiểm định trước (`Table N`, kiểm tra tiêu đề cột không trùng lặp).

---

⬅️ [Chương 1: Kiến trúc 3 Công cụ & Self-Critique](./01_bai_toan_va_kien_truc_reader_agent.md) | ➡️ [Chương 3: Huấn luyện LayoutLMv3 trên DocLayNet](./03_huan_luyen_layoutlmv3_doclaynet.md)
