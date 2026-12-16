# Chương 4: Ma trận Thực thi của Agent 2 trên 6 Chế độ Vận hành

Hệ thống hỗ trợ 6 chế độ thực thi chính thức (`gpu_finetune`, `gpu_max`, `gemini`, `cpu_max`, `cpu_min`, `hybrid`), trong đó mỗi chế độ có một lớp `*ReaderAgent` riêng trong [`src/modes/`](../src/modes/) nhưng đều kế thừa `BaseAgent` và chia sẻ lõi `build_source_units_from_chunks`, `deduplicate_and_merge_source_units`.

---

## 4.1. Bảng So sánh Toàn diện 6 Biến thể Reader

| Chế độ | Lớp & Đường dẫn | Giới hạn Chunk (`limit`) | Chiến lược Trích bảng & Bố cục | Làm sạch Văn bản (`text_cleaner`) | Hành vi Fallback khi không có chunk / worker |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gpu_finetune`** | [`GPUFinetuneReaderAgent`](../src/modes/gpu_finetune/reader.py) | `14` | Gọi `POST /api/reader/layout` tới LayoutLMv3 (`REMOTE_INFERENCE_URL`, tối đa `3` trang đầu). | Nguyên văn từ chunk/bảng | Nếu remote tắt, lỗi, hoặc trả `extracted_tables` rỗng → quét cục bộ tối đa `6` trang (ưu tiên trang chứa từ khóa `table`, `bảng`, `bleu`) qua `extract_table_or_equations_tool`, giữ tối đa `4` bảng. |
| **`gpu_max`** | [`GPUMaxReaderAgent`](../src/modes/gpu_max/reader.py) | `10` | Gọi `extract_local_tables_for_pages` (tối đa `3` trang đầu) trên `pdf_paths`. | Nguyên văn | Nếu chưa có `source_units`, gọi `parse_pdf_document` lấy tối đa `8` units đầu mỗi PDF. |
| **`gemini`** | [`GeminiReaderAgent`](../src/modes/gemini/reader.py) | `10` | Gọi `extract_local_tables_for_pages` (tối đa `3` trang đầu) trên `pdf_path`. | Nguyên văn | Nếu chưa có `source_units`, fallback `parse_pdf_document` lấy tối đa `8` units đầu mỗi PDF. |
| **`cpu_max`** | [`CPUMaxReaderAgent`](../src/modes/cpu_max/reader.py) | `None` *(lấy toàn bộ)* | Đọc sạch toàn bộ `retrieved_docs` trên toàn bộ `pdf_paths`. | **`clean_source_text`** (làm sạch sâu tiếng Việt + tách từ dính) | Nếu `retrieved_docs` rỗng, parse trực tiếp toàn bộ PDF qua `parse_pdf_document` rồi áp dụng `clean_source_text`. |
| **`cpu_min`** | [`CPUMinReaderAgent`](../src/modes/cpu_min/reader.py) | Không cắt cứng | Đọc `retrieved_docs`, nếu có `pdf_path` và trang trúng trích thêm bảng local. | **`sanitize_unit_text`** (gỡ `<br>`, HTML tags, khoảng trắng thừa) | Nếu `retrieved_docs` rỗng, dùng `load_or_parse_selected_pdf` / `extract_table_or_equations_tool` cho trang 1. |
| **`hybrid`** | [`HybridReaderAgent`](../src/modes/hybrid/reader.py) | Kế thừa nhánh được chọn | Điều phối qua `model_gateway.get_hybrid_backend_chain(caps, stage="reader")` (**Zero Gemini**). | Kế thừa `gpu_finetune` hoặc `cpu_max` | Nếu `gpu_finetune` không khả dụng, lỗi, hoặc trả rỗng → tự động chuyển về `CPUMaxReaderAgent` 100% offline. |

---

## 4.2. Chuỗi Dự phòng Thích ứng trong `HybridReaderAgent`

[`HybridReaderAgent`](../src/modes/hybrid/reader.py) sử dụng `probe_all_capabilities()` và `model_gateway.get_hybrid_backend_chain(caps, stage="reader")` để quyết định đường chạy tối ưu mà **không bao giờ gọi Gemini** (Zero Gemini cho tầng đọc PDF cục bộ):

```mermaid
flowchart TD
    START["HybridReaderAgent.run(state)"] --> PROBE["probe_all_capabilities() + get_hybrid_backend_chain(stage='reader')"]
    PROBE --> CHK{"'gpu_finetune' trong backend_chain?"}
    CHK -->|"Có"| GPU["Gọi GPUFinetuneReaderAgent.run(state)"]
    GPU --> OK{"Có source_units & không exception?"}
    OK -->|"Có"| RET1["Trả kết quả GPUFinetune (có fallback bảng local bên trong)"]
    OK -->|"Không / Lỗi"| CPU["Fallback sang CPUMaxReaderAgent.run(state) — 100% Offline PyMuPDF"]
    CHK -->|"Không"| CPU
    CPU --> RET2["Trả kết quả CPUMax (đã clean_source_text + dedup provenance)"]
```

---

## 4.3. Thuật toán Làm sạch Văn bản Chuyên sâu (`clean_source_text`)

Khi PDF tiếng Việt được trích xuất bằng PyMuPDF hoặc OCR, rất hay phát sinh lỗi dính chữ hoa–thường (ví dụ `"BáoThủ"`, `"trênĐường"`) hoặc thẻ `<br>` sót lại từ bảng Markdown. Hàm [`clean_source_text`](../src/modes/cpu_max/reader.py#L21-L44) trong `CPUMaxReaderAgent` xử lý theo 5 bước cẩn trọng để **không phá hỏng mã nguồn kỹ thuật**:

1. **Gỡ thẻ HTML:** Chuyển `<br>`, `<br/>` thành dấu cách và xóa thẻ `<...>`.
2. **Làm sạch dấu gạch dưới Markdown bọc từ:** Gỡ `_` ở rìa từ (như `_Báo Thủ đô_`), nhưng dùng lookaround `(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])` để **bảo toàn `snake_case`** trong code/cấu hình (như `proxy_pass`, `worker_connections`).
3. **Tách từ dính chữ thường–hoa tiếng Việt:** Áp dụng `([à-ỹ])([A-ZĐ])` và `([a-z])([Đ])` để tách `ThủĐô` → `Thủ Đô` hoặc `báoĐiện` → `báo Điện` mà **vẫn bảo toàn `camelCase` tiếng Anh** của định danh code (như `generateHosts`). *(Lưu ý từ kiểm thử thực tế: khi chữ thường đứng trước thuộc ASCII không dấu và chữ hoa kế tiếp không phải `Đ`, ví dụ `BáoThủ`, regex cố ý không tách để tránh làm hỏng `camelCase`.)*
4. **Tách từ dính sau dấu câu:** Sửa dấu `.`, `,`, `;`, `:` bị dính chữ cái đứng sau, có ngoại lệ negative lookbehind `(?<!http)(?<!https)` trước `:` và yêu cầu chữ hoa sau dấu `.` để **bảo toàn đuôi file (`.conf`), tên miền (`.org`), URL (`http://...`), cổng (`:8080`) và số thập phân**.
5. **Chuẩn hóa khoảng trắng:** Gom `[ \t]+` về 1 dấu cách và `.strip()`.

Trong khi đó, [`sanitize_unit_text`](../src/modes/cpu_min/reader.py#L21-L28) ở chế độ `cpu_min` chỉ thực hiện bước rút gọn nhẹ (gỡ `<br>`, HTML tag và khoảng trắng thừa) để giữ chi phí CPU tối thiểu.

---

⬅️ [Chương 3: Hệ sinh thái Bảng & Hình ảnh](./03_he_sinh_thai_bang_hinh_anh.md) | ➡️ [Chương 5: Huấn luyện Vòng 1 — LayoutLMv3 & DocLayNet](./05_huan_luyen_vong_1_layoutlmv3.md)
