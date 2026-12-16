# Chương 3: Ma trận 6 Chế độ Thực thi & Chuẩn hóa Văn bản

Agent 2 cung cấp 6 lớp `*ReaderAgent` chuyên biệt cho từng chế độ vận hành trong [`src/modes/`](../src/modes/). Tất cả đều kế thừa `BaseAgent` và chia sẻ cùng chuẩn đầu ra `SourceUnit` thông qua `build_source_units_from_chunks` và `deduplicate_and_merge_source_units`.

---

## 3.1. Bảng So sánh 6 Chế độ Thực thi

| Chế độ | Lớp thực thi | Giới hạn chunk (`limit`) | Chiến lược Bảng & Bố cục | Làm sạch văn bản | Cơ chế Fallback |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`gpu_finetune`** | [`GPUFinetuneReaderAgent`](../src/modes/gpu_finetune/reader.py) | `14` | Gọi `POST /api/reader/layout` tới worker GPU 1 (tối đa `3` trang đầu). | Nguyên văn | Nếu remote tắt, lỗi, hoặc trả `extracted_tables` rỗng → quét tối đa `6` trang local (ưu tiên trang chứa `table`, `bảng`, `bleu`) qua `extract_table_or_equations_tool`, lấy tối đa `4` bảng. |
| **`gpu_max`** | [`GPUMaxReaderAgent`](../src/modes/gpu_max/reader.py) | `10` | Gọi `extract_local_tables_for_pages` (tối đa `3` trang đầu) trên `pdf_paths`. | Nguyên văn | Nếu `source_units` rỗng → parse trực tiếp tối đa `8` units đầu mỗi PDF. |
| **`gemini`** | [`GeminiReaderAgent`](../src/modes/gemini/reader.py) | `10` | Gọi `extract_local_tables_for_pages` (tối đa `3` trang đầu) trên `pdf_path`. | Nguyên văn | Nếu `source_units` rỗng → parse trực tiếp tối đa `8` units đầu mỗi PDF. |
| **`cpu_max`** | [`CPUMaxReaderAgent`](../src/modes/cpu_max/reader.py) | `None` *(toàn bộ)* | Duyệt toàn bộ `retrieved_docs` trên toàn bộ `pdf_paths`. | **`clean_source_text`** | Nếu `retrieved_docs` rỗng → gọi `parse_pdf_document` trên toàn bộ `pdf_paths` rồi chạy `clean_source_text`. |
| **`cpu_min`** | [`CPUMinReaderAgent`](../src/modes/cpu_min/reader.py) | Không cắt cứng | Đọc `retrieved_docs`, nếu có `pdf_path` và trang trúng thì trích bảng local. | **`sanitize_unit_text`** | Nếu `retrieved_docs` rỗng → dùng `load_or_parse_selected_pdf` / `extract_table_or_equations_tool` tại trang 1. |
| **`hybrid`** | [`HybridReaderAgent`](../src/modes/hybrid/reader.py) | Theo nhánh được chọn | Điều phối qua `model_gateway.get_hybrid_backend_chain(caps, stage="reader")` (**Zero Gemini**). | Theo nhánh được chọn | Nếu `gpu_finetune` không khả dụng, lỗi, hoặc trả rỗng → tự động lùi về `CPUMaxReaderAgent` ngoại tuyến 100%. |

---

## 3.2. Chuỗi Dự phòng Thích ứng của `HybridReaderAgent`

```mermaid
flowchart TD
    START["HybridReaderAgent.run(state)"] --> PROBE["probe_all_capabilities() + get_hybrid_backend_chain(stage='reader')"]
    PROBE --> CHK{"'gpu_finetune' trong backend_chain?"}
    CHK -->|"Có"| GPU["Gọi GPUFinetuneReaderAgent.run(state)"]
    GPU --> OK{"Có source_units & không lỗi?"}
    OK -->|"Có"| RET1["Trả kết quả GPUFinetune"]
    OK -->|"Không / Exception"| CPU["Fallback sang CPUMaxReaderAgent.run(state) — 100% Offline"]
    CHK -->|"Không"| CPU
    CPU --> RET2["Trả kết quả CPUMax (đã clean_source_text + dedup provenance)"]
```

---

## 3.3. Chuẩn hóa Văn bản Tiếng Việt Chuyên sâu (`clean_source_text` vs `sanitize_unit_text`)

Hàm [`clean_source_text`](../src/modes/cpu_max/reader.py#L21-L44) trong `CPUMaxReaderAgent` xử lý lỗi tách chữ/HTML từ PDF tiếng Việt theo 5 bước mà vẫn bảo toàn định danh mã nguồn và URL:

1. **Gỡ thẻ HTML:** Chuyển `<br>`, `<br/>` thành dấu cách và xóa thẻ `<...>`.
2. **Làm sạch dấu `_` bọc từ Markdown:** Dùng `(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])` để gỡ `_` ở rìa từ nhưng giữ nguyên `snake_case` (ví dụ `proxy_pass`).
3. **Tách từ dính chữ thường–hoa tiếng Việt:** Áp dụng `([à-ỹ])([A-ZĐ])` và `([a-z])([Đ])` để tách `ThủĐô` → `Thủ Đô` hoặc `báoĐiện` → `báo Điện`, trong khi cố ý giữ nguyên các định danh `camelCase` tiếng Anh (như `generateHosts`). *(Lưu ý: chữ thường ASCII không dấu đứng trước chữ hoa khác `Đ` không bị tách nhằm tránh phá hỏng tên hàm/biến.)*
4. **Tách chữ dính sau dấu câu:** Chèn dấu cách sau `.`, `,`, `;`, `:` khi dính chữ cái liền sau, có ngoại lệ bảo vệ URL (`http://`, `https://`), cổng (`:8080`), tên miền (`.org`) và đuôi tệp (`.conf`).
5. **Chuẩn hóa khoảng trắng:** Gom `[ \t]+` về 1 khoảng trắng và `.strip()`.

Ở chế độ nhẹ, [`sanitize_unit_text`](../src/modes/cpu_min/reader.py#L21-L28) trong `CPUMinReaderAgent` chỉ gỡ `<br>`, thẻ HTML và gom khoảng trắng để tối ưu tốc độ trên CPU.

---

⬅️ [Chương 2: Phân tích PDF & Đa phương thức](./02_pdf_and_multimodal_parsing.md) | ➡️ [Chương 4: Huấn luyện LayoutLMv3 & Đặc tả Triển khai](./04_model_training_and_serving.md)
