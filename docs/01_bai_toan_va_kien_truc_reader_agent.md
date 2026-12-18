# Chương 1: Bài toán Nghiên cứu, Kiến trúc 3 Công cụ & Vòng lặp Self-Critique (`ReaderAgent`)

---

## 1.1. Bối cảnh & Yêu cầu Thiết kế của Agent 2

Trong hệ thống Multi-Agent Research RAG, **Agent 2 (Document Layout Reader)** là cửa ngõ đọc hiểu tài liệu PDF, đứng trước các tác tử suy luận (`Summarizer`, `Fact-Checker`, `Writer`). Khác với cách đọc một công cụ duy nhất, tài liệu khoa học thực tế có ba hình thái rất khác nhau:
1. **PDF kỹ thuật số bố cục đơn giản** (1 cột, thuần text): dùng PyMuPDF đọc trực tiếp cho tốc độ cao và độ chính xác text tuyệt đối (`confidence = 1.0`).
2. **PDF bản scan / ảnh thuần** (không có lớp text số): phải render ảnh trang và dùng OCR (Tesseract) để trích văn bản theo từng đoạn kèm độ tin cậy.
3. **PDF học thuật phức tạp** (2 cột, bảng biểu, tiêu đề, công thức đan xen): cần mô hình phân loại bố cục 2D (`LayoutLMv3`) gắn nhãn cấu trúc và xử lý tràn ngữ cảnh qua cửa sổ trượt.

Vì vậy, Agent 2 của nhánh `final/agent/2/tng` (nguồn `tricong142/multi-agent-research-rag`) được thiết kế theo kiến trúc **Multi-Tool Dispatcher + Self-Critique Loop**, kết hợp **Heuristic Guardrails** (luật tất định chạy cục bộ, 0 chi phí) với **LLM Chain-of-Thought** tùy chọn (`allow_remote=True`, Google Gemini) và tích hợp vào pipeline RAG qua lớp adapter **`PdfReader`**.

---

## 1.2. Kiến trúc Tổng thể: `ReaderAgent` & `PdfReader` Adapter

```mermaid
flowchart LR
    PDF["Tệp PDF + Question"] --> AD["PdfReader Adapter (IDF Page Ranking + Table Boost)"]
    AD -->|"Chọn trang theo budget"| RA["ReaderAgent.process_page(pdf_path, page_no)"]
    RA --> FEAT["1. Trích đặc trưng Heuristic (has_text_layer, avg_block_count, image_area_ratio)"]
    FEAT --> ROUTE{"2. Định tuyến: Guardrails trước -> Gemini CoT (nếu allow_remote)"}
    ROUTE -->|"alt_segmentation"| T1["PyMuPDF Blocks"]
    ROUTE -->|"ocr_fallback"| T2["Tesseract OCR (Paragraphs)"]
    ROUTE -->|"layoutlmv3"| T3["LayoutLMv3 Line-Level + Sliding Window"]
    T1 & T2 & T3 --> CRIT{"3. Self-Critique (Guardrails -> Gemini Critique, max 3 vòng)"}
    CRIT -->|"Không đạt & còn fallback"| ROUTE
    CRIT -->|"Đạt"| OUT["ExtractedBlock[] -> SourceChunk[] (kèm bảng ruled/registered)"]
```

---

## 1.3. Chuẩn Giao tiếp Dữ liệu: `ExtractedBlock` & `SourceChunk`

### A. Định dạng nội bộ giữa 3 công cụ: `ExtractedBlock` ([`common_schema.py`](../src/train_agent2_reader/tools/common_schema.py))
Cả 3 công cụ (`alt_segmentation`, `ocr_fallback`, `layoutlmv3`) đều trả về danh sách `ExtractedBlock` thống nhất:

| Trường | Kiểu | Ý nghĩa |
| :--- | :--- | :--- |
| `page_no` | `int` | Chỉ số trang 0-based trong PDF (`0, 1, 2...`). |
| `text` | `str` | Văn bản của block hoặc dòng đã trích xuất. |
| `bbox` | `List[float]` | Tọa độ `[x0, y0, x1, y1]` theo hệ point PDF gốc (`72 DPI`). |
| `label` | `Optional[str]` | Nhãn cấu trúc 11 lớp DocLayNet *(chỉ `tool_layoutlmv3` gán nhãn này)*. |
| `confidence` | `Optional[float]` | Độ tin cậy `[0.0, 1.0]` (`1.0` với text layer PyMuPDF, trung bình từ với OCR, `softmax` với LayoutLMv3). |
| `source_tool` | `str` | Tên công cụ đã sinh block (`alt_segmentation`, `ocr_fallback`, `layoutlmv3`). |

### B. Định dạng đầu ra cho RAG Pipeline: `SourceChunk` ([`adapters.py`](../src/research_rag/adapters.py) & [`state.py`](../src/research_rag/state.py))
`PdfReader` chuyển đổi `ExtractedBlock` (cắt theo `max_chunk_chars = 2000`, mặc định `max_pages = 20`) cùng các bảng trích xuất thành danh sách `SourceChunk`:
- `doc_id` / `source_id`: định danh truy vết dạng `pdf:{document_hash}:p{page_no}:b{block_no}:c{part_no}` (trong đó `document_hash` là 16 ký tự đầu SHA-256 của file PDF gốc).
- `metadata`: `{"page_no", "bbox", "label", "source_tool"}` phục vụ kiểm chứng ngược về đúng vị trí trên trang PDF.

---

## 1.4. Hai Chế độ Vận hành: Cục bộ Mặc định vs Điều phối Từ xa

1. **Chế độ Cục bộ An toàn (`allow_remote = False` — Mặc định sản xuất):**
   - Không bao giờ gọi Gemini API (không cần API key, không tốn quota/chi phí).
   - Trang không có text layer (`<= 20` ký tự) → đi thẳng `ocr_fallback`.
   - Trang có text layer → đi thẳng `alt_segmentation`; nếu trả rỗng hoặc lỗi, fallback 1 lần sang `ocr_fallback`.
   - Mọi block trích ra đều qua bộ kiểm tra biên nghiêm ngặt (*local extraction guards*).
2. **Chế độ Cộng tác LLM (`allow_remote = True` — Opt-in / Diagnostics):**
   - Heuristic Guardrails lọc trước các trường hợp rõ ràng (`<= 15` block và `< 10%` diện tích ảnh → `alt_segmentation`; không có text → `ocr_fallback`).
   - Chỉ các trang **mơ hồ** mới gọi **Gemini Router** (`reader_policy.py`) để quyết định dùng `layoutlmv3`, `ocr_fallback` hay `alt_segmentation` kèm giải thích Chain-of-Thought, và dùng **Gemini Critique** đánh giá lại kết quả (tối đa `MAX_RETRIES = 3` vòng).

---

⬅️ [Trang chủ Dự án](../README.md) | ➡️ [Chương 2: Thuật toán Trích xuất & Kiểm soát Lỗi](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)
