# Agent 2 — Document Layout Reader (`final/agent/2/tng`)

> **Báo cáo giới hạn 2 mặt giấy A4** (Word: *Times New Roman 12 pt*, giãn dòng `1.15`, lề `2.0–2.5 cm`; LaTeX: `11 pt`).

---

## MẶT 1 — Kiến trúc 3 Công cụ, Vòng lặp Self-Critique & Tích hợp RAG

### 1. Vai trò & Kiến trúc Tổng thể của `ReaderAgent`

Trong hệ thống Multi-Agent Research RAG, **Agent 2 (Document Layout Reader)** đảm nhiệm bước bóc tách cấu trúc tài liệu PDF đầu vào thành các khối bằng chứng có tọa độ phục vụ tầng suy luận và kiểm chứng. Do tài liệu thực tế bao gồm cả PDF văn bản đơn giản, PDF bản scan thuần ảnh và bài báo khoa học đa cột có bảng biểu phức tạp, Agent 2 được thiết kế theo mô hình **Multi-Tool Dispatcher + Self-Critique Loop** (`ReaderAgent`), hợp nhất **3 công cụ trích xuất** dưới cùng một lược đồ dữ liệu `ExtractedBlock(page_no, text, bbox, label, confidence, source_tool)`:

1. **`alt_segmentation` (PyMuPDF):** Đọc trực tiếp lớp văn bản số cho tài liệu sạch (`confidence = 1.0`).
2. **`ocr_fallback` (Tesseract OCR):** Render ảnh trang (`200 DPI`) và gom từ theo `(block_num, par_num)` thành đoạn văn bản giữ nguyên tọa độ gốc.
3. **`layoutlmv3` (`LayoutLMv3Tool`):** Gom từ cấp độ dòng `(block_no, line_no)`, kết hợp ảnh trang để phân loại 11 nhãn bố cục DocLayNet bằng cửa sổ trượt **`max_length = 512, stride = 64`** (`return_overflowing_tokens = True`), khử trùng lặp qua `seen_word_idx` để không mất dòng cuối trang.

Kiến trúc điều phối hai tầng kết hợp lớp adapter **`PdfReader`** được minh họa trong **Hình 1**.

```mermaid
flowchart LR
    PDF["PDF + Question"] --> AD["PdfReader Adapter (IDF Page Ranking + Table Boost)"]
    AD --> RA["ReaderAgent.process_page(pdf_path, page_no)"]
    RA --> FT["Đặc trưng Heuristic (text layer, block count, image ratio)"]
    FT --> RT{"Định tuyến: Guardrails -> Gemini CoT (nếu allow_remote)"}
    RT -->|"alt_segmentation / ocr_fallback / layoutlmv3"| EX["Trích xuất ExtractedBlock[]"]
    EX --> CR{"Self-Critique (Guardrails -> Gemini, max 3 vòng)"}
    CR -->|"Lỗi & còn fallback"| RT
    CR -->|"Đạt"| OUT["SourceChunk[] (kèm bảng ruled/registered)"]
```

*Hình 1: Kiến trúc điều phối 3 công cụ, vòng lặp tự kiểm tra (Self-Critique) và lớp adapter `PdfReader`.*

---

### 2. Cơ chế Định tuyến Hybrid, Guardrails & Adapter `PdfReader`

Luồng xử lý tài liệu kết hợp quy tắc tất định cục bộ (chi phí bằng 0) với suy luận LLM tùy chọn:

- **Chế độ Cục bộ Mặc định (`allow_remote = False`):** Trang thiếu text layer (`<= 20` ký tự) đi thẳng sang `ocr_fallback`; trang có text layer đi thẳng `alt_segmentation` (fallback sang OCR nếu rỗng/lỗi). Bộ **Heuristic Guardrails** kiểm tra chặt độ tin cậy tối thiểu (`MIN_ACCEPTABLE_CONFIDENCE = 0.15`), tính hữu hạn (`math.isfinite`) và biên hộp bao `(0 <= x0 < x1 <= width + 1)` — từ chối mọi block lỗi theo nguyên tắc *fail-closed*.
- **Chế độ Cộng tác LLM (`allow_remote = True`):** Guardrails xử lý nhanh các trang đơn giản (`avg_block_count <= 15` và `image_area_ratio < 0.1`), chỉ chuyển các trang mơ hồ sang **Gemini Router / Critique** (`reader_policy.py`), với chuỗi dự phòng tối đa `MAX_RETRIES = 3` (`alt_segmentation → ocr_fallback → layoutlmv3`).
- **Tích hợp RAG qua `PdfReader` (`adapters.py`):** Dùng **Lexical Preview + trọng số IDF** kết hợp regex nhận diện caption bảng (`Table N` / `Bảng N`) và `Abstract` để xếp hạng trang ưu tiên; đồng thời bóc tách hàng số từ bảng có đường kẻ ngang không lưới dọc (`pdf_ruled_table.py`, tách cột bằng `median` và `bisect_right`) và chuyển thành `SourceChunk` gắn định danh `pdf:{hash}:p{page}:b{block}:c{part}`.

---

<!-- PAGE BREAK: Mặt 2 -->

## MẶT 2 — Huấn luyện `LayoutLMv3`, Chính sách An toàn & Kiểm chứng

### 3. Quy trình Huấn luyện `LayoutLMv3-base` trên `DocLayNet-base`

Mô hình phân loại cấu trúc trang được tinh chỉnh từ **`microsoft/layoutlmv3-base`** (`LayoutLMv3ForTokenClassification`, **11 nhãn DocLayNet**: `Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title`) qua quy trình 3 giai đoạn trên Kaggle T4 (`16 GB` VRAM):

1. **Khám phá & Nạp Parquet (`00_inspect_doclaynet.py`):** Truy xuất trực tiếp nhánh **`refs/convert/parquet`** của `pierreguillou/DocLayNet-base` để tránh lỗi loading script cũ bị chặn trong `datasets`.
2. **Chuẩn hóa Hệ Tọa độ Gốc (`01_process_doclaynet.py`):** Khắc phục sai lệch hệ tọa độ quan trọng: ảnh COCO đi kèm có kích thước `1025 × 1025`, nhưng tọa độ `bboxes_line` đo trên **`(original_width, original_height)`** của trang PDF gốc. Dữ liệu chọn cấp dòng **`bboxes_line`** để khớp hoàn toàn với bước inference line-level.
3. **Phòng thủ Kép & Huấn luyện (`01_train_layoutlmv3.py`):** Áp dụng **double-defense clamping** hộp bao về `[0, 1000]` cả trước và sau `LayoutLMv3Processor` nhằm triệt tiêu lỗi `CUDA ScatterGatherKernel out of bounds` trong bảng embedding 1024 phần tử. Các siêu tham số tối ưu cho T4 được tổng hợp trong **Bảng 1**.

| Tham số huấn luyện | Giá trị cấu hình (`01_train_layoutlmv3.py`) |
| :--- | :--- |
| **Mô hình & Đầu vào** | `microsoft/layoutlmv3-base`, `apply_ocr = False`, `MAX_LENGTH = 512` |
| **Lô & Tích lũy** | `PER_DEVICE_BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 4` (Batch hiệu dụng = `16` / `32`) |
| **Tối ưu & Độ chính xác** | `NUM_EPOCHS = 5`, `LEARNING_RATE = 2e-5`, `warmup_steps = 10%` tổng bước, **`fp16 = True`** |
| **Tiêu chí chọn lọc** | `compute_metrics_fn` (Accuracy, Macro P/R/F1 bỏ `-100`), lưu checkpoint tốt nhất theo **`f1`** + `label_map.json` |

*Bảng 1: Cấu hình huấn luyện `LayoutLMv3` trên tập `DocLayNet-base` tối ưu cho Kaggle Tesla T4 16GB.*

---

### 4. Chính sách An toàn API & Kiểm soát Dự phòng

Khi bật chế độ từ xa (`allow_remote = True`), [`reader_policy.py`](../src/train_agent2_reader/reader_policy.py) sử dụng SDK `google-genai` kèm lược đồ **Pydantic** (`RouterDecision`, `CritiqueDecision`) và kiểm soát transport qua 5 giới hạn chặt chẽ (**Bảng 2**).

| Cơ chế bảo vệ | Giá trị / Quy tắc áp dụng |
| :--- | :--- |
| **Quyền sở hữu Retry** | `sdk_attempts = 1` trong `genai.Client`, `max_attempts = 3` trong `reader_policy` (tránh nhân bội số lần gọi) |
| **Timeout & Ngân sách** | `request_timeout_seconds = 30.0s` mỗi phase; `call_budget_seconds = 240.0s` mỗi logical call (ném `ReaderApiBudgetExceeded` nếu trễ) |
| **Điều tiết & Backoff** | Pacing chia sẻ lock (`GEMINI_REQUEST_INTERVAL_SECONDS`); thử lại `408, 429, 500, 502, 503, 504` (`1s → 4s` hoặc `Retry-After`) |
| **Dừng lỗi & Bảo mật** | Dừng ngay ở `400, 401, 403, 404`; lọc `safe_error_details` theo allowlist để không rò rỉ API key/identity trong log |

*Bảng 2: Chính sách an toàn giao tiếp API và chống rò rỉ thông tin nhạy cảm.*

---

### 5. Đánh giá, Kiểm chứng & Hướng Phát triển

- **Khung đánh giá hai tầng:** [`eval_reader.py`](../src/train_agent2_reader/eval_reader.py) đo **Router Accuracy** (độ chính xác chọn công cụ đầu) và **Critique Recovery Rate** (tỷ lệ tự sửa lỗi); [`reader_reliability.py`](../src/research_rag/evaluation/reader_reliability.py) kiểm tra độ phủ trích dẫn (`overall_exact_span_rate`, `mean_token_recall`), tuân thủ ngân sách API và cho phép phát lại chống giả mạo (`replay_diagnostic`).
- **Kết quả kiểm thử tự động (`pytest`):** Toàn bộ **`31/31` test cases (`23` subtests)** chạy ngoại tuyến đạt **100% pass**, xác minh trọn vẹn cửa sổ trượt `stride = 64` không sót dòng cuối, chế độ local + Guardrails + fallback OCR, toàn bộ chính sách retry/budget/redaction qua `httpx.MockTransport` và cổng `replay_diagnostic`.
- **Thực trạng & Ba hướng nâng cấp trọng tâm:**
  1. **Huấn luyện & đo kiểm end-to-end trên `DocLayNet-base`:** Chạy trọn pipeline `00 → 01` trên Kaggle T4 để xuất trọng số `layoutlmv3_doclaynet_model` và đo `eval_reader.py` trên tập PDF đa bố cục có gán nhãn độc lập.
  2. **Mở rộng OCR đa ngôn ngữ (Tiếng Việt):** Bổ sung ngôn ngữ `vie+eng` trong `tool_ocr_fallback.py` (hiện mặc định `eng` của Tesseract).
  3. **Tích hợp `LayoutLMv3` cục bộ vào nhánh fallback `allow_remote = False`:** Giảm phụ thuộc vào endpoint Gemini khi mạng gặp lỗi tạm thời (như `HTTP 503` ghi nhận ở các lượt probe từ xa).
