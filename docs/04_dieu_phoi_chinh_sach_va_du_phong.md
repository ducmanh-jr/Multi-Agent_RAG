# Chương 4: Điều phối Chính sách Gemini API & Cơ chế Dự phòng Bền vững

---

## 4.1. Kiến trúc An toàn Giao tiếp LLM ([`reader_policy.py`](../src/train_agent2_reader/reader_policy.py))

Khi chế độ `allow_remote = True` được bật cho các trang mơ hồ, Agent 2 sử dụng SDK chính thức **`google-genai`** (thay thế cho `google-generativeai` đã lỗi thời) kết hợp **Structured Outputs (Pydantic)** cho 2 vai trò:
- **`RouterDecision`:** Chọn `chosen_tool` ∈ `{alt_segmentation, ocr_fallback, layoutlmv3}` kèm `reasoning` và `confidence`.
- **`CritiqueDecision`:** Đánh giá chất lượng văn bản trích xuất (`is_acceptable`, `issues`, `suggested_action` ∈ `{accept, retry_with_ocr_fallback, retry_with_layoutlmv3, retry_with_alt_segmentation, fail}`).

### 5 Lớp Bảo vệ Vận hành trong `request_policy()`
Để tránh vòng lặp vô hạn, tràn hạn mức API hoặc lộ API key trong log, `reader_policy.py` áp đặt kỷ luật vận hành nghiêm ngặt:

| Quy tắc / Tham số | Giá trị cấu hình | Ý nghĩa bảo vệ |
| :--- | :--- | :--- |
| **`sdk_attempts = 1`** | Tắt retry nội bộ trong `genai.Client` | Chỉ có `reader_policy` làm **chủ sở hữu duy nhất của ngân sách retry** (tránh hiện tượng 3 × 3 = 9 lần gọi ngầm). |
| **`max_attempts = 3`** | Tối đa `3` lần gửi mỗi logical call | Giới hạn số lần thử lại cho mỗi bước Router hoặc Critique. |
| **`request_timeout_seconds = 30.0`** | HTTP timeout `30s` mỗi phase (`30_000 ms`) | Ngăn một request treo vô thời hạn; luôn co hẹp lại theo phần ngân sách còn lại của `call_budget_seconds`. |
| **`call_budget_seconds = 240.0`** | Tổng ngân sách thời gian mỗi logical call | Tính cả thời gian chờ `Retry-After`, pacing và transport. Nếu vượt ngân sách hoặc phản hồi về trễ → ném `ReaderApiBudgetExceeded` và từ chối mọi text. |
| **`request_interval_seconds`** | Biến `GEMINI_REQUEST_INTERVAL_SECONDS` (mặc định `0`, diagnostic `61s`) | Dùng `threading.Lock()` chia sẻ mốc `_last_request_at` giữa các bước Router và Critique để điều tiết lưu lượng (*pacing*). |

### Phân loại Mã lỗi HTTP & Bảo mật Log
- **Mã có thể thử lại (`RETRYABLE_HTTP_CODES`):** `{408, 429, 500, 502, 503, 504}` — sử dụng backoff `1.0s → 4.0s` (có jitter) hoặc tuân thủ header `Retry-After` / `RetryInfo` của Google nếu còn nằm trong `call_budget_seconds`.
- **Mã dừng ngay lập tức:** `400`, `401`, `403`, `404` dừng ở lần thử đầu tiên (`outcome = "non_retryable"`).
- **Lọc thông tin nhạy cảm (`safe_error_details`):** Chỉ giữ các trường siêu dữ liệu an toàn theo allowlist (`reason`, `quotaMetric`, `quotaId`, `quotaValue`, `retryDelay`), tuyệt đối không lưu message thô hay `GEMINI_API_KEY` vào trace.

---

## 4.2. Chuỗi Fallback & Xử lý Lỗi Cấp Batch (`PdfReader`)

```mermaid
flowchart TD
    S["Bắt đầu trang: tool_0 (Guardrail / Router)"] --> RUN["Chạy tool_i"]
    RUN --> CHK{"Đạt Guardrail & Critique?"}
    CHK -->|"Đạt"| OK["Xuất ExtractedBlock[]"]
    CHK -->|"Không đạt"| NEXT{"Còn vòng (< MAX_RETRIES=3) & còn tool kế tiếp?"}
    NEXT -->|"Chế độ local"| LOC["alt_segmentation -> ocr_fallback -> None"]
    NEXT -->|"Chế độ remote"| REM["_DEFAULT_FALLBACK_CHAIN: alt_segmentation -> ocr_fallback -> layoutlmv3 -> None"]
    LOC & REM --> RUN
    NEXT -->|"Hết đường"| FAIL["Fail-closed: blocks=[], success=False -> PdfReader ném ReaderBatchError"]
```

- **Nguyên tắc *Fail-Closed*:** Khi một trang thất bại hoàn toàn sau các vòng fallback (ví dụ thiếu binary Tesseract hoặc lỗi API `503`), `ReaderAgent` không bao giờ xuất văn bản lỗi/rác; `PdfReader` ném `ReaderBatchError(diagnostics)` giữ nguyên trace chẩn đoán từng trang.
- **Khôi phục theo hạn chót (`recover_for_question`):** Trong luồng truy vấn thời gian thực có `deadline_at`, nếu đường đọc chuẩn không kịp ngân sách, `PdfReader` có thể kích hoạt nhánh `pdf_native_recovery` (đọc trực tiếp `document[i].get_text("blocks", sort=True)` trước deadline) để đảm bảo hệ thống không bị treo vô hạn.

---

⬅️ [Chương 3: Huấn luyện LayoutLMv3 trên DocLayNet](./03_huan_luyen_layoutlmv3_doclaynet.md) | ➡️ [Chương 5: Đánh giá, Kiểm chứng & Lộ trình Cải tiến](./05_danh_gia_kiem_chung_va_cai_tien.md)
