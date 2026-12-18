# Chương 4: Điều phối Chính sách API & Hệ thống Dự phòng

⬅️ [Chương 3: Huấn luyện LayoutLMv3 trên DocLayNet](./03_huan_luyen_layoutlmv3_doclaynet.md) | ➡️ [Chương 5: Đánh giá, Kiểm chứng & Cải tiến](./05_danh_gia_kiem_chung_va_cai_tien.md)

---

> [!IMPORTANT]
> **Tóm tắt 30 giây:** Chương này giải thích cách Agent 2 **tự bảo vệ khi gọi API Gemini** và **không bao giờ chết chùm khi gặp PDF hỏng**. Hệ thống chạy theo vòng lặp tối đa `3` lần thử trên mỗi trang: nếu công cụ nhẹ cho kết quả xấu hoặc hết độ tin cậy, Agent 2 chuyển qua chuỗi dự phòng nội bộ (`alt_segmentation` → `ocr_fallback` → `layoutlmv3`), còn ở tầng gọi API từ xa, bộ điều phối áp đặt giới hạn `30s/request`, ngân sách tổng `240s/lần gọi`, và tắt retry ngầm của SDK để kiểm soát trọn vẹn độ trễ.

---

## 1. Tại sao cần tách Chế độ Nội bộ và Điều phối Từ xa?

Khi xử lý tài liệu khoa học, hai tình huống đối nghịch thường xảy ra:
- **Kiểm thử hoặc chạy ngoại tuyến (`allow_remote=False`):** Hệ thống cần phản hồi nhanh, lặp lại ổn định và không tốn chi phí API hay bị chặn bởi giới hạn tần suất (rate limit).
- **Chạy thực tế có cố vấn LLM (`allow_remote=True`):** Với các trang bố cục nhập nhằng, Agent 2 gọi mô hình Gemini (`gemini-3.6-flash`) thông qua **Structured Outputs** (ép đầu ra theo schema Pydantic của thư viện `google-genai`) để đóng 2 vai:
  1. **Router (`get_router_decision`):** Chọn công cụ trích xuất phù hợp nhất dựa trên tín hiệu heuristic của trang.
  2. **Critic (`get_critique`):** Chấm điểm chất lượng và gợi ý công cụ tiếp theo nếu kết quả đạt thấp.

```mermaid
flowchart TD
    START(["Bắt đầu xử lý trang PDF"]) --> FEAT["Đo đặc trưng Heuristic trên trang"]
    FEAT --> ROUTE{"Chế độ allow_remote?"}

    ROUTE -- "False: Nội bộ" --> LOC["Router Heuristic chọn công cụ đầu"]
    ROUTE -- "True: Có Gemini" --> REM["Router Gemini gợi ý công cụ đầu"]

    LOC --> RUN["Thực thi công cụ và ghi nhận điểm tin cậy"]
    REM --> RUN

    RUN --> CRIT["Critic kiểm tra độ tin cậy và Guardrails"]
    CRIT --> OK{"Đạt ngưỡng tin cậy ≥ 0.15 và hợp lệ?"}

    OK -- "Đạt" --> DONE(["Trả về danh sách ExtractedBlock"])
    OK -- "Không đạt và số lần thử < 3" --> NEXT{"Còn công cụ dự phòng?"}
    OK -- "Đạt trần 3 lần thử" --> BEST(["Trả về kết quả tốt nhất đã ghi nhận"])

    NEXT -- "alt_segmentation → ocr_fallback" --> RUN
    NEXT -- "ocr_fallback → layoutlmv3" --> RUN
    NEXT -- "Hết chuỗi dự phòng" --> BEST

    classDef io fill:#0f766e,stroke:#134e4a,color:#ffffff,font-weight:bold
    classDef router fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef critic fill:#7c3aed,stroke:#5b21b6,color:#ffffff
    classDef check fill:#f59e0b,stroke:#b45309,color:#111827,font-weight:bold
    classDef output fill:#16a34a,stroke:#14532d,color:#ffffff,font-weight:bold

    class START io
    class FEAT,LOC,REM,RUN router
    class CRIT critic
    class ROUTE,OK,NEXT check
    class DONE,BEST output
```

---

## 2. Cơ chế Bảo vệ 5 Lớp cho API Gemini

Một lỗi phổ biến khi tích hợp LLM vào pipeline dữ liệu là **để SDK tự retry ngầm chồng lên vòng lặp retry của ứng dụng**. Khi mạng chập chờn hoặc gặp lỗi `429 Too Many Requests`, tổng thời gian chờ phình to theo cấp số nhân và làm treo toàn bộ tiến trình đọc PDF.

Trong [reader_policy.py](../src/train_agent2_reader/reader_policy.py), nhóm phát triển khóa chặt rủi ro này bằng **5 lớp bảo vệ đồng bộ**:

| Lớp bảo vệ | Giá trị mặc định | Tác dụng thực tế |
| :--- | :--- | :--- |
| **1. Tắt retry ngầm của SDK** | `sdk_attempts = 1` | Buộc `google-genai` thử đúng `1` lần mỗi request, không nhân bội retry ẩn bên dưới |
| **2. Timeout cứng từng request** | `30.0` giây (`30_000 ms`) | Cắt đứt ngay các kết nối bị treo từ phía máy chủ thay vì đợi vô hạn |
| **3. Ngân sách tổng mỗi lần gọi** | `240.0` giây (`ReaderApiBudgetExceeded`) | Bảo đảm cả cụm retry không bao giờ vượt quá `4` phút trên một lời gọi Router/Critic |
| **4. Retry có chọn lọc + Backoff** | Tối đa `3` lần, chờ `1.0s → 4.0s` | Chỉ thử lại với mã HTTP tạm thời: `408, 429, 500, 502, 503, 504` |
| **5. Giãn nhịp & Lọc thông tin lỗi** | `GEMINI_REQUEST_INTERVAL_SECONDS` + allowlist | Chèn khoảng nghỉ chủ động giữa các request và chỉ giữ thông tin an toàn trong `safe_error_details` |

> [!TIP]
> **Chi tiết kỹ thuật về chống rò rỉ dữ liệu lỗi:** Khi API gặp sự cố, hàm `safe_error_details` chỉ trích xuất một danh sách trường cho phép (allowlist như loại lỗi, mã trạng thái HTTP, thông điệp rút gọn), ngăn việc log nhầm header chứa khóa API hoặc payload nhạy cảm ra tệp nhật ký.

---

## 3. Vòng lặp Thực thi & Chuỗi Dự phòng Từng Cấp

Tại [reader_agent.py](../src/train_agent2_reader/reader_agent.py), `ReaderAgent` không đặt cược vào một thuật toán duy nhất. Mọi lần chạy đều đi theo trật tự phân tầng từ nhanh đến sâu:

1. **Giới hạn vòng lặp (`MAX_RETRIES = 3`):** Mỗi trang chỉ được thử tối đa `3` lượt.
2. **Ngưỡng chấp nhận (`MIN_ACCEPTABLE_CONFIDENCE = 0.15`):** Nếu công cụ đạt điểm tin cậy dưới `0.15` hoặc vi phạm Guardrails (như mô tả ở Chương 2), kết quả bị đánh dấu yếu.
3. **Chuỗi hạ cấp mặc định (`_DEFAULT_FALLBACK_CHAIN`):**
   - Lượt 1 thất bại với `alt_segmentation` → tự động chuyển sang `ocr_fallback`.
   - Lượt 2 thất bại với `ocr_fallback` → tự động chuyển sang `layoutlmv3` (nếu đã nạp mô hình).
   - Khi chạm điểm cuối `layoutlmv3: None` hoặc hết `3` lần thử → dừng vòng lặp và chọn phương án tốt nhất thu được.

```text
Luồng hạ cấp tuần tự khi một trang khó đọc:
[alt_segmentation] --(yếu / dính cột)--> [ocr_fallback] --(ảnh mờ / bảng phức tạp)--> [layoutlmv3] --> Kết thúc
```

---

## 4. Cô lập Lỗi Ở Tầng Tài Liệu (`PdfReader` & `recover_for_question`)

Ở tầng tích hợp vào Multi-Agent RAG ([adapters.py](../src/research_rag/adapters.py)), một bài báo PDF hỏng không được phép làm sập cả lô xử lý nhiều tài liệu. `PdfReader` xử lý điều này bằng hai cơ chế:

- **Chế độ dự phòng theo câu hỏi (`recover_for_question`):** Khi luồng chính gặp lỗi hoặc bỏ sót ngữ cảnh cần thiết cho câu hỏi hiện tại, `PdfReader` kích hoạt `pdf_native_recovery`, đọc lại trang bằng `blocks(sort=True)` của PyMuPDF kèm giới hạn `max_pages=20` và `max_chunk_chars=2000`.
- **Ngoại lệ có ngữ cảnh (`ReaderBatchError`):** Khi xử lý theo lô nhiều tệp PDF, nếu một tệp thất bại, lỗi được gói gọn thành `ReaderBatchError` mang theo định danh tệp và nguyên nhân cụ thể thay vì đánh sập cả pipeline tìm kiếm/suy luận phía sau.

> [!WARNING]
> **Ranh giới thiết kế:** `recover_for_question` là lớp cứu hộ định hướng theo truy vấn khi kết quả đọc ban đầu thiếu hoặc hỏng. Nó ưu tiên **tính toàn vẹn nội dung thô có trật tự đọc** (`blocks(sort=True)`) hơn là tốc độ phân tích sâu, nhằm bảo đảm Agent tổng hợp phía sau vẫn có đủ ngữ liệu trả lời.

---

**Liên kết mã nguồn liên quan:**
- Chính sách API & Pydantic schema: [reader_policy.py](../src/train_agent2_reader/reader_policy.py)
- Vòng lặp điều phối & chuỗi dự phòng: [reader_agent.py](../src/train_agent2_reader/reader_agent.py)
- Bộ chuyển đổi RAG & cô lập lỗi lô: [adapters.py](../src/research_rag/adapters.py)
