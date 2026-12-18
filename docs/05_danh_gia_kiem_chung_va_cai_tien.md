# Chương 5: Đánh giá, Kiểm chứng & Cải tiến

⬅️ [Chương 4: Điều phối Chính sách & Dự phòng](./04_dieu_phoi_chinh_sach_va_du_phong.md) | ➡️ [Chương 6: Sổ tay Vấn đáp & Ánh xạ Báo cáo](./06_so_tay_van_dap_va_anh_xa_bao_cao.md)

---

> [!IMPORTANT]
> **Tóm tắt 30 giây:** Việc kiểm chứng Agent 2 được thực hiện trên **hai tầng độc lập**: kiểm thử đơn vị tự động (**31 test cases** cộng **23 subtests**) và khung đo độ tin cậy đọc tài liệu (`eval_reader.py` + `reader_reliability.py`). Báo cáo này trình bày trung thực cả phần đã kiểm chứng cục bộ lẫn các giới hạn hạ tầng thực tế như lỗi Kaggle HTTP 503 khi thăm dò và việc chưa đưa file trọng số nhị phân `.safetensors` lên Git.

---

## 1. Kiến trúc Kiểm thử 2 Tầng của Nhánh `tng`

Thay vì chỉ chạy thử một vài đoạn PDF mẫu rồi kết luận bằng mắt thường, mã nguồn tổ chức việc đánh giá theo hai tầng rõ ràng:

```mermaid
flowchart LR
    T1["Tầng 1: Kiểm thử tự động pytest - 31 test cases + 23 subtests"] --> V1["Khóa cứng thuật toán cửa sổ trượt 512, retry API và fallback"]
    T2["Tầng 2: Khung đánh giá chuyên biệt eval_reader + reader_reliability"] --> V2["Đo Router Accuracy, Critique Recovery Rate và Exact Span Rate"]

    V1 --> GATE["Báo cáo trung thực: Phân tách phần đã chạy và giới hạn chưa đo thực tế"]
    V2 --> GATE

    classDef t1 fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef t2 fill:#0f766e,stroke:#134e4a,color:#ffffff
    classDef out fill:#16a34a,stroke:#14532d,color:#ffffff,font-weight:bold

    class T1,V1 t1
    class T2,V2 t2
    class GATE out
```

---

## 2. Kết quả Bộ Kiểm thử Tự động (`pytest`)

Toàn bộ bộ kiểm thử trong thư mục `tests/` chạy ngoại tuyến hoàn toàn (dùng mock cho API Gemini và giả lập các trường hợp lỗi PDF) để bảo đảm tính lặp lại:

| Tệp kiểm thử | Trọng tâm kiểm tra | Quy mô thực tế |
| :--- | :--- | :--- |
| [test_layout_windowing.py](../tests/test_layout_windowing.py) | Cửa sổ trượt `max_length=512`, `stride=64`, chống gán nhãn lặp `seen_word_idx`, cắt `[0, 1000]` | Nằm trong tổng `31` test cases |
| [test_reader_local.py](../tests/test_reader_local.py) | Vòng lặp `ReaderAgent`, heuristic chọn tool, guardrails và chuỗi hạ cấp | Nằm trong tổng `31` test cases |
| [test_reader_api_retry.py](../tests/test_reader_api_retry.py) | Retry mã `408/429/5xx`, backoff `1.0s..4.0s`, cắt budget `240s`, lọc `safe_error_details` | Nằm trong tổng `31` test cases |
| [test_reader_reliability.py](../tests/test_reader_reliability.py) | Tóm tắt lượt thử, so sánh `overall_exact_span_rate`, `mean_token_recall`, phân nhóm `by_layout` | Bao gồm thêm `23` subtests |

> [!TIP]
> **Mục đích của `conftest.py`:** Tệp [conftest.py](../tests/conftest.py) bảo đảm môi trường kiểm thử chạy sạch mà không đòi hỏi khóa API Gemini thật hay GPU cục bộ, giúp kiểm tra hồi quy logic thuật toán trong vài giây sau mỗi lần sửa mã.

---

## 3. Hai Bộ Thước đo ở Tầng Đánh giá Chuyên biệt

### 3.1. Đánh giá Quyết định Điều phối ([eval_reader.py](../src/train_agent2_reader/eval_reader.py))
- **`Router Accuracy`:** Đo tỷ lệ Router chọn đúng công cụ phù hợp ngay từ lượt đầu tiên trên tập trang gắn nhãn mẫu.
- **`Critique Recovery Rate`:** Đo tỷ lệ Critic cứu thành công một trang sau khi lượt đầu thất bại và kích hoạt đúng nhánh dự phòng (`alt_segmentation` → `ocr_fallback` → `layoutlmv3`).

### 3.2. Đánh giá Độ tin cậy Trích xuất Văn bản ([reader_reliability.py](../src/research_rag/evaluation/reader_reliability.py))
- **Quy trình chuẩn:** Dùng `run_diagnostic` chạy qua tập tài liệu kiểm chuẩn, lưu nhật ký chi tiết và có thể phát lại bằng `replay_diagnostic` mà không cần gọi lại mô hình.
- **Chỉ số cốt lõi theo `criteria.json`:**
  - `overall_exact_span_rate`: Tỷ lệ trích xuất khớp chính xác từng đoạn văn bản gốc.
  - `mean_token_recall`: Độ phủ trung bình số từ gốc giữ lại được (không bị cắt xén hay mất đoạn).
  - `by_layout`: Phân rã kết quả theo từng kiểu bố cục (1 cột, 2 cột, bảng biểu, tài liệu scan) kết hợp cùng `summarize_attempts`.

---

## 4. Minh bạch Giới hạn Thực nghiệm (Không tô hồng số liệu)

> [!WARNING]
> **Nguyên tắc trung thực khoa học:** Trong quá trình tổng hợp nhánh độc lập `final/agent/2/tng`, các khoảng trống sau được ghi nhận thẳng thắn để người đọc và hội đồng nắm rõ:
> 1. **Chưa đính kèm trọng số `.safetensors` vào Git:** Kho lưu trữ Git chỉ chứa mã nguồn huấn luyện, điều phối và kiểm thử; tệp trọng số `model.safetensors` của LayoutLMv3 không được commit vào lịch sử Git để giữ kho nhẹ.
> 2. **Trạng thái thăm dò Kaggle HTTP 503:** Khi kiểm tra điểm cuối dịch vụ từ xa trong giai đoạn xác minh hạ tầng Kaggle, yêu cầu thăm dò ghi nhận mã `HTTP 503` (dịch vụ tạm thời chưa sẵn sàng), do đó chưa công bố điểm benchmark suy luận trực tiếp trên GPU từ môi trường này.
> 3. **Số liệu kiểm chứng hiện có:** Đã xác thực đầy đủ **31 test cases + 23 subtests** của bộ kiểm thử đơn vị và luồng `reader_smoke.py` nội bộ; chỉ số `Router Accuracy` và `overall_exact_span_rate` trên bộ PDF đầy đủ phụ thuộc vào môi trường có sẵn trọng số LayoutLMv3 và khóa API Gemini hợp lệ.

---

## 5. Lộ trình Cải tiến Ưu tiên (P0 → P2)

| Mức độ | Hạng mục cải tiến | Vấn đề hiện tại giải quyết |
| :--- | :--- | :--- |
| **P0 (Khẩn cấp)** | Đóng gói và công bố artifact trọng số LayoutLMv3 kèm checksum `SHA-256` | Giúp bất kỳ máy nào clone nhánh `tng` cũng kích hoạt được nhánh `layoutlmv3` thực thụ thay vì dừng ở 2 công cụ nhẹ |
| **P1 (Quan trọng)** | Ghi lại báo cáo baseline đầy đủ từ `reader_reliability.py` và `eval_reader.py` | Bổ sung bảng số liệu `overall_exact_span_rate` và `by_layout` trên tập PDF chuẩn có kiểm chứng |
| **P2 (Mở rộng)** | Giảm ngưỡng lệ thuộc OCR toàn trang khi phát hiện bảng kẻ khung đơn giản | Tối ưu độ trễ cho tài liệu dài bằng cách chuyển thẳng sang `pdf_ruled_table` trước khi dựng ảnh `200 DPI` |

---

**Liên kết mã nguồn liên quan:**
- Đánh giá Router/Critic: [eval_reader.py](../src/train_agent2_reader/eval_reader.py)
- Đánh giá độ tin cậy theo bố cục: [reader_reliability.py](../src/research_rag/evaluation/reader_reliability.py)
- Kiểm tra khói đầu-cuối: [reader_smoke.py](../src/research_rag/evaluation/reader_smoke.py)
- Bộ kiểm thử tự động: [test_reader_reliability.py](../tests/test_reader_reliability.py)
