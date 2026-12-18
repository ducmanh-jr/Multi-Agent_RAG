# Chương 5: Đánh giá, Kiểm chứng & Cải tiến

⬅️ [Chương 4: Điều phối Chính sách & Dự phòng](./04_dieu_phoi_chinh_sach_va_du_phong.md) | ➡️ [Chương 6: Sổ tay Vấn đáp & Ánh xạ Báo cáo](./06_so_tay_van_dap_va_anh_xa_bao_cao.md)

---

> [!IMPORTANT]
> **Tóm tắt 30 giây:** Việc kiểm chứng Agent 2 được thực hiện trên **hai tầng độc lập**: kiểm thử đơn vị tự động (**31 test cases** cộng **23 subtests**) và khung đo độ tin cậy đọc tài liệu (`eval_reader.py` + `reader_reliability.py`). Báo cáo này trình bày trung thực cả phần đã kiểm chứng cục bộ lẫn các giới hạn hạ tầng thực tế như lỗi Kaggle HTTP 503 khi thăm dò và việc chưa đưa file trọng số nhị phân `.safetensors` lên Git.

---

## 1. Kiến trúc Kiểm thử 2 Tầng của Nhánh `tng`

Thay vì chỉ chạy thử một vài đoạn PDF mẫu rồi kết luận bằng mắt thường, mã nguồn tổ chức việc đánh giá theo hai tầng rõ ràng:

![Kiến trúc kiểm chứng hai tầng nhánh tng](./assets/fig04_tng_eval_tiers.png)
*Hình 5.1: Tách biệt hai tầng kiểm chứng (`31 test cases + 23 subtests` và khung `eval_reader` / `reader_reliability`) cùng ranh giới minh bạch.*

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
> **Nguyên tắc trung thực khoa học & Hạn chế thực chất trong mã nguồn `tng`:** Khi kiểm toán sâu mã nguồn của nhánh `final/agent/2/tng` (và đối chiếu repo gốc `tricong142/multi-agent-research-rag`), cần ghi nhận thẳng thắn **4 vấn đề thiếu chuyên nghiệp / khoảng trống lớn**:
> 1. **Trọng số `LayoutLMv3` bị "treo" (Dead Path) trong luồng chạy mặc định:** Dù `adapters.py` (dòng 112–113) có truyền đường dẫn `layoutlmv3_doclaynet_model`, nó không bật `allow_remote = True`. Tại `reader_agent.py` (dòng 130, 230, 282), `allow_remote = False` **khóa chết không bao giờ gọi `layoutlmv3`**, biến mô hình fine-tune thành mã chết khi chạy RAG mặc định; ngay cả repo gốc (`cpu_preflight.py`, `compose.remote.yaml`) cũng xác nhận LayoutLMv3 không được dùng trong chế độ mặc định.
> 2. **Bỏ qua kiểm tra thứ tự cột và bảng ở chế độ mặc định (`reader_agent.py`, dòng 196–198):** Hàm `_critique` trả thẳng `True` với ghi chú `# shortcut: extraction guards do not certify reading order or table semantics` — không kiểm chứng đọc đúng 2 cột (trong khi `tool_alt_segmentation.py` chỉ đọc `get_text("blocks")` thô).
> 3. **Chưa đính kèm trọng số `.safetensors` trên Git:** Repo gốc lưu `model.safetensors` (`503,730,412` bytes) trong gói ZIP transfer riêng ngoài GitHub; nhánh `tng` chỉ giữ mã nguồn, chưa kèm file trọng số hay `label_map.json`.
> 4. **Thăm dò Kaggle `HTTP 503` & thiếu số liệu benchmark thực tế:** Lần thăm dò hạ tầng Kaggle ghi nhận mã `HTTP 503`; chỉ có **31 test cases + 23 subtests** ngoại tuyến (mock API), chưa có bảng đo `Router Accuracy` hay `overall_exact_span_rate` trên PDF thực tế có trọng số `LayoutLMv3` hoạt động.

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
