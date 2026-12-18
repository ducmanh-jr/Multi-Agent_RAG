# Chương 5: Đánh giá, Kiểm chứng & Lộ trình Cải tiến

---

## 5.1. Hai Bộ Đánh giá Chuyên biệt cho Agent 2

Khác với đánh giá chung toàn hệ thống RAG, nhánh `final/agent/2/tng` có hai công cụ đo lường độc lập dành riêng cho Agent 2:

1. **Đánh giá Định tuyến & Tự sửa lỗi ([`eval_reader.py`](../src/train_agent2_reader/eval_reader.py)):**
   - **Router Accuracy:** Tỷ lệ lần chọn công cụ đầu tiên khớp với `expected_tool` trên tập PDF có gán nhãn thủ công (`alt_segmentation` / `ocr_fallback` / `layoutlmv3`).
   - **Critique Recovery Rate:** Trong các ca công cụ đầu tiên bị chọn sai hoặc thất bại, tỷ lệ mà vòng Self-Critique tự động chuyển sang công cụ dự phòng và thu được kết quả đạt chuẩn (`success = True`).
2. **Đánh giá Độ phủ Ngữ cảnh & Giám sát Kỷ luật API ([`reader_reliability.py`](../src/research_rag/evaluation/reader_reliability.py) & [`reader_smoke.py`](../src/research_rag/evaluation/reader_smoke.py)):**
   - Ghi nhận trước tiêu chí nghiệm thu (`criteria.json`, `recorded_before_inference = True`) và kiểm tra mã băm SHA-256 của từng tệp PDF đầu vào.
   - Tính `overall_exact_span_rate`, `mean_token_recall`, thống kê theo bố cục `by_layout`, và `summarize_attempts` (xác nhận tuân thủ `max_attempts <= 3`, timeout $\le 30\text{s}$ và `call_budget_seconds`).
   - Hỗ trợ **kiểm chứng phát lại ngoại tuyến (`replay_diagnostic`)**: có khả năng phát hiện mọi hành vi chỉnh sửa lén dữ liệu trích xuất hoặc điểm số sau khi chạy.

---

## 5.2. Kết quả Kiểm chứng Tự động (`tests/` — `31 passed, 23 subtests passed`)

Chạy kiểm thử độc lập toàn bộ mã nguồn Agent 2 trong môi trường ngoại tuyến:

```powershell
$env:PYTHONPATH = "src"; C:\Users\Admin\.ng\.m\repositories\.Multi-Agent_RAG\.venv\Scripts\python.exe -m pytest tests -v
```

| Tệp kiểm thử | Số test / subtest | Nội dung xác minh | Kết quả |
| :--- | :---: | :--- | :---: |
| [`test_layout_windowing.py`](../tests/test_layout_windowing.py) | `1` | Cửa sổ trượt `LayoutLMv3Tool` (`return_overflowing_tokens=True`) giữ nguyên dòng cuối trang trên trang dài vượt 512 tokens, khử trùng qua `seen_word_idx` và không truyền `overflow_to_sample_mapping` vào model | **PASSED** |
| [`test_reader_local.py`](../tests/test_reader_local.py) | `7` (+ 5 subtests) | Đọc PDF text bằng `alt_segmentation` (0 gọi cloud), fallback sang `ocr_fallback` khi parser rỗng/lỗi (không lộ thông tin nhạy cảm), chặn block OCR confidence thấp/NaN/tọa độ ngoài trang, ném `ReaderBatchError` khi thiếu binary Tesseract, và gom đoạn OCR giữ tọa độ | **7/7 PASSED** |
| [`test_reader_api_retry.py`](../tests/test_reader_api_retry.py) | `14` (+ 6 subtests) | Phục hồi `503 -> 200` với 1 retry owner và timeout `30s`, dừng sau `3` attempts khi `503` kéo dài, tuân thủ `Retry-After` & `429` trong `budget`, dừng ngay với `400/401/403/404`, pacing giữa Router & Critique, lọc sạch API key/secret trong log | **14/14 PASSED** |
| [`test_reader_reliability.py`](../tests/test_reader_reliability.py) | `9` (+ 4 subtests) | Lọc trang đơn, ghi `criteria.json`, cấm ghi đè run cũ, replay ngoại tuyến không cần PDF/model, phát hiện sửa lén artifact/điểm số, và kiểm tra cổng thất bại khi lỗi API hoặc thiếu trace | **9/9 PASSED** |

*(Ghi chú kỹ thuật: Trong môi trường chưa cài `pytesseract` và `google-genai`, tệp [`tests/conftest.py`](../tests/conftest.py) cung cấp shim tương thích dùng `httpx.MockTransport` thật để kiểm tra toàn bộ logic transport và guardrails.)*

---

## 5.3. Thực trạng Chạy Trực tiếp & Lộ trình Cải tiến (P0–P2)

- **Thực trạng khách quan từ nguồn gốc:**
  - Chế độ cục bộ (`PyMuPDF` + `Tesseract` + `PdfReader`) và toàn bộ 31 bài kiểm thử ngoại tuyến đã được xác minh hoàn chỉnh.
  - Ở nhánh điều phối từ xa (`allow_remote=True`), nhật ký kiểm tra trên Kaggle ghi nhận dịch vụ Gemini từng trả lỗi `HTTP 503` ở bước Router; ngoài ra, bộ trọng số `layoutlmv3_doclaynet_model` cần được sinh bằng 3 script trong `training/notebooks/` trên Kaggle T4 chứ không đóng gói file `.safetensors` nặng trực tiếp vào Git.

| Ưu tiên | Hạng mục cải tiến | Giải pháp cụ thể |
| :---: | :--- | :--- |
| **P0** | Hoàn thiện vòng huấn luyện `LayoutLMv3` trên Kaggle T4 | Chạy trọn bộ `00_inspect → 01_process → 01_train` trên `DocLayNet-base`, xuất `layoutlmv3_doclaynet_model` kèm `label_map.json` và đo `eval_reader.py` trên tập PDF chuẩn có gán nhãn thật. |
| **P1** | Mở rộng OCR đa ngôn ngữ (Tiếng Việt) | Bổ sung `lang="vie+eng"` và gói `tesseract-ocr-vie` trong `tool_ocr_fallback.py` (hiện mặc định `eng` của Tesseract). |
| **P1** | Giảm phụ thuộc vào `allow_remote` khi mạng không ổn định | Tích hợp trực tiếp mô hình `LayoutLMv3` cục bộ vào nhánh fallback `allow_remote=False` cho các trang PDF có bảng/nhiều cột phức tạp (`avg_block_count > 15`). |
| **P2** | Đánh giá độ chính xác cấp ô bảng & thứ tự đọc | Bổ sung tập benchmark có ground-truth cấp ô bảng và thứ tự đọc (vượt ra ngoài kiểm tra sự hiện diện cụm từ của `reader_smoke.py`). |

---

⬅️ [Chương 4: Điều phối Chính sách Gemini & Dự phòng](./04_dieu_phoi_chinh_sach_va_du_phong.md) | ➡️ [Chương 6: Sổ tay Vấn đáp & Ánh xạ Báo cáo](./06_so_tay_van_dap_va_anh_xa_bao_cao.md)
