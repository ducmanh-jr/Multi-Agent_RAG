# Chương 6: Sổ tay Vấn đáp & Ánh xạ 1-1 từ Báo cáo 2 Mặt (`report/`)

Tài liệu này ánh xạ trực tiếp **từng mục, sơ đồ, bảng biểu và con số** trên bản báo cáo 2 mặt [`report/agent2_tng_report_2pages.md`](../report/agent2_tng_report_2pages.md) về phần giải thích chi tiết trong `docs/`, giúp bạn trả lời nhanh và chắc chắn mọi câu hỏi bảo vệ.

---

## 6.1. Bảng Ánh xạ 1-1: Thầy Chỉ Vào Đâu → Mở Đọc Ở Đâu

| Vị trí trên Báo cáo 2 Mặt (`report/`) | Nội dung tóm tắt trên báo cáo | Mở phần `docs/` để giải thích sâu |
| :--- | :--- | :--- |
| **Mặt 1 — Mục 1 & Hình 1** | Kiến trúc 3 công cụ (`alt_segmentation`, `ocr_fallback`, `layoutlmv3`), `ExtractedBlock`, `SourceChunk`, `PdfReader` | [Chương 1 — Toàn bộ chương](./01_bai_toan_va_kien_truc_reader_agent.md) |
| **Mặt 1 — Mục 2** | Cửa sổ trượt `LayoutLMv3` (`stride=64`, line-level), OCR gom đoạn `(block_num, par_num)`, Guardrails (`15` blocks, `0.1`, `0.15`), IDF ranking & `pdf_ruled_table` | [Chương 2 — Toàn bộ chương](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) |
| **Mặt 2 — Mục 3 & Bảng 1** | Quy trình 3 bước trên `DocLayNet-base` (`refs/convert/parquet`), `original_width/height` vs `1025×1025`, `bboxes_line`, double-defense clamping & siêu tham số T4 | [Chương 3 — Toàn bộ chương](./03_huan_luyen_layoutlmv3_doclaynet.md) |
| **Mặt 2 — Mục 4 & Bảng 2** | Chính sách an toàn `google-genai` (`max_attempts=3`, `30s`, `240s` budget, secret redaction), `_DEFAULT_FALLBACK_CHAIN` & `ReaderBatchError` | [Chương 4 — Toàn bộ chương](./04_dieu_phoi_chinh_sach_va_du_phong.md) |
| **Mặt 2 — Mục 5** | `eval_reader.py` (`Router Accuracy`, `Critique Recovery Rate`), `reader_reliability.py`, `31/31` unit tests (`23` subtests), thực trạng & lộ trình P0–P2 | [Chương 5 — Toàn bộ chương](./05_danh_gia_kiem_chung_va_cai_tien.md) |

---

## 6.2. Bộ 12 Câu hỏi Vấn đáp Trọng tâm & Gợi ý Trả lời Chuẩn

### Nhóm A — Kiến trúc 3 Công cụ & `PdfReader` Adapter

1. **Hỏi: Vì sao Agent 2 không dùng một bộ parser duy nhất mà phải tách thành 3 công cụ (`alt_segmentation`, `ocr_fallback`, `layoutlmv3`)?**
   - **Trả lời:** Mỗi loại PDF có bản chất khác nhau: PDF text đơn giản dùng PyMuPDF rất nhanh và độ tin cậy tuyệt đối (`1.0`); PDF scan ảnh không có text layer bắt buộc phải chạy OCR Tesseract; còn PDF học thuật phức tạp nhiều cột/bảng cần `LayoutLMv3` phân loại 11 nhãn cấu trúc. Gộp 3 công cụ dưới cùng chuẩn `ExtractedBlock` giúp cân bằng tốc độ, chi phí và độ chính xác. *(Xem [Chương 1](./01_bai_toan_va_kien_truc_reader_agent.md)).*

2. **Hỏi: Khi chạy mặc định `allow_remote=False`, hệ thống có gọi Gemini không?**
   - **Trả lời:** Tuyệt đối **không**. Ở chế độ mặc định (`allow_remote=False`), mọi trang có text layer đi thẳng `alt_segmentation`, trang không có text layer đi thẳng `ocr_fallback`, chỉ tự kiểm tra biên bằng Heuristic Guardrails (`local_extraction_guards`) và hoàn toàn không gọi Gemini API. *(Xem [Chương 1 — Mục 1.4](./01_bai_toan_va_kien_truc_reader_agent.md)).*

3. **Hỏi: `PdfReader` chọn trang nào để đọc trước trên một tài liệu PDF dài?**
   - **Trả lời:** `PdfReader` đọc lướt text nhẹ trên từng trang và xếp hạng theo 4 tầng ưu tiên: (1) trang chứa caption `Table N`/`Bảng N` trùng với bảng được hỏi; (2) mục `Abstract` nếu câu hỏi hỏi mục tiêu; (3) bộ ưu tiên bằng chứng trực tiếp; và (4) tổng trọng số **IDF** các từ khóa truy vấn trên trang. Trang scan trống text vẫn được giữ làm ứng viên cho các lượt sau chứ không bị loại nhầm. *(Xem [Chương 2 — Mục 2.3](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)).*

---

### Nhóm B — Thuật toán Line-Level, Cửa sổ Trượt & Guardrails

4. **Hỏi: Cửa sổ trượt `stride=64` trong `tool_layoutlmv3.py` giải quyết vấn đề gì?**
   - **Trả lời:** `LayoutLMv3` chỉ nhận tối đa `512` tokens. Một trang bài báo 2 cột nhiều chữ thường vượt ngưỡng này; nếu cắt thẳng sẽ mất sạch đoạn cuối trang. `tool_layoutlmv3.py` bật `return_overflowing_tokens=True` với `stride=64`, chạy inference lần lượt từng cửa sổ, dùng `seen_word_idx` khử trùng các dòng ở vùng giao thoa và kiểm tra `len(seen_word_idx) == len(texts)` để đảm bảo 100% dòng đều được phủ. *(Xem [Chương 2 — Mục 2.1](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)).*

5. **Hỏi: Tại sao `tool_ocr_fallback.py` lại gom các từ lại thay vì trả từng từ từ Tesseract?**
   - **Trả lời:** Trả từng từ rời rạc sẽ làm vỡ ngữ cảnh khi chunking và không thể trích dẫn nguyên câu. `tool_ocr_fallback.py` nhóm các từ theo `(block_num, par_num)`, hợp nhất bounding box ngoài cùng rồi quy đổi ngược từ pixel DPI sang point PDF gốc (`scale = 72 / dpi`), giữ được cả đoạn văn bản lẫn tọa độ trích dẫn chính xác.

6. **Hỏi: Heuristic Guardrails chặn những lỗi gì của OCR?**
   - **Trả lời:** Guardrails kiểm tra tính hữu hạn (`math.isfinite`), giới hạn tọa độ trong kích thước trang `(0 <= x0 < x1 <= width + 1)`, tính không rỗng của text, và độ tin cậy trung bình `>= MIN_ACCEPTABLE_CONFIDENCE (0.15)`. Nếu vi phạm, khối lỗi bị loại bỏ hoàn toàn chứ không bao giờ lọt xuống tầng RAG. *(Xem [Chương 2 — Mục 2.2](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)).*

---

### Nhóm C — Huấn luyện `LayoutLMv3` trên `DocLayNet-base`

7. **Hỏi: Điểm bẫy tọa độ lớn nhất khi xử lý `pierreguillou/DocLayNet-base` là gì và em xử lý thế nào?**
   - **Trả lời:** Ảnh `image` trong `DocLayNet-base` đã resize về chuẩn COCO `1025 × 1025`, nhưng `bboxes_line` và `bboxes_block` lại tính trên kích thước trang gốc `(original_width, original_height)`. Nếu chia cho `1025` tọa độ sẽ sai hoàn toàn. Vì vậy `01_process_doclaynet.py` bắt buộc chuẩn hóa bằng `original_width` và `original_height` về `[0, 1000]` và chọn `bboxes_line` để khớp inference line-level. *(Xem [Chương 3 — Mục 3.1](./03_huan_luyen_layoutlmv3_doclaynet.md)).*

8. **Hỏi: "Phòng thủ kép tọa độ" (`double-defense clamping`) trong `01_train_layoutlmv3.py` nghĩa là gì?**
   - **Trả lời:** Bảng embedding tọa độ 2D của `LayoutLMv3` có đúng `1024` phần tử (`0..1023`); chỉ 1 tọa độ âm hoặc $\ge 1024$ sẽ gây lỗi chết GPU `CUDA ScatterGatherKernel out of bounds`. Em clamp bbox về `[0, 1000]` cả **trước** khi gọi `processor` lẫn **sau** khi `processor` encode xong. *(Xem [Chương 3 — Mục 3.2](./03_huan_luyen_layoutlmv3_doclaynet.md)).*

9. **Hỏi: Vì sao trong `01_train_layoutlmv3.py` lại đặt `batch=4, grad_accum=4, fp16=True, epochs=5`?**
   - **Trả lời:** Trên GPU Kaggle T4 16GB, `fp16=True` là bắt buộc để không OOM; `batch=4 × grad_accum=4` giữ effective batch = `16` (hoặc `32` trên 2 GPU) giúp tận dụng Tensor Cores nhanh hơn batch 2 mà vẫn vừa VRAM; và `5 epochs` là điểm hội tụ tối ưu cho transfer learning pretrained LayoutLMv3 mà không overfit. *(Xem [Chương 3 — Mục 3.3](./03_huan_luyen_layoutlmv3_doclaynet.md)).*

---

### Nhóm D — Điều phối API, Đánh giá & Kiểm chứng

10. **Hỏi: Tại sao trong `reader_policy.py` lại đặt `sdk_attempts = 1`?**
    - **Trả lời:** Để tránh hiện tượng "retry nhân đôi" (nếu SDK tự retry 3 lần và policy ngoài retry 3 lần sẽ thành 9 lần gọi khi lỗi `503`/`429`). Đặt `sdk_attempts = 1` giúp `reader_policy` làm **chủ sở hữu duy nhất** của ngân sách `max_attempts = 3`, `call_budget_seconds = 240` và khoảng chờ `pacing`. *(Xem [Chương 4 — Mục 4.1](./04_dieu_phoi_chinh_sach_va_du_phong.md)).*

11. **Hỏi: Hai chỉ số `Router Accuracy` và `Critique Recovery Rate` trong `eval_reader.py` khác nhau thế nào?**
    - **Trả lời:** `Router Accuracy` đo tỷ lệ lần chọn tool **đầu tiên** đúng ngay lập tức. Còn `Critique Recovery Rate` đo khả năng "tự sửa lỗi" của vòng Self-Critique — tức là trong những trường hợp tool đầu tiên bị chọn sai hoặc lỗi, có bao nhiêu phần trăm ca vẫn được vòng critique chuyển sang công cụ dự phòng và thành công ở kết quả cuối. *(Xem [Chương 5 — Mục 5.1](./05_danh_gia_kiem_chung_va_cai_tien.md)).*

12. **Hỏi: Em đã kiểm chứng độ tin cậy của nhánh này như thế nào?**
    - **Trả lời:** Toàn bộ bộ test gồm **`31` test cases (`23` subtests)** chạy ngoại tuyến đạt **100% pass**: kiểm thử cửa sổ trượt `LayoutLMv3` (`stride=64`), đường chạy cục bộ PyMuPDF/OCR + fallback + chặn block lỗi, toàn bộ chính sách retry/budget/secret-redaction của `reader_policy` qua `httpx.MockTransport`, và cổng phát lại chống giả mạo của `reader_reliability.py`. *(Xem [Chương 5 — Mục 5.2](./05_danh_gia_kiem_chung_va_cai_tien.md)).*

---

⬅️ [Chương 5: Đánh giá, Kiểm chứng & Cải tiến](./05_danh_gia_kiem_chung_va_cai_tien.md) | 📄 [Mở Báo cáo 2 Mặt (`report/`)](../report/agent2_tng_report_2pages.md)
