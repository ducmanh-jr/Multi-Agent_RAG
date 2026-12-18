# Chương 5: Kiến trúc Hợp nhất (`ULTIMATE`) & 10 Luận điểm Bảo vệ Chuyên sâu

⬅️ [Chương 4: Độ tin cậy, Kiểm thử & Vận hành](./04_do_tin_cay_kiem_thu_va_van_hanh.md) | 📑 [Trang chủ So sánh](../README.md)

---

> [!IMPORTANT]
> **Tầm nhìn kiến trúc hợp nhất:** Nếu chọn nhánh **`ims` làm nền tảng chủ đạo (xương sống sản xuất)** và cấy đúng **3 miếng ghép phòng thủ tinh hoa từ nhánh `tng`**, nhóm sẽ có phiên bản Agent 2 hoàn thiện nhất cả về **thuật toán PDF thực chiến, độ ổn định hạ tầng lẫn sức mạnh huấn luyện LayoutLMv3**.

---

## 1. Bản đồ Hợp nhất: Lấy `ims` làm Nòng cốt + Ghép 3 Tinh hoa `tng`

![Kiến trúc hợp nhất ims và tng thành phiên bản Ultimate](./assets/fig05_ult_unified_roadmap.png)
*Hình 5.1: Hợp nhất nền tảng Production của `ims` (trên–trái) với 3 lớp phòng thủ dữ liệu & API của `tng` (dưới–trái).*

### Ba nâng cấp cụ thể khi đưa `tng` vào `ims` (không cần đập đi làm lại)
1. **Nhúng Cửa sổ trượt `512 / 64` + `seen_word_idx` vào bước inference trên GPU 1 (`ims`):** Giúp `02_agent2_reader` không bị mất các đoạn ở nửa dưới trang báo 2 cột quá dài (vượt ngưỡng `512` tokens).
2. **Thay dữ liệu `144` trang tự sinh bằng `DocLayNet-base` + Kẹp kép `[0, 1000]` + Xóa `warmup_steps = 10` cứng (`ims`):** Giữ nguyên **Multi-Class Focal Loss ($\gamma = 2.0$)** và bộ vá `triton.ops` của `ims`, nhưng nạp dữ liệu thật có đủ `Picture`/`Formula` cùng `warmup_ratio = 0.08` để bứt phá khỏi ngưỡng `Macro F1 = 8.46%`.
3. **Bọc Policy 5 lớp (`sdk_attempts = 1`, `30s/req`, `240s` budget) cho các lời gọi API mở rộng:** Ngăn tuyệt đối hiện tượng SDK tự retry ngầm làm phình độ trễ khi tích hợp VLM/LLM từ xa.

---

## 2. Bộ 10 Câu hỏi Phản biện So sánh Chuyên sâu Khi Vấn đáp

### Câu 1: Vì sao khẳng định nhánh `ims` tốt vượt trội hơn nhánh `tng` ở góc độ sản phẩm hoàn chỉnh?
> **Trả lời:** Vì `ims` giải quyết triệt để **bài toán cốt lõi nhất của đọc báo khoa học PDF** (tách 2 cột `sort_blocks_column_aware`, lọc cookie/rác, bóc bảng Booktabs không kẻ dọc `±14 pt` kèm làm phẳng tiêu đề gộp, đọc biểu đồ/công thức toán, quản trị xuất xứ đa nguồn `content_hash` + `merge_provenance`) và có sẵn kiến trúc **Dual-T4 + manifest SHA-256**. Trong khi đó, `tng` đọc PDF cơ sở bằng block thô của PyMuPDF, chưa có bộ lọc rác hay bóc Booktabs tổng quát, chưa đọc được biểu đồ và chưa có artifact trọng số phát hành.

### Câu 2: Điểm yếu lớn nhất của nhánh `tng` nếu đem xử lý trực tiếp bài báo học thuật là gì?
> **Trả lời:** Hai điểm yếu chí mạng: (1) `tool_alt_segmentation.py` lấy thẳng `page.get_text("blocks")` mà **không chia cột trái/phải**, dễ trộn ngang dòng khi gặp bài báo 2 cột; (2) khi gặp bảng LaTeX Booktabs (chỉ có 3 đường ngang, không có đường kẻ dọc) mà không khớp đúng tên bảng `Table N` của `pdf_ruled_table`, luồng `ReaderAgent` không tự trích được bảng Markdown sạch như `ims`.

### Câu 3: Còn điểm yếu nào của nhánh `ims` mà nhánh `tng` lại làm tốt hơn?
> **Trả lời:** Có 3 điểm `tng` xử lý rất tốt để học hỏi: (1) dùng cửa sổ trượt `max_length=512, stride=64` và `seen_word_idx` để không mất chữ cuối trang dài; (2) phát hiện lỗi quy chiếu `original_width/height` vs `1025×1025` trên `DocLayNet-base` kèm kẹp kép `[0, 1000]`; (3) kỷ luật tắt retry ngầm SDK (`sdk_attempts=1`) trong `reader_policy.py`.

### Câu 4: Tại sao `Macro F1 = 8.46%` ở `ims` lại không mâu thuẫn với việc `ims` hoạt động tốt khi tích hợp?
> **Trả lời:** Vì `ims` thiết kế thông minh theo cơ chế **Graceful Fallback**: đặt `is_mandatory: false` trong `agent2_manifest.json` và dùng hệ thống **Booktabs + PyMuPDF 2 cột** làm tuyến phòng thủ cục bộ. Nhờ vậy, chất lượng đọc chữ và bảng của toàn pipeline RAG vẫn ổn định ngay cả khi `LayoutLMv3` vòng 1 chưa hội tụ xong.

### Câu 5: Khác biệt giữa `SourceUnit` (`ims`) và `SourceChunk` (`tng`) ảnh hưởng thế nào tới Agent 3 & Agent 4?
> **Trả lời:** `SourceUnit` của `ims` có cả `context_hash` lẫn `content_hash` + `merge_provenance`, cho phép gộp các câu trùng lặp giữa nhiều bài báo để tiết kiệm token cho Agent 3 mà vẫn bảo toàn 100% danh sách xuất xứ cho Agent 4 kiểm chứng. `SourceChunk` của `tng` mới dừng ở định danh từng đoạn đơn lẻ theo file và trang.

### Câu 6: Sự khác nhau trong cách thiết lập OCR giữa hai nhánh là gì?
> **Trả lời:** `tng` tích hợp trực tiếp `tool_ocr_fallback.py` trong `ReaderAgent` với `DEFAULT_DPI = 300`, timeout `60s`, gom từ theo `(block_num, par_num)` và chia tọa độ theo `72 / dpi`. Còn `ims` tách OCR/VLM cho hình ảnh và công thức sang `figure_reader.py` (`RapidOCR`, `LaTeX OCR`, `kaggle_vlm`) và đánh dấu `scanned_image` ở `pdf_parser.py` (tương lai gắn thêm fallback trực tiếp vào parser).

### Câu 7: Tại sao cấu trúc thư mục `training/` của `ims` chuyên nghiệp hơn `tng`?
> **Trả lời:** `ims` tách thành package 6 module có trách nhiệm rõ ràng (`config`, `data_loader`, `model_builder`, `trainer`, `evaluator`, `train_agent2_t4x2.py`) kèm lớp tự vá `triton.ops`/`bitsandbytes`/`transformers`. Còn `tng` để dưới dạng 4 notebook script rời rạc nên khó gọi tự động từ CLI hay CI/CD.

### Câu 8: So sánh cách hai nhánh cô lập lỗi khi xử lý lô nhiều PDF cùng lúc?
> **Trả lời:** `ims` dùng khối `try / except` theo từng tài liệu trong `node.py`, trả về trạng thái `PARTIAL_EXTRACTION_FAILURE` khi vẫn cứu được các file tốt và chỉ báo `EXTRACTION_FAILED` khi hỏng toàn bộ. `tng` bọc lỗi từng file vào `ReaderBatchError` ở `adapters.py` và hỗ trợ cứu hộ câu hỏi qua `recover_for_question`.

### Câu 9: Kết quả kiểm thử `pytest` của hai nhánh chứng minh được điều gì và KHÔNG chứng minh được điều gì?
> **Trả lời:** `19/19` test của `ims` chứng minh thuật toán đọc 2 cột, bóc Booktabs, băm SHA-256 và schema Focal Loss chạy đúng hoàn toàn ngoại tuyến. `31 + 23 subtests` của `tng` chứng minh logic cửa sổ trượt `512/64`, retry API và guardrails chạy đúng với Mock API. Cả hai bộ test **không thay thế** cho đánh giá trên tập PDF benchmark quy mô lớn chạy GPU thật.

### Câu 10: Nếu có 1 tuần nâng cấp tiếp sau khi bảo vệ, thứ tự ưu tiên sẽ làm gì?
> **Trả lời:** Giữ nguyên kiến trúc của `ims`, thực hiện đúng 3 bước P0–P1: (1) Sửa `warmup_steps=10` thành `warmup_ratio=0.08` và train trên `DocLayNet-base` chuẩn kèm kẹp `[0, 1000]` để kéo `Macro F1`; (2) Gửi trực tiếp ảnh PNG `3` trang trọng tâm qua `/api/reader/layout` kèm cửa sổ trượt `512/64` thay vì chỉ gửi `basename`; (3) Gắn `tool_ocr_fallback` vào nhánh `scanned_image` của `pdf_parser.py`.
