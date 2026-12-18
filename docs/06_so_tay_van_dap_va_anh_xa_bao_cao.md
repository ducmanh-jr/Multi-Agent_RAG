# Chương 6: Sổ tay Vấn đáp & Ánh xạ 1-1 với Báo cáo 2 Mặt

⬅️ [Chương 5: Đánh giá, Kiểm chứng & Cải tiến](./05_danh_gia_kiem_chung_va_cai_tien.md) | 📑 [Trang chủ Dự án](../README.md)

---

> [!IMPORTANT]
> **Cách dùng sổ tay này khi bảo vệ:** Khi giám khảo chỉ vào bất kỳ số liệu, thuật toán hay sơ đồ nào trên bản in 2 mặt `report/agent2_tng_report_2pages.md` (lưu cục bộ), bảng ánh xạ dưới đây giúp bạn chỉ ra ngay **tệp code chính xác** và **câu giải thích tự nhiên trong 15 giây**.

---

## 1. Bảng Ánh xạ 1-1 từ Báo cáo 2 Mặt sang Tài liệu & Mã nguồn

| Nội dung trên Báo cáo 2 Mặt | Tài liệu chi tiết | Tệp mã nguồn chứng minh |
| :--- | :--- | :--- |
| Kiến trúc **3 công cụ + Router + Critic** | [Chương 1](./01_bai_toan_va_kien_truc_reader_agent.md) | [reader_agent.py](../src/train_agent2_reader/reader_agent.py) |
| Thuật toán chia cột **Y-X (`alt_segmentation`)** | [Chương 2](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | [tool_alt_segmentation.py](../src/train_agent2_reader/tools/tool_alt_segmentation.py) |
| **OCR Dự phòng `200 DPI`**, `60s`, ánh xạ `72 DPI` | [Chương 2](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | [tool_ocr_fallback.py](../src/train_agent2_reader/tools/tool_ocr_fallback.py) |
| **Cửa sổ trượt `512 / 64`** & chống lặp `seen_word_idx` | [Chương 2](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | [tool_layoutlmv3.py](../src/train_agent2_reader/tools/tool_layoutlmv3.py) |
| **3 Guardrails** (`≤ 15`, `< 0.1`, `< 0.15`) & trích bảng | [Chương 2](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | [reader_agent.py](../src/train_agent2_reader/reader_agent.py) |
| Sửa lỗi tọa độ **`original_width/height` vs `1025x1025`** | [Chương 3](./03_huan_luyen_layoutlmv3_doclaynet.md) | [01_process_doclaynet.py](../training/notebooks/01_process_doclaynet.py) |
| Siêu tham số **T4 16GB** (`batch 4×4`, `lr 2e-5`, `fp16`) | [Chương 3](./03_huan_luyen_layoutlmv3_doclaynet.md) | [01_train_layoutlmv3.py](../training/notebooks/01_train_layoutlmv3.py) |
| **5 lớp bảo vệ API** (`30s`, `240s`, `sdk_attempts=1`) | [Chương 4](./04_dieu_phoi_chinh_sach_va_du_phong.md) | [reader_policy.py](../src/train_agent2_reader/reader_policy.py) |
| **Cô lập lỗi RAG** (`recover_for_question`, `ReaderBatchError`) | [Chương 4](./04_dieu_phoi_chinh_sach_va_du_phong.md) | [adapters.py](../src/research_rag/adapters.py) |
| **31 test cases + 23 subtests** & minh bạch giới hạn | [Chương 5](./05_danh_gia_kiem_chung_va_cai_tien.md) | [reader_reliability.py](../src/research_rag/evaluation/reader_reliability.py) |

---

## 2. Bộ 12 Câu hỏi Vấn đáp Trọng tâm & Trả lời Mẫu

### Câu 1: Vì sao phải dùng tới 3 công cụ trích xuất thay vì chạy LayoutLMv3 cho mọi trang?
> **Trả lời ngắn:** Vì chạy mô hình AI sâu trên mọi trang vừa chậm vừa thừa thãi. Với trang văn bản thuần sạch sẽ, phân cụm hình học (`alt_segmentation`) cho kết quả gần như tức thì với chi phí bằng `0`. Chỉ khi gặp trang bị lỗi font, scan ảnh hoặc bố cục rối mà Guardrails bắt được, Agent 2 mới nâng cấp dần lên `ocr_fallback` hoặc `layoutlmv3`.

### Câu 2: `alt_segmentation` tránh lỗi đọc ngang qua hai cột bằng cách nào?
> **Trả lời ngắn:** Nó xếp các khối theo trục dọc (`y0`) và kiểm tra xem hai khối kế tiếp có gối nhau theo chiều dọc và lệch hẳn sang trái/phải hay không. Nếu phát hiện phân tách 2 cột rõ rệt, nó nhóm tất cả các khối thuộc cột trái để đọc hết từ trên xuống dưới trước, rồi mới sang cột phải.

### Câu 3: Vì sao OCR phải dùng `200 DPI` rồi lại chia tọa độ về hệ `72 DPI`?
> **Trả lời ngắn:** Ảnh ở `72 DPI` quá mờ khiến Tesseract đọc sai chữ và dính dấu câu, nên phải render ở `200 DPI` để nhận dạng nét chữ sắc nét. Nhưng sau khi OCR trả về tọa độ theo pixel ảnh lớn, hệ thống phải nhân ngược với tỷ lệ `72 / 200` để hộp bao (`bbox`) khớp trở lại hệ tọa độ chuẩn `72 DPI` của PDF gốc.

### Câu 4: Cơ chế cửa sổ trượt `max_length=512`, `stride=64` giải quyết bài toán gì?
> **Trả lời ngắn:** LayoutLMv3 chỉ nhận tối đa `512` token mỗi lượt, trong khi một trang báo cáo khoa học dày chữ thường có `800–1200` token. Cửa sổ trượt cắt trang thành nhiều lát chồng lấn `64` token để câu văn ở rìa lát trước vẫn còn ngữ cảnh ở lát sau, đồng thời dùng tập `seen_word_idx` để mỗi từ chỉ được gán nhãn đúng `1` lần duy nhất.

### Câu 5: Lỗi tọa độ `original_width/height` vs `1025x1025` khi train DocLayNet nghiêm trọng thế nào?
> **Trả lời ngắn:** DocLayNet cung cấp hộp `bboxes_line` chuẩn hóa theo khung ảnh `1025x1025`, nhưng ảnh trả về hoặc thông số lại có `original_width/height` khác kích thước đó. Nếu chia cho nhầm kích thước khi quy về thang `[0, 1000]`, tọa độ sẽ vượt ngưỡng `1000`, làm bảng nhúng vị trí `1024` của LayoutLMv3 bắn lỗi `CUDA device-side assert` chết ngay giữa quá trình train.

### Câu 6: Nhánh `tng` chống lỗi `CUDA assert` ở tọa độ bằng cách nào?
> **Trả lời ngắn:** Bằng hai lớp phòng thủ trong [01_process_doclaynet.py](../training/notebooks/01_process_doclaynet.py) và [01_train_layoutlmv3.py](../training/notebooks/01_train_layoutlmv3.py): lớp 1 quy đổi chuẩn theo hệ quy chiếu `1025x1025` thay vì nhầm kích thước gốc; lớp 2 kẹp cứng mọi tọa độ vào đoạn `[0, 1000]` trước khi đưa vào bộ tokenize.

### Câu 7: Guardrails kiểm tra những gì sau mỗi lượt công cụ chạy xong?
> **Trả lời ngắn:** Guardrails chặn 3 lỗi điển hình: (1) công cụ `alt_segmentation` chạy trên trang rối hơn `15` khối, (2) trang có quá nhiều ký tự trắng hoặc lỗi mã font dẫn đến tỷ lệ từ sạch quá thấp (`< 0.1`), và (3) điểm tin cậy tổng thể nhỏ hơn ngưỡng `0.15`. Khi chạm bất kỳ điều kiện nào, hệ thống tự động hạ cấp sang công cụ kế tiếp.

### Câu 8: Tại sao phải tắt cơ chế retry mặc định của SDK `google-genai` (`sdk_attempts=1`)?
> **Trả lời ngắn:** Nếu để SDK tự retry ngầm trong khi tầng điều phối của mình cũng có vòng retry `3` lần, tổng số request bắn ra có thể nhân lên `9` lần hoặc nhiều hơn khi gặp lỗi `429`/`503`. Đặt `sdk_attempts=1` giúp tầng `reader_policy.py` kiểm soát chính xác số lần thử, backoff `1s..4s` và ngân sách trần `240s`.

### Câu 9: `allow_remote=False` có làm mất khả năng chọn công cụ thông minh không?
> **Trả lời ngắn:** Không mất mà chuyển về chế độ tất định dựa trên heuristic (`_extract_heuristic_features` và `_decide_tool`). Chế độ này chạy nhanh, không cần khóa API hay mạng, lý tưởng cho kiểm thử CI/CD (`31` test cases) và triển khai môi trường đóng.

### Câu 10: Bảng biểu và ngữ cảnh ô trong nhánh `tng` được giữ lại bằng cách nào?
> **Trả lời ngắn:** Khi gặp bảng có đường kẻ (`pdf_ruled_table`), hệ thống gom từ theo hàng và cột kẻ để tái tạo cấu trúc bảng giữ nguyên vị trí cột. Sau đó `pdf_cell_context` và xếp hạng trang theo `IDF` giúp công cụ RAG phía sau tìm đúng đoạn chứa đáp án mà không bị trộn chữ giữa các ô cạnh nhau.

### Câu 11: Nếu một tệp PDF trong lô bị hỏng hoàn toàn thì hệ thống phản ứng ra sao?
> **Trả lời ngắn:** Tầng `adapters.py` bắt và gói lỗi vào `ReaderBatchError` kèm định danh tệp để các tài liệu khác vẫn chạy bình thường. Với các trang chỉ bị hỏng một phần hoặc thiếu đoạn cần thiết cho câu hỏi, `recover_for_question` kích hoạt luồng cứu hộ `pdf_native_recovery` đọc tuần tự `blocks(sort=True)` với giới hạn `20` trang.

### Câu 12: Điểm trung thực quan trọng nhất cần nhấn mạnh về kết quả thực nghiệm và hạn chế của nhánh `tng` là gì?
> **Trả lời ngắn:** Ngoài việc kho Git không lưu trọng số `.safetensors` và thăm dò Kaggle gặp `HTTP 503`, lỗ hổng lớn nhất ngay trong code `tng` là **`adapters.py` truyền `layoutlmv3_model_dir` nhưng lại để `allow_remote=False` mặc định**. Tại `reader_agent.py` (dòng 130, 197, 230, 282), cờ này **khóa cứng không cho fallback sang `layoutlmv3`** và bỏ qua kiểm tra thứ tự đọc 2 cột, khiến mô hình LayoutLMv3 thực tế không chạy trong luồng mặc định của hệ thống RAG.
