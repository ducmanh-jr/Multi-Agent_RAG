# Chương 1: Bài toán Thực tế, Kiến trúc 3 Công cụ & Vòng Tự Kiểm tra

> [!IMPORTANT]
> **3 ý quan trọng nhất cần nhớ trong chương này:**
> 1. **Đúng việc chọn đúng công cụ:** PDF sạch dùng PyMuPDF (nhanh, miễn phí), trang scan dùng Tesseract OCR, trang phức tạp nhiều cột/bảng dùng LayoutLMv3 — cả 3 trả về cùng một khuôn mẫu dữ liệu thống nhất (`ExtractedBlock`).
> 2. **An toàn và tiết kiệm:** Hệ thống dùng **luật nhanh cục bộ (Guardrails)** để tự quyết ngay với các trang rõ ràng, mặc định chạy hoàn toàn ngoại tuyến (`allow_remote = False`) và chỉ hỏi Gemini khi thực sự bật chế độ từ xa cho trang mơ hồ.
> 3. **Không bao giờ tung dữ liệu lỗi:** Sau khi đọc xong, mọi kết quả đều đi qua bước tự kiểm tra (Self-Critique); nếu rỗng hoặc tọa độ vô lý sẽ tự chuyển sang công cụ khác (tối đa 3 lần).

---

## 1. Tại sao Cần Tới 3 Công cụ Khác nhau Để Đọc PDF?

Một tài liệu PDF ngoài đời thực không giống nhau. Nếu chỉ dùng một công cụ duy nhất, bạn luôn gặp bế tắc:
- Nếu chỉ dùng **PyMuPDF**: đọc cực nhanh file PDF xuất từ Word/LaTeX, nhưng gặp PDF scan (chụp từ máy in) sẽ trả về **trang trắng trơn 0 chữ**.
- Nếu chỉ dùng **Tesseract OCR**: đọc được trang scan, nhưng bắt cả các trang chữ số sạch đi chụp ảnh lại rồi nhận dạng lại vừa **chậm**, vừa **dễ đọc nhầm ký tự** (`0` thành `O`, `1` thành `l`).
- Nếu chỉ dùng **LayoutLMv3**: hiểu bố cục 2D rất tốt, nhưng **nặng VRAM**, không cần thiết phải bật cho những trang văn bản đơn giản 1 cột.

Do đó, [`ReaderAgent`](../src/train_agent2_reader/reader_agent.py) đóng vai trò người điều phối thông minh, thống nhất cả 3 công cụ dưới cùng một cấu trúc dữ liệu chung là **`ExtractedBlock`** ([`common_schema.py`](../src/train_agent2_reader/tools/common_schema.py)).

---

## 2. Luồng Chạy Thực tế Giữa `PdfReader` và `ReaderAgent`

![Cơ chế Router và Self-Critique của ReaderAgent](./assets/fig01_tng_router_flow.png)
*Hình 1.1: Luồng định tuyến trang theo IDF, đánh giá đặc trưng và vòng tự phê bình (`≤ 3` lượt).*

---

## 3. Khuôn mẫu Dữ liệu: Từ `ExtractedBlock` đến `SourceChunk`

### Trong nội bộ Agent 2 (`ExtractedBlock`)
Mọi công cụ đọc xong đều phải trả về danh sách các khối chuẩn gồm 6 thông tin: `page_no` (trang số mấy), `text` (chữ đọc được), `bbox` (khung tọa độ `[x0, y0, x1, y1]` theo hệ point PDF gốc), `label` (nhãn 11 lớp — chỉ `LayoutLMv3` gán nhãn này), `confidence` (độ tự tin từ `0.0` đến `1.0`), và `source_tool` (tên công cụ đã đọc).

### Khi giao sang hệ thống RAG (`SourceChunk`)
Lớp adapter [`PdfReader`](../src/research_rag/adapters.py) nhận các khối trên, cắt nhỏ theo ngưỡng `max_chunk_chars = 2000` ký tự (tối đa `max_pages = 20` trang mỗi tài liệu), và gắn cho từng đoạn một mã định danh truy vết duy nhất:
- `pdf:<16-ký-tự-SHA256-của-PDF>:p<trang>:b<khối>:c<phần>`

---

## 4. Hai Chế độ Chạy: Mặc định Ngoại tuyến vs Bật Gemini Từ xa

| Chế độ | Khi nào dùng? | Cách hoạt động thực tế |
| :--- | :--- | :--- |
| **`allow_remote = False`** *(Mặc định)* | Chạy ngoại tuyến không gọi Gemini (`adapters.py` mặc định chế độ này) | Trang không có chữ số → chạy OCR; trang có chữ số → chạy PyMuPDF. **Lưu ý thiết kế quan trọng:** tại `reader_agent.py` (dòng 130, 230, 282), khi `allow_remote = False` hệ thống **khóa cứng không bao giờ chuyển sang `layoutlmv3`** (kể cả khi `adapters.py` đã truyền `layoutlmv3_model_dir`), đồng thời `_critique` (dòng 196–198) bỏ qua kiểm tra thứ tự cột và ngữ nghĩa bảng. |
| **`allow_remote = True`** *(Tùy chọn)* | Chẩn đoán hoặc xử lý PDF học thuật bố cục rối | Phải bật cờ này **và** có khóa API Gemini + thư mục trọng số `layoutlmv3_doclaynet_model/` thì nhánh `layoutlmv3` mới có thể được Router hoặc fallback gọi tới. |

---

⬅️ [Trang chủ Dự án](../README.md) | ➡️ [Chương 2: Thuật toán Trích xuất, Cửa sổ Trượt & Guardrails](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)
