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

```mermaid
flowchart TD
    Q["Câu hỏi + Tệp PDF"] --> RANK["PdfReader: Đọc lướt và xếp hạng trang quan trọng nhất"]
    RANK --> FEAT["Đo đặc trưng trang: Có chữ số không, bao nhiêu khối, nhiều ảnh không"]
    FEAT --> DEC{"Quyết định công cụ"}
    DEC -->|"Không có chữ số"| OCR["Tesseract OCR"]
    DEC -->|"Đơn giản hoặc chạy local"| PYM["PyMuPDF"]
    DEC -->|"Mơ hồ và bật Gemini"| GEM["Hỏi Gemini Router chọn 1 trong 3 công cụ"]
    GEM --> LMV["LayoutLMv3"]
    PYM --> CHK{"Tự kiểm tra chất lượng (tối đa 3 vòng)"}
    OCR --> CHK
    LMV --> CHK
    CHK -->|"Đạt chuẩn"| OK["Đóng gói thành SourceChunk chuyển cho RAG"]
    CHK -->|"Lỗi hoặc rỗng và còn vòng thử"| DEC

    classDef main fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef dec fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef tool fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d

    class RANK,FEAT main
    class DEC,CHK dec
    class Q,OCR,PYM,GEM,LMV tool
    class OK ok
```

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
| **`allow_remote = False`** *(Mặc định)* | Chạy sản xuất ổn định, không tốn tiền API, không cần mạng | Trang không có lớp chữ số → chạy OCR; trang có lớp chữ số → chạy PyMuPDF. Nếu lỗi hoặc rỗng thì dự phòng 1 lần sang OCR. **Không bao giờ gọi Gemini.** |
| **`allow_remote = True`** *(Tùy chọn)* | Chẩn đoán hoặc xử lý PDF học thuật bố cục rối | Các trang rõ ràng vẫn tự quyết bằng luật nhanh (tiết kiệm API); chỉ những trang **mơ hồ** mới hỏi Gemini Router chọn công cụ và Gemini Critique chấm lại kết quả. |

---

⬅️ [Trang chủ Dự án](../README.md) | ➡️ [Chương 2: Thuật toán Trích xuất, Cửa sổ Trượt & Guardrails](./02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)
