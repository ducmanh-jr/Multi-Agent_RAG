# Chương 6: Thiết kế Giao diện Hướng Minh bạch (Trustworthy AI UI)

## 6.1. Triết lý Thiết kế Monochrome và Nguyên tắc Human-in-the-Loop

Đối với một hệ thống RAG đa tác tử phục vụ nghiên cứu, giao diện người dùng không chỉ đóng vai trò khung nhập câu hỏi và hiển thị văn bản trả lời, mà còn phải truyền tải được **trạng thái suy luận** và **bằng chứng kiểm chứng** một cách trực quan, giảm thiểu gánh nặng nhận thức cho người đọc. Xuất phát từ nguyên tắc đó, giao diện Web SPA của dự án ([index.html](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/web/index.html), [style.css](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/web/assets/css/style.css), [app.js](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/web/assets/js/app.js)) được thiết kế theo phong cách **Monochrome tối giản (Đen – Trắng – Xám trung tính)**.

Bảng màu đơn sắc có độ tương phản cao giúp làm nổi bật những thành phần thực sự quan trọng trong nghiên cứu: cấu trúc đề mục, công thức toán học **KaTeX**, khối mã nguồn và thẻ trích dẫn nguồn theo trang. Bố cục gồm hai khu vực rõ ràng: thanh bên trái (Sidebar) quản lý lịch sử phiên chat (`chat_sessions`), danh sách tài liệu PDF hỗ trợ chọn nhiều tệp cùng lúc, cùng liên kết tới trang giám sát nhật ký `/web/log`; và không gian làm việc trung tâm (Workspace) dành cho đối thoại nghiên cứu, đi kèm hiệu ứng nền tuyết rơi nhẹ nhàng ([bg-effects.js](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/web/assets/js/bg-effects.js)) không gây phân tâm khi đọc tài liệu dài.

---

## 6.2. Luồng Tương tác và Các Thành phần Cốt lõi

Mối liên kết giữa thao tác của người dùng trên trình duyệt và các dịch vụ backend được tổ chức thành một vòng khép kín liền mạch:

```mermaid
flowchart TD
    subgraph UI["Giao diện Web Monochrome (SPA)"]
        USER["Người dùng Nghiên cứu"]
        SB["Sidebar: Phiên Chat & Chọn Đa PDF"]
        POP["Agent Popover: Chọn gpu_finetune, Tunnel URL & Quota"]
        INPUT["Khung Nhập liệu + Lệnh Slash + Phím tắt"]
        TRAIN["Thanh Tiến trình 3-Dots Sliding Train"]
        WS["Workspace: KaTeX + Thẻ Hình ảnh + Nguồn Trích dẫn"]
        CLEAN["Chế độ Clean View (Ẩn ký hiệu trích dẫn)"]
        USER --> SB
        USER --> POP
        USER --> INPUT
        WS -->|"Bật / Tắt"| CLEAN
    end

    INPUT -->|"POST /api/research/stream"| API["FastAPI Backend + LangGraph"]
    API -->|"Cập nhật từng Tác tử"| TRAIN
    API -->|"Kết quả Đã kiểm toán"| WS
```

Các tính năng tương tác trọng yếu được thiết kế nhằm hỗ trợ tối đa cho người nghiên cứu và công tác kiểm thử:

1. **Bảng Điều phối Agent Popover (2 Tab):** Cho phép người dùng chuyển đổi tức thì giữa 6 chế độ thực thi (`cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`), tinh chỉnh chế độ riêng cho từng tác tử, nhập **Kaggle Cloudflare Tunnel URL** & **Admin Token** để kiểm tra trạng thái GPU từ xa, đồng thời theo dõi hạn mức sử dụng Gemini API trong ngày (ví dụ `0 / 1.500`).
2. **Thanh Trạng thái Tiến trình Tác tử (3-Dots Sliding Train):** Thay vì hiển thị một vòng quay chờ thụ động, giao diện phản ánh trực tiếp nút tác tử đang thực thi (`Router`, `Retrieval`, `Reader`, `Summarizer`, `FactChecker`, `Writer`) cùng hiệu ứng chuyển động 3 chấm, giúp người dùng nhận biết hệ thống đang ở giai đoạn truy xuất hay đang kiểm chứng.
3. **Render Công thức KaTeX và Thẻ Hình ảnh Minh họa:** Toàn bộ công thức inline (`$...$`) và block (`$$...$$`) được biên dịch qua thư viện **KaTeX**. Nhờ lớp hậu xử lý loại bỏ các thẻ không tương thích (như `\tag{...}`), các bài toán phức tạp đạt `0` lỗi hiển thị (`.katex-error`). Khi câu trả lời đề cập tới hình vẽ trong PDF (chẳng hạn `Figure 2`), ảnh minh họa được nạp trực tiếp từ `/api/documents/{doc_id}/figures/{figure_id}`.
4. **Chế độ Clean View và Đối chiếu Nguồn Trích dẫn:** Người dùng có thể chuyển đổi linh hoạt giữa chế độ xem đầy đủ trích dẫn theo từng đoạn/trang và chế độ **Clean View** (`stripCitationsForCleanView`) để đọc văn bản liền mạch như một bài báo tổng hợp, đồng thời mở rộng bảng nguồn và `reasoning_trace` bất cứ lúc nào để kiểm chứng.
5. **Hệ thống Phím tắt và Lệnh Slash 1-Click:** Giao diện tích hợp các phím tắt quen thuộc (`Ctrl + K` tìm kiếm/điều hướng, `Ctrl + B` đóng/mở Sidebar, `Ctrl + S` thao tác nhanh phiên làm việc) cùng menu gợi ý lệnh slash (`/tom-tat`, `/phan-tich`, `/so-sanh`, `/tim-kiem`) giúp chuẩn hóa thao tác truy vấn phức tạp chỉ bằng một cú nhấp chuột.

---

⬅️ [Chương 5: Backend & Pipeline Dữ liệu](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/05_backend_pipeline_du_lieu_va_pdf.md) | 📑 [Mục lục](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/README.md) | ➡️ [Chương 7: Thực nghiệm & Benchmark](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/07_thuc_nghiem_benchmark_va_danh_gia.md)
