# Chương 1: Tổng quan Nghiên cứu và Đặt Bài toán

## 1.1. Bối cảnh và Đặt vấn đề

Sự phát triển nhanh chóng của các mô hình ngôn ngữ lớn (LLM) đã mở ra khả năng đọc hiểu và tổng hợp tri thức tự động ở quy mô chưa từng có. Tuy nhiên, khi đưa LLM vào các bài toán tra cứu chuyên sâu trên tài liệu khoa học, hồ sơ kỹ thuật hoặc giáo trình chuyên ngành, mô hình thuần túy thường gặp phải hai rào cản lớn: tri thức đóng băng tại thời điểm huấn luyện và xu hướng "ảo giác" (hallucination) khi phải trả lời những chi tiết không nằm trong vùng nhớ tham số. Kiến trúc **Retrieval-Augmented Generation (RAG)** ra đời như một hướng tiếp cận tất yếu nhằm neo câu trả lời của mô hình vào ngữ cảnh thực tế được truy xuất từ kho tài liệu.

Dẫu vậy, qua khảo sát và thực nghiệm trên các hệ thống RAG thế hệ đầu (thường được gọi là *Naive RAG* — gồm một bước cắt đoạn, một lượt tìm kiếm vector và một lời gọi sinh văn bản), chúng tôi nhận thấy bốn hạn chế mang tính hệ thống khiến chúng khó đáp ứng được yêu cầu khắt khe của môi trường nghiên cứu:

Thứ nhất là **sự mù ngữ cảnh do truy xuất một lượt (Blind Single-Shot Retrieval)**. Khi người dùng đặt một câu hỏi phức hợp — chẳng hạn yêu cầu so sánh hai phương pháp nằm ở hai tài liệu PDF khác nhau, hoặc tóm tắt toàn bộ một báo cáo kỹ thuật — một lượt tìm kiếm top-$k$ truyền thống rất dễ bị thiên lệch về một tài liệu dài hơn hoặc bỏ sót các đoạn chuyển tiếp quan trọng. Nếu kết quả truy xuất ban đầu thiếu hụt, hệ thống không có cơ chế tự nhận biết để đặt lại truy vấn bổ sung.

Thứ hai là **khoảng trống kiểm chứng ở mức mệnh đề (Lack of Atomic Verification)**. Ngay cả khi đoạn văn bản được truy xuất có chứa thông tin đúng, LLM trong quá trình diễn giải lại có thể vô tình ghép nhầm con số, suy diễn quá mức hoặc làm sai lệch điều kiện của một định lý. Nếu thiếu bước tách câu trả lời thành từng mệnh đề độc lập và đối chiếu ngược lại văn bản gốc, người dùng cuối không có cơ sở để tin tưởng hoàn toàn vào báo cáo được sinh ra.

Thứ ba là **điểm mù đa phương thức (Multimodal Blindness)**. Tài liệu học thuật hiếm khi chỉ là văn bản thuần túy; tri thức cốt lõi thường nằm trong các công thức toán học, bảng biểu, đồ thị thực nghiệm hoặc các trang tài liệu dạng ảnh scan. Các bộ tách văn bản thông thường làm gãy cấu trúc ký hiệu toán học hoặc bỏ qua hoàn toàn nội dung biểu đồ.

Thứ tư là **sự phụ thuộc cứng vào hạ tầng suy luận (Single-Backend Lock-in)**. Một hệ thống chỉ dựa vào API đám mây sẽ đối mặt với bài toán chi phí và bảo mật dữ liệu nội bộ; ngược lại, một hệ thống chỉ chạy trên CPU cục bộ lại bị giới hạn nặng về năng lực lập luận và tổng hợp ngôn ngữ.

---

## 1.2. Câu hỏi Nghiên cứu và Mục tiêu Kỹ thuật

Từ bốn vấn đề thực tiễn nêu trên, nghiên cứu này đặt ra ba câu hỏi trọng tâm:
1. *Làm thế nào để tổ chức một quy trình suy luận đa tác tử có khả năng tự phát hiện khoảng trống thông tin, tự điều chỉnh truy vấn và từ chối an toàn khi bằng chứng không đủ?*
2. *Làm thế nào để huấn luyện và vận hành đồng thời nhiều mô hình chuyên biệt cho từng vai trò (định tuyến, đọc bố cục, tóm tắt, phê bình, kiểm chứng, biên tập, nhúng và tái xếp hạng) trên phần cứng GPU phổ thông có bộ nhớ hạn chế (Dual Tesla T4)?*
3. *Làm thế nào để thiết kế một kiến trúc thực thi linh hoạt cho phép chuyển đổi hoặc cô lập hoàn toàn giữa CPU cục bộ, Cloud API và GPU từ xa mà không làm sai lệch hành vi hệ thống?*

Để trả lời các câu hỏi này, dự án **Multi-Agent RAG** hướng tới các mục tiêu kỹ thuật cụ thể được tóm tắt trong bảng sau:

| Trụ cột Mục tiêu | Cách tiếp cận Kiến trúc trong Dự án |
|---|---|
| **Tính trung thực & Có căn cứ (Groundedness)** | Tách phát biểu thành các `AtomicClaim`, chạy kiểm chứng hai tầng (`Inner Critic` và `fact_checker_node`), kích hoạt `retry_loop_node` khi thiếu bằng chứng và đối chiếu số liệu hậu xử lý qua `citation_audit.py`. |
| **Điều phối Ngữ cảnh Thông minh** | Sử dụng `AgenticSupervisorPlanner` phân loại ý định ngay từ cửa ngõ đồ thị, hỗ trợ lệnh slash (`/tom-tat`, `/phan-tich`, `/so-sanh`, `/tim-kiem`) và xử lý ngoại lệ trang ngoài phạm vi. |
| **Xử lý Đa phương thức (Text + Math + Figure)** | Kết hợp `PyMuPDF`, `RapidOCR`, trích xuất công thức LaTeX (`figure_reader.py`), phân tích hình ảnh minh họa và chuẩn hóa hiển thị bằng **KaTeX**. |
| **Cô lập Hạ tầng & Đa chế độ (`ModelGateway`)** | Thiết kế 6 chế độ thực thi độc lập (`cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`), ngăn chặn tuyệt đối việc fallback ngầm sang Gemini khi chạy cục bộ hoặc GPU. |
| **Tối ưu Hóa Dual T4 (2 × 15 GB VRAM)** | Chia sẻ mô hình nền `Qwen2.5-7B-Instruct` 4-bit NF4 kết hợp **Multi-LoRA / rsLoRA Hot-Swap** cho cụm 7 mô hình, đồng thời hỗ trợ `Qwen2.5-32B-Instruct-AWQ` (`TP=2`) ở chế độ `gpu_max`. |

---

## 1.3. Kiến trúc Tổng thể và Phạm vi Các Phân hệ

Xét trên bình diện toàn hệ thống, **Multi-Agent RAG** được tổ chức theo kiến trúc phân tầng rõ ràng giữa lớp tương tác người dùng, lớp điều phối logic và lớp hạ tầng suy luận. Mối liên kết giữa bốn phân hệ cốt lõi được minh họa trong sơ đồ dưới đây:

```mermaid
flowchart LR
    subgraph L1["1. Giao diện & API"]
        UI["Web UI Monochrome (SPA + KaTeX)"]
        API["FastAPI Backend + SQLite"]
        UI <-->|"REST / SSE"| API
    end

    subgraph L2["2. Điều phối Đa tác tử"]
        GRAPH["LangGraph StateGraph (12 Nút)"]
        SUP["Supervisor Planner + Kiểm chứng 2 tầng"]
        GRAPH --- SUP
    end

    subgraph L3["3. Hạ tầng Thực thi (ModelGateway)"]
        GW["Định tuyến Cô lập 6 Chế độ"]
        GPU_FN["Ưu tiên 1: gpu_finetune (Cụm 7 Mô hình Dual T4)"]
        GPU_MAX["Ưu tiên 2: gpu_max (Qwen2.5-32B-AWQ)"]
        CPU["Cục bộ: cpu_min / cpu_max"]
        GEM["Đám mây: Gemini API (Cô lập)"]
        GW -->|"Chế độ ưu tiên"| GPU_FN
        GW -->|"Dự phòng GPU"| GPU_MAX
        GW -->|"Ngoại tuyến"| CPU
        GW -->|"Cloud API"| GEM
    end

    API --> GRAPH
    GRAPH --> GW
```

Trong kiến trúc này, mỗi phân hệ đảm nhận một trách nhiệm chuyên biệt nhưng gắn kết chặt chẽ với nhau:
- **Phân hệ Điều phối Đa tác tử (`main/core/`):** Đóng vai trò "bộ não" trung tâm, nơi đồ thị trạng thái `StateGraph` gồm 12 nút vận hành xoay quanh cấu trúc dữ liệu `AgentState`, phối hợp cùng `AgenticSupervisorPlanner` để quyết định luồng đi của từng truy vấn.
- **Phân hệ Thực thi & Cổng Mô hình (`main/modes/` & `model_gateway.py`):** Đóng vai trò lớp trừu tượng hóa hạ tầng, giúp cùng một đồ thị logic có thể chạy mượt mà trên CPU thuần túy, Google Gemini API hoặc cụm GPU Kaggle thông qua Cloudflare Tunnel.
- **Phân hệ Xử lý Dữ liệu, PDF & Huấn luyện (`tools.py`, `figure_reader.py`, `citation_audit.py`, `db.py`, `kaggle/`):** Đảm nhận việc chuyển hóa tài liệu thô thành đơn vị bằng chứng chuẩn hóa (`SourceUnit`), lưu trữ bền vững trên SQLite (`workspace.db`), cũng như quy trình huấn luyện và phục vụ cụm 7 mô hình chuyên biệt trên Dual T4.
- **Phân hệ Giao diện & API (`main/api/` & `main/web/`):** Cung cấp cổng giao tiếp REST/SSE qua FastAPI và giao diện Web SPA phong cách Monochrome, giúp người dùng quan sát tiến trình từng tác tử, kiểm tra trích dẫn theo trang và đọc công thức toán học trực quan.

Bố cục các chương tiếp theo của tài liệu lần lượt đi sâu vào từng phân hệ theo đúng trình tự từ kiến trúc điều phối trung tâm (Chương 2), cơ chế 6 chế độ thực thi (Chương 3), phương pháp huấn luyện và tối ưu cụm 7 mô hình (Chương 4), thiết kế backend và pipeline xử lý tài liệu (Chương 5), thiết kế giao diện (Chương 6), cho tới phần thực nghiệm đánh giá toàn diện (Chương 7) và kết luận hướng phát triển (Chương 8).

---

📑 [Mục lục](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/README.md) | ➡️ [Chương 2: Kiến trúc Hệ thống & StateGraph](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/02_kien_truc_he_thong_stategraph.md)
