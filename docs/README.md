# Báo cáo Kỹ thuật Toàn phần: Kiến trúc Hệ thống Multi-Agent RAG Có Kiểm chứng và Triển khai Đa chế độ trên Hạ tầng GPU Hạn chế

## Tóm tắt (Abstract)

Trong những năm gần đây, mô hình **Retrieval-Augmented Generation (RAG)** đã trở thành phương pháp chủ đạo nhằm giảm thiểu ảo giác và cập nhật tri thức ngoài cho các mô hình ngôn ngữ lớn (LLM). Tuy nhiên, khi áp dụng vào kho tài liệu học thuật và kỹ thuật phức tạp — vốn chứa nhiều công thức toán học LaTeX, biểu đồ trực quan, trang scan và cấu trúc lập luận trải dài trên nhiều trang hoặc nhiều văn bản — các hệ thống RAG truyền thống thường bộc lộ bốn điểm nghẽn căn bản: *truy xuất mù ngữ cảnh một lượt*, *thiếu cơ chế kiểm chứng mệnh đề ở mức nguyên tử*, *mất mát thông tin đa phương thức*, và *sự phụ thuộc cứng vào một hạ tầng suy luận duy nhất*.

Nghiên cứu này trình bày thiết kế, hiện thực hóa và đánh giá thực nghiệm toàn diện hệ thống **Multi-Agent RAG**. Thay vì sử dụng một chuỗi xử lý tuyến tính đơn giản, hệ thống mô hình hóa quá trình suy luận thành một đồ thị trạng thái có chu trình tự sửa lỗi (`LangGraph StateGraph`, gồm 12 nút xử lý), kết hợp bộ lập kế hoạch định tuyến `AgenticSupervisorPlanner`, cơ chế kiểm chứng hai tầng (`Inner Critic` và `NLI Fact-Checker`) cùng tầng kiểm toán trích dẫn hậu xử lý (`Citation Audit`). Để giải quyết bài toán triển khai trên phần cứng phổ thông nhưng vẫn bảo đảm chất lượng suy luận chuyên sâu, hệ thống đề xuất cổng điều phối **6 chế độ thực thi cô lập (`ModelGateway`)** và kiến trúc **cụm 7 mô hình chuyên biệt (8 thành phần trọng số)** vận hành đồng thời trên **Kaggle Dual Tesla T4 (2 × 15 GB VRAM)** thông qua chia sẻ mô hình nền `Qwen2.5-7B-Instruct` 4-bit NF4, kỹ thuật **Multi-LoRA / rsLoRA Hot-Swap** và quy trình căn chỉnh hai giai đoạn (`SFT` → `DPO` / `RPO`).

Kết quả thực nghiệm cho thấy hệ thống đạt được sự cân bằng linh hoạt giữa tốc độ và độ tin cậy: trên tập đánh giá triệt tiêu 100 truy vấn đa ngành, việc kết hợp truy xuất lai và Reranker tinh chỉnh LoRA giúp nâng `nDCG@10` từ `0.614` lên `0.759` và `MRR@10` đạt `0.781`; trong khi kiểm thử đối chứng End-to-End trên giao diện thực tế (`CPU Min`, `Gemini API`, `GPU Finetune`) và bộ bài toán Toán học `THTT 572` khẳng định khả năng trích xuất chính xác, hiển thị KaTeX với `0` lỗi render và kiểm soát tốt các trường hợp ngoại lệ biên.

### Các Đóng góp Khoa học Chính
1. **Mô hình hóa Điều phối Đa tác tử Có trạng thái & Cơ chế Tự phục hồi:** Xây dựng đồ thị 12 nút với hợp đồng trạng thái `AgentState` và cơ chế làm sạch ngữ cảnh thử lại `ATTEMPT_STATE_RESET_FIELDS`, cho phép hệ thống tự phát hiện khoảng trống bằng chứng và truy vấn bổ sung mà không gây nhiễm ngữ cảnh giữa các vòng lặp.
2. **Kiến trúc Đa chế độ Cô lập Tuyệt đối (`ModelGateway`):** Chuẩn hóa 6 chế độ vận hành (`cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`) với chính sách ngăn chặn rò rỉ/fallback ngầm sang API đám mây.
3. **Tối ưu Hóa Huấn luyện & Phục vụ 7 Mô hình trên Dual T4:** Kết hợp chia sẻ mô hình nền 4-bit, `rsLoRA`, `RPO/DPO`, phân loại NLI có trọng số bất đối xứng (`class_weights`) và tái huấn luyện vòng 2 (`retrain_lora_t4x2` trên `taidng/UIT-ViQuAD2.0`), giữ tổng mức tiêu thụ VRAM thực tế ở mức `12.80 / 30.0 GB`.
4. **Hệ thống Kiểm toán Trích dẫn & Giao diện Minh bạch (Trustworthy AI):** Kết hợp pipeline OCR/LaTeX/Figure, đối chiếu số liệu `Citation Audit` và giao diện web Monochrome hỗ trợ theo dõi tiến trình tác tử, KaTeX và đối chiếu nguồn trực tiếp.

---

## Cấu trúc Toàn văn Báo cáo

| Chương | Tên Chương & Liên kết | Nội dung Trọng tâm |
|---|---|---|
| **Chương 1** | [01_tong_quan_va_bai_toan.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/01_tong_quan_va_bai_toan.md) | Bối cảnh nghiên cứu, phân tích hạn chế của RAG cổ điển, câu hỏi nghiên cứu, mục tiêu và kiến trúc tổng thể. |
| **Chương 2** | [02_kien_truc_he_thong_stategraph.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/02_kien_truc_he_thong_stategraph.md) | Thiết kế đồ thị `StateGraph` 12 nút, hợp đồng `AgentState`, kiểm chứng 2 tầng, vòng lặp `retry_loop_node` và `AgenticSupervisorPlanner`. |
| **Chương 3** | [03_chi_tiet_6_che_do_thuc_thi.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/03_chi_tiet_6_che_do_thuc_thi.md) | Chính sách cô lập `ModelGateway`, phân tích 6 chế độ thực thi, cơ chế định tuyến `hybrid` và tối ưu `gpu_finetune`. |
| **Chương 4** | [04_huan_luyen_va_cum_7_mo_hinh_kaggle.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/04_huan_luyen_va_cum_7_mo_hinh_kaggle.md) | Cơ sở toán học, chi tiết huấn luyện 7 mô hình, thống kê bộ dữ liệu, tái huấn luyện Round 2 và hạ tầng Dual T4 / Cloudflare Tunnel. |
| **Chương 5** | [05_backend_pipeline_du_lieu_va_pdf.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/05_backend_pipeline_du_lieu_va_pdf.md) | Kiến trúc FastAPI, mô hình dữ liệu SQLite 5 bảng, pipeline PDF/OCR/LaTeX/Figure và kiểm toán trích dẫn (`Citation Audit`). |
| **Chương 6** | [06_giao_dien_nguoi_dung_va_trai_nghiem.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/06_giao_dien_nguoi_dung_va_trai_nghiem.md) | Thiết kế giao diện Monochrome hướng minh bạch, Popover điều phối 2 tab, thanh tiến trình 3-dots, KaTeX và Clean View. |
| **Chương 7** | [07_thuc_nghiem_benchmark_va_danh_gia.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/07_thuc_nghiem_benchmark_va_danh_gia.md) | Thiết lập thực nghiệm, nghiên cứu triệt tiêu (`A1–A4`), benchmark đối chứng 3 chế độ, kiểm thử 10 chủ đề & Toán `THTT 572`, đo đạc VRAM. |
| **Chương 8** | [08_han_che_va_huong_phat_trien.md](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/08_han_che_va_huong_phat_trien.md) | Tổng kết kết quả đạt được, phân tích thẳng thắn các hạn chế hiện hữu và định hướng nghiên cứu phát triển. |
