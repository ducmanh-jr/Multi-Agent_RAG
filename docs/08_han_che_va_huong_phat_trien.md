# Chương 8: Kết luận, Hạn chế Hiện hữu và Hướng Phát triển

## 8.1. Tổng kết các Kết quả Đạt được

Qua quá trình thiết kế, xây dựng, huấn luyện và kiểm chứng thực nghiệm, hệ thống **Multi-Agent RAG** đã hoàn thành trọn vẹn các mục tiêu nghiên cứu đặt ra ở Chương 1:
- **Về mặt điều phối suy luận:** Đồ thị trạng thái `StateGraph` 12 nút kết hợp `AgenticSupervisorPlanner`, kiểm chứng hai tầng và cơ chế làm sạch trạng thái `ATTEMPT_STATE_RESET_FIELDS` đã thay thế mô hình RAG tuyến tính dễ sai sót bằng một quy trình có khả năng tự phát hiện khoảng trống thông tin và dừng an toàn (*fail-closed*) khi kiểm chứng thất bại.
- **Về mặt kiến trúc hạ tầng:** Cổng `ModelGateway` chuẩn hóa 6 chế độ thực thi cô lập tuyệt đối, cho phép hệ thống vận hành linh hoạt từ CPU cục bộ, Cloud API (`gemini`) cho tới GPU từ xa mà không xảy ra rò rỉ dữ liệu ngoài chính sách.
- **Về mặt huấn luyện và tối ưu phần cứng:** Cụm **7 mô hình chuyên biệt** sử dụng chung mô hình nền `Qwen2.5-7B-Instruct` 4-bit NF4, kỹ thuật `rsLoRA`, căn chỉnh `SFT` → `DPO/RPO` và tái huấn luyện vòng 2 (`retrain_lora_t4x2` trên `taidng/UIT-ViQuAD2.0`) đã vận hành ổn định trên Kaggle Dual T4 với tổng mức tiêu thụ chỉ `12.80 / 30.0 GB` VRAM, đồng thời cải thiện rõ rệt các chỉ số truy xuất (`nDCG@10 = 0.759`, `MRR@10 = 0.781`).

---

## 8.2. Phân tích Các Hạn chế Hiện hữu

Bên cạnh những kết quả đạt được, việc nhìn nhận thẳng thắn các giới hạn hiện tại là cơ sở quan trọng để định hướng nâng cấp hệ thống:

1. **Độ trễ tích lũy trên chuỗi suy luận tuần tự (`gpu_finetune`):** Do phải đi qua nhiều tác tử kế tiếp nhau trên phần cứng T4 (`Retrieval` → `Reader` → `Summarizer` → `FactChecker` → `Writer`, cộng thêm `retry_loop_node` khi thiếu bằng chứng), thời gian phản hồi End-to-End trên `gpu_finetune` hiện dao động ở mức `18.7s`–`35.4s` cho truy vấn tiêu chuẩn và lên tới `66.1s` với bài toán toán học dài.
2. **Tính tạm thời của phiên Kaggle và Quick Tunnel:** Hạ tầng Kaggle giới hạn thời gian hoạt động của mỗi phiên notebook và URL của `trycloudflare.com` thay đổi sau mỗi lần khởi động lại, đòi hỏi thao tác cập nhật lại `Tunnel URL` và `Admin Token` trên giao diện web.
3. **Sự chưa đồng bộ ở một số kiểm tra biên giữa các chế độ:** Thực nghiệm trên truy vấn `B4` (*"Tóm tắt trang 0"*) cho thấy trong khi `gpu_finetune` từ chối chính xác ngay trong `0.7s`, cả `cpu_min` và `gemini` đều bỏ qua kiểm tra giới hạn trang; đồng thời `gemini` đôi khi bỏ sót cặp dấu `$$` quanh công thức block (như ở `B1`).
4. **Giới hạn của chế độ trích xuất thuần (`cpu_min`) và OCR toán học phức tạp:** Ở `cpu_min`, câu trả lời chỉ dừng ở mức ghép đoạn văn bản thô (0 công thức KaTeX chuẩn, dễ dính lỗi render `$` giả trên biến cấu hình); còn với các trang tạp chí toán học scan 2 cột mật độ ký hiệu cao, bộ trích xuất vẫn phụ thuộc vào tầng hậu xử lý `sanitize_answer_prose`.

---

## 8.3. Lộ trình Nghiên cứu và Phát triển Tiếp theo

Để khắc phục các hạn chế trên và mở rộng quy mô ứng dụng, lộ trình phát triển hệ thống được chia thành ba giai đoạn nối tiếp:

```mermaid
flowchart LR
    subgraph P0["Hiện tại (Nền tảng Vững chắc)"]
        NOW["StateGraph 12 Nút + Cụm 7 Mô hình gpu_finetune + 6 Chế độ"]
    end

    subgraph P1["Ngắn hạn (Tối ưu & Đồng bộ)"]
        SHORT["Prefix Caching + Đồng bộ Boundary Guard + Bộ Test Hồi quy"]
    end

    subgraph P2["Trung hạn (Mở rộng Trí tuệ)"]
        MID["Native VLM Reader (Qwen2.5-VL) + GraphRAG Đa tài liệu"]
    end

    subgraph P3["Dài hạn (Quy mô Tổ chức)"]
        LONG["Multi-Tenant Workspace + Quản trị Quota GPU Nội bộ"]
    end

    NOW --> SHORT
    SHORT --> MID
    MID --> LONG
```

- **Trong ngắn hạn:** Đồng bộ hóa logic kiểm tra trang ngoài phạm vi và bộ chuẩn hóa `$$` cho công thức block sang tất cả các chế độ (`cpu_min`, `cpu_max`, `gemini`); kích hoạt Prefix Caching trên vLLM/T4 để cắt giảm 30–40% độ trễ lặp prompt; và tự động hóa bộ kiểm thử hồi quy định kỳ dựa trên 4 truy vấn chuẩn `B1`–`B4` cùng tập Toán `THTT 572`.
- **Trong trung hạn:** Nâng cấp `02_agent2_reader` lên kiến trúc **Vision-Language Model (VLM)** đầu-cuối (như `Qwen2.5-VL`) để đọc trực tiếp bảng biểu, đồ thị và công thức từ ảnh trang PDF mà không phụ thuộc nhiều tầng OCR rời; đồng thời bổ sung chỉ mục đồ thị tri thức (**GraphRAG**) phục vụ phân tích liên kết chéo trên các bộ tài liệu lớn.
- **Trong dài hạn:** Mở rộng kiến trúc lưu trữ SQLite/Backend sang mô hình **Multi-Tenant Workspace** hỗ trợ phân quyền người dùng, cách ly dữ liệu theo nhóm nghiên cứu và quản trị hạn mức tài nguyên GPU nội bộ.

---

⬅️ [Chương 7: Thực nghiệm & Benchmark](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/07_thuc_nghiem_benchmark_va_danh_gia.md) | 📑 [Mục lục](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/README.md)
