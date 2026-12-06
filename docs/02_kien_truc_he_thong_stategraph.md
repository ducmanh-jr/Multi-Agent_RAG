# Chương 2: Kiến trúc Điều phối Đa tác tử dựa trên StateGraph

## 2.1. Từ Pipeline Tuyến tính đến Đồ thị Trạng thái Có Chu trình

Trong các thiết kế RAG cổ điển, luồng xử lý thường đi theo một đường thẳng cố định: *nhận câu hỏi → tìm kiếm đoạn văn → ghép prompt → sinh câu trả lời*. Cách tiếp cận tuyến tính này bộc lộ sự mong manh rõ rệt khi gặp các tình huống thực tế đa dạng: một câu chào hỏi thông thường lại bị ép đi qua bước tìm kiếm PDF tốn kém, một câu hỏi mơ hồ không được yêu cầu làm rõ mà vẫn ép mô hình đoán mò, hoặc một bản tóm tắt thiếu số liệu vẫn đi thẳng tới người dùng cuối.

Để khắc phục triệt để những hạn chế đó, hệ thống **Multi-Agent RAG** mô hình hóa toàn bộ quá trình suy luận dưới dạng một **đồ thị trạng thái có hướng và có chu trình phản hồi (`LangGraph StateGraph`)**, được cài đặt tại [graph.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/graph.py#L694-L956). Kiến trúc đồ thị này mang lại ba năng lực cốt lõi:
1. **Phân nhánh sớm theo ý định:** Ngay tại nút đầu vào, hệ thống nhận diện bản chất truy vấn để chọn đường đi tối ưu (trả lời trực tiếp, gọi công cụ, phản hồi mẫu, tìm nguồn mới hoặc truy xuất PDF cục bộ), tránh lãng phí tài nguyên cho những tác vụ không cần RAG.
2. **Kiểm chứng phân tầng (Two-Tier Verification):** Mọi câu trả lời nghiên cứu đều phải đi qua hai cửa kiểm soát độc lập trước khi được phép biên tập thành báo cáo cuối cùng.
3. **Tự phục hồi có kiểm soát và cơ chế Fail-Closed:** Khi bằng chứng chưa đủ, đồ thị cho phép quay lại truy xuất bổ sung qua vòng lặp thử lại; nhưng khi chạm giới hạn hoặc gặp lỗi kiểm chứng kỹ thuật, hệ thống chủ động dừng an toàn và xuất cảnh báo minh bạch thay vì che giấu rủi ro.

---

## 2.2. Cấu trúc Đồ thị 12 Nút (`StateGraph`)

Đồ thị điều phối trung tâm gồm **12 nút xử lý** liên kết qua các cạnh tĩnh và các hàm định tuyến điều kiện (`route_after_orchestrator`, `route_after_scout`, `route_after_summarizer`, `route_after_fact_check`), được biểu diễn trực quan như sau:

```mermaid
flowchart TD
    N_START(["Bắt đầu"]) --> ORCH["orchestrator_router"]

    ORCH -->|"CHAT / GENERAL_QA"| DIRECT["direct_assistant_node"]
    ORCH -->|"TOOL_TASK"| TASK["task_execution_node"]
    ORCH -->|"REJECT / CLARIFY"| TMPL["template_response_node"]
    ORCH -->|"Need external or new source"| SCOUT["scout_node"]
    ORCH -->|"LOCAL_PDF / Selected PDFs"| RET["retrieval_node"]

    DIRECT --> N_END(["Kết thúc"])
    TASK --> N_END
    TMPL --> N_END

    SCOUT -->|"Found valid source"| RET
    SCOUT -->|"REJECT / CLARIFY / Error"| TMPL

    RET --> READ["reader_node"]
    READ --> SUM["summarizer_node"]

    SUM -->|"Pass Tier 1"| FC["fact_checker_node"]
    SUM -->|"Missing evidence + retries left"| RETRY["retry_loop_node"]
    SUM -->|"VERIFICATION_FAILED / Max retries"| ESC["escalation_node"]

    FC -->|"Pass Tier 2"| WRITER["writer_node"]
    FC -->|"Not enough info + retries left"| RETRY
    FC -->|"Max retries / Failed"| ESC

    RETRY --> RET
    WRITER --> N_END
    ESC --> N_END
```

Nhìn vào sơ đồ trên, có thể chia 12 nút thành ba nhóm chức năng rõ rệt:

### Nhóm 1: Định tuyến Đầu vào và Xử lý Nhanh
- **`orchestrator_router`:** Cổng tiếp nhận đầu tiên của mọi yêu cầu. Nút này ủy quyền cho `AgenticSupervisorPlanner` phân tích ngữ nghĩa câu hỏi, ánh xạ các lệnh slash chuyên biệt (`/tom-tat`, `/phan-tich`, `/so-sanh`, `/tim-kiem`) và xác định `primary_intent`.
- **`direct_assistant_node`:** Đảm nhận các câu hỏi hội thoại thông thường hoặc kiến thức chung không gắn với tài liệu PDF.
- **`task_execution_node`:** Thực thi `_run_task_execution` kết hợp `ToolRegistry` cho các tác vụ mang tính công cụ như tính toán biểu thức an toàn (`safe_math_eval`) hoặc thao tác đọc trang chỉ định.
- **`template_response_node`:** Trả về phản hồi có cấu trúc khi câu hỏi bị từ chối (`REJECT`), cần người dùng làm rõ (`CLARIFY`), hoặc không tìm thấy nguồn hợp lệ sau bước `scout_node`.
- **`scout_node`:** Thực hiện định vị nguồn tài liệu mới hoặc tìm kiếm nguồn nghiên cứu bên ngoài trong nhánh câu hỏi hỗn hợp (`MIXED_QA`), đồng thời gắn thẻ `source_type` để phân biệt rõ giữa tài liệu nội bộ người dùng tải lên và nguồn tham khảo mở rộng.

### Nhóm 2: Chuỗi Suy luận Nghiên cứu Cốt lõi
- **`retrieval_node`:** Chịu trách nhiệm truy xuất các đoạn văn bản và trang tài liệu liên quan nhất từ kho PDF đã chọn, đồng thời chuẩn hóa đầu ra thành tập `SourceUnit` phục vụ cho toàn bộ các bước sau.
- **`reader_node`:** Không chỉ đọc sâu nội dung văn bản của các trang được chọn, nút này còn gọi `add_figure_evidence` và `add_vision_equation_evidence` (từ `core.figure_qa`) để trích xuất bổ sung thông tin từ biểu đồ và công thức toán học dưới dạng ảnh/LaTeX.
- **`summarizer_node`:** Tổng hợp câu trả lời nháp (`answer`), bóc tách danh sách mệnh đề (`claims`) kèm khoảng bằng chứng (`evidence_spans`), sau đó kích hoạt bộ tự phê bình nội tại (Inner Critic — Tầng 1) để tự kiểm tra xem bản nháp đã thực sự bám sát bằng chứng hay chưa.
- **`fact_checker_node`:** Thực hiện kiểm chứng Tầng 2 độc lập bằng cách đối chiếu từng `AtomicClaim` với `source_units` và `retrieved_docs`, gán nhãn độ tin cậy (`fact_check_label`) và chi tiết `claim_check_results`.

### Nhóm 3: Tự phục hồi, Fail-Closed và Biên tập Cuối
- **`retry_loop_node`:** Nút điều phối vòng lặp khi một trong hai tầng kiểm chứng phát hiện thiếu bằng chứng (`EvidenceGap`) và số lần thử lại vẫn nằm trong giới hạn cho phép.
- **`escalation_node`:** Cơ chế bảo vệ cuối cùng khi vòng lặp chạm ngưỡng tối đa hoặc khi gặp lỗi kỹ thuật kiểm chứng (`VERIFICATION_FAILED`). Trong trường hợp `VERIFICATION_FAILED`, hệ thống tuân thủ nguyên tắc *fail-closed*: gắn nhãn `confidence = "low"`, `processing_status = "VERIFICATION_FAILED"` và xuất báo cáo kèm cảnh báo rõ ràng để người dùng không nhầm lẫn với kết quả đã được xác minh.
- **`writer_node`:** Đảm nhận khâu hoàn thiện văn phong học thuật, chuẩn hóa trích dẫn theo trang/tài liệu và chạy kiểm toán hậu xử lý `write_with_citation_audit` ([citation_audit.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/citation_audit.py#L693)) trước khi trả kết quả cuối cùng về cho người dùng.

---

## 2.3. Hợp đồng Trạng thái `AgentState` và Tính Toàn vẹn Dữ liệu

Để 12 nút có thể phối hợp mà không làm rò rỉ hoặc ghi đè sai dữ liệu của nhau, toàn bộ thông tin luân chuyển được chuẩn hóa trong cấu trúc `AgentState` (`TypedDict`) tại [state.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/state.py). Trong đó, tính truy nguyên nguồn gốc (provenance) được bảo đảm nhờ bốn kiểu dữ liệu trung tâm:
- **`SourceUnit`:** Đại diện cho một đơn vị bằng chứng đã được chuẩn hóa (`doc_id`, `page_no`, `text`), đi kèm `context_hash` (`compute_context_hash`) và `content_hash` (`compute_content_hash`). Nhờ hai mã băm này, hàm `deduplicate_and_merge_source_units` loại bỏ hoàn toàn tình trạng trùng lặp văn bản khi hệ thống gộp kết quả từ nhiều lượt truy xuất.
- **`EvidenceSpan`:** Trỏ trực tiếp tới một trích đoạn cụ thể bên trong `SourceUnit`, đóng vai trò cầu nối giữa dữ liệu thô và phát biểu của mô hình.
- **`AtomicClaim` & `ClaimCheckResult`:** Mỗi câu trả lời phức hợp được phân rã thành các mệnh đề nguyên tử để `fact_checker_node` đánh giá riêng lẻ từng phát biểu là được hỗ trợ, mâu thuẫn hay thiếu thông tin.
- **`EvidenceGap`:** Ghi nhận chính xác khía cạnh còn thiếu bằng chứng để truyền ngược cho bộ lập kế hoạch sinh truy vấn mới.

---

## 2.4. Cơ chế Kiểm chứng Hai tầng và Vòng lặp Tự sửa lỗi

Một điểm thiết kế tinh tế nhưng rất quan trọng của đồ thị là cách hệ thống xử lý trạng thái khi quay lại vòng lặp thử lại. Nếu giữ nguyên các biến nháp (`answer`, `claims`, kết quả kiểm chứng cũ) sang lượt kế tiếp, mô hình ở vòng sau rất dễ bị "nhiễm" bởi chính sai sót của vòng trước. Ngược lại, nếu xóa toàn bộ trạng thái, hệ thống sẽ quên mất những đoạn mình đã đọc và lặp lại vô hạn đúng các đoạn đó.

```mermaid
sequenceDiagram
    participant SUM as summarizer_node (Tier 1)
    participant FC as fact_checker_node (Tier 2)
    participant RETRY as retry_loop_node
    participant SUP as AgenticSupervisorPlanner
    participant RET as retrieval_node
    participant ESC as escalation_node

    SUM->>SUM: Inner Critic kiểm tra bằng chứng
    alt Thiếu bằng chứng và còn lượt retry
        SUM->>RETRY: route_after_summarizer()
        RETRY->>RETRY: build_attempt_reset_state() giữ seen_chunks
        RETRY->>SUP: build_gap_requeries()
        SUP-->>RET: Truy vấn bù thiếu mới
    else Lỗi kiểm chứng VERIFICATION_FAILED
        SUM->>ESC: route_after_summarizer() tới Fail-Closed
    else Đạt Tier 1
        SUM->>FC: Kiểm chứng từng AtomicClaim
        alt Chưa đủ bằng chứng và còn lượt retry
            FC->>RETRY: route_after_fact_check()
            RETRY->>RET: Thử lại với truy vấn mới
        else Hết lượt retry
            FC->>ESC: Xuất cảnh báo confidence=low
        end
    end
```

Chính vì vậy, `retry_loop_node` gọi hàm `build_attempt_reset_state()` ([state.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/state.py#L543)) để xóa sạch toàn bộ các trường trung gian được liệt kê trong `ATTEMPT_STATE_RESET_FIELDS`, trong khi vẫn bảo toàn `seen_chunks` (thông qua `merge_seen_chunks`) và tăng bộ đếm `retry_count`. Song song đó, `AgenticSupervisorPlanner` ([supervisor.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/supervisor.py#L101)) sử dụng `build_gap_requeries` để sinh ra các truy vấn mục tiêu mới nhắm thẳng vào phần thông tin còn thiếu. Cơ chế hai mặt này vừa bảo đảm tính sạch sẽ của ngữ cảnh suy luận ở mỗi vòng, vừa giúp vòng lặp hội tụ nhanh và dừng đúng ngưỡng an toàn.

---

⬅️ [Chương 1: Tổng quan & Đặt Bài toán](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/01_tong_quan_va_bai_toan.md) | 📑 [Mục lục](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/README.md) | ➡️ [Chương 3: Chi tiết 6 Chế độ Thực thi](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/03_chi_tiet_6_che_do_thuc_thi.md)
