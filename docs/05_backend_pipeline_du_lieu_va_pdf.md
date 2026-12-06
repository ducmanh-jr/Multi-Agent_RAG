# Chương 5: Kiến trúc Backend FastAPI, Lưu trữ SQLite và Pipeline Xử lý Dữ liệu

## 5.1. Tầng Phục vụ API (`FastAPI`)

Nếu `LangGraph` và cụm mô hình Kaggle là phần lõi suy luận, thì tầng Backend FastAPI đóng vai trò cầu nối vận hành toàn bộ vòng đời dữ liệu — từ khâu tiếp nhận tài liệu PDF, quản lý phiên hội thoại, điều phối luồng chạy bất đồng bộ/streaming cho tới giám sát trạng thái hệ thống. Toàn bộ các điểm cuối (endpoints) được tổ chức tập trung trong [app.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/api/app.py) và [routes_sessions.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/api/routes_sessions.py), phân thành 6 nhóm chức năng:

| Nhóm API | Các Endpoint Tiêu biểu | Vai trò trong Hệ thống |
|---|---|---|
| **Giám sát & Năng lực** | `GET /api/health`, `GET /api/capabilities`, `GET /api/diagnostics`, `GET /api/auth/status` | Theo dõi sức khỏe dịch vụ, kiểm tra backend khả dụng (`cpu`, `gemini`, `gpu_finetune`, `gpu_max`) và trạng thái xác thực. |
| **Cấu hình Chế độ & Quota** | `GET /api/config`, `POST /api/config/mode`, `POST /api/config/agents`, `POST /api/config/agents/auto-select`, `POST /api/config/agents/preset`, `GET /api/config/gemini-usage` | Chuyển đổi chế độ toàn cục hoặc từng tác tử, quản lý preset và thống kê lượt dùng Gemini API trong ngày. |
| **Điều khiển Kaggle & CPU** | `POST /api/config/remote-url`, `GET /api/config/remote-url/test`, `POST /api/remote/switch-mode`, `GET /api/remote/gpu-status`, `POST /api/config/local-cpu/start` | Thiết lập Cloudflare Tunnel URL, kiểm tra VRAM Dual T4 từ xa và chuyển đổi `gpu_finetune` ↔ `gpu_max`. |
| **Kho Tài liệu & Hình ảnh** | `GET /api/documents`, `POST /api/documents/upload`, `GET /api/documents/{doc_id}/file`, `GET /api/documents/{doc_id}/figures/{figure_id}`, `POST /api/documents/reindex`, `DELETE /api/documents/{doc_id}` | Tải lên PDF, phục vụ tệp PDF gốc, trả ảnh biểu đồ trích xuất (`figures`), đánh chỉ mục lại hoặc xóa tài liệu. |
| **Nghiên cứu & Phiên Chat** | `POST /api/runs`, `POST /api/research`, `POST /api/research/stream`, `GET /api/runs/{run_id}`, `GET /api/runs/{run_id}/trace`, `GET /api/runs/{run_id}/export`, `GET/PATCH/DELETE /api/sessions` | Khởi chạy RAG (đồng bộ hoặc SSE streaming), truy xuất trace suy luận, xuất báo cáo và quản lý phiên hội thoại. |
| **Nhật ký Hệ thống** | `GET /api/logs/recent`, `GET /api/logs/snapshot`, `GET /api/logs/stream`, `POST /api/logs/clear` | Truyền phát log thời gian thực phục vụ trang giám sát `/web/log`. |

---

## 5.2. Mô hình Lưu trữ Bền vững trên SQLite (`data/workspace.db`)

Để bảo đảm tính gọn nhẹ khi triển khai cục bộ nhưng vẫn lưu trữ đầy đủ dấu vết kiểm chứng cho từng lượt suy luận, hệ thống sử dụng cơ sở dữ liệu quan hệ **SQLite** gồm 5 bảng được khởi tạo trong [db.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/db.py#L75-L205):

```mermaid
erDiagram
    DOCUMENTS ||--o{ CHAT_SESSIONS : "linked via document_id"
    DOCUMENTS ||--o{ RESEARCH_RUNS : "referenced by document_id"
    CHAT_SESSIONS ||--o{ RESEARCH_RUNS : "contains session_id"

    DOCUMENTS {
        TEXT id PK
        TEXT name
        TEXT path
        INTEGER size
        TEXT doc_type
        TEXT uploaded_at
        TEXT metadata
    }

    CHAT_SESSIONS {
        TEXT id PK
        TEXT title
        TEXT created_at
        TEXT updated_at
        TEXT document_id FK
    }

    RESEARCH_RUNS {
        TEXT id PK
        TEXT question
        TEXT status
        TEXT created_at
        TEXT final_report
        TEXT verified_claims
        TEXT rejected_claims
        TEXT evidence_spans
        TEXT reasoning_trace
        TEXT error
        TEXT document_id FK
        TEXT session_id FK
    }

    LLM_CACHE {
        TEXT prompt_hash PK
        TEXT prompt
        TEXT response
        TEXT created_at
    }

    API_USAGE_LOGS {
        INTEGER id PK
        TEXT provider
        TEXT model
        TEXT endpoint
        TEXT timestamp
    }
```

Thiết kế lược đồ này phục vụ đồng thời ba mục tiêu: thứ nhất, bảng `documents` tự động đồng bộ với thư mục upload (`sync_uploads_to_db`); thứ hai, bảng `chat_sessions` và `research_runs` lưu trọn vẹn cả câu trả lời (`final_report`) lẫn dữ liệu kiểm chứng (`verified_claims`, `rejected_claims`, `evidence_spans`, `reasoning_trace`) giúp người dùng hoặc nhóm đánh giá kỹ thuật có thể kiểm toán lại bất kỳ phiên chạy nào; thứ ba, hai bảng `llm_cache` và `api_usage_logs` hỗ trợ tái sử dụng phản hồi theo `prompt_hash` và kiểm soát hạn mức gọi API đám mây.

---

## 5.3. Pipeline Xử lý Tài liệu Đa phương thức và Kiểm toán Trích dẫn

Vòng đời của một tài liệu PDF kể từ khi được nạp vào hệ thống cho tới khi trở thành câu trả lời đã kiểm toán trải qua chuỗi xử lý liên hoàn giữa phân tích văn bản, OCR, nhận diện công thức/biểu đồ và đối chiếu số liệu:

```mermaid
flowchart LR
    subgraph IN["1. Tiền xử lý Đa phương thức"]
        PDF["Tệp PDF đầu vào"] --> PARSE["Phân tích Trang PDF"]
        PARSE -->|"Có lớp văn bản"| TEXT["Trích xuất Text theo trang"]
        PARSE -->|"Trang ảnh scan"| OCR["RapidOCR Khôi phục chữ"]
        PARSE -->|"Biểu đồ / Công thức"| FIG["Đọc Hình ảnh & LaTeX-OCR"]
    end

    subgraph VERIFY["2. Chuẩn hóa & Kiểm toán"]
        SU["Chuẩn hóa SourceUnit (Hash + Số trang)"]
        AUDIT["Đối chiếu Số liệu & Trích dẫn (Citation Audit)"]
        OUT["Báo cáo Chuẩn xác (Verified + KaTeX)"]
        SU --> AUDIT
        AUDIT --> OUT
    end

    TEXT --> SU
    OCR --> SU
    FIG --> SU
```

Cụ thể, ở giai đoạn tiền xử lý và đọc hiểu ([tools.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/tools.py), [figure_reader.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/figure_reader.py)):
- Hàm `load_or_parse_selected_pdf` trích xuất văn bản theo từng trang kèm bộ nhớ đệm (`clear_pdf_cache`). Nếu gặp trang PDF scan không có lớp văn bản, `_ocr_scanned_pages_cached` tự động kích hoạt **RapidOCR** (`_get_rapidocr`, `_recognize_rapidocr`) để khôi phục nội dung.
- Đối với tài liệu toán học và khoa học, `extract_page_latex_equations` và `read_page_equations_latex` kết hợp `_get_latexocr` cùng bộ lọc `_is_clean_latex` chuyển đổi vùng công thức sang chuỗi LaTeX chuẩn. Đồng thời, `read_figure` chọn nhà cung cấp thị giác phù hợp với chế độ hiện hành (`_resolve_vision_provider`) để diễn giải biểu đồ và sơ đồ trong tài liệu.

Ở giai đoạn hậu kiểm trước khi xuất bản ([citation_audit.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/citation_audit.py), [domain_guard.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/utils/domain_guard.py#L58-L90)):
- **`audit_claim_citations`** chuẩn hóa biểu thức văn bản và toán học (`_normalized`, `_math_normalized`, `_canonical_num_str`), sau đó đối chiếu các giá trị số (`_numeric_literals`, `_missing_numeric_literals`) xuất hiện trong từng mệnh đề (`claim_text`) với nguồn gốc (`evidence_quote`, `citation_source_units`) để phát hiện sớm hiện tượng sai lệch con số.
- **`write_with_citation_audit` và `_verify_post_writer_prose`** rà soát lại toàn bộ văn bản sau bước biên tập của `writer_node`, bảo đảm mọi trích dẫn trỏ đúng về `doc_id` và `page_no` thực tế (`citation_location`).
- **`domain_guard.py`** sử dụng hàm `_has_phrase` với fallback không dấu có điều kiện (`len(words) >= 2`), giúp giữ độ chính xác khi khớp cụm từ tiếng Việt mà không gây nhận diện nhầm trên các từ đơn ngắn.

---

⬅️ [Chương 4: Huấn luyện & Cụm 7 Mô hình](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/04_huan_luyen_va_cum_7_mo_hinh_kaggle.md) | 📑 [Mục lục](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/README.md) | ➡️ [Chương 6: Giao diện Người dùng](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/06_giao_dien_nguoi_dung_va_trai_nghiem.md)
