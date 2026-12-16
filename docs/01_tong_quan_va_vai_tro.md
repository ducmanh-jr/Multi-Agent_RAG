# Chương 1: Tổng quan & Vai trò của Agent 2 (Reader Agent) trong Multi-Agent RAG

---

## 1.1. Sứ mệnh của Agent 2 trong Hệ thống Đa tác tử

Trong kiến trúc Multi-Agent RAG 6 tác tử (`Scout → Retrieval → Reader → Summarizer → Fact-Checker → Writer`), **Agent 2 (Reader Agent)** đóng vai trò là **cổng chuẩn hóa bằng chứng cấu trúc** nằm ngay giữa khâu truy xuất thô (*Agent 1*) và khâu tổng hợp suy luận (*Agent 3*).

Nhiệm vụ cốt lõi của Agent 2 là chuyển đổi các nguồn dữ liệu không đồng nhất — bao gồm một hoặc nhiều tệp PDF/TXT/MD cục bộ, danh sách đoạn trích `retrieved_docs` đã xếp hạng, bảng LaTeX/lưới phức tạp, hình minh họa và công thức toán học — thành danh sách **`SourceUnit` chuẩn hóa có dấu vết xuất xứ (provenance) bất biến**, tọa độ bounding box, chỉ mục trang chính xác và mã băm SHA-256 phục vụ kiểm chứng nguyên văn ở tầng sau.

---

## 1.2. Vị trí trong LangGraph `StateGraph` và Kiến trúc 3 Tầng của `_reader_node`

Trong đồ thị điều phối gốc của hệ thống (`final/multi:main/core/graph.py`), luồng thực thi đi qua node `reader_node` theo sơ đồ sau:

```mermaid
flowchart LR
    R1["Agent 1: retrieval_node (Hybrid BM25 + Vector + Rerank)"] --> R2["Agent 2: reader_node"]
    R2 --> S3["Agent 3: summarizer_node (Generator + Critic)"]
    S3 -->|"Tier 1 Retry"| LOOP["retry_loop_node"]
    S3 -->|"Pass"| FC4["Agent 4: fact_checker_node"]
    FC4 -->|"Tier 2 Retry"| LOOP
    LOOP --> R1

    subgraph R2_INNER["Kiến trúc 3 Tầng bên trong _reader_node"]
        direction TB
        L1["Tầng 1: local_agents['reader'].run(state) — Reader theo 6 Mode + Bảng"]
        L2["Tầng 2: figure_qa.add_figure_evidence(state, res, norm_mode)"]
        L3["Tầng 3: figure_qa.add_vision_equation_evidence(state, res, norm_mode)"]
        L1 --> L2 --> L3
    end
```

Điểm quan trọng cần phân biệt rõ trong thực tế triển khai (`main/core/graph.py` dòng 751–761) là **`_reader_node` không chỉ gọi `ReaderAgent.run(state)`**, mà vận hành theo **kiến trúc 3 tầng nối tiếp**:

1. **Tầng 1 — Core / Mode Reader (`local_agents["reader"].run(state)`):**
   - Thực thi `ReaderAgent` lõi ([`src/agents/agent2_reader/node.py`](../src/agents/agent2_reader/node.py)) hoặc biến thể Reader tương ứng của một trong 6 chế độ (`gpu_finetune`, `gpu_max`, `gemini`, `cpu_max`, `cpu_min`, `hybrid`).
   - Hợp nhất `retrieved_docs` và/hoặc phân tích trực tiếp tệp PDF để tạo `SourceUnit` kèm bảng Markdown (`extract_table_or_equations_tool`).
2. **Tầng 2 — Figure Evidence Enrichment (`add_figure_evidence`):**
   - Định vị danh mục hình vẽ (`extract_pdf_figures`), khớp hình liên quan tới truy vấn, cắt ảnh và gọi đọc hình (`read_figure`) khi truy vấn yêu cầu trực tiếp hình vẽ ([`src/core/figure_qa.py`](../src/core/figure_qa.py#L362-L449)).
   - Chỉ văn bản gốc trong PDF (`caption`, `embedded_text`, `reference`) được đưa vào danh sách `source_units` phục vụ kiểm chứng nguyên văn; quan sát từ OCR/VLM được giữ tách biệt trong `document_schema["figure_evidence"]`.
3. **Tầng 3 — Vision Equation Evidence (`add_vision_equation_evidence`):**
   - Kích hoạt có điều kiện khi truy vấn thuộc nhóm công thức/toán học (`is_math_equation_query`) và chế độ có hỗ trợ Vision (`gemini`, `ollama`, `kaggle_vlm`), trích xuất LaTeX chính xác cho tối đa 2–3 trang liên quan để tránh lỗi mất ký tự toán học của PyMuPDF ([`src/core/figure_qa.py`](../src/core/figure_qa.py#L1075-L1100)).

---

## 1.3. Hợp đồng Dữ liệu Đầu vào / Đầu ra (`AgentState` & `SourceUnit`)

Định nghĩa chính thức tại [`src/core/state.py`](../src/core/state.py#L32-L160):

### Cấu trúc `SourceUnit`

| Trường | Kiểu dữ liệu | Ý nghĩa kỹ thuật |
| :--- | :--- | :--- |
| `id` | `str` | Định danh duy nhất của đơn vị bằng chứng (ví dụ `doc_p3_b12` hoặc `table_layoutlmv3_1`). |
| `text` | `str` | Nội dung văn bản hoặc bảng Markdown đã trích xuất. |
| `doc_id` | `str` | Tên/ID tài liệu nguồn (thường là tên file bỏ phần mở rộng). |
| `page_no` | `int` | Số trang nguồn (mặc định `1`, hỗ trợ kiểm tra không âm). |
| `bbox` | `Optional[list[float]]` | Tọa độ hộp bao `[x0, y0, x1, y1]` làm tròn 2 chữ số thập phân (nếu có từ PDF parser). |
| `character_offset` | `int` | Vị trí ký tự tích lũy trong dòng văn bản trích xuất. |
| `context_hash` | `str` | 16 ký tự đầu SHA-256 của `f"{doc_id}:{page_no}:{text.strip()}"` (`compute_context_hash`). |
| `provenance` | `list[dict[str, Any]]` | Danh sách đầy đủ các bản ghi xuất xứ `{"doc_id", "page_no", "unit_id", "character_offset"}` được chuẩn hóa qua `normalize_provenance_entry`. |

### Đầu vào & Đầu ra trên `AgentState`

- **Đầu vào chính Agent 2 đọc:**
  - `pdf_path`: đường dẫn 1 tệp chính đang chọn.
  - `pdf_paths`: danh sách nhiều tệp tài liệu (hỗ trợ Multi-PDF).
  - `retrieved_docs`: danh sách chunk văn bản thô đã truy xuất và xếp hạng từ Agent 1.
  - `query`, `document_schema`, `mode`: phục vụ chọn bảng/hình/công thức ở Tầng 2–3.
- **Đầu ra chính Agent 2 ghi vào State:**
  - `source_units`: `list[dict]` đã khử trùng theo `compute_content_hash(text)` nhưng gộp toàn bộ `provenance`.
  - `document_schema`: siêu dữ liệu cấu trúc trang (`pages`, `sections`, `parse_status`, `figure_evidence`, `vision_equations_done`).
  - `extracted_tables`: danh sách bảng bổ sung (trong chế độ `gpu_finetune`).
  - `processing_status`: `"SUCCESS"` hoặc `"EXTRACTION_FAILED"`.
  - `error_stage`, `error_code`, `error_message`: cờ lỗi tường minh (`"PARTIAL_EXTRACTION_FAILURE"` hoặc `"PDF_EXTRACTION_FAILED"`).
  - `reasoning_trace`: nhật ký thực thi phục vụ hiển thị tiến trình và truy vết.

---

⬅️ [Trang chủ Agent 2](../README.md) | ➡️ [Chương 2: Kiến trúc Đọc Bố cục PDF & Bảo toàn Xuất xứ](./02_kien_truc_doc_bo_cuc_pdf.md)
