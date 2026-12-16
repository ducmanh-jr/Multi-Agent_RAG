# Agent 2 — Document Reader

> **Bộ phận Phân tích Cấu trúc Tài liệu, Trích xuất Bảng Booktabs, Đọc Hình & Chuẩn hóa Bằng chứng (`SourceUnit`) cho Hệ thống Multi-Agent RAG**

Agent 2 (**Reader Agent**) đảm nhiệm bước chuẩn hóa tri thức đầu vào giữa tầng truy xuất (`Agent 1`) và tầng tổng hợp lập luận (`Agent 3`). Tác tử này tiếp nhận các tệp PDF/TXT/MD và tập chunk `retrieved_docs`, khôi phục thứ tự đọc đúng cho bài báo 2 cột, bóc tách bảng LaTeX không có đường kẻ dọc, hỗ trợ trích xuất thông tin từ hình vẽ/công thức, và đóng gói thành các `SourceUnit` gắn tọa độ không gian + dấu vết xuất xứ đa nguồn (`provenance`).

---

## Kiến trúc Tổng quan

```mermaid
flowchart LR
    IN["Đầu vào: PDF / TXT / MD + retrieved_docs"] --> CORE["Core & 6 Mode Readers (Column-Aware Parser + Text Sanitizer)"]
    CORE --> TAB["Table Extractor (LaTeX Booktabs + find_tables)"]
    CORE --> FIG["Visual & Math Readers (pdf_figures + figure_geometry + figure_reader)"]
    TAB --> MERGE["Deduplicate & Merge Provenance (SHA-256 Content Hash)"]
    FIG --> MERGE
    MERGE --> OUT["Đầu ra: SourceUnit[] + document_schema + processing_status"]
```

---

## Cấu trúc Thư mục

```text
.
├── README.md
├── docs/
│   ├── 01_architecture.md                 # Vai trò, hợp đồng AgentState & SourceUnit, khử trùng đa nguồn
│   ├── 02_pdf_and_multimodal_parsing.md   # Column-aware parser, Booktabs table extractor & đọc hình/công thức
│   ├── 03_execution_modes.md              # Ma trận 6 chế độ thực thi & chuẩn hóa văn bản tiếng Việt
│   ├── 04_model_training_and_serving.md   # Pipeline huấn luyện LayoutLMv3 11 nhãn DocLayNet & đặc tả serving
│   └── 05_verification.md                 # Hướng dẫn chạy & kết quả bộ kiểm thử độc lập
├── src/
│   ├── agents/agent2_reader/              # Lõi ReaderAgent & bộ phân tích PDF theo cột
│   ├── modes/                             # 6 biến thể Reader (gpu_finetune, gpu_max, gemini, cpu_max, cpu_min, hybrid)
│   ├── core/                              # SourceUnit, Booktabs, Figure/Geometry/Vision OCR, Gateway, Tools
│   ├── utils/                             # Logger, LLM client, capability probe, tiện ích runtime
│   └── serving/agent2_manifest.json       # Đặc tả checkpoint 02_agent2_reader trên Kaggle Dual T4
├── training/
│   ├── layoutlmv3/                        # Pipeline huấn luyện microsoft/layoutlmv3-base (Focal Loss gamma=2.0)
│   └── dataset/                           # Bộ sinh dữ liệu DocLayNet & tập layout_doclaynet_144.jsonl (144 trang)
└── tests/                                 # Bộ kiểm thử độc lập chạy ngoại tuyến (19/19 passed)
```

---

## Thông số Kỹ thuật Cốt lõi

| Thành phần | Đặc tả | Nguồn chính |
| :--- | :--- | :--- |
| **Lõi đọc PDF** | Sắp xếp 2 cột (`width > 0.75 * page_width`, `x_mid ± 25`), lọc boilerplate, phân loại `simple` / `complex` / `scanned_image` | [`pdf_parser.py`](./src/agents/agent2_reader/tools/pdf_parser.py) |
| **Hợp nhất & Chịu lỗi** | Khử trùng bằng `compute_content_hash` nhưng bảo toàn toàn bộ `provenance` đa tài liệu; tách `PARTIAL_EXTRACTION_FAILURE` vs `EXTRACTION_FAILED` | [`node.py`](./src/agents/agent2_reader/node.py), [`state.py`](./src/core/state.py) |
| **Trích bảng LaTeX** | Ưu tiên `pdf_booktabs` (bảng chỉ có đường kẻ ngang, gộp header đa tầng) trước `page.find_tables()` | [`pdf_booktabs.py`](./src/core/pdf_booktabs.py), [`tools.py`](./src/core/tools.py) |
| **Hình & Công thức** | Định vị figure/caption song ngữ, đo biểu đồ cột theo pixel, RapidOCR / LaTeX OCR / Vision | [`pdf_figures.py`](./src/core/pdf_figures.py), [`figure_geometry.py`](./src/core/figure_geometry.py), [`figure_reader.py`](./src/core/figure_reader.py) |
| **6 Chế độ Thực thi** | `gpu_finetune`, `gpu_max`, `gemini`, `cpu_max` (`clean_source_text`), `cpu_min` (`sanitize_unit_text`), `hybrid` (`gpu_finetune` → `cpu_max`) | [`src/modes/`](./src/modes/) |
| **Mô hình LayoutLMv3** | `microsoft/layoutlmv3-base` (`02_agent2_reader`, 11 nhãn DocLayNet, GPU 1, `/api/reader/layout`, `503.73 MB`) | [`agent2_manifest.json`](./src/serving/agent2_manifest.json), [`training/layoutlmv3/`](./training/layoutlmv3/) |

---

## Tài liệu Chi tiết & Kiểm thử Nhanh

- **Tài liệu kỹ thuật:**
  1. [Kiến trúc & Hợp đồng Dữ liệu](./docs/01_architecture.md)
  2. [Phân tích PDF 2 Cột, Bảng Booktabs & Đa phương thức](./docs/02_pdf_and_multimodal_parsing.md)
  3. [Ma trận 6 Chế độ Thực thi](./docs/03_execution_modes.md)
  4. [Huấn luyện LayoutLMv3 & Đặc tả Triển khai](./docs/04_model_training_and_serving.md)
  5. [Kiểm thử Độc lập](./docs/05_verification.md)

- **Chạy toàn bộ bộ kiểm thử (ngoại tuyến, không cần GPU hoặc API key):**

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest tests -v
```
