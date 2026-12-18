# Agent 2 — Document Reader (`gpu_finetune`)

> **Mô-đun Phân tích Cấu trúc Tài liệu, Trích xuất Bảng Booktabs & Huấn luyện LayoutLMv3 cho Chế độ `gpu_finetune`**

Agent 2 (**`GPUFinetuneReaderAgent`**) đảm nhiệm khâu chuẩn hóa bằng chứng tài liệu giữa tầng truy xuất (`Agent 1`) và tầng tổng hợp (`Agent 3`) trên hạ tầng **Kaggle Dual Tesla T4**. Thành phần này kết hợp mô hình phân loại bố cục 2D **`02_agent2_reader` (`microsoft/layoutlmv3-base`)** chạy trên **GPU 1** với bộ phân tích PDF theo cột và trích bảng LaTeX Booktabs cục bộ để xuất ra danh sách **`SourceUnit`** chuẩn hóa kèm tọa độ, offset ký tự và dấu vết xuất xứ đa nguồn (`provenance`).

---

## Kiến trúc `GPUFinetuneReaderAgent`

```mermaid
flowchart LR
    IN["Đầu vào: retrieved_docs (top 14) + pdf_path"] --> SU["Chuẩn hóa SourceUnit nền (page_no, offset, SHA-256)"]
    SU --> REM["POST /api/reader/layout (GPU 1 - LayoutLMv3 11 nhãn, top 3 trang)"]
    REM -->|"Có bảng/cấu trúc"| AUG["Gắn bảng vào SourceUnit (tối đa 4 bảng)"]
    REM -->|"Timeout / 501 / Rỗng"| FB["Fallback cục bộ: pdf_booktabs + find_tables (top 6 trang)"]
    FB --> AUG
    AUG --> DEDUP["Khử trùng theo content_hash & gộp toàn bộ provenance"]
    DEDUP --> OUT["Đầu ra: source_units + document_schema + extracted_tables"]
```

---

## Cấu trúc Dự án

```text
.
├── README.md
├── docs/
│   ├── 01_architecture.md                     # Vai trò GPUFinetuneReaderAgent, SourceUnit & khử trùng xuất xứ
│   ├── 02_pdf_and_table_parsing.md            # Đọc PDF 2 cột, trích bảng LaTeX Booktabs & hỗ trợ đọc hình/công thức
│   ├── 03_layoutlmv3_training_and_serving.md  # Huấn luyện LayoutLMv3 (Focal Loss) & triển khai Kaggle GPU 1
│   └── 04_verification.md                     # Hướng dẫn chạy & kết quả bộ kiểm thử độc lập
├── src/
│   ├── modes/gpu_finetune/reader.py           # GPUFinetuneReaderAgent (remote /api/reader/layout + fallback bảng)
│   ├── agents/agent2_reader/                  # Lõi ReaderAgent, build_source_units_from_chunks & pdf_parser.py
│   ├── core/                                  # SourceUnit, pdf_booktabs.py, tools.py, figure_reader.py, figure_geometry.py
│   ├── utils/                                 # Logger, LLM client & tiện ích runtime
│   └── serving/agent2_manifest.json           # Đặc tả checkpoint 02_agent2_reader trên GPU 1
├── training/
│   ├── layoutlmv3/                            # Pipeline huấn luyện microsoft/layoutlmv3-base (Focal Loss gamma=2.0)
│   └── dataset/                               # Bộ sinh dữ liệu DocLayNet & tập layout_doclaynet_144.jsonl (144 trang)
└── tests/                                     # Bộ kiểm thử độc lập chạy ngoại tuyến
```

---

## Thông số Kỹ thuật Cốt lõi

| Thành phần | Đặc tả thực tế | Tệp nguồn |
| :--- | :--- | :--- |
| **Mode Reader** | `GPUFinetuneReaderAgent`: lấy top `14` chunks, gọi `/api/reader/layout` (top `3` trang), fallback quét tối đa `6` trang & lấy tối đa `4` bảng | [`reader.py`](./src/modes/gpu_finetune/reader.py) |
| **Lõi PDF & Xuất xứ** | Sắp xếp 2 cột (`width > 0.75 * page_width`, `x_mid ± 25`), lọc boilerplate, khử trùng theo `compute_content_hash` giữ full `provenance` | [`node.py`](./src/agents/agent2_reader/node.py), [`pdf_parser.py`](./src/agents/agent2_reader/tools/pdf_parser.py) |
| **Trích bảng LaTeX** | Ưu tiên `pdf_booktabs` (bảng không kẻ dọc, gộp header đa tầng) trước `page.find_tables()` | [`pdf_booktabs.py`](./src/core/pdf_booktabs.py), [`tools.py`](./src/core/tools.py) |
| **Mô hình LayoutLMv3** | `microsoft/layoutlmv3-base`, `11` nhãn DocLayNet, Focal Loss ($\gamma = 2.0$), `epochs=5`, `lr=3e-5`, `max_seq=512` | [`training/layoutlmv3/`](./training/layoutlmv3/) |
| **Dữ liệu Huấn luyện** | `144` trang (`Train: 130`, `Val: 14`), `53,896` tokens, bbox chuẩn hóa `[0, 1000]` | [`layout_doclaynet_144.jsonl`](./training/dataset/layout_doclaynet_144.jsonl) |
| **Triển khai GPU 1** | `02_agent2_reader` (`model.safetensors`: `503,730,436` bytes, `target_gpu: 1`, `/api/reader/layout`, `is_mandatory: false`) | [`agent2_manifest.json`](./src/serving/agent2_manifest.json) |

---

## Tài liệu Chi tiết & Chạy Kiểm thử

- [01 — Kiến trúc `GPUFinetuneReaderAgent` & Hợp đồng `SourceUnit`](./docs/01_architecture.md)
- [02 — Phân tích Bố cục PDF 2 Cột & Trích xuất Bảng Booktabs](./docs/02_pdf_and_table_parsing.md)
- [03 — Huấn luyện `LayoutLMv3` & Triển khai trên Kaggle Dual T4](./docs/03_layoutlmv3_training_and_serving.md)
- [04 — Kiểm thử Độc lập](./docs/04_verification.md)

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest tests -v
```
