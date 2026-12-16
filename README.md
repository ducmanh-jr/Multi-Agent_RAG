# Agent 2 — Reader Agent (`final/agent/2/ims`)

> **Hồ sơ Kỹ thuật Toàn diện & Mã nguồn Độc lập của Agent 2 (Document Structure, Table/Figure/Equation Reader & LayoutLMv3 Training Pipeline)**  
> Được tổng hợp và kiểm chứng 1-1 từ 3 nhánh gốc của dự án `Multi-Agent_RAG`:
> - **`final/multi`** (`100dde0`) — Mã nguồn Production, 6 chế độ thực thi, hệ sinh thái Booktabs/Figure/Vision & cấu hình serving Kaggle.
> - **`experiment/model-training`** (`b356ac7`) — Pipeline huấn luyện Round 1 `microsoft/layoutlmv3-base` 11 nhãn DocLayNet, dữ liệu & log Colab thực tế.
> - **`experiment/training-round-2`** (`04473c6`) — Đặc tả manifest `v2.1.0` và đối chiếu phạm vi Round 2.

---

## 1. Kiến trúc Tổng thể của Agent 2

Trong đồ thị `StateGraph` (`retrieval_node → reader_node → summarizer_node`), node `reader_node` thực thi **kiến trúc 3 tầng nối tiếp**, biến các tài liệu PDF/TXT/MD và danh sách chunk truy xuất thành các `SourceUnit` chuẩn hóa có tọa độ bbox, mã băm ngữ cảnh SHA-256 và dấu vết xuất xứ đa tài liệu (`provenance`):

```mermaid
flowchart LR
    IN["Input State: pdf_path, pdf_paths, retrieved_docs, query"] --> T1

    subgraph NODE["_reader_node (3 Tầng Nối tiếp)"]
        direction TB
        T1["Tầng 1: Mode Reader (gpu_finetune | gpu_max | gemini | cpu_max | cpu_min | hybrid) + Table Extractor (Booktabs & find_tables)"]
        T2["Tầng 2: figure_qa.add_figure_evidence() — Định vị, cắt ảnh, đọc hình & OCR/Geometry"]
        T3["Tầng 3: figure_qa.add_vision_equation_evidence() — Phiên âm LaTeX công thức (Vision modes)"]
        T1 --> T2 --> T3
    end

    T3 --> OUT["Output State: source_units (dedup + full provenance), document_schema, processing_status"]
```

---

## 2. Thông số Kỹ thuật Cốt lõi (Verified Facts)

| Hạng mục | Thông số thực tế | Nguồn đối chiếu |
| :--- | :--- | :--- |
| **Lõi Parser PDF** | Sắp xếp 2 cột (`width > 0.75 * page_width`, biên cột `x_mid ± 25`), lọc boilerplate, phân loại `simple` / `complex` / `scanned_image` | [`pdf_parser.py`](./src/agents/agent2_reader/tools/pdf_parser.py) |
| **Khử trùng & Chịu lỗi** | Khử trùng theo `compute_content_hash` nhưng giữ 100% `provenance` đa file; tách rõ `PARTIAL_EXTRACTION_FAILURE` vs `EXTRACTION_FAILED` | [`node.py`](./src/agents/agent2_reader/node.py), [`state.py`](./src/core/state.py) |
| **Trích xuất Bảng** | Ưu tiên LaTeX `booktabs` không kẻ dọc + gộp header 2–3 tầng; fallback `find_tables()` bỏ trùng `<br>`/`|ColN|` | [`pdf_booktabs.py`](./src/core/pdf_booktabs.py), [`tools.py`](./src/core/tools.py) |
| **Đọc Hình & Công thức** | Định vị figure/caption song ngữ (`Fig.`, `Hình`), đo cột pixel (`figure_geometry.py`), RapidOCR / LaTeX OCR / Vision | [`pdf_figures.py`](./src/core/pdf_figures.py), [`figure_reader.py`](./src/core/figure_reader.py), [`figure_qa.py`](./src/core/figure_qa.py) |
| **6 Chế độ Thực thi** | `gpu_finetune` (14), `gpu_max` (10), `gemini` (10), `cpu_max` (`None` + `clean_source_text`), `cpu_min` (`sanitize_unit_text`), `hybrid` (`gpu_finetune` → `cpu_max`) | [`src/modes/`](./src/modes/) |
| **Mô hình Huấn luyện (R1)** | `microsoft/layoutlmv3-base`, 11 nhãn DocLayNet, Focal Loss ($\gamma = 2.0$), `epochs=5`, `lr=3e-5`, `max_seq=512` | [`training/round1_layoutlmv3/`](./training/round1_layoutlmv3/) |
| **Dữ liệu Huấn luyện** | `144` trang (`Train: 130`, `Val: 14`), `53,896` tokens (`Text: 61.12%`, `Picture: 0.00%`), bbox trong `[50, 954]` | [`doclaynet_144_stats.json`](./training/data_engineering/doclaynet_144_stats.json) |
| **Log Colab & Manifest** | `eval_accuracy = 0.5992`, `eval_macro_f1 = 0.0846`; Manifest `v2.1.0` đặt `02_agent2_reader` (`503.73 MB`, `target_gpu=1`, `is_mandatory=false`) | [`colab_agent1-agent2-agent4.ipynb`](./training/notebooks/colab_agent1-agent2-agent4.ipynb), [`weights_manifest_v2.1.0.json`](./training/round2_context/weights_manifest_v2.1.0.json) |

---

## 3. Bản đồ Tài liệu & Thành phần trong Nhánh

### Bộ Tài liệu Chuyên sâu 8 Chương (`docs/`)
| Chương | Nội dung trọng tâm |
| :--- | :--- |
| [01 — Tổng quan & Vai trò](./docs/01_tong_quan_va_vai_tro.md) | Vị trí trong `StateGraph`, kiến trúc 3 tầng của `_reader_node`, hợp đồng `AgentState` & `SourceUnit` |
| [02 — Đọc Bố cục PDF & Xuất xứ](./docs/02_kien_truc_doc_bo_cuc_pdf.md) | Thuật toán `sort_blocks_column_aware`, bộ lọc boilerplate, khử trùng giữ đa provenance, xử lý lỗi cục bộ |
| [03 — Hệ sinh thái Bảng & Hình ảnh](./docs/03_he_sinh_thai_bang_hinh_anh.md) | `pdf_booktabs`, `find_tables()`, `pdf_figures`, `figure_geometry`, `figure_reader` và ranh giới trong `figure_qa` |
| [04 — Ma trận 6 Chế độ Thực thi](./docs/04_ma_tran_6_che_do_thuc_thi.md) | So sánh 6 mode, fallback `HybridReaderAgent` (Zero Gemini) và thuật toán `clean_source_text` |
| [05 — Huấn luyện Vòng 1 (LayoutLMv3)](./docs/05_huan_luyen_vong_1_layoutlmv3.md) | Weak-supervision generator, thống kê 144 trang, Focal Loss ($\gamma = 2.0$) và chẩn đoán log Colab (`Macro F1 = 0.0846`) |
| [06 — Vòng 2 & Hạ tầng Kaggle](./docs/06_vong_2_va_ha_tang_kaggle.md) | Giải trình phạm vi Round 2, đặc tả `weights_manifest v2.1.0` (`GPU_1`) và trạng thái `/api/reader/layout` |
| [07 — Đánh giá & Kiểm chứng](./docs/07_danh_gia_va_kiem_chung.md) | Tổng hợp số liệu thực nghiệm đúng phạm vi Agent 2 & kết quả bộ test độc lập |
| [08 — Hạn chế & Lộ trình Cải tiến](./docs/08_han_che_va_lo_trinh_cai_tien.md) | Phân tích thẳng thắn 5 gap kỹ thuật thực tế & lộ trình nâng cấp P0–P2 |

### Mã nguồn, Huấn luyện, Kiểm thử & Truy vết
- **Production Code (`PYTHONPATH=src`):** [`src/`](./src/) (32-file runtime closure + 7 mode package markers + [`serving_kaggle/`](./src/serving_kaggle/))
- **Training & Dataset:** [`training/`](./training/) (`round1_layoutlmv3/`, `data_engineering/`, `notebooks/`, `round2_context/`)
- **Bộ kiểm thử độc lập:** [`benchmarks/tests/`](./benchmarks/tests/)
- **Bảng truy vết 1-1:** [`provenance/SOURCE_TRACEABILITY.md`](./provenance/SOURCE_TRACEABILITY.md)

---

## 4. Chạy Kiểm chứng Độc lập (Offline 100%)

Yêu cầu môi trường `.venv` có `pymupdf` (`fitz`) và `pytest` (không cần GPU, không cần mạng, không cần API key):

```powershell
# 1. Chạy toàn bộ unit tests kiểm chứng Agent 2 (Production + 6 modes + Booktabs + DocLayNet schema)
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest benchmarks/tests -v

# 2. Chạy lại script thống kê phân bố 11 nhãn trên layout_doclaynet_144.jsonl
.venv\Scripts\python.exe training/data_engineering/analyze_doclaynet_distribution.py
```
