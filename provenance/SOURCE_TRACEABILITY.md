# Nguồn Truy vết Mã nguồn & Dữ liệu — Agent 2 (`final/agent/2/ims`)

Tài liệu này ghi nhận ánh xạ 1-1 toàn bộ tệp, mã nguồn, cấu hình, dữ liệu huấn luyện và kết quả kiểm chứng trên nhánh **`final/agent/2/ims`** về đúng nhánh nguồn, commit SHA và đường dẫn gốc.

---

## 1. Ba nguồn dữ liệu gốc (Authoritative Sources)

| Mã nguồn | Nhánh / Repository | Commit SHA | Vai trò đối với Agent 2 |
| :--- | :--- | :--- | :--- |
| **S1** | Local `final/multi` | `100dde0eab29aa36049636a09d7f4331a27da92e` | **Production Runtime:** Lõi `ReaderAgent`, `pdf_parser.py`, 6 biến thể `reader.py`, module bảng/hình ảnh (`pdf_booktabs`, `pdf_figures`, `figure_qa`, `figure_reader`, `figure_geometry`), và hạ tầng phục vụ Kaggle (`weights_manifest.json`, `finetune_server.py`). |
| **S2** | GitHub `ducmanh-jr/Multi-Agent_RAG` — `experiment/model-training` | `b356ac7cca5bdae04479f17b728be7aa987cec00` | **Training Round 1:** Pipeline huấn luyện `microsoft/layoutlmv3-base` 11 nhãn DocLayNet (`training_lab/agent2_reader/`), trình sinh dữ liệu `generate_rich_doclaynet_data.py`, tập dữ liệu 144 trang, log thực thi trong `colab_agent1-agent2-agent4.ipynb`, và kết quả benchmark hệ thống. |
| **S3** | GitHub `ducmanh-jr/Multi-Agent_RAG` — `experiment/training-round-2` | `04473c671db0fa65d7e3396f9fee564bf09` | **Training Round 2 Context:** Chuẩn hóa `weights_manifest.json` v2.1.0, `kaggle_finetune_server.py`, `worker_manager.py`, và xác nhận phạm vi Round 2 (`retrain_lora_t4x2.py` chỉ retrain Agent 3 & Agent 5, giữ nguyên Agent 2). |

---

## 2. Production Code (`src/`)

Tất cả mã nguồn dưới `src/` được trích nguyên văn từ **`final/multi`** (commit `100dde0eab29aa36049636a09d7f4331a27da92e`) và giữ nguyên Python package namespace (`agents.*`, `modes.*`, `core.*`, `utils.*`) để có thể import và chạy kiểm thử trực tiếp với `PYTHONPATH=src`.

> **Lưu ý thích ứng tối thiểu (Standalone Scope):** 7 tệp `src/modes/**/__init__.py` được rút gọn để chỉ export lớp `*ReaderAgent` của Agent 2 (tránh kéo theo `modes.registry` và các Agent 1/3/4/5 nằm ngoài phạm vi nhánh). Toàn bộ các tệp logic `reader.py`, `node.py`, `pdf_parser.py` và các module `core/*` đều giữ nguyên 100% nguyên văn.

### 2.1. Thành phần cốt lõi Agent 2, 6 Chế độ & Multimodal

| Tệp trên `final/agent/2/ims` | Nguồn | Commit SHA | Đường dẫn gốc | Vai trò |
| :--- | :--- | :--- | :--- | :--- |
| `src/agents/agent2_reader/node.py` | S1 (`final/multi`) | `100dde0` | `main/agents/agent2_reader/node.py` | Lõi `ReaderAgent`, `build_source_units_from_chunks`, `extract_local_tables_for_pages` |
| `src/agents/agent2_reader/tools/pdf_parser.py` | S1 (`final/multi`) | `100dde0` | `main/agents/agent2_reader/tools/pdf_parser.py` | `parse_pdf_document`, `sort_blocks_column_aware`, `is_boilerplate` |
| `src/modes/gpu_finetune/reader.py` | S1 (`final/multi`) | `100dde0` | `main/modes/gpu_finetune/reader.py` | `GPUFinetuneReaderAgent` (LayoutLMv3 `/api/reader/layout` + local fallback) |
| `src/modes/gpu_max/reader.py` | S1 (`final/multi`) | `100dde0` | `main/modes/gpu_max/reader.py` | `GPUMaxReaderAgent` |
| `src/modes/gemini/reader.py` | S1 (`final/multi`) | `100dde0` | `main/modes/gemini/reader.py` | `GeminiReaderAgent` |
| `src/modes/cpu_max/reader.py` | S1 (`final/multi`) | `100dde0` | `main/modes/cpu_max/reader.py` | `CPUMaxReaderAgent` & `clean_source_text` |
| `src/modes/cpu_min/reader.py` | S1 (`final/multi`) | `100dde0` | `main/modes/cpu_min/reader.py` | `CPUMinReaderAgent` & `sanitize_unit_text` |
| `src/modes/hybrid/reader.py` | S1 (`final/multi`) | `100dde0` | `main/modes/hybrid/reader.py` | `HybridReaderAgent` (`gpu_finetune` → `cpu_max`) |
| `src/core/pdf_booktabs.py` | S1 (`final/multi`) | `100dde0` | `main/core/pdf_booktabs.py` | Trích bảng LaTeX booktabs không kẻ dọc |
| `src/core/pdf_figures.py` | S1 (`final/multi`) | `100dde0` | `main/core/pdf_figures.py` | Định vị & cắt ảnh hình minh họa trong PDF |
| `src/core/figure_reader.py` | S1 (`final/multi`) | `100dde0` | `main/core/figure_reader.py` | Đọc hình & công thức (RapidOCR, LaTeX OCR, Vision) |
| `src/core/figure_geometry.py` | S1 (`final/multi`) | `100dde0` | `main/core/figure_geometry.py` | Đo hình học pixel biểu đồ cột |
| `src/core/figure_qa.py` | S1 (`final/multi`) | `100dde0` | `main/core/figure_qa.py` | `add_figure_evidence` & `add_vision_equation_evidence` (gọi trong `_reader_node`) |
| `src/core/tools.py` | S1 (`final/multi`) | `100dde0` | `main/core/tools.py` | `extract_table_or_equations_tool`, `load_or_parse_selected_pdf` |
| `src/core/state.py` | S1 (`final/multi`) | `100dde0` | `main/core/state.py` | `AgentState`, `SourceUnit`, `compute_content_hash`, `deduplicate_and_merge_source_units` |

### 2.2. Runtime Dependency Closure & Kaggle Serving Specs

| Tệp / Nhóm tệp | Nguồn | Commit SHA | Đường dẫn gốc | Vai trò |
| :--- | :--- | :--- | :--- | :--- |
| `src/core/{base_agent,claim_semantics,config,db,model_gateway,schemas,verifier}.py` | S1 (`final/multi`) | `100dde0` | `main/core/*.py` | Closure phụ thuộc runtime cho `ReaderAgent`, config & gateway |
| `src/agents/agent3_summarizer/components/prose_style.py` | S1 (`final/multi`) | `100dde0` | `main/agents/agent3_summarizer/components/prose_style.py` | Closure import từ `core/verifier.py` / `figure_qa.py` |
| `src/utils/{bilingual,domain_guard,json_repair,language,llm_client,local_vulkan_setup,logger,number_drift}.py` | S1 (`final/multi`) | `100dde0` | `main/utils/*.py` | Tiện ích runtime (logger, LLM client, capability probe, số liệu/ngôn ngữ) |
| `src/{agents,core,modes,utils}/**/__init__.py` | S1 (`final/multi`) | `100dde0` | `main/**/__init__.py` | Package markers (riêng `src/modes/**/__init__.py` thu gọn theo phạm vi Agent 2) |
| `src/serving_kaggle/agent2_manifest_entry.json` | S1 (`final/multi`) | `100dde0` | `kaggle/config/weights_manifest.json` | Khai báo checkpoint `02_agent2_reader` |
| `src/serving_kaggle/finetune_server_reader_excerpt.py` | S1 (`final/multi`) | `100dde0` | `kaggle/workers/finetune_server.py` | Trích đoạn `LayoutRequest`, `capabilities["layout_reader"]`, `/api/reader/layout` (L572–576, L690–695, L899–906) |

---

## 3. Training & Data Engineering (`training/`)

Các tệp huấn luyện Round 1 được tải chọn lọc qua raw GitHub HTTPS từ **`experiment/model-training`** (commit `b356ac7cca5bdae04479f17b728be7aa987cec00`), còn đặc tả Round 2 lấy từ **`experiment/training-round-2`** (commit `04473c671db0fa65d7e3396f9fee564bf09`) để giữ nguyên `.git` gọn nhẹ.

> **Lưu ý chống trùng lặp dữ liệu:** Trong nhánh `experiment/model-training`, hai tệp `training_lab/agent2_reader/dataset/layout_doclaynet_sample.jsonl` và `training_lab/data/doclaynet_real/layout_doclaynet_clean.jsonl` có cùng SHA-256 `f0fdf1c2647cec0be5789e8658859a9ab1d17e2cfe775f70748ea65c3dea50fb` (`144` dòng, `1,861,499` bytes). Nhánh `final/agent/2/ims` chỉ lưu duy nhất một bản tại `training/data_engineering/layout_doclaynet_144.jsonl`.
>
> **Lưu ý phạm vi Benchmark:** `training_lab/experiments/results/ablation_benchmark_results.json` đo **Agent 1 Retrieval** (`BM25 → BGE-M3 → Reranker`) và `world_class_benchmark_results.json` đo chỉ số NLI cấp hệ thống, nên **không** gán làm benchmark riêng của Agent 2.

| Tệp trên `final/agent/2/ims` | Nguồn | Commit SHA | Đường dẫn gốc / Vai trò |
| :--- | :--- | :--- | :--- |
| `training/round1_layoutlmv3/train_agent2_t4x2.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/train_agent2_t4x2.py` — Script huấn luyện T4x2 + `patch_environment` |
| `training/round1_layoutlmv3/src/__init__.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/src/__init__.py` |
| `training/round1_layoutlmv3/src/config.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/src/config.py` — `DOCLAYNET_LABELS` (11 nhãn) & `Agent2TrainingConfig` |
| `training/round1_layoutlmv3/src/data_loader.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/src/data_loader.py` — Tokenizer + clamp `[0, 1000]` + split `90/10` |
| `training/round1_layoutlmv3/src/model_builder.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/src/model_builder.py` — `microsoft/layoutlmv3-base` (`num_labels=11`) |
| `training/round1_layoutlmv3/src/trainer.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/src/trainer.py` — `FocalLossLayoutTrainer(gamma=2.0)` |
| `training/round1_layoutlmv3/src/evaluator.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/src/evaluator.py` — `compute_layout_metrics` (Accuracy, Macro F1, per-class F1) |
| `training/data_engineering/generate_rich_doclaynet_data.py` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/data_engineering/generate_rich_doclaynet_data.py` — Heuristic weak-supervision generator |
| `training/data_engineering/layout_doclaynet_144.jsonl` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/agent2_reader/dataset/layout_doclaynet_sample.jsonl` (trùng SHA với `layout_doclaynet_clean.jsonl`) |
| `training/data_engineering/analyze_doclaynet_distribution.py` | Tự viết (`final/agent/2/ims`) | — | Script kiểm toán định lượng phân bố 11 nhãn, độ dài token và tọa độ bbox |
| `training/data_engineering/doclaynet_144_stats.json` | Tự sinh (`final/agent/2/ims`) | — | Kết quả thống kê JSON thực đo từ `layout_doclaynet_144.jsonl` |
| `training/notebooks/colab_agent1-agent2-agent4.ipynb` | S2 (`experiment/model-training`) | `b356ac7` | `training_lab/finish-lab/colab_agent1-agent2-agent4.ipynb` — Notebook kèm log huấn luyện thực tế (Cell 2–3) |
| `training/round2_context/weights_manifest_v2.1.0.json` | S3 (`experiment/training-round-2`) | `04473c6` | `kaggle/weights_manifest.json` — Manifest v2.1.0 chuẩn hóa `02_agent2_reader` |
| `training/round2_context/round2_scope_note.md` | Tổng hợp S3 | `04473c6` | Giải trình phạm vi Round 2 (`retrain_lora_t4x2.py` không retrain Agent 2) |

---

## 4. Tài liệu Chuyên sâu (`docs/` & `README.md`)

Toàn bộ tài liệu được biên soạn trực tiếp từ kết quả đọc mã nguồn, kiểm toán log Colab và số liệu thực đo từ `doclaynet_144_stats.json`:

| Tài liệu | Phạm vi nội dung | Nguồn đối chiếu chính |
| :--- | :--- | :--- |
| [`README.md`](../README.md) | Trang chủ tổng quan Agent 2, sơ đồ 3 tầng, thông số thực đo & hướng dẫn chạy kiểm thử | S1 + S2 + S3 |
| [`docs/01_tong_quan_va_vai_tro.md`](../docs/01_tong_quan_va_vai_tro.md) | Vị trí trong `StateGraph`, kiến trúc 3 tầng `_reader_node`, hợp đồng `AgentState` & `SourceUnit` | S1 (`graph.py`, `state.py`, `figure_qa.py`) |
| [`docs/02_kien_truc_doc_bo_cuc_pdf.md`](../docs/02_kien_truc_doc_bo_cuc_pdf.md) | Thuật toán 2 cột `sort_blocks_column_aware`, bộ lọc boilerplate, khử trùng giữ provenance & lỗi cục bộ | S1 (`pdf_parser.py`, `node.py`, `state.py`) |
| [`docs/03_he_sinh_thai_bang_hinh_anh.md`](../docs/03_he_sinh_thai_bang_hinh_anh.md) | Trích bảng LaTeX Booktabs + `find_tables()`, hệ sinh thái hình ảnh/công thức & ranh giới trong `figure_qa` | S1 (`pdf_booktabs.py`, `tools.py`, `pdf_figures.py`, `figure_reader.py`, `figure_geometry.py`, `figure_qa.py`) |
| [`docs/04_ma_tran_6_che_do_thuc_thi.md`](../docs/04_ma_tran_6_che_do_thuc_thi.md) | So sánh 6 chế độ thực thi, chuỗi fallback `HybridReaderAgent` & thuật toán `clean_source_text` | S1 (`modes/*/reader.py`, `model_gateway.py`) |
| [`docs/05_huan_luyen_vong_1_layoutlmv3.md`](../docs/05_huan_luyen_vong_1_layoutlmv3.md) | Sinh dữ liệu weak-supervision, thống kê 144 trang, LayoutLMv3 + Focal Loss & phân tích log Colab | S2 (`agent2_reader/*`, `generate_rich_doclaynet_data.py`, `colab_agent1-agent2-agent4.ipynb`) |
| [`docs/06_vong_2_va_ha_tang_kaggle.md`](../docs/06_vong_2_va_ha_tang_kaggle.md) | Giải trình phạm vi Round 2, đặc tả `weights_manifest v2.1.0` (`GPU_1`) & thực tế endpoint `/api/reader/layout` | S1 + S3 (`weights_manifest.json`, `finetune_server.py`, `retrain_lora_t4x2.py`) |
| [`docs/07_danh_gia_va_kiem_chung.md`](../docs/07_danh_gia_va_kiem_chung.md) | Tổng hợp đánh giá tách đúng phạm vi Agent 2, log Colab, thống kê dataset & bộ test `pytest` | S1 + S2 + `benchmarks/tests/` |
| [`docs/08_han_che_va_lo_trinh_cai_tien.md`](../docs/08_han_che_va_lo_trinh_cai_tien.md) | Kiểm toán 5 gap kỹ thuật thực tế & lộ trình khắc phục P0–P2 | S1 + S2 + S3 |

---

## 5. Bộ Kiểm thử & Benchmark (`benchmarks/`)

Bộ kiểm thử độc lập chạy ngoại tuyến (`$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest benchmarks/tests -v` — **`19 passed` in `1.87s`**):

| Tệp trên `final/agent/2/ims` | Nguồn / Loại | Số test | Ghi chú |
| :--- | :--- | :---: | :--- |
| [`benchmarks/tests/test_pdf_parser_and_columns.py`](../benchmarks/tests/test_pdf_parser_and_columns.py) | Tự viết (`final/agent/2/ims`) | `5` | Kiểm thử `sort_blocks_column_aware`, `is_boilerplate`, `.md`/missing, PDF 2 cột & trang scan/trống |
| [`benchmarks/tests/test_reader_provenance_resilience.py`](../benchmarks/tests/test_reader_provenance_resilience.py) | Tự viết (`final/agent/2/ims`) | `4` | Kiểm thử khử trùng đa nguồn giữ full provenance, `PARTIAL_EXTRACTION_FAILURE`, `EXTRACTION_FAILED`, `PARSING_FAILED` |
| [`benchmarks/tests/test_modes_and_sanitization.py`](../benchmarks/tests/test_modes_and_sanitization.py) | Tự viết (`final/agent/2/ims`) | `4` | Kiểm thử `clean_source_text`, `sanitize_unit_text`, `build_source_units_from_chunks`, 5 mode offline & fallback `GPUFinetuneReaderAgent` |
| [`benchmarks/tests/test_booktabs_and_tables.py`](../benchmarks/tests/test_booktabs_and_tables.py) | Tự viết (`final/agent/2/ims`) | `2` | Kiểm thử trích bảng LaTeX booktabs không kẻ dọc & `extract_table_or_equations_tool` |
| [`benchmarks/tests/test_doclaynet_schema.py`](../benchmarks/tests/test_doclaynet_schema.py) | Tự viết (`final/agent/2/ims`) | `4` | Kiểm thử toàn vẹn `layout_doclaynet_144.jsonl`, `doclaynet_144_stats.json`, `classify_block`, `compute_layout_metrics` |
