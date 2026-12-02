# 🖥️ Thư Mục Chính Dự Án (`main/`)

`main/` là trung tâm điều phối của toàn bộ hệ thống **Multi-Agent Research RAG**, bao gồm máy chủ FastAPI, đồ thị trạng thái LangGraph, **6 chế độ thực thi chính thức** (`modes/`), giao diện người dùng (`web/`) và bộ kiểm thử đánh giá tự động (`eval/`, `tests/`).

---

## 🗂️ Cấu Trúc Thư Mục `main/`

| Thư mục / Tệp | Chức năng chi tiết |
| :--- | :--- |
| [`main.py`](main.py) | Điểm khởi chạy ứng dụng (`--serve` để mở Web Server cổng `8000`, hoặc chạy truy vấn CLI với cờ `--mode`). |
| [`core/`](core/) | **Unified Agentic Engine**: Đồ thị 2 tầng LangGraph (`graph.py`: 9-Intent Front-Door + Fast-Path / `ResearchDAG` + `SupervisorHub` + Parallel Fan-out), hợp đồng trạng thái (`state.py`, `schemas.py`), `RunConfig` & chính sách `ProviderRouter` (`config.py`, `model_gateway.py`, `provider_router.py`), phân tích PDF/Figure/Bảng (`pdf_ingest.py`, `figure_qa.py`, `tools.py`), và bộ kiểm chứng (`verifier.py`, `citation_audit.py`, `evidence_store.py`). |
| [`modes/`](modes/) | **6 Chế độ Thực thi Chính thức**: `gpu_finetune` (7 mô hình QLoRA/DoRA + BGE-M3/BGE-Reranker), `hybrid` (Zero-Gemini mặc định; tùy chọn `HYBRID_PROVIDER_PROFILE=gemini_first` chỉ cho `planner`), `gpu_max` (32B AWQ), `gemini` (Cloud Foundation API), `cpu_min`, `cpu_max` cùng [`registry.py`](modes/registry.py). |
| [`agents/`](agents/) | **Các thành phần Agent cơ sở**: [`agent0_scout`](agents/agent0_scout/), Semantic/Dense/Rerank/FTS5/BM25 ([`agent1_retrieval`](agents/agent1_retrieval/)), đọc PDF/Equation/Table ([`agent2_reader`](agents/agent2_reader/)), tổng hợp & span binding ([`agent3_summarizer`](agents/agent3_summarizer/)), kiểm chứng ([`agent4_fact_checker`](agents/agent4_fact_checker/)), xuất báo cáo ([`agent5_writer`](agents/agent5_writer/)). |
| [`models/`](models/) | **Mô hình Trọng số Cục bộ Offline**: Chứa `multilingual-e5-small` (~493 MB) phục vụ riêng cho Agent 0 (Scout Paper Ranking) chạy 100% offline. |
| [`api/`](api/) | **Modular FastAPI Backend**: `app.py`, `auth.py`, `citations.py`, `figures.py`, `research_runs.py`, `run_manifest.py`, `schemas.py`, `sessions.py` — quản lý phiên, PDF region/figure overlays, tải tài liệu (`.pdf`/`.txt`/`.md`/`.docx`), kiểm tra phần cứng (`/api/capabilities`). |
| [`web/`](web/) | **Giao diện Web Nghiên cứu hợp nhất** (phục vụ tại `/web/`, chuyển hướng `/` & `/demo2/` → `/web/`, kèm `/web/log/` viewer): Sidecar PDF + LaTeX/Equation contextual highlight, KaTeX, bảng so sánh, thay đổi kích thước pane và cấu hình chế độ. |
| [`eval/`](eval/) | **Bộ Benchmark 120 câu hỏi song ngữ**: Chứa `benchmark_120.jsonl`, `metrics.py`, `run_benchmark.py` và báo cáo `benchmark_report.md`. |
| [`tests/`](tests/) | **Bộ Kiểm Thử Tự Động (`pytest`)**: Bắt đầu với `test_provider_policy.py` kiểm chứng chính sách provider, chế độ chính thức và cô lập Gemini. |
| [`utils/`](utils/) | Tiện ích hệ thống: `llm_client.py` (kết nối Ollama Vulkan, Gemini, Kaggle), `local_vulkan_setup.py` (thăm dò tài nguyên phần cứng), `bilingual.py`. |
| `uploads/` & `data/` | Thư mục lưu trữ tài liệu PDF người dùng tải lên và cơ sở dữ liệu SQLite (`workspace.db`, `corpus.jsonl`). |

---

## 🚀 Các Lệnh Vận Hành Chính

### 1. Khởi chạy Web Workspace (`http://localhost:8000/web/`)
```bash
cd main
py -3.10 -X utf8 main.py --serve
```

### 2. Chạy truy vấn trực tiếp từ dòng lệnh (CLI)
```bash
# Thực thi chế độ Tinh chỉnh Toàn diện 7 Mô hình (gpu_finetune):
py -3.10 -X utf8 main/main.py --query "Tóm tắt đóng góp chính của bài báo FlashAttention" --mode gpu_finetune

# Thực thi chế độ Đa tác tử Cân bằng Tự chủ (hybrid):
py -3.10 -X utf8 main/main.py --query "Deep learning for image recognition overview" --mode hybrid

# Thực thi chế độ Cục bộ Siêu tốc Không phụ thuộc GPU/Mạng (cpu_min):
py -3.10 -X utf8 main/main.py --query "What is quantum computing overview?" --mode cpu_min
```

### 3. Chạy bộ kiểm thử tự phục hồi & ổn định hệ thống
```bash
# Kiểm tra tính toàn vẹn và khả năng khởi tạo của toàn bộ 7 chế độ:
python main/tests/system_sanity_check.py

# Kiểm tra 4 kịch bản tự phục hồi lỗi và suy thoái mềm của chế độ Hybrid:
python main/tests/test_hybrid_resilience.py
```
