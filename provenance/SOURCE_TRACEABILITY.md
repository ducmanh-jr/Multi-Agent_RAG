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

*(Sẽ được điền đầy đủ trong Phase 1.)*

| Tệp trên nhánh `final/agent/2/ims` | Nguồn | Commit SHA | Đường dẫn gốc | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| *(Chờ Phase 1)* | — | — | — | — |

---

## 3. Training & Data Engineering (`training/`)

*(Sẽ được điền đầy đủ trong Phase 2.)*

| Tệp trên nhánh `final/agent/2/ims` | Nguồn | Commit SHA | Đường dẫn gốc | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| *(Chờ Phase 2)* | — | — | — | — |

---

## 4. Tài liệu Chuyên sâu (`docs/` & `README.md`)

*(Sẽ được điền đầy đủ trong Phase 3 & Phase 4.)*

| Tài liệu | Phạm vi nội dung | Nguồn đối chiếu chính |
| :--- | :--- | :--- |
| *(Chờ Phase 3–4)* | — | — |

---

## 5. Bộ Kiểm thử & Benchmark (`benchmarks/`)

*(Sẽ được điền đầy đủ trong Phase 2 & Phase 5.)*

| Tệp trên nhánh `final/agent/2/ims` | Nguồn / Loại | Ghi chú |
| :--- | :--- | :--- |
| *(Chờ Phase 2 & 5)* | — | — |
