# Phạm vi của `experiment/training-round-2` đối với Agent 2 (Reader)

- **Nguồn đối chiếu:** GitHub `ducmanh-jr/Multi-Agent_RAG`, nhánh `experiment/training-round-2`, commit `04473c671db0fa65d7e3396f9fee564bf09`.
- **Trạng thái đối với Agent 2:** **Không tái huấn luyện (No Retrain in Round 2).**

## 1. Tại sao Round 2 không retrain `02_agent2_reader`?

Trong `kaggle/retrain_lora_t4x2.py` của nhánh `experiment/training-round-2`, danh sách `ADAPTER_SPECS` chỉ định đúng 2 mục tiêu trên mô hình nền `Qwen/Qwen2.5-7B-Instruct` (GPU 0):
1. `generator` → `03_agent3_summarizer/generator_qlora` (`r=64`, `lora_alpha=128`, `use_rslora=True`)
2. `writer` → `05_agent5_writer` (`r=32`, `lora_alpha=64`, `use_rslora=True`)

Mục tiêu của Round 2 là cải thiện chất lượng tiếng Việt, chống pha trộn ngôn ngữ (`looks_vietnamese`) và tăng kỷ luật từ chối khi thiếu bằng chứng (`UIT-ViQuAD2.0` + `RPO/DPO`). Vì `02_agent2_reader` sử dụng mô hình **token classification** độc lập (`microsoft/layoutlmv3-base`, phân loại 11 nhãn bố cục không gian theo tọa độ `[0, 1000]`) chứ không phải LLM sinh ngôn ngữ `Qwen2.5-7B-Instruct`, nên Agent 2 không nằm trong vòng tái huấn luyện này.

## 2. Đóng góp của Round 2 cho Agent 2

1. **Chuẩn hóa đặc tả trọng số (`weights_manifest.json` v2.1.0):**
   - Định danh checkpoint: `02_agent2_reader` (`role: layout_reader`, `artifact_type: document_layout_model`).
   - Mô hình gốc: `microsoft/layoutlmv3-base`.
   - File trọng số chính: `model.safetensors` (`503,730,436` bytes, SHA-256 `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1`).
   - Cấu hình triển khai: `target_gpu: 1`, `target_endpoint: /api/reader/layout`, **`is_mandatory: false`**.
2. **Bảo toàn giao diện API phục vụ trên Kaggle (`kaggle/kaggle_finetune_server.py`):**
   - Khai báo `LayoutRequest` / `ReaderLayoutRequest` (`pdf_path: str`, `pages: list[int] = []`).
   - Quảng bá capability `"layout_reader": "reader" in _models` tại `/health`.
   - Endpoint `@app.post("/api/reader/layout")` giữ nguyên ở trạng thái kiểm tra capability (trả HTTP `501` nếu `"reader" not in _models`, hoặc stub `{"layouts": []}`), để `GPUFinetuneReaderAgent` tự động fallback sang `extract_table_or_equations_tool` ở local khi chưa nạp model LayoutLMv3 trên GPU 1.
