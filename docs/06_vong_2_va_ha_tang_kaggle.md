# Chương 6: Huấn luyện Vòng 2 & Hạ tầng Triển khai Agent 2 trên Kaggle Dual T4

Chương này đối chiếu chính xác phạm vi của nhánh `experiment/training-round-2` (`04473c6`) và kiến trúc triển khai thực tế của checkpoint `02_agent2_reader` trên cụm Kaggle Dual T4 (`final/multi` @ `100dde0`).

---

## 6.1. Phạm vi của `experiment/training-round-2` đối với Agent 2

Theo phân tích chi tiết tại [`round2_scope_note.md`](../training/round2_context/round2_scope_note.md):
- Trong Round 2, kịch bản tái huấn luyện `kaggle/retrain_lora_t4x2.py` chỉ cập nhật **2 adapter LoRA trên xương sống `Qwen/Qwen2.5-7B-Instruct` (GPU 0)** là `generator` (Agent 3) và `writer` (Agent 5) bằng dữ liệu `UIT-ViQuAD2.0` + `RPO/DPO`.
- **Agent 2 (`02_agent2_reader`) không được huấn luyện lại ở Round 2**, vì nó là một encoder phân loại token không gian độc lập (`microsoft/layoutlmv3-base`) chạy trên `GPU 1`, tách biệt hoàn toàn với họ Qwen2.5.

---

## 6.2. Đặc tả Trọng số trong `weights_manifest.json` (v2.1.0)

Cả [`training/round2_context/weights_manifest_v2.1.0.json`](../training/round2_context/weights_manifest_v2.1.0.json) lẫn [`src/serving_kaggle/agent2_manifest_entry.json`](../src/serving_kaggle/agent2_manifest_entry.json) đều khóa đặc tả chính thức của checkpoint `02_agent2_reader` như sau:

| Thuộc tính Manifest | Giá trị chính thức |
| :--- | :--- |
| `id` | `02_agent2_reader` |
| `role` / `capability` | `layout_reader` |
| `artifact_type` | `document_layout_model` |
| `base_model` | `microsoft/layoutlmv3-base` |
| `sub_path` | `02_agent2_reader` |
| `target_gpu` | `1` (T4 thứ hai, tách khỏi Qwen 7B trên GPU 0) |
| `target_endpoint` | `/api/reader/layout` |
| **`is_mandatory`** | **`false`** *(cho phép cụm worker khởi động bình thường kể cả khi chưa nạp model này)* |
| `required_files` | `config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json` |
| `primary_file.filename` | `model.safetensors` |
| `primary_file.size_bytes` | **`503,730,436` bytes** (~480.4 MiB) |
| `primary_file.sha256` | `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1` |

---

## 6.3. Luồng Giao tiếp Thực tế giữa Local Backend và Kaggle Worker

Đối chiếu [`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py#L46-L72) và [`src/serving_kaggle/finetune_server_reader_excerpt.py`](../src/serving_kaggle/finetune_server_reader_excerpt.py):

```mermaid
sequenceDiagram
    participant App as Local GPUFinetuneReaderAgent
    participant Tun as Cloudflare Tunnel + Supervisor Gateway
    participant W as Kaggle finetune_server.py (GPU 1)
    participant Local as Local extract_table_or_equations_tool

    App->>App: build_source_units_from_chunks(retrieved_docs, limit=14)
    alt REMOTE_INFERENCE_URL được cấu hình
        App->>Tun: POST /api/reader/layout {pdf_path: basename, pages: top 3}
        Tun->>W: Forward request
        alt "reader" chưa có trong _models
            W-->>App: HTTP 501 (Capability 'layout_reader' chưa được nạp)
        else "reader" đã gắn cờ giả lập
            W-->>App: 200 OK {"layouts": []} (extracted_tables rỗng)
        end
    end
    Note over App,Local: Khi extracted_tables rỗng hoặc HTTP != 200
    App->>Local: Quét tối đa 6 trang (ưu tiên trang có từ khóa table/bảng/bleu)
    Local-->>App: Trả bảng Markdown (Booktabs + find_tables) -> gắn vào SourceUnits
```

### Trạng thái Kết nối Thực tế của `/api/reader/layout`
Qua kiểm toán mã nguồn `kaggle/workers/finetune_server.py` (trích đoạn lưu tại [`finetune_server_reader_excerpt.py`](../src/serving_kaggle/finetune_server_reader_excerpt.py)):
1. Schema đầu vào `LayoutRequest` (`pdf_path: str`, `pages: list[int] = []`) và cờ `/health` (`"layout_reader": "reader" in _models`) đã được chuẩn bị sẵn.
2. Tuy nhiên, hàm nạp cụm dual-GPU `load_hf_dual_gpu_cluster()` hiện chỉ nạp cụm `qwen_cluster` / `qwen_cluster_gpu1` (cùng các loader cho `factcheck`, `embedding`, `reranker`), **chưa nạp trọng số `02_agent2_reader` vào `_models["reader"]`**.
3. Endpoint `@app.post("/api/reader/layout")` hiện trả `HTTP 501` khi chưa có `"reader"` trong `_models`, hoặc trả stub `{"layouts": []}` — đồng thời payload từ `GPUFinetuneReaderAgent` gửi lên chỉ là `os.path.basename(pdf_path)` (tên file, không gửi binary/bytes của PDF lên worker).
4. Nhờ cơ chế fallback bền vững ngay trong `GPUFinetuneReaderAgent`, luồng suy luận không bao giờ bị ngắt quãng: hệ thống tự chuyển sang `extract_table_or_equations_tool` tại máy local để trích xuất bảng LaTeX Booktabs và `find_tables()` chính xác.

---

⬅️ [Chương 5: Huấn luyện Vòng 1 LayoutLMv3](./05_huan_luyen_vong_1_layoutlmv3.md) | ➡️ [Chương 7: Đánh giá, Kiểm chứng & Kết quả Thực nghiệm](./07_danh_gia_va_kiem_chung.md)
