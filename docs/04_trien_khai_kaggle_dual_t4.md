# Chương 4: Kiến trúc Triển khai trên Cụm Kaggle Dual Tesla T4

---

## 4.1. Bài toán Phân bổ VRAM Bất đối xứng (`2 × 15 GB`)

Trên hạ tầng miễn phí **Kaggle Dual NVIDIA Tesla T4** (mỗi GPU có ~`15.0 GB` VRAM khả dụng, tổng `30.0 GB`), hệ thống `gpu_finetune` vận hành **7 mô hình chuyên biệt** cùng lúc. Trong đó, xương sống sinh ngôn ngữ `Qwen/Qwen2.5-7B-Instruct` lượng tử hóa 4-bit NF4 cùng các adapter LoRA (`Router`, `Generator`, `Critic`, `Writer`) chiếm phần lớn bộ nhớ trên **GPU 0**.

Để tránh tràn VRAM (*Out-Of-Memory*) hoặc tranh chấp bộ nhớ GPU khi xử lý song song, kiến trúc hệ thống áp dụng **phân bổ phần cứng bất đối xứng**:
- **`GPU 0`:** Giữ mô hình nền `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) và hoán đổi động các adapter sinh ngôn ngữ.
- **`GPU 1`:** Đảm nhận các mô hình encoder / phân loại nhẹ hơn, bao gồm **`02_agent2_reader` (`microsoft/layoutlmv3-base`)** phục vụ endpoint `POST /api/reader/layout`.

---

## 4.2. Đặc tả Checkpoint trong `agent2_manifest.json` (`v2.1.0`)

Định nghĩa chính thức tại [`src/serving/agent2_manifest.json`](../src/serving/agent2_manifest.json):

| Thuộc tính Manifest | Giá trị chính thức | Ý nghĩa kỹ thuật |
| :--- | :--- | :--- |
| `id` | `02_agent2_reader` | Định danh checkpoint Agent 2 trong cụm 7 mô hình. |
| `role` / `capability` | `layout_reader` | Tên năng lực quảng bá qua `/health` của worker. |
| `artifact_type` | `document_layout_model` | Mô hình phân tích bố cục tài liệu độc lập (không phải PEFT LoRA trên Qwen). |
| `base_model` | `microsoft/layoutlmv3-base` | Kiến trúc xương sống encoder 2D. |
| `target_gpu` | `1` | Gắn cố định vào GPU T4 thứ hai. |
| `target_endpoint` | `/api/reader/layout` | API suy luận cấu trúc trang. |
| `is_mandatory` | **`false`** | Worker vẫn khởi động và phục vụ bình thường nếu chưa nạp checkpoint này. |
| `required_files` | `config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json` | 4 tệp bắt buộc để dựng model + tokenizer + processor. |
| `primary_file.filename` | `model.safetensors` | Trọng số chính đã huấn luyện. |
| `primary_file.size_bytes` | **`503,730,436` bytes** (`≈ 480.4 MiB`) | Kích thước kiểm chứng trước khi nạp. |
| `primary_file.sha256` | `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1` | Mã băm SHA-256 kiểm tra toàn vẹn artifact. |

---

## 4.3. Giao thức Giao tiếp & Cơ chế *Graceful Fallback*

```mermaid
sequenceDiagram
    participant App as Local GPUFinetuneReaderAgent
    participant Tun as Cloudflare Tunnel + Gateway
    participant W as Kaggle Worker (GPU 1)
    participant Local as Local extract_table_or_equations_tool

    App->>App: build_source_units_from_chunks(retrieved_docs, limit=14)
    alt REMOTE_INFERENCE_URL được cấu hình & pdf_path tồn tại
        App->>Tun: POST /api/reader/layout {"pdf_path": basename, "pages": top 3}
        Tun->>W: Chuyển tiếp request
        alt Worker đã nạp 02_agent2_reader & có kết quả
            W-->>App: 200 OK {"extracted_tables": [...], "document_schema": {...}}
        else Worker chưa nạp (HTTP 501) / Lỗi mạng / Trả rỗng
            W-->>App: Lỗi hoặc {"layouts": []} (extracted_tables = [])
        end
    end
    Note over App,Local: Khi extracted_tables rỗng hoặc remote không khả dụng
    App->>Local: Duyệt tối đa 6 trang (ưu tiên trang có 'table'/'bảng'/'bleu')
    Local-->>App: Trích bảng LaTeX Booktabs + find_tables() -> gắn tối đa 4 bảng
```

### Ba lớp an toàn trong `GPUFinetuneReaderAgent` ([`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py))
1. **Không gửi đường dẫn nội bộ máy trạm:** Payload chỉ gửi `os.path.basename(pdf_path)` cùng tối đa `3` số trang liên quan nhất (`pages[:3]`).
2. **Bảo vệ Timeout:** Đặt `timeout = float(self.settings.REMOTE_TIMEOUT_SECONDS) * 2` và bọc toàn bộ lời gọi HTTP trong `try ... except Exception` để lỗi mạng hoặc `HTTP 501` không bao giờ làm ngắt luồng RAG.
3. **Fallback tức thì tại máy cục bộ:** Ngay khi `extracted_tables` rỗng, agent tự quét tối đa `6` trang (ưu tiên trang chứa từ khóa bảng) qua `extract_table_or_equations_tool`, đóng gói tối đa `4` bảng sạch vào `source_units` với tiền tố `[LayoutLMv3 Extracted Table]:`.

---

⬅️ [Chương 3: Mô hình LayoutLMv3 & Huấn luyện](./03_huan_luyen_layoutlmv3_focal_loss.md) | ➡️ [Chương 5: Thực nghiệm, Kiểm chứng & Cải tiến](./05_thuc_nghiem_kiem_chung_va_cai_tien.md)
