# Chương 4: Huấn luyện Mô hình LayoutLMv3 & Đặc tả Triển khai

---

## 4.1. Kiến trúc Mô hình & Bộ Nhãn 11 Lớp DocLayNet

Checkpoint chuyên biệt của Agent 2 (`02_agent2_reader`) được xây dựng trên nền **`microsoft/layoutlmv3-base`** với bài toán phân loại token đa lớp không gian (`AutoModelForTokenClassification`) cho **11 nhãn cấu trúc DocLayNet** khai báo trong [`training/layoutlmv3/src/config.py`](../training/layoutlmv3/src/config.py):

| ID | Nhãn | Quy tắc gán nhãn tự động trong `classify_block` |
| :---: | :--- | :--- |
| `0` | `Caption` | Khớp regex `^(Figure\|Fig\.\|Table)\s+\d+` |
| `1` | `Footnote` | Vị trí cuối trang `rel_y0 >= 0.85` và bắt đầu bằng số hoặc `*`, `†` |
| `2` | `Formula` | Chứa ký hiệu toán học (`∑, ∫, ∂, √, ≤, ≥, ≠, ±, λ`) hoặc biểu thức `x = ...` ngắn `< 60` ký tự |
| `3` | `List-item` | Bắt đầu bằng ký tự đầu dòng (`*`, `-`, `•`, `1.`, `1)`) |
| `4` | `Page-footer` | Nằm ở 8% đáy trang (`rel_y0 >= 0.92`) và `len(t) < 100` |
| `5` | `Page-header` | Nằm ở 8% đầu trang (`rel_y1 <= 0.08`) và `len(t) < 100` |
| `6` | `Picture` | Khai báo trong hệ 11 nhãn chuẩn (không phát sinh từ block văn bản thuần `block_type == 0`) |
| `7` | `Section-header` | `len(t) < 80`, không kết thúc bằng `.`, không thỏa điều kiện `Title` |
| `8` | `Table` | Block có `>= 3` dòng và có dòng chứa `>= 3` cụm số |
| `9` | `Text` | Nhãn mặc định cho văn bản thân bài |
| `10` | `Title` | `len(t) < 80`, không kết thúc bằng `.`, `rel_y0 < 0.20` và (`isupper()` hoặc `<= 6` từ) |

---

## 4.2. Dữ liệu & Pipeline Huấn luyện (`training/`)

### Bộ sinh & Tập dữ liệu 144 Trang
- Script [`generate_rich_doclaynet_data.py`](../training/dataset/generate_rich_doclaynet_data.py) trích xuất các block văn bản từ PyMuPDF, chuẩn hóa hộp bao về lưới số nguyên `[0, 1000]`, cắt tối đa `510` tokens/trang và xuất tập [`layout_doclaynet_144.jsonl`](../training/dataset/layout_doclaynet_144.jsonl).
- Thống kê trực tiếp trên tập 144 trang:
  - **Tổng quy mô:** `144` trang (`53,896` tokens), tọa độ hộp bao nằm hoàn toàn trong `[0, 1000]`.
  - **Phân bố lớp nổi bật:** `Text` chiếm **`32,939` tokens (`61.12%`)**, `Section-header` chiếm `11,860` tokens (`22.01%`), `Table` chiếm `3,743` (`6.94%`), `List-item` chiếm `2,427` (`4.50%`), `Footnote` chiếm `969` (`1.80%`), `Page-header` chiếm `794` (`1.47%`), `Title` chiếm `672` (`1.25%`), `Page-footer` chiếm `248` (`0.46%`), `Caption` chiếm `206` (`0.38%`), `Formula` chiếm `38` (`0.07%`), và `Picture` là `0` tokens (`0.00%`).

### Cấu hình Huấn luyện & Hàm mất mát Focal Loss
Pipeline trong [`training/layoutlmv3/`](../training/layoutlmv3/) gồm 5 module (`config.py`, `data_loader.py`, `model_builder.py`, `trainer.py`, `evaluator.py`) và script chạy [`train_agent2_t4x2.py`](../training/layoutlmv3/train_agent2_t4x2.py):
- **Nạp & chia tập ([`data_loader.py`](../training/layoutlmv3/src/data_loader.py)):** clamp bbox `[0, 1000]`, `max_length = 512`, `padding = "max_length"`, tách `90/10` (`seed = 42`) → `130` trang train / `14` trang validation.
- **Siêu tham số ([`config.py`](../training/layoutlmv3/src/config.py) & [`trainer.py`](../training/layoutlmv3/src/trainer.py)):** `epochs = 5`, `learning_rate = 3e-5`, `per_device_train_batch_size = 16`, `gradient_accumulation_steps = 2` (Effective Batch Size = `32`), `lr_scheduler_type = "cosine"`, `weight_decay = 0.01`, chọn checkpoint tốt nhất theo `macro_f1`.
- **Multi-Class Focal Loss (`FocalLossLayoutTrainer`, $\gamma = 2.0$):**
  $$\mathcal{L}_{\text{focal}} = \frac{1}{|M|} \sum_{i \in M} (1 - p_{t,i})^{2.0} \cdot \text{CE}_i, \quad p_{t,i} = \exp(-\text{CE}_i)$$
  với $M$ là các token hợp lệ (`label != -100`), được đánh giá qua [`compute_layout_metrics`](../training/layoutlmv3/src/evaluator.py) (Accuracy, Macro F1 và F1 từng lớp).
- **Tương thích runtime (`train_agent2_t4x2.py`):** `patch_environment()` vá `triton.ops` cho Triton 3+, dọn `BNB_CUDA_VERSION`, fallback `bitsandbytes` khi thiếu CUDA; `sanitize_torchvision()` tắt cờ torchvision trong `transformers`.

---

## 4.3. Đặc tả Triển khai Kaggle Dual T4 & Ghi chú Vận hành

Theo [`src/serving/agent2_manifest.json`](../src/serving/agent2_manifest.json):

| Thuộc tính | Giá trị đặc tả |
| :--- | :--- |
| `id` | `02_agent2_reader` |
| `role` / `capability` | `layout_reader` (`document_layout_model`) |
| `base_model` | `microsoft/layoutlmv3-base` |
| `target_gpu` / `target_endpoint` | `1` (GPU T4 thứ hai) / `/api/reader/layout` |
| `is_mandatory` | `false` *(tùy chọn; hệ thống fallback mượt sang extractor cục bộ khi chưa bật)* |
| `primary_file` | `model.safetensors` (`503,730,436` bytes, SHA-256 `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1`) |
| `required_files` | `config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json` |

### Các điểm cần hoàn thiện khi nâng cấp giai đoạn tiếp theo
1. **Tăng quy mô & cân bằng tập DocLayNet:** Bổ sung dữ liệu đa nhãn (bao gồm `Picture`, `Formula`, `Caption`) và thay `warmup_steps=10` cố định trong `trainer.py` bằng `warmup_ratio` để mô hình không bị sụp đổ về lớp đa số `Text` trên tập nhỏ.
2. **Đồng bộ báo lỗi `PARSING_FAILED` trong `ReaderAgent.run()`:** Hiện `parse_pdf_document()` bắt lỗi nội bộ và trả `schema["parse_status"] == "PARSING_FAILED"`, trong khi `ReaderAgent.run()` mới kiểm tra nhánh `except Exception`. Cần kiểm tra thêm `schema.get("parse_status") == "PARSING_FAILED"` trong `node.py`.
3. **Nối luồng ảnh trang tới `/api/reader/layout`:** Gửi ảnh trang đã render (thay vì chỉ `basename(pdf_path)`) khi bật inference LayoutLMv3 trên GPU 1.
4. **Cửa sổ trượt > 512 tokens & OCR trang scan:** Hỗ trợ `stride` cho trang 2 cột dài và gọi OCR trực tiếp trong `parse_pdf_document` cho trang `scanned_image`.

---

⬅️ [Chương 3: Ma trận 6 Chế độ Thực thi](./03_execution_modes.md) | ➡️ [Chương 5: Kiểm thử Độc lập](./05_verification.md)
