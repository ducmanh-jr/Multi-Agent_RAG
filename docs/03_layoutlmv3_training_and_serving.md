# Chương 3: Huấn luyện `LayoutLMv3` & Triển khai trên Kaggle Dual T4

---

## 3.1. Kiến trúc Mô hình `02_agent2_reader` (11 Nhãn DocLayNet)

Checkpoint chuyên biệt của chế độ `gpu_finetune` được xây dựng trên mô hình nền **`microsoft/layoutlmv3-base`** với đầu ra **`AutoModelForTokenClassification`** phân loại **11 nhãn cấu trúc DocLayNet** ([`training/layoutlmv3/src/config.py`](../training/layoutlmv3/src/config.py)):

| ID | Nhãn | Quy tắc gán nhãn trong `classify_block` |
| :---: | :--- | :--- |
| `0` | `Caption` | Khớp regex `^(Figure\|Fig\.\|Table)\s+\d+` |
| `1` | `Footnote` | Vị trí đáy trang `rel_y0 >= 0.85` và bắt đầu bằng số hoặc `*`, `†` |
| `2` | `Formula` | Chứa ký hiệu toán học (`∑, ∫, ∂, √, ≤, ≥, ≠, ±, λ`) hoặc biểu thức `x = ...` (`< 60` ký tự) |
| `3` | `List-item` | Bắt đầu bằng ký tự đầu dòng (`*`, `-`, `•`, `1.`, `1)`) |
| `4` | `Page-footer` | Nằm ở 8% đáy trang (`rel_y0 >= 0.92`) và `len(t) < 100` |
| `5` | `Page-header` | Nằm ở 8% đầu trang (`rel_y1 <= 0.08`) và `len(t) < 100` |
| `6` | `Picture` | Khai báo trong hệ 11 nhãn chuẩn (không phát sinh từ block văn bản `block_type == 0`) |
| `7` | `Section-header` | `len(t) < 80`, không kết thúc bằng `.`, không thỏa điều kiện `Title` |
| `8` | `Table` | Block có `>= 3` dòng và có dòng chứa `>= 3` cụm số |
| `9` | `Text` | Nhãn mặc định cho văn bản thân bài |
| `10` | `Title` | `len(t) < 80`, không kết thúc bằng `.`, `rel_y0 < 0.20` và (`isupper()` hoặc `<= 6` từ) |

---

## 3.2. Dữ liệu & Hàm mất mát Multi-Class Focal Loss

- **Tập dữ liệu ([`training/dataset/`](../training/dataset/)):** `generate_rich_doclaynet_data.py` trích xuất block từ PyMuPDF, chuẩn hóa tọa độ hộp bao về lưới số nguyên **`[0, 1000]`**, cắt tối đa `510` tokens/trang và xuất tập `layout_doclaynet_144.jsonl` gồm **`144` trang** (**`53,896` tokens**; chia `90/10` thành `130` trang train / `14` trang validation; toàn bộ bbox hợp lệ trong `[0, 1000]`).
- **Phân bố lớp thực tế:** `Text` chiếm **`32,939` tokens (`61.12%`)**, `Section-header` chiếm `11,860` (`22.01%`), `Table` chiếm `3,743` (`6.94%`), `List-item` chiếm `2,427` (`4.50%`), `Footnote` chiếm `969` (`1.80%`), `Page-header` chiếm `794` (`1.47%`), `Title` chiếm `672` (`1.25%`), `Page-footer` chiếm `248` (`0.46%`), `Caption` chiếm `206` (`0.38%`), `Formula` chiếm `38` (`0.07%`), và `Picture` là `0` tokens (`0.00%`).
- **Hàm mất mát Multi-Class Focal Loss (`FocalLossLayoutTrainer`):** Với hệ số tập trung $\gamma = 2.0$ trên các token hợp lệ $M = \{i \mid y_i \neq -100\}$:

$$\mathcal{L}_{\text{focal}} = \frac{1}{|M|} \sum_{i \in M} (1 - p_{t,i})^{2.0} \cdot \text{CE}_i, \qquad p_{t,i} = \exp(-\text{CE}_i)$$

| Tham số Huấn luyện | Giá trị (`Agent2TrainingConfig` & `Trainer`) |
| :--- | :--- |
| **Base model & Task** | `microsoft/layoutlmv3-base` (`classifier_dropout=0.1`, `num_labels=11`) |
| **Lịch tối ưu** | `epochs=5`, `lr=3e-5`, `cosine` scheduler, `weight_decay=0.01`, `warmup_steps=10` |
| **Batch & Độ dài** | `per_device_train_batch_size=16`, `gradient_accumulation_steps=2` (Effective Batch = `32`), `max_seq_length=512`, `fp16` |
| **Đánh giá & Chọn lọc** | `compute_layout_metrics` (Accuracy, Macro F1, F1 từng lớp), `metric_for_best_model="macro_f1"` |

---

## 3.3. Đặc tả Triển khai trên Kaggle Dual Tesla T4 & Hướng Nâng cấp

Theo [`src/serving/agent2_manifest.json`](../src/serving/agent2_manifest.json):

| Thuộc tính Manifest | Đặc tả chính thức |
| :--- | :--- |
| **ID & Capability** | `02_agent2_reader` — `layout_reader` (`document_layout_model`) |
| **GPU đích & Endpoint** | **`GPU 1`** (tách khỏi cụm `Qwen2.5-7B-Instruct` 4-bit trên GPU 0) — `POST /api/reader/layout` |
| **Trọng số chính** | `model.safetensors` (**`503,730,436` bytes ≈ `480.4 MiB`**), SHA-256 `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1` |
| **Tệp bắt buộc** | `config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json` |
| **Trạng thái bắt buộc** | **`is_mandatory = false`** *(hệ thống fallback tự động sang Booktabs + `find_tables()` khi chưa bật)* |

### Lộ trình Hoàn thiện cho `gpu_finetune`
1. **Tái huấn luyện trên DocLayNet gốc cân bằng 11 lớp:** Mở rộng tập dữ liệu (2.000–5.000 trang có đầy đủ `Picture`, `Formula`, `Caption`), thay `warmup_steps=10` cố định bằng `warmup_ratio` và bổ sung trọng số lớp $\alpha_c \propto 1/\sqrt{f_c}$ vào Focal Loss.
2. **Kích hoạt suy luận LayoutLMv3 thời gian thực trên GPU 1:** Cập nhật payload `/api/reader/layout` gửi trực tiếp ảnh trang đã render (PNG/base64) thay vì chỉ gửi `basename(pdf_path)`.
3. **Đồng bộ kiểm tra `PARSING_FAILED` & cửa sổ trượt `> 512` tokens:** Kiểm tra `schema.get("parse_status") == "PARSING_FAILED"` trong `ReaderAgent.run()` và bật `stride` khi tokenize các trang 2 cột mật độ cao.

---

⬅️ [Chương 2: Đọc PDF 2 Cột & Bảng Booktabs](./02_pdf_and_table_parsing.md) | ➡️ [Chương 4: Kiểm thử Độc lập](./04_verification.md)
