# Chương 3: Thiết kế Mô hình `LayoutLMv3`, Dữ liệu & Huấn luyện Focal Loss

Chương này trình bày trọn vẹn phần học sâu của Agent 2 (`02_agent2_reader`) trong [`training/layoutlmv3/`](../training/layoutlmv3/) và [`training/dataset/`](../training/dataset/).

---

## 3.1. Vì sao Chọn `microsoft/layoutlmv3-base`?

Khác với BERT hay Qwen thuần văn bản chỉ nhìn thấy chuỗi token 1D, **LayoutLMv3** là mô hình Transformer đa phương thức kết hợp **nhúng ngữ nghĩa từ (Text Embeddings)** với **nhúng vị trí không gian 2D (2D Spatial Position Embeddings)** từ tọa độ hộp bao `[x0, y0, x1, y1]` đã chuẩn hóa về `[0, 1000]`. Nhờ đó, mô hình nhận biết được các quy luật hình học đặc thù của tài liệu khoa học:
- `Page-header` luôn nằm ở mép trên cùng ($y_1 / H \le 0.08$), `Page-footer` nằm ở mép dưới cùng ($y_0 / H \ge 0.92$).
- `Caption` thường nằm sát ngay trên bảng hoặc dưới hình vẽ, bắt đầu bằng `Table N` hoặc `Figure N`.
- `Table` gồm nhiều token ngắn xếp thẳng cột trên nhiều hàng liên tiếp.

Trong bài toán của Agent 2 (`model_builder.py`), mô hình sử dụng kiến trúc **`AutoModelForTokenClassification`** với **`num_labels = 11`**, `classifier_dropout = 0.1` và `add_prefix_space = True` (bắt buộc cho tokenizer BPE của RoBERTa/LayoutLMv3 khi đầu vào đã tách sẵn theo từng từ `tokens`).

---

## 3.2. Bộ 11 Nhãn DocLayNet & Kỹ thuật Sinh Dữ liệu Weak-Supervision

File [`generate_rich_doclaynet_data.py`](../training/dataset/generate_rich_doclaynet_data.py) trích xuất các block văn bản (`block_type == 0`) từ PDF bằng PyMuPDF, chuẩn hóa hộp bao về `[0, 1000]`, giữ tối đa `510` tokens/trang (để dành 2 token đặc biệt `[CLS]` và `[SEP]` cho giới hạn `512` của LayoutLMv3), và gán nhãn bằng hàm heuristic `classify_block`:

| ID | Nhãn (`DOCLAYNET_LABELS`) | Điều kiện Heuristic trong `classify_block` | Số token | Tỷ lệ (%) | Số trang (/144) |
| :---: | :--- | :--- | ---: | ---: | ---: |
| `0` | `Caption` | Khớp regex `^(Figure\|Fig\.\|Table)\s+\d+` | 206 | 0.38% | 26 |
| `1` | `Footnote` | `rel_y0 >= 0.85` và bắt đầu bằng số, `*`, hoặc `†` | 969 | 1.80% | 28 |
| `2` | `Formula` | Chứa ký hiệu toán (`∑, ∫, ∂, √, ≤, ≥, ≠, ±, λ`) hoặc biểu thức `x = ...` `< 60` ký tự | 38 | 0.07% | 6 |
| `3` | `List-item` | Bắt đầu bằng `*`, `-`, `•`, hoặc `1.`, `1)` | 2,427 | 4.50% | 46 |
| `4` | `Page-footer` | `rel_y0 >= 0.92` và `len(t) < 100` | 248 | 0.46% | 37 |
| `5` | `Page-header` | `rel_y1 <= 0.08` và `len(t) < 100` | 794 | 1.47% | 134 |
| `6` | `Picture` | Khai báo trong bộ 11 nhãn chuẩn *(không sinh từ `block_type == 0`)* | **0** | **0.00%** | **0** |
| `7` | `Section-header` | `len(t) < 80`, không kết thúc bằng `.`, không thỏa điều kiện `Title` | 11,860 | 22.01% | 142 |
| `8` | `Table` | Block `>= 3` dòng và có ít nhất 1 dòng chứa `>= 3` cụm số | 3,743 | 6.94% | 20 |
| `9` | `Text` | Nhãn mặc định cho văn bản thân bài | **32,939** | **61.12%** | 127 |
| `10` | `Title` | `len(t) < 80`, không kết thúc bằng `.`, `rel_y0 < 0.20` và (`isupper()` hoặc `<= 6` từ) | 672 | 1.25% | 82 |

- **Tổng quy mô tập [`layout_doclaynet_144.jsonl`](../training/dataset/layout_doclaynet_144.jsonl):** **`144` trang**, **`53,896` tokens**; toàn bộ bounding box hợp lệ trong `[0, 1000]`.
- **Chia tập ([`data_loader.py`](../training/layoutlmv3/src/data_loader.py)):** Cắt theo tỷ lệ `val_split_ratio = 0.1` (`seed = 42`) → **`Train: 130` trang**, **`Val: 14` trang**, `padding = "max_length"`, `truncation = True`, `max_length = 512`.

---

## 3.3. Cơ sở Toán học của Hàm Mất mát Multi-Class Focal Loss

Trong phân loại token bố cục, mất cân bằng lớp rất lớn (`Text` chiếm `61.12%`, trong khi 6 lớp thiểu số cộng lại chưa tới `5%`). Nếu dùng Cross-Entropy chuẩn $\text{CE}(p_t) = -\log(p_t)$, tổng gradient bị chi phối bởi hàng chục nghìn token `Text` dễ đoán (có $p_t \to 1$).

Do đó, [`FocalLossLayoutTrainer`](../training/layoutlmv3/src/trainer.py) sử dụng **Multi-Class Focal Loss** với hệ số tập trung $\gamma = 2.0$, chỉ tính trên mặt nạ các token hợp lệ $M = \{i \mid y_i \neq -100\}$ (bỏ qua padding và các subword token phụ được tokenizer gán `-100`):

$$\text{CE}_i = -\log p_{t,i}, \qquad p_{t,i} = \exp(-\text{CE}_i)$$

$$\mathcal{L}_{\text{focal}} = \frac{1}{\max(|M|, 1)} \sum_{i \in M} (1 - p_{t,i})^{\gamma} \cdot \text{CE}_i, \qquad \gamma = 2.0$$

**Cơ chế hoạt động trực giác (để giải thích khi vấn đáp):**
- Với một token `Text` dễ đoán đạt $p_t = 0.9$, trọng số điều biến là $(1 - 0.9)^2 = \mathbf{0.01}$ — nghĩa là đóng góp mất mát bị **giảm đi 100 lần**.
- Với một token `Formula` hoặc `Table` khó đoán có $p_t = 0.2$, trọng số điều biến là $(1 - 0.2)^2 = \mathbf{0.64}$ — giữ lại phần lớn gradient để ép mô hình tập trung sửa lỗi trên các lớp hiếm.

---

## 3.4. Siêu tham số, Độ đo Đánh giá & Vá Tương thích Môi trường

| Thành phần | Giá trị / Cơ chế cài đặt | Tệp nguồn |
| :--- | :--- | :--- |
| **Optimizer & LR** | `epochs = 5`, `learning_rate = 3e-5`, `lr_scheduler_type = "cosine"`, `weight_decay = 0.01`, `warmup_steps = 10` *(cố định trong `trainer.py`, ghi đè `warmup_ratio = 0.06`)* | [`config.py`](../training/layoutlmv3/src/config.py), [`trainer.py`](../training/layoutlmv3/src/trainer.py) |
| **Batch & Precision** | `per_device_train_batch_size = 16`, `gradient_accumulation_steps = 2` (Effective Batch = **`32`**), `fp16` tự bật trên 1 GPU hoặc DDP (`LOCAL_RANK`) | [`trainer.py`](../training/layoutlmv3/src/trainer.py) |
| **Độ đo chọn mô hình** | `compute_layout_metrics`: lọc bỏ nhãn `-100`, tính `accuracy`, **`macro_f1`** (`average="macro"`), và `f1_<class>` cho cả 11 lớp; `metric_for_best_model = "macro_f1"` | [`evaluator.py`](../training/layoutlmv3/src/evaluator.py) |
| **Tương thích Kaggle/Colab** | `safe_build_config` (tự chuyển `eval_strategy`/`evaluation_strategy` giữa các bản `transformers`); `patch_environment` (mock `triton.ops` cho Triton 3+, dọn `BNB_CUDA_VERSION`, fallback `bitsandbytes`); `sanitize_torchvision` | [`trainer.py`](../training/layoutlmv3/src/trainer.py), [`train_agent2_t4x2.py`](../training/layoutlmv3/train_agent2_t4x2.py) |

---

⬅️ [Chương 2: Thuật toán Đọc PDF & Bảng Booktabs](./02_thuat_toan_pdf_va_booktabs.md) | ➡️ [Chương 4: Triển khai trên Cụm Kaggle Dual Tesla T4](./04_trien_khai_kaggle_dual_t4.md)
