# Chương 5: Huấn luyện Vòng 1 — LayoutLMv3 11 Nhãn DocLayNet (`experiment/model-training`)

Toàn bộ mã nguồn huấn luyện vòng 1 và log thực nghiệm trong chương này được trích từ nhánh `experiment/model-training` (`b356ac7`) vào [`training/round1_layoutlmv3/`](../training/round1_layoutlmv3/), [`training/data_engineering/`](../training/data_engineering/) và [`training/notebooks/`](../training/notebooks/).

---

## 5.1. Kiến trúc Sinh Dữ liệu Weak-Supervision (`generate_rich_doclaynet_data.py`)

Thay vì gán nhãn thủ công toàn bộ từ bộ DocLayNet chuẩn, script [`generate_rich_doclaynet_data.py`](../training/data_engineering/generate_rich_doclaynet_data.py) trích xuất các block văn bản (`block_type == 0`) qua `page.get_text("blocks")` từ PyMuPDF (nguồn cấu hình mặc định trỏ tới sách *Software Engineering — A Practitioner's Approach*, Roger Pressman, tối đa `150` trang), chuẩn hóa hộp bao về lưới số nguyên `[0, 1000]` của LayoutLMv3, cắt tối đa `510` tokens mỗi trang và phân loại vào **11 nhãn DocLayNet** bằng hàm heuristic [`classify_block`](../training/data_engineering/generate_rich_doclaynet_data.py#L22-L66):

| ID | Nhãn (`DOCLAYNET_LABELS`) | Quy tắc Heuristic gán nhãn trong `classify_block` |
|---|---|---|
| `0` | `Caption` | Khớp regex `^(Figure\|Fig\.\|Table)\s+\d+` (không phân biệt hoa/thường). |
| `1` | `Footnote` | Vị trí cuối trang `rel_y0 >= 0.85` và bắt đầu bằng số hoặc `*`, `†`. |
| `2` | `Formula` | Chứa ký hiệu toán học (`∑, ∫, ∂, √, ≤, ≥, ≠, ±, λ`) hoặc đoạn `< 60` ký tự có biểu thức `x = ...`. |
| `3` | `List-item` | Bắt đầu bằng ký tự đầu dòng (`*`, `-`, `•`, hoặc `1.`, `1)`). |
| `4` | `Page-footer` | Nằm ở 8% đáy trang (`rel_y0 >= 0.92`) và `len(t) < 100`. |
| `5` | `Page-header` | Nằm ở 8% đầu trang (`rel_y1 <= 0.08`) và `len(t) < 100`. |
| `6` | `Picture` | Khai báo trong bảng nhãn chuẩn, **nhưng không sinh từ `block_type == 0`** (xem thống kê mục 5.2). |
| `7` | `Section-header` | `len(t) < 80`, không kết thúc bằng dấu `.`, không thỏa điều kiện `Title`. |
| `8` | `Table` | Block có `>= 3` dòng và có ít nhất 1 dòng chứa `>= 3` cụm chữ số. |
| `9` | `Text` | Nhãn mặc định cho các đoạn văn bản thân bài. |
| `10` | `Title` | `len(t) < 80`, không kết thúc bằng `.`, `rel_y0 < 0.20` và (`isupper()` hoặc `<= 6` từ). |

> **Chống trùng lặp:** Hai tệp `layout_doclaynet_sample.jsonl` và `layout_doclaynet_clean.jsonl` trên nhánh `experiment/model-training` trùng nhau 100% từng byte (SHA-256 `f0fdf1c2647cec0be5789e8658859a9ab1d17e2cfe775f70748ea65c3dea50fb`), nên nhánh này lưu 1 bản chuẩn tại [`layout_doclaynet_144.jsonl`](../training/data_engineering/layout_doclaynet_144.jsonl).

---

## 5.2. Kiểm toán Định lượng Tập Dữ liệu `layout_doclaynet_144.jsonl`

Kết quả đo đạc thực tế từ [`analyze_doclaynet_distribution.py`](../training/data_engineering/analyze_doclaynet_distribution.py) lưu tại [`doclaynet_144_stats.json`](../training/data_engineering/doclaynet_144_stats.json):

- **Tổng quy mô:** **`144` trang**, **`53,896` tokens** (`min = 24`, `median = 401.0`, `mean = 374.28`, `max = 512` tokens/trang; `0` trang vượt ngưỡng 512).
- **Tính hợp lệ tọa độ bbox:** `min_coord = 50`, `max_coord = 954`, `invalid_box_count = 0`, `out_of_range_coords_count = 0` (toàn bộ nằm trọn trong `[0, 1000]`).

| ID | Nhãn | Số token | Tỷ lệ (%) | Số trang có mặt (/144) | Nhận xét mất cân bằng |
|---|---|---|---|---|---|
| `9` | `Text` | **32,939** | **61.12%** | 127 | Lớp đa số áp đảo |
| `7` | `Section-header` | **11,860** | **22.01%** | 142 | Cao thứ 2 (do quy tắc `< 80` ký tự dễ dính các dòng ngắn) |
| `8` | `Table` | **3,743** | **6.94%** | 20 | Trung bình |
| `3` | `List-item` | **2,427** | **4.50%** | 46 | Thấp |
| `1` | `Footnote` | **969** | **1.80%** | 28 | Rất thấp |
| `5` | `Page-header` | **794** | **1.47%** | 134 | Phổ biến nhưng ít token |
| `10` | `Title` | **672** | **1.25%** | 82 | Thấp |
| `4` | `Page-footer` | **248** | **0.46%** | 37 | Cực thấp |
| `0` | `Caption` | **206** | **0.38%** | 26 | Cực thấp |
| `2` | `Formula` | **38** | **0.07%** | 6 | Gần như vắng mặt |
| `6` | `Picture` | **0** | **0.00%** | 0 | **Trống hoàn toàn** vì generator bỏ qua block ảnh (`block_type != 0`) |

---

## 5.3. Mô hình, Hàm mất mát Focal Loss & Tham số Huấn luyện

Pipeline huấn luyện được chia thành các module trong [`training/round1_layoutlmv3/src/`](../training/round1_layoutlmv3/src/):

1. **Khởi tạo mô hình ([`model_builder.py`](../training/round1_layoutlmv3/src/model_builder.py)):**
   - Base model: `microsoft/layoutlmv3-base` qua `AutoModelForTokenClassification` với `num_labels = 11`, `classifier_dropout = 0.1`, `add_prefix_space = True`.
2. **Nạp dữ liệu ([`data_loader.py`](../training/round1_layoutlmv3/src/data_loader.py)):**
   - Clamp bbox về `[0, 1000]`, mã hóa `padding="max_length"`, `truncation=True`, `max_length=512`, tách `train/val` theo tỷ lệ `90/10` (`seed=42`) → **`Train: 130` trang, `Val: 14` trang**.
3. **Siêu tham số ([`config.py`](../training/round1_layoutlmv3/src/config.py) & [`trainer.py`](../training/round1_layoutlmv3/src/trainer.py)):**
   - `epochs = 5`, `lr = 3e-5`, `per_device_train_batch_size = 16`, `gradient_accumulation_steps = 2` (Effective Batch Size = `32`), `lr_scheduler_type = "cosine"`, `weight_decay = 0.01`.
   - `metric_for_best_model = "macro_f1"`, `greater_is_better = True`, `load_best_model_at_end = True`.
   - **`warmup_steps = 10`** truyền cứng trong `trainer.py` (dòng 80), làm `safe_build_config` bỏ qua `warmup_ratio = 0.06`.
4. **Hàm mất mát Multi-Class Focal Loss ([`trainer.py`](../training/round1_layoutlmv3/src/trainer.py#L43-L57)):**
   $$\mathcal{L}_{\text{focal}} = \frac{1}{|M|} \sum_{i \in M} (1 - p_{t,i})^{\gamma} \cdot \text{CE}_i, \quad \gamma = 2.0,\; p_{t,i} = \exp(-\text{CE}_i)$$
   trong đó $M$ là tập các token hợp lệ (`label != -100`).
5. **Tương thích môi trường ([`train_agent2_t4x2.py`](../training/round1_layoutlmv3/train_agent2_t4x2.py)):**
   - `patch_environment()` vá tương thích `triton.ops` cho Triton 3+, dọn biến `BNB_CUDA_VERSION`, tạo fallback giả lập `bitsandbytes` khi thiếu driver CUDA; `sanitize_torchvision()` tắt cờ `torchvision` trong `transformers` để tránh xung đột C++ operator.

---

## 5.4. Phân tích Nhật ký Thực thi Thực tế trên Colab (`colab_agent1-agent2-agent4.ipynb`)

Log chạy thực tế tại Cell 2 của [`colab_agent1-agent2-agent4.ipynb`](../training/notebooks/colab_agent1-agent2-agent4.ipynb) ghi nhận chính xác quá trình huấn luyện của Agent 2:

- **Chia tập:** `130` trang train / `14` trang validation.
- **Số bước cập nhật thực tế:** `12` steps (tới `epoch = 2.67`, tổng thời gian `train_runtime = 179.036s`, `train_loss = 1.2329`).
- **Kết quả đánh giá trên tập Validation (`14` trang):**
  - Tại `epoch = 2.0`: `eval_loss = 0.8334`, `eval_accuracy = 0.5992`, `eval_macro_f1 = 0.0749`.
  - Tại `epoch = 2.67`: `eval_loss = 0.7143`, `eval_accuracy = 0.5992`, `eval_macro_f1 = 0.0749` (`f1_text = 0.7494`; **toàn bộ 10 nhãn còn lại đều `0.0`**).
  - Mô hình tốt nhất được chọn (`load_best_model_at_end=True`): **`Best LayoutLMv3 Validation Metrics: Macro F1 = 0.0846`**.

### Chẩn đoán Nguyên nhân Kỹ thuật (Root Cause Analysis)
Hiện tượng **sụp đổ về lớp đa số (Majority-Class Collapse — chỉ dự đoán nhãn `Text`)** dù đã dùng Focal Loss ($\gamma = 2.0$) bắt nguồn trực tiếp từ 3 nguyên nhân cộng hưởng:
1. **Lỗi tỷ lệ Warmup nghiêm trọng:** Với `130` mẫu và Effective Batch Size = `32`, mỗi epoch chỉ có ~4–5 steps; tổng cộng chỉ chạy `12` steps nhưng `trainer.py` đặt cứng `warmup_steps = 10` (chiếm **83.3%** toàn bộ quá trình tối ưu), khiến Learning Rate chưa kịp đạt đỉnh đã bước vào suy giảm Cosine.
2. **Tập mẫu quá nhỏ + mất cân bằng cực đoan:** `Text` chiếm `61.12%`, trong khi 6 lớp thiểu số cộng lại chưa tới `5%` và `Picture` = `0%`. Với `14` trang validation, nhiều lớp gần như không có mặt để hội tụ trọng số đầu phân loại `classifier` mới khởi tạo ngẫu nhiên.
3. **Không có trọng số nghịch đảo tần suất lớp ($\alpha_c$):** Focal Loss thuần $(1 - p_t)^2 \text{CE}$ chỉ giảm trọng số token dễ ở cuối quá trình, nhưng ở 12 bước đầu khi xác suất dự đoán còn nhiễu, gradient từ `32,939` token `Text` vẫn áp đảo hoàn toàn các lớp có `38–248` tokens.

---

⬅️ [Chương 4: Ma trận 6 Chế độ Thực thi](./04_ma_tran_6_che_do_thuc_thi.md) | ➡️ [Chương 6: Vòng 2 & Hạ tầng Phục vụ trên Kaggle](./06_vong_2_va_ha_tang_kaggle.md)
