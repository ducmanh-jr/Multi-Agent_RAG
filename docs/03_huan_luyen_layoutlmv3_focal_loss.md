# Chương 3: Mô hình `LayoutLMv3`, Dữ liệu & Huấn luyện Focal Loss

> [!IMPORTANT]
> **3 điểm quan trọng nhất trong chương này:**
> 1. **Tại sao chọn `LayoutLMv3-base`:** Mô hình nhìn được cả **nội dung chữ** lẫn **vị trí 2D trên trang** (tọa độ chuẩn hóa `0..1000`), giúp phân biệt tiêu đề, chân trang, bảng biểu và công thức.
> 2. **Thực trạng tập dữ liệu 144 trang:** Dữ liệu được sinh tự động theo luật (weak-supervision) nên **lệch lớp cực mạnh** — chữ thường `Text` chiếm tới **61.12%**, trong khi công thức chỉ **0.07%** và hình ảnh `Picture` bằng **0%**.
> 3. **Tại sao dùng Focal Loss ($\gamma = 2.0$):** Để giảm lực phạt từ hàng chục nghìn chữ `Text` dễ đoán, ép mô hình tập trung học các lớp hiếm như bảng biểu và chú thích.

---

## 1. Vì sao Không Dùng Qwen Hay BERT Thuần Để Đọc Bố cục?

- Mô hình ngôn ngữ thuần (`Qwen`, `BERT`) chỉ nhìn thấy văn bản xếp thành **1 dòng dài từ trái sang phải**, nên rất khó phân biệt dòng `"Bảng 1: Kết quả..."` là tiêu đề bảng hay một câu văn bình thường.
- Ngược lại, **`microsoft/layoutlmv3-base`** kết hợp song song **ngữ nghĩa của từ** và **tọa độ khung chữ nhật `[x0, y0, x1, y1]`** trên trang. Nhờ biết vị trí 2D, mô hình dễ dàng nhận ra `Page-header` luôn nằm sát mép trên, `Page-footer` nằm sát mép dưới, còn `Table` gồm các chữ số xếp thẳng hàng theo cột.

Mô hình được cấu hình theo bài toán **phân loại từng token (`AutoModelForTokenClassification`)** vào **11 nhãn cấu trúc DocLayNet** ([`training/layoutlmv3/src/config.py`](../training/layoutlmv3/src/config.py)).

---

## 2. Tập Dữ liệu `144` Trang & Sự Mất Cân bằng Lớp

Thay vì gán nhãn bằng tay từng trang, script [`generate_rich_doclaynet_data.py`](../training/dataset/generate_rich_doclaynet_data.py) tự động cắt khối văn bản từ sách PDF bằng PyMuPDF, quy đổi tọa độ về lưới **`0 – 1000`**, giới hạn tối đa `510` chữ mỗi trang và gán nhãn bằng quy tắc phỏng đoán (*heuristic*):

| ID | Nhãn DocLayNet | Cách máy tự đoán nhãn | Số token | Tỷ lệ (%) | Số trang xuất hiện |
| :---: | :--- | :--- | ---: | ---: | ---: |
| `9` | `Text` | Mặc định cho văn bản thân bài | **32,939** | **61.12%** | 127 / 144 |
| `7` | `Section-header` | Đoạn ngắn dưới 80 ký tự, không chấm cuối | 11,860 | 22.01% | 142 / 144 |
| `8` | `Table` | Khối có từ 3 dòng trở lên và nhiều cụm số | 3,743 | 6.94% | 20 / 144 |
| `3` | `List-item` | Bắt đầu bằng gạch đầu dòng hoặc `1.`, `1)` | 2,427 | 4.50% | 46 / 144 |
| `1` | `Footnote` | Nằm ở 15% cuối trang, mở đầu bằng số hoặc `*`, `†` | 969 | 1.80% | 28 / 144 |
| `5` | `Page-header` | Nằm sát 8% mép trên trang | 794 | 1.47% | 134 / 144 |
| `10` | `Title` | Đoạn ngắn ở 20% đầu trang, viết hoa hoặc tối đa 6 từ | 672 | 1.25% | 82 / 144 |
| `4` | `Page-footer` | Nằm sát 8% mép dưới trang | 248 | 0.46% | 37 / 144 |
| `0` | `Caption` | Mở đầu bằng `Figure ...`, `Fig. ...` hoặc `Table ...` | 206 | 0.38% | 26 / 144 |
| `2` | `Formula` | Chứa ký hiệu toán (`∑, ∫, √, λ...`) hoặc phương trình ngắn | 38 | 0.07% | 6 / 144 |
| `6` | `Picture` | Khai báo trong bộ nhãn nhưng **không sinh từ block chữ** | **0** | **0.00%** | **0 / 144** |

- **Tổng cộng:** **`144` trang** (`53,896` tokens), chia `90/10` thành **`130` trang học** và **`14` trang kiểm tra** (`seed = 42`).

> [!WARNING]
> **Điểm yếu chí tử của dữ liệu này:** Vì script chỉ lấy block chữ (`block_type == 0`) nên hoàn toàn **không có mẫu `Picture` nào (0%)**, lớp `Formula` chỉ có `38` từ, trong khi `Text` + `Section-header` chiếm tới hơn **83%** toàn tập dữ liệu.

---

## 3. Hàm Mất mát Multi-Class Focal Loss — Hiểu Bản chất Trong 1 Phút

Nếu dùng hàm mất mát Cross-Entropy thông thường ($\text{CE} = -\log p_t$), hàng chục nghìn chữ `Text` dễ đoán sẽ áp đảo hoàn toàn quá trình cập nhật trọng số. Do đó, [`FocalLossLayoutTrainer`](../training/layoutlmv3/src/trainer.py) nhân thêm hệ số điều biến $(1 - p_{t,i})^{\gamma}$ với $\gamma = 2.0$ (chỉ tính trên tập token thật $M$, bỏ qua padding `-100`):

$$\mathcal{L}_{\text{focal}} = \frac{1}{|M|} \sum_{i \in M} (1 - p_{t,i})^{2.0} \cdot \text{CE}_i, \qquad p_{t,i} = \exp(-\text{CE}_i)$$

**Ví dụ bằng số để dễ giải thích khi bảo vệ:**
- Với chữ `Text` quen thuộc mà mô hình đoán đúng tới **90%** ($p_t = 0.9$): hệ số phạt chỉ còn $(1 - 0.9)^2 = \mathbf{0.01}$ — nghĩa là đóng góp mất mát bị **thu nhỏ đi 100 lần**.
- Với ký hiệu `Formula` khó đoán mà mô hình mới đoán đúng **20%** ($p_t = 0.2$): hệ số phạt giữ ở mức $(1 - 0.2)^2 = \mathbf{0.64}$ — giữ lại lực học để ép mô hình sửa sai ở các lớp hiếm.

---

## 4. Cấu hình Huấn luyện Trên Kaggle Dual T4

| Tham số | Giá trị cài đặt | Giải thích ngắn gọn |
| :--- | :--- | :--- |
| **Kích thước lô & Tích lũy** | `batch = 16`, `grad_accum = 2` (Batch hiệu dụng = **`32`**) | Giảm tiêu thụ VRAM mỗi lượt nạp mà vẫn cập nhật trọng số ổn định. |
| **Số vòng & Tốc độ học** | `epochs = 5`, `lr = 3e-5`, lịch giảm `cosine`, `weight_decay = 0.01` | Tốc độ học chuẩn cho fine-tune mô hình encoder pretrained. |
| **Độ dài chuỗi & Precision** | `max_seq_length = 512`, `fp16` (tự bật theo GPU) | Khớp giới hạn 512 của LayoutLMv3 và tiết kiệm một nửa bộ nhớ trên GPU T4. |
| **Chọn bản tốt nhất** | Đo sau mỗi epoch bằng `compute_layout_metrics`, chọn theo **`macro_f1`** | Dùng `Macro F1` thay cho `Accuracy` để không bị đánh lừa bởi lớp đa số `Text`. |

---

⬅️ [Chương 2: Thuật toán Đọc PDF & Bảng Booktabs](./02_thuat_toan_pdf_va_booktabs.md) | ➡️ [Chương 4: Triển khai trên Kaggle Dual Tesla T4](./04_trien_khai_kaggle_dual_t4.md)
