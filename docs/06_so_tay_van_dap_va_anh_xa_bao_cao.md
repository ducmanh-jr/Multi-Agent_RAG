# Chương 6: Sổ tay Vấn đáp & Ánh xạ 1-1 từ Báo cáo 2 Mặt (`report/`)

Tài liệu này giúp bạn **trả lời ngay lập tức mọi câu hỏi khi giảng viên chỉ vào bất kỳ dòng, hình, công thức hay con số nào** trên bản báo cáo 2 mặt tại [`report/agent2_gpu_finetune_report_2pages.md`](../report/agent2_gpu_finetune_report_2pages.md).

---

## 6.1. Bảng Ánh xạ 1-1: Thầy Chỉ Vào Đâu → Mở Đọc Ở Đâu

| Vị trí trên Báo cáo 2 Mặt (`report/`) | Nội dung tóm tắt trên báo cáo | Mở phần `docs/` để giải thích chi tiết |
| :--- | :--- | :--- |
| **Mặt 1 — Mục 1 & Hình 1** | Vai trò Agent 2 giữa Agent 1 & Agent 3; `SourceUnit` (`context_hash`, `provenance`) | [Chương 1 — Mục 1.1, 1.2, 1.4](./01_bai_toan_va_kien_truc_gpu_finetune.md) |
| **Mặt 1 — Mục 2** | Quy trình 4 bước: `top 14` chunks → `/api/reader/layout` (`top 3` trang) → fallback (`top 6` trang, `max 4` bảng) → `dedup` | [Chương 1 — Mục 1.3](./01_bai_toan_va_kien_truc_gpu_finetune.md#13-luồng-xử-lý-4-bước-bên-trong-gpufinetunereaderagent) |
| **Mặt 1 — Mục 2 (Fallback Booktabs)** | Thuật toán đọc 2 cột & bóc bảng LaTeX Booktabs không kẻ dọc | [Chương 2 — Mục 2.1, 2.2, 2.3](./02_thuat_toan_pdf_va_booktabs.md) |
| **Mặt 1 — Mục 3** | `microsoft/layoutlmv3-base`, 11 nhãn DocLayNet, bbox `[0, 1000]`, tập `144` trang (`53,896` tokens, chia `130/14`) | [Chương 3 — Mục 3.1, 3.2](./03_huan_luyen_layoutlmv3_focal_loss.md) |
| **Mặt 2 — Mục 4 & Công thức** | Mất cân bằng lớp (`Text 61.12%` vs `Formula 0.07%`), công thức Multi-Class Focal Loss ($\gamma=2.0$) & Bảng 1 | [Chương 3 — Mục 3.3, 3.4](./03_huan_luyen_layoutlmv3_focal_loss.md) |
| **Mặt 2 — Mục 5 & Bảng 2** | Phân bổ VRAM bất đối xứng (`GPU 1` tách `GPU 0`), `503.73 MB`, SHA-256, `is_mandatory=false` | [Chương 4 — Toàn bộ chương](./04_trien_khai_kaggle_dual_t4.md) |
| **Mặt 2 — Mục 6** | Kết quả `59.92% Acc` / `8.46% Macro F1`, kiểm thử `19/19`, và 3 hướng nâng cấp | [Chương 5 — Toàn bộ chương](./05_thuc_nghiem_kiem_chung_va_cai_tien.md) |

---

## 6.2. Bộ 12 Câu hỏi Vấn đáp Trọng tâm & Gợi ý Trả lời Chuẩn

### Nhóm A — Kiến trúc & Dữ liệu đầu vào (`GPUFinetuneReaderAgent`)

1. **Hỏi: Vì sao đã có bước Retrieval (Agent 1) trả về chunks rồi mà còn cần Agent 2?**
   - **Trả lời ngắn:** Retrieval trả về các đoạn văn rời rạc, dễ bị lẫn thứ tự cột trên PDF 2 cột và thường mất sạch cấu trúc bảng biểu LaTeX. Agent 2 chuẩn hóa chúng thành `SourceUnit` kèm số trang, bbox, mã băm `context_hash`, bổ sung bảng Markdown nguyên vẹn (qua LayoutLMv3 hoặc Booktabs) và hợp nhất dấu vết `provenance` để Agent 3/4 trích dẫn chính xác. *(Xem [Chương 1](./01_bai_toan_va_kien_truc_gpu_finetune.md)).*

2. **Hỏi: Điểm khác biệt giữa `context_hash` và `content_hash` trong hệ thống của em là gì?**
   - **Trả lời ngắn:** `compute_context_hash` băm `doc_id:page_no:text` (16 ký tự đầu SHA-256) để gắn định danh bất biến cho một trích dẫn gắn với đúng tài liệu và đúng trang. Còn `compute_content_hash` chỉ băm `text.strip()` (bỏ qua tên file) để phát hiện hai tài liệu khác nhau có cùng đoạn văn bản giống hệt nhau; khi trùng, hệ thống giữ 1 `SourceUnit` nhưng gọi `merge_provenance` để lưu đủ xuất xứ của cả hai tài liệu. *(Xem [Chương 1 — Mục 1.4](./01_bai_toan_va_kien_truc_gpu_finetune.md)).*

3. **Hỏi: Tại sao lại chọn ngưỡng `limit=14` chunks, remote `3` trang, fallback `6` trang và tối đa `4` bảng?**
   - **Trả lời ngắn:** Các ngưỡng này cân bằng giữa độ bao phủ bằng chứng và ngân sách ngữ cảnh/độ trễ trên Dual T4: `14` chunks đủ ngữ cảnh cho `Qwen2.5-7B-Instruct` trên GPU 0; gửi `3` trang qua mạng giữ độ trễ thấp; khi fallback cục bộ bằng C-engine PyMuPDF rất nhanh nên mở rộng quét lên `6` trang (ưu tiên trang có từ khóa `"table"`, `"bảng"`, `"bleu"`), và giới hạn `4` bảng để không làm loãng prompt sinh câu trả lời.

---

### Nhóm B — Thuật toán Đọc PDF 2 Cột & Bảng Booktabs

4. **Hỏi: Thuật toán `sort_blocks_column_aware` xử lý bài báo 2 cột có tiêu đề lớn ở trên và chân trang ở dưới như thế nào?**
   - **Trả lời ngắn:** Đầu tiên thuật toán tách các block rộng hơn `0.75 * page_width` vào nhóm `full_span_blocks`. Các block còn lại phân vào cột trái/phải quanh tâm `x_mid = page_width / 2` với dung sai `± 25 pt`. Nếu có cả hai cột, nó lấy `min_col_y` (đỉnh cao nhất của 2 cột) để tách `full_span` thành `headers` (trên `min_col_y`) và `footers` (từ `min_col_y` trở xuống), rồi xuất đúng thứ tự `headers → cột trái → cột phải → footers`. *(Xem [Chương 2 — Mục 2.1](./02_thuat_toan_pdf_va_booktabs.md)).*

5. **Hỏi: Bảng LaTeX Booktabs không có đường kẻ dọc thì hệ thống tách cột bằng cách nào? Nếu 2 bảng đặt cạnh nhau trên cùng 1 trang thì sao?**
   - **Trả lời ngắn:**
     - **Tách 2 bảng cạnh nhau:** `_group_booktabs_rules` gom các đường kẻ ngang có cùng biên trái–phải `(x0, x1)` trong sai số `± 14.0 pt`. Hai bảng đặt cạnh nhau có `(x0, x1)` khác hẳn nhau nên tự động tách thành 2 vùng bảng riêng biệt.
     - **Tách cột không có đường dọc:** Trước hết tính ngưỡng khoảng cách chữ-trong-cùng-ô dựa trên trung vị `med_space` ($\text{gap\_thr} = \max(3.8, \min(6.2, 1.75 \times \text{med\_space}))$) để gom từ thành ô; sau đó **tạm loại các ô tiêu đề gộp** (ô trùm $\ge 2$ ô ở hàng khác) trước khi chiếu tọa độ X thành các dải cột `bands`. *(Xem [Chương 2 — Mục 2.3](./02_thuat_toan_pdf_va_booktabs.md)).*

6. **Hỏi: Tại sao `find_tables()` của PyMuPDF đã có sẵn mà em vẫn phải viết thêm `pdf_booktabs.py`?**
   - **Trả lời ngắn:** PyMuPDF `find_tables()` gặp bảng Booktabs (thiếu kẻ dọc hoặc có tiêu đề gộp 2–3 tầng) hay tạo ra ký tự `<br>` ghép nhiều hàng vào 1 ô hoặc sinh tên cột giả `|Col1|`. Vì vậy hệ thống chạy `pdf_booktabs` **trước**, làm phẳng tiêu đề 2–3 tầng thành `Nhóm (Cột con)`, rồi mới dùng `find_tables()` bổ sung và tự động bỏ qua bản từ `find_tables()` nếu chứa `<br>` hoặc `|ColN|`.

---

### Nhóm C — Mô hình LayoutLMv3, Focal Loss & Thực nghiệm

7. **Hỏi: Tại sao lại chọn `LayoutLMv3` thay vì dùng thẳng Qwen 7B hay ViT/ResNet ảnh thuần?**
   - **Trả lời ngắn:** `Qwen2.5-7B` chỉ nhận chuỗi văn bản 1D, không thấy tọa độ 2D trên trang. Còn CNN/ViT thuần ảnh tốn nhiều chi phí OCR lại. `LayoutLMv3-base` (~503 MB) kết hợp trực tiếp **text token + tọa độ hộp bao 2D `[0, 1000]`**, gọn nhẹ đủ chạy trên **GPU 1** mà không đụng cụm Qwen 7B ở GPU 0. *(Xem [Chương 3 — Mục 3.1](./03_huan_luyen_layoutlmv3_focal_loss.md)).*

8. **Hỏi: Giải thích ý nghĩa các biến và hệ số $\gamma = 2.0$ trong công thức Focal Loss trên báo cáo?**
   - **Trả lời ngắn:** Trong công thức $\mathcal{L}_{\text{focal}} = \frac{1}{|M|} \sum_{i \in M} (1 - p_{t,i})^{2.0} \cdot \text{CE}_i$: $M$ là tập token hợp lệ (bỏ qua padding `-100`), $\text{CE}_i = -\log p_{t,i}$ là Cross-Entropy, $p_{t,i}$ là xác suất dự đoán đúng nhãn thật. Hệ số $(1 - p_{t,i})^{2.0}$ tự động giảm mạnh trọng số của các token dễ thuộc lớp đa số `Text` (ví dụ $p_t = 0.9 \Rightarrow$ trọng số còn $0.01$) để dồn gradient cho các lớp hiếm như `Table`, `Formula`, `Caption`. *(Xem [Chương 3 — Mục 3.3](./03_huan_luyen_layoutlmv3_focal_loss.md)).*

9. **Hỏi: Tại sao đã dùng Focal Loss mà `eval_macro_f1` vòng đầu vẫn chỉ đạt `8.46%` (`0.0846`) trong khi `eval_accuracy` là `59.92%`?**
   - **Trả lời ngắn (rất ghi điểm về tính trung thực khoa học):** Có 3 nguyên nhân đo được trực tiếp từ log và dữ liệu:
     1. `trainer.py` đặt cứng `warmup_steps = 10` trong khi toàn bộ quá trình train trên `130` trang (`batch=32`) chỉ có **`12` steps** — mô hình mất 83% thời gian cho warmup.
     2. Dữ liệu `144` trang sinh tự động từ `block_type == 0` bị lệch nặng (`Text = 61.12%`, `Formula = 0.07%`, **`Picture = 0.00%`**).
     3. Focal Loss chưa gắn trọng số lớp nghịch đảo $\alpha_c$, nên ở 12 bước đầu gradient từ `Text` vẫn áp đảo 10 lớp còn lại. *(Xem [Chương 5 — Mục 5.1](./05_thuc_nghiem_kiem_chung_va_cai_tien.md)).*

---

### Nhóm D — Triển khai Dual T4 & Kiểm chứng

10. **Hỏi: Tại sao trong `agent2_manifest.json` lại đặt `is_mandatory = false` và có fallback cục bộ?**
    - **Trả lời ngắn:** Vì hai lý do thực tế: (1) mô hình `02_agent2_reader` vòng đầu mới đạt `Macro F1 = 8.46%`, chưa đủ độ tin cậy để thay thế hoàn toàn bộ bóc bảng thuật toán `pdf_booktabs`; (2) trong kiến trúc `GPUFinetuneReaderAgent`, nếu worker GPU 1 tắt, chưa nạp model (`HTTP 501`), hoặc gặp lỗi mạng, hệ thống tự động fallback tức thì về `pdf_booktabs + find_tables()` giúp pipeline RAG vẫn vận hành ổn định 100%. *(Xem [Chương 4](./04_trien_khai_kaggle_dual_t4.md)).*

11. **Hỏi: Trong `GPUFinetuneReaderAgent`, `POST /api/reader/layout` hiện tại truyền gì lên server? Hạn chế là gì?**
    - **Trả lời ngắn:** Hiện tại payload gửi `{"pdf_path": os.path.basename(pdf_path), "pages": list(pages_covered)[:3]}`. Hạn chế là nếu người dùng vừa upload một tệp PDF mới ở máy local mà worker Kaggle chưa có bản sao tệp đó trên đĩa thì worker không thể mở file để render trang; hướng cải tiến P1 là gửi trực tiếp ảnh trang PNG/base64 đã render từ local lên GPU 1. *(Xem [Chương 5 — Mục 5.3](./05_thuc_nghiem_kiem_chung_va_cai_tien.md)).*

12. **Hỏi: Em đã kiểm chứng Agent 2 như thế nào mà không cần bật cụm Kaggle?**
    - **Trả lời ngắn:** Em xây dựng bộ kiểm thử ngoại tuyến `tests/` gồm `5` module với **`19` test cases (`19/19 PASSED`)**, kiểm chứng cả nhánh gọi remote `/api/reader/layout` (giả lập HTTP 200), nhánh fallback bảng Booktabs cục bộ, thuật toán sắp xếp 2 cột trên PDF tổng hợp, khử trùng giữ `provenance`, cô lập lỗi tệp hỏng, kiểm tra toàn vẹn `144` mẫu DocLayNet (`53,896` tokens) và hàm `compute_layout_metrics`. *(Xem [Chương 5 — Mục 5.2](./05_thuc_nghiem_kiem_chung_va_cai_tien.md)).*

---

⬅️ [Chương 5: Thực nghiệm, Kiểm chứng & Cải tiến](./05_thuc_nghiem_kiem_chung_va_cai_tien.md) | 📄 [Mở Báo cáo 2 Mặt (`report/`)](../report/agent2_gpu_finetune_report_2pages.md)
