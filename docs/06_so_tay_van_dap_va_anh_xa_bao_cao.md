# Chương 6: Sổ tay Vấn đáp & Bảng Tra Nhanh cho Báo cáo 2 Mặt

> [!TIP]
> **Cách dùng sổ tay này khi bảo vệ:** Khi thầy chỉ vào bất kỳ mục, hình hay con số nào trên tờ báo cáo 2 mặt (`report/agent2_gpu_finetune_report_2pages.md`, lưu ở máy), hãy liếc bảng dưới để biết mở chương nào và trả lời theo đúng mẫu ngắn gọn bên dưới.

---

## 1. Bảng Tra Nhanh 1-1 Từ Báo cáo 2 Mặt

| Thầy chỉ vào mục nào trên Báo cáo? | Nội dung nằm trên mặt báo cáo | Mở đọc chi tiết ở đâu? |
| :--- | :--- | :--- |
| **Mặt 1 — Mục 1 & Hình 1** | Vai trò Agent 2 giữa Agent 1 & Agent 3; thẻ `SourceUnit` | [Chương 1 — Mục 1 & 3](./01_bai_toan_va_kien_truc_gpu_finetune.md) |
| **Mặt 1 — Mục 2** | Luồng 4 bước: `14` chunks → `/api/reader/layout` (`3` trang) → fallback (`6` trang, `4` bảng) → `dedup` | [Chương 1 — Mục 2 & 4](./01_bai_toan_va_kien_truc_gpu_finetune.md) |
| **Mặt 1 — Mục 2 (Booktabs & 2 cột)** | Đọc hết cột trái rồi sang cột phải; bóc bảng không có đường kẻ dọc | [Chương 2 — Mục 1, 2 & 3](./02_thuat_toan_pdf_va_booktabs.md) |
| **Mặt 1 — Mục 3** | `LayoutLMv3-base`, 11 nhãn DocLayNet, tọa độ `0..1000`, tập `144` trang (`130/14`) | [Chương 3 — Mục 1 & 2](./03_huan_luyen_layoutlmv3_focal_loss.md) |
| **Mặt 2 — Mục 4 & Công thức** | Mất cân bằng `Text 61.12%` vs `Formula 0.07%`; Focal Loss ($\gamma = 2.0$) & Bảng 1 | [Chương 3 — Mục 3 & 4](./03_huan_luyen_layoutlmv3_focal_loss.md) |
| **Mặt 2 — Mục 5 & Bảng 2** | Chia tải `GPU 1` tách `GPU 0`, `503.73 MB`, SHA-256, `is_mandatory = false` | [Chương 4 — Mục 1, 2 & 3](./04_trien_khai_kaggle_dual_t4.md) |
| **Mặt 2 — Mục 6** | Kết quả `59.92% Acc` / `8.46% Macro F1`, `19/19` tests, 3 hướng nâng cấp | [Chương 5 — Mục 1, 2 & 3](./05_thuc_nghiem_kiem_chung_va_cai_tien.md) |

---

## 2. 12 Câu hỏi Thầy Hay Hỏi Nhất & Cách Trả lời Tự nhiên, Trúng Trọng tâm

### Nhóm 1 — Kiến trúc & Dữ liệu đầu vào

1. **Hỏi: Agent 1 tìm ra văn bản rồi, sao không gửi thẳng cho Agent 3 mà phải qua Agent 2?**
   - **Trả lời tự nhiên:** Vì Agent 1 trả về các đoạn chữ cắt rời nên gặp 3 lỗi lớn: đọc lộn dòng giữa 2 cột bài báo, làm vỡ nát số liệu trong bảng biểu, và trùng lặp đoạn trích giữa nhiều file làm mất tên file gốc. Agent 2 xử lý sạch 3 lỗi đó rồi đóng gói vào `SourceUnit` có số trang và mã băm SHA-256 để tầng sau trích dẫn chính xác.

2. **Hỏi: `context_hash` và `content_hash` khác nhau chỗ nào?**
   - **Trả lời ngắn:** `context_hash` băm cả **tên file + số trang + chữ** để khẳng định đoạn này đến từ đúng trang đó. Còn `content_hash` **chỉ băm nội dung chữ** để phát hiện 2 file khác nhau chép cùng 1 câu — khi trùng thì gộp lại thành 1 đoạn nhưng nối thêm xuất xứ của cả 2 file vào `provenance`.

3. **Hỏi: Sao lại giới hạn `14` đoạn, gửi `3` trang remote, fallback `6` trang và tối đa `4` bảng?**
   - **Trả lời ngắn:** `14` đoạn vừa đủ ngữ cảnh cho Qwen 7B mà không tràn prompt; gửi `3` trang qua mạng tránh nghẽn đường truyền; fallback ở máy cục bộ rất nhanh nên quét rộng lên `6` trang (ưu tiên trang có chữ `table`/`bảng`/`bleu`), nhưng chỉ giữ tối đa `4` bảng đẹp nhất để không làm loãng câu trả lời.

---

### Nhóm 2 — Đọc 2 Cột & Bóc Bảng Booktabs

4. **Hỏi: Làm sao thuật toán tách được tiêu đề lớn ở trên, cột trái, cột phải và chân trang?**
   - **Trả lời ngắn:** Khối nào rộng hơn **75% trang** được xếp vào nhóm toàn chiều ngang (`full_span`). Các khối hẹp hơn chia sang trái/phải quanh tâm trang (nới biên `± 25 pt`). Lấy đỉnh cao nhất của hai cột làm mốc cắt: phần ở trên là tiêu đề (đọc trước), phần ở dưới là chân trang (đọc sau cùng), ở giữa đọc hết cột trái rồi mới sang cột phải.

5. **Hỏi: Bảng LaTeX Booktabs không có kẻ dọc, vậy tách cột và tách 2 bảng cạnh nhau kiểu gì?**
   - **Trả lời ngắn:**
     - **Tách 2 bảng cạnh nhau:** Gom các nét gạch ngang có cùng mép trái–phải `(x0, x1)` trong sai số `± 14 pt`; hai bảng đứng cạnh nhau có mép X khác hẳn nhau nên tách riêng ngay lập tức.
     - **Tách cột không có kẻ dọc:** Đo trung vị khoảng cách chữ bình thường trong ô để tính ngưỡng tách cột tự động $\text{gap\_thr} = \max(3.8, \min(6.2, 1.75 \times \text{med\_space}))$, đồng thời **tạm gác các ô tiêu đề gộp nhiều cột** trước khi chiếu lên trục hoành để hai cột con không bị dính làm một.

6. **Hỏi: Thư viện PyMuPDF có hàm `find_tables()` sẵn rồi, sao phải viết thêm `pdf_booktabs.py`?**
   - **Trả lời ngắn:** `find_tables()` sinh ra để bắt bảng có lưới kẻ ô. Khi gặp bảng Booktabs thiếu nét dọc và có tiêu đề gộp 2–3 tầng, nó rất hay đẻ ra thẻ `<br>` hoặc cột giả `|Col1|`. Vì vậy em chạy `pdf_booktabs` trước, làm phẳng tiêu đề 2–3 tầng thành `Nhóm (Cột con)`, rồi mới dùng `find_tables()` bổ sung những bảng lưới bị sót.

---

### Nhóm 3 — LayoutLMv3, Focal Loss & Thực nghiệm

7. **Hỏi: Sao không dùng Qwen 7B đọc luôn bố cục mà lại ghép thêm `LayoutLMv3`?**
   - **Trả lời ngắn:** Qwen 7B chỉ đọc chữ theo 1 chiều nên không nhìn thấy vị trí trên–dưới–trái–phải của trang. `LayoutLMv3-base` (~503 MB) đọc đồng thời chữ và tọa độ 2D `[0, 1000]`, lại nhẹ nên đặt riêng sang **GPU 1** mà không đụng cụm Qwen ở GPU 0.

8. **Hỏi: Giải thích công thức Focal Loss $\mathcal{L}_{\text{focal}}$ bằng ví dụ dễ hiểu?**
   - **Trả lời ngắn:** Hệ số $(1 - p_{t,i})^{2.0}$ giúp "hạ âm lượng" các chữ `Text` dễ đoán. Nếu mô hình đã đoán đúng chữ `Text` tới $90\%$ ($p_t = 0.9$), hệ số chỉ còn $(1 - 0.9)^2 = 0.01$ — lực phạt giảm **100 lần**, buộc mô hình dồn sức học các lớp khó và hiếm như `Table` hay `Formula`.

9. **Hỏi: Đã dùng Focal Loss sao `Macro F1` vẫn chỉ đạt `8.46%` (`0.0846`)?**
   - **Trả lời thẳng thắn (rất ghi điểm trung thực khoa học):** Do 3 lỗi phối hợp trong đợt chạy thử: (1) gán cứng `warmup_steps = 10` trong khi tổng số bước trên 130 trang chỉ có **`12` steps** (hết 83% thời gian cho warmup); (2) tập `144` trang sinh tự động bị lệch nặng (`Text = 61.12%`, **`Picture = 0%`**); và (3) Focal Loss chưa gắn thêm trọng số nghịch đảo tần suất từng lớp.

---

### Nhóm 4 — Triển khai GPU 1 & Kiểm thử

10. **Hỏi: Vì sao đặt `is_mandatory = false` trong `agent2_manifest.json`?**
    - **Trả lời ngắn:** Thứ nhất, bản train vòng đầu mới đạt `Macro F1 = 8.46%`, chưa đủ tin cậy để thay thế hoàn toàn bộ bóc bảng Booktabs. Thứ hai, đặt tùy chọn giúp hệ thống vẫn vận hành mượt 100% nhờ đường fallback cục bộ ngay cả khi GPU 1 tắt hoặc gặp lỗi mạng.

11. **Hỏi: Đường gọi `/api/reader/layout` hiện tại còn điểm yếu gì?**
    - **Trả lời ngắn:** Hiện tại máy trạm mới gửi tên file (`basename`) lên worker GPU 1, nên nếu người dùng vừa upload một PDF mới ở máy local thì worker từ xa sẽ không có file đó trên đĩa. Hướng sửa ở giai đoạn tiếp theo là render tối đa 3 trang thành ảnh PNG/base64 gửi thẳng lên GPU 1.

12. **Hỏi: Em chứng minh Agent 2 chạy đúng bằng cách nào khi không bật Kaggle?**
    - **Trả lời ngắn:** Em chạy bộ kiểm thử độc lập gồm `5` file với **`19/19` test cases đạt PASSED** ở chế độ ngoại tuyến, kiểm tra đủ cả: cắt `14` chunks, fallback Booktabs, nhận bảng mock từ `/api/reader/layout`, đọc đúng 2 cột PDF tổng hợp, khử trùng giữ nguồn đa file, cô lập file hỏng và kiểm tra schema `144` trang (`53,896` tokens).

---

⬅️ [Chương 5: Kết quả Thực nghiệm & Cải tiến](./05_thuc_nghiem_kiem_chung_va_cai_tien.md) | 📑 [Trang chủ Dự án](../README.md)
