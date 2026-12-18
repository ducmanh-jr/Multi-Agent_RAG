# Chương 5: Kết luận Ưu thế Nhánh `ims` & 10 Luận điểm Bảo vệ Chuyên sâu

⬅️ [Chương 4: Độ tin cậy, Kiểm thử & Vận hành](./04_do_tin_cay_kiem_thu_va_van_hanh.md) | 📑 [Trang chủ So sánh](../README.md)

---

> [!IMPORTANT]
> **Kết luận dứt khoát từ toàn bộ quá trình đối chiếu mã nguồn:**
> Nhánh **`final/agent/2/ims` vượt trội áp đảo nhánh `final/agent/2/tng`** cả về chiều sâu thuật toán đọc tài liệu khoa học, khả năng đa phương thức, quản trị xuất xứ đa nguồn lẫn độ sẵn sàng triển khai thực tế (`Dual-T4 + Manifest SHA-256 + Booktabs fallback`). Nhánh `ims` hoàn toàn đủ nền tảng để đứng độc lập làm phương án chính thức và tự tối ưu nội tại (P0–P1), không cần phụ thuộc hay gộp mã từ `tng`.

---

## 1. Năm Lợi thế Chiến lược Khẳng định Sự Vượt trội của `ims`

![5 lợi thế chiến lược khẳng định ưu thế nhánh ims](./assets/fig05_ult_decision_verdict.png)
*Hình 5.1: Năm trụ cột kỹ thuật xác minh từ mã nguồn đưa đến quyết định chọn nhánh `ims` làm phương án chính thức.*

### Đối chiếu theo Tình huống Thực tế Khi Chấm Bài báo Khoa học
| Tình huống trên PDF đầu vào | Nhánh `ims` xử lý thế nào? | Nhánh `tng` xử lý thế nào? | Kết quả hơn thua |
| :--- | :--- | :--- | :---: |
| **1. Trang bài báo chia 2 cột kèm header ngang** | Tách chuẩn qua `sort_blocks_column_aware` (`75%`, `±25 pt`), đọc trọn Cột Trái rồi mới sang Cột Phải. | `tool_alt_segmentation.py` lấy thẳng `page.get_text("blocks")` thô, không chia cột. | **`ims` thắng tuyệt đối** |
| **2. Bảng LaTeX Booktabs (3 gạch ngang, 0 gạch dọc) nhiều tầng tiêu đề** | `pdf_booktabs.py` gom đường ngang (`±14 pt`), tách cột bằng `gap_thr` và ghép `BLEU (EN-DE)`. | Luồng `ReaderAgent` không tự xuất Booktabs; `pdf_ruled_table.py` phụ thuộc truy vấn đúng `Table N`. | **`ims` thắng tuyệt đối** |
| **3. Câu hỏi cần đọc số trên biểu đồ cột hoặc công thức LaTeX** | Có sẵn `figure_reader.py` (`37 KB`) + `figure_geometry.py` đo pixel chiều cao cột. | Chưa có mô-đun đọc hình ảnh hay đo biểu đồ. | **`ims` có, `tng` không** |
| **4. Hai bài báo trích cùng 1 câu hoặc 1 số liệu chuẩn** | Băm `content_hash` + `merge_provenance` gộp thành 1 `SourceUnit` nhưng **giữ đủ xuất xứ cả 2 file**. | Truy vết `SourceChunk` riêng lẻ, không gộp đa nguồn. | **`ims` vượt trội cho RAG** |
| **5. Dùng thật trọng số & Không "làm màu" cấu hình** | Tách **GPU 0 (LLM)** — **GPU 1 (`02_agent2_reader`)**, kèm `agent2_manifest.json` (`480.4 MiB`, `SHA-256`, `is_mandatory=false`). | `adapters.py` truyền `layoutlmv3_model_dir` nhưng để `allow_remote=False`, làm **`L282` khóa chết `layoutlmv3`**; `compose.remote.yaml` không mount model Agent 2; `cpu_preflight.py` L71 thừa nhận không dùng khi chạy mặc định. | **`ims` dùng thật & minh bạch** |

---

## 2. Lộ trình Tự Hoàn thiện Nội tại Ngay Trên Nhánh `ims` (Không phụ thuộc `tng`)

Dựa trên phân tích thẳng thắn tại Chương 3 và Chương 4, bản thân nhánh `ims` đã chỉ rõ 3 đầu việc cải tiến nội bộ để vươn lên hoàn hảo:
- **P0 — Mở khóa hội tụ `LayoutLMv3`:** Thay `warmup_steps = 10` gán cứng trong `training/layoutlmv3/src/trainer.py` bằng `warmup_ratio = 0.08`, train trên tập **DocLayNet chuẩn** (`2.000–5.000` trang có đủ lớp `Picture` và `Formula`) kèm trọng số lớp $\alpha_c$ trong Focal Loss để vượt ngưỡng `Macro F1 = 8.46%`.
- **P1 — Gửi ảnh trực tiếp & nối cờ `PARSING_FAILED`:** Nâng cấp `/api/reader/layout` gửi trực tiếp ảnh PNG `3` trang trọng tâm thay cho `basename`, và kiểm tra `schema.get("parse_status") == "PARSING_FAILED"` ngay trong `node.py`.
- **P2 — Hỗ trợ trang dài > 512 token:** Mở rộng `data_loader.py` với cửa sổ trượt khi xử lý trang dày chữ.

---

## 3. Bộ 10 Câu hỏi Phản biện So sánh Chuyên sâu Khi Vấn đáp

### Câu 1: Vì sao khẳng định nhánh `ims` tốt vượt trội hơn nhánh `tng`?
> **Trả lời:** Vì `ims` giải quyết trọn vẹn cả **3 bài toán sống còn của đọc tài liệu khoa học PDF** (xếp cột 2-column, bóc bảng Booktabs không kẻ dọc kèm gộp tiêu đề, quản trị xuất xứ đa nguồn bằng `content_hash` + `merge_provenance`) và đã đóng gói đầy đủ cho vận hành thực tế (`7,375` dòng `src/`, `Dual-T4`, `agent2_manifest.json` + `SHA-256`, `19/19` test thật PASS). Nhánh `tng` gọn hơn nhưng còn thiếu tất cả các lớp xử lý PDF chuyên biệt trên và chưa có tệp trọng số phát hành.

### Câu 2: Điểm yếu thiếu chuyên nghiệp lớn nhất ngay trong mã nguồn nhánh `tng` là gì?
> **Trả lời:** Có 3 lỗi thiết kế nặng nề khi soi trực tiếp mã nguồn:
> 1. **Trọng số `LayoutLMv3` bị "treo" thành mã chết trong luồng mặc định:** `adapters.py` (dòng 112–113) vẫn gán đường dẫn `layoutlmv3_doclaynet_model` vào `ReaderAgent`, nhưng giữ mặc định `allow_remote=False`. Kết quả là tại `reader_agent.py` (dòng 130, 230, 282), nhánh `layoutlmv3` bị chặn đứng hoàn toàn (`if not self.allow_remote and next_tool == 'layoutlmv3': break`). Chính repo gốc (`cpu_preflight.py` L71, `compose.remote.yaml`) cũng xác nhận LayoutLMv3 không được dùng và không được mount ở chế độ mặc định.
> 2. **Kiểm tra đầu ra kiểu "cho qua" (`# shortcut` tại dòng 196–198):** Khi `allow_remote=False`, hàm `_critique` trả về `True` ngay với dòng chú thích thừa nhận *không kiểm chứng thứ tự đọc hay cấu trúc bảng*.
> 3. **Lõi đọc PDF cơ sở thô sơ:** `tool_alt_segmentation.py` chỉ đọc thẳng `page.get_text("blocks")`, không tách 2 cột và không lọc boilerplate hay bóc Booktabs như `ims`.

### Câu 3: Còn về phần nhánh `tng` có điểm gì đáng chú ý trong thiết kế kỹ thuật?
> **Trả lời:** Điểm sáng hiếm hoi của `tng` nằm ở phần phòng thủ biên (`edge guards`): dùng cửa sổ trượt `512/64` + `seen_word_idx` để không rớt chữ cuối trang dài, vá bẫy `original_width/height` vs `1025×1025` trên `DocLayNet-base`, và chặn retry ngầm SDK (`sdk_attempts = 1`) khi gọi API Gemini. Tuy nhiên, đây chỉ là lớp phòng thủ vệ tinh, không thay thế được lõi đọc 2 cột, Booktabs và hạ tầng serving của `ims`.

### Câu 4: Tại sao `ims` chỉ đạt `Macro F1 = 8.46%` ở vòng train đầu mà vẫn được đánh giá vượt trội hơn `tng`?
> **Trả lời:** Thứ nhất, `ims` **đo thật và công bố minh bạch log 12 steps**, chỉ rõ nguyên nhân kỹ thuật (`warmup_steps=10` chiếm `83.3%` quá trình train + dữ liệu thử `144` trang thiếu `Picture`), còn `tng` hoàn toàn **chưa có tệp trọng số `.safetensors` hay số đo F1 thực tế nào được công bố**. Thứ hai, ngay cả khi chưa dùng `LayoutLMv3`, `ims` vẫn vận hành ổn định nhờ cờ `is_mandatory=false` và bộ bóc Booktabs/PyMuPDF 2 cột cực mạnh.

### Câu 5: Khác biệt giữa `SourceUnit` (`ims`) và `SourceChunk` (`tng`) ảnh hưởng thế nào tới Agent 3 & Agent 4?
> **Trả lời:** `SourceUnit` của `ims` sử dụng **băm kép** (`context_hash` cho vị trí gốc và `content_hash` cho nội dung), cho phép khử trùng đoạn văn giống hệt nhau giữa nhiều bài báo mà vẫn giữ đủ danh sách gốc qua `merge_provenance`. Nhờ vậy Agent 3 tiết kiệm token còn Agent 4 kiểm chứng được mọi nguồn. `SourceChunk` của `tng` chỉ đánh ID tuyến tính theo từng file/trang.

### Câu 6: Vì sao cấu trúc huấn luyện của `ims` chuyên nghiệp và dễ mở rộng hơn `tng`?
> **Trả lời:** `ims` tách `training/layoutlmv3/src/` thành package 6 module rõ ràng (`config`, `data_loader`, `model_builder`, `trainer`, `evaluator`, `train_agent2_t4x2.py`), cài **Multi-Class Focal Loss ($\gamma = 2.0$)** và vá tự động các lỗi C++/Triton trên Kaggle. `tng` tổ chức thành 4 file notebook script rời rạc và chỉ dùng Cross-Entropy mặc định.

### Câu 7: Nhánh `ims` xử lý hình ảnh và biểu đồ vượt trội hơn `tng` ở chỗ nào?
> **Trả lời:** `ims` sở hữu bộ đôi `figure_reader.py` (`37 KB`, hỗ trợ `kaggle_vlm`, `RapidOCR`, `LaTeX OCR`) và `figure_geometry.py` (đo chiều cao cột biểu đồ bằng pixel). Trong khi đó, nhánh `tng` hoàn toàn chưa có mô-đun phân tích hình ảnh biểu đồ hay phiên âm công thức toán.

### Câu 8: So sánh cách hai nhánh xử lý khi 1 file PDF trong lô bị lỗi hoặc hỏng định dạng?
> **Trả lời:** `ims` cô lập lỗi từng file trong `node.py`, gán cờ `PARTIAL_EXTRACTION_FAILURE` kèm `SUCCESS` khi còn các file tốt để không mất kết quả cả lô, và chỉ trả `EXTRACTION_FAILED` khi toàn bộ đều hỏng. `tng` bọc lỗi vào `ReaderBatchError` ở tầng `adapters.py` và hỗ trợ `recover_for_question`.

### Câu 9: Kết quả `19/19 PASSED` của `ims` khác gì so với `31 + 23 subtests PASSED` của `tng`?
> **Trả lời:** Cả hai bộ test đều PASS 100% khi chạy cục bộ, nhưng **`19` tests của `ims` kiểm chứng trực tiếp thuật toán thật trên dữ liệu PDF/Booktabs/JSONL thật (`layout_doclaynet_144.jsonl`)**, còn phần lớn test API và độ tin cậy của `tng` phải chạy qua **Mock giả lập** do thiếu file trọng số model thật và thăm dò Kaggle trả `HTTP 503`.

### Câu 10: Nếu hội đồng hỏi nên chọn nhánh nào để bảo vệ và phát triển tiếp trong đồ án, câu trả lời chốt là gì?
> **Trả lời:** Chọn dứt khoát nhánh **`final/agent/2/ims`** vì hội tụ đủ cả lõi thuật toán PDF khoa học (2 cột + Booktabs + VLM hình/công thức), quản trị nguồn SHA-256 kép, đóng gói Dual-T4 thực tế và độ minh bạch thực nghiệm cao.
