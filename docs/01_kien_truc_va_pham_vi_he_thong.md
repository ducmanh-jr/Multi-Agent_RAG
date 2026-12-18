# Chương 1: So sánh Kiến trúc Hệ thống, Quy mô Mã nguồn & Quản trị Bằng chứng

📑 [Trang chủ So sánh](../README.md) | ➡️ [Chương 2: Đọc PDF 2 Cột & Bóc tách Bảng](./02_doc_pdf_2_cot_va_boc_tach_bang.md)

---

> [!IMPORTANT]
> **Kết luận chương 1:** Xét ở góc độ kiến trúc phần mềm hoàn chỉnh, nhánh `ims` thắng tuyệt đối ở 3 điểm: **(1) tách tải 2 GPU phục vụ thực chiến (Dual-T4)**, **(2) cấu trúc dữ liệu `SourceUnit` băm kép chống trùng lặp mà không mất xuất xứ**, và **(3) quy mô lõi tích hợp đầy đủ từ DB, gateway đến manifest phát hành**. Nhánh `tng` gọn hơn, mạnh ở mô hình Router/Critic tại chỗ nhưng thiếu hoàn toàn lớp hạ tầng Serving và quản trị đa nguồn.

---

## 1. So sánh Luồng Kiến trúc Vận hành Thực tế

![So sánh luồng kiến trúc ims và tng](./assets/fig01_ult_arch_comparison.png)
*Hình 1.1: Kiến trúc lai GPU từ xa kết hợp dự phòng Booktabs của `ims` đối chiếu với vòng lặp 3 công cụ tại chỗ của `tng`.*

### 1.1. Triết lý thiết kế khác biệt hoàn toàn
- **Nhánh `ims` (Kiến trúc Lai Tách GPU + Dự phòng Cứng):**
  - Agent 2 đóng vai trò `GPUFinetuneReaderAgent` (`ims: src/modes/gpu_finetune/reader.py`), nhận tối đa **`14` đoạn văn bản** do Agent 1 tìm được (`limit=14`).
  - Thay vì để máy trạm yếu phải gánh mô hình Deep Learning `LayoutLMv3`, `ims` gửi tối đa **`3` trang trọng tâm** qua `POST /api/reader/layout` tới **GPU 1** trên Kaggle (tách riêng khỏi **GPU 0** đang chạy `Qwen2.5-7B`).
  - Nếu GPU 1 chưa nạp mô hình hoặc mạng chập chờn, `ims` lập tức hạ cánh sang quét **`6` trang cục bộ** (ưu tiên các trang có chữ `"table"`, `"bảng"`, `"bleu"`) bằng thuật toán Booktabs và chọn tối đa **`4` bảng** đẹp nhất.
- **Nhánh `tng` (Kiến trúc Điều phối Tuần tự 1 Tiến trình — Lệch giữa Khai báo & Chạy Mặc định):**
  - `PdfReader` (`tng: src/research_rag/adapters.py`) xếp hạng trang theo **IDF** (giới hạn `max_pages = 20`), khởi tạo `ReaderAgent(layoutlmv3_model_dir=str(model_dir))` ở dòng 112–113 nhưng **không bật `allow_remote = True`**.
  - Trớ trêu là tại `reader_agent.py` (dòng 130, 230, 282), khi `allow_remote = False`, hệ thống **khóa cứng không cho phép gọi hay fallback sang `layoutlmv3`**, còn dòng 196–198 bỏ qua kiểm tra thứ tự đọc/bảng (`# shortcut`). Do đó, mô hình `LayoutLMv3Tool` thực chất bị vô hiệu hóa hoàn toàn ở luồng chạy mặc định, dù repo gốc có đóng gói trọng số trong ZIP riêng (`cpu_preflight.py` L71 cũng xác nhận LayoutLMv3 không được dùng trong chế độ mặc định).

---

## 2. Đối chiếu Quy mô Thực tế Từ Hệ thống Tệp

Qua kiểm đếm trực tiếp tệp nguồn Python (loại bỏ `__pycache__`):

| Thành phần mã nguồn | Nhánh `ims` | Nhánh `tng` | Nhận xét kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Lõi `src/`** | **`25` tệp `.py`, `7,375` dòng** (+ `agent2_manifest.json`) | `28` tệp `.py`, `4,594` dòng | `ims` dày dặn hơn **`+60.5%` số dòng code thực thi**, bao phủ đầy đủ gateway, DB, parser, biểu đồ, bóc bảng, đa ngôn ngữ |
| **Thư mục `training/`** | **`8` tệp `.py` + `layout_doclaynet_144.jsonl` (`1.86 MB`), `577` dòng** | `4` tệp `.py` (`notebooks`), `654` dòng | `ims` tổ chức chuẩn **package modular** (`src/config.py`, `trainer.py`, ...); `tng` viết dạng **4 file notebook script rời** |
| **Thư mục `tests/`** | `5` tệp `.py`, `531` dòng (`19` tests PASS) | `5` tệp `.py`, `730` dòng (`31 + 23 subtests` PASS) | Cả hai đều kiểm thử sạch ngoại tuyến; `tng` viết nhiều mock test cho API retry hơn |

---

## 3. Chiến lược Lưu vết & Chống Trùng lặp: `SourceUnit` vs `SourceChunk`

Đây là khác biệt quan trọng quyết định độ tin cậy của câu trả lời tổng hợp ở Agent 3 và bước kiểm chứng sự thật ở Agent 4:

| Thuộc tính | `SourceUnit` (`ims: src/core/state.py`) | `SourceChunk` (`tng: adapters.py` & `common_schema.py`) |
| :--- | :--- | :--- |
| **Định danh & Vị trí** | `id`, `doc_id`, `page_no`, `bbox`, `character_offset` | `pdf:<16-char-SHA256>:p<trang>:b<khối>:c<phần>`, giới hạn `max_chunk_chars = 2000` |
| **Cơ chế băm chống giả mạo** | **Băm kép:** `context_hash` (tên file + số trang + nội dung) **và** `content_hash` (chỉ nội dung) | Chỉ dùng `16` ký tự đầu của hash tệp PDF gốc để tạo ID theo vị trí |
| **Khử trùng đa tài liệu** | **`deduplicate_and_merge_source_units` + `merge_provenance`:** Gộp đoạn giống hệt từ 2 PDF thành 1 để tiết kiệm token, **nhưng vẫn giữ đủ danh sách gốc của cả 2 PDF** | Không có cơ chế hợp nhất trùng nội dung đa tài liệu theo `content_hash` |
| **Trích dẫn bảng biểu** | Gắn cờ `[LayoutLMv3 Extracted Table]` vào `SourceUnit` để hòa chung hàng bằng chứng | Tách luồng `pdf_cell_context` / `pdf_table_registry` khi truy vấn câu hỏi bảng cụ thể |

> [!TIP]
> **Vì sao `content_hash` + `merge_provenance` của `ims` vượt trội trong RAG nhiều bài báo?**
> Khi hệ thống truy xuất 5 bài báo cùng trích dẫn lại một kết quả chuẩn từ bài gốc (ví dụ điểm BLEU kinh điển), bộ lọc ngây thơ sẽ xóa 4 bản trùng và làm mất 4 nguồn tham chiếu; còn nếu giữ cả 5 bản thì tốn gấp 5 lần ngữ cảnh LLM. Thiết kế băm kép của `ims` giải quyết trọn vẹn bài toán này mà không đánh đổi bên nào.

---

**Tổng kết Chương 1:** Ở tầng kiến trúc và dữ liệu đầu ra, `ims` hoàn thiện hơn hẳn một bậc nhờ mô hình phục vụ Dual-T4 thực tế và quản trị xuất xứ đa nguồn qua băm kép SHA-256.
