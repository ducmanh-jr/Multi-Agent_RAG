# Chương 8: Hạn chế Thực tế (Audit Gaps) & Lộ trình Cải tiến Agent 2

Chương này trình bày thẳng thắn **5 lỗ hổng kỹ thuật thực tế** phát hiện trong quá trình kiểm toán mã nguồn từ cả 3 nhánh, cùng giải pháp khắc phục cụ thể và tiêu chí nghiệm thu cho từng hạng mục.

---

## 8.1. Tổng hợp 5 Hạn chế Kỹ thuật Hiện hữu

### Gap 1 — Mô hình `02_agent2_reader` (LayoutLMv3) bị Majority-Class Collapse (`Macro F1 = 0.0846`)
- **Bằng chứng:** Log Colab Cell 2 (`eval_macro_f1 = 0.0846`, `10/11` lớp đạt `0.0` tại epoch 2.0/2.67) và thống kê từ `doclaynet_144_stats.json` (`Text = 61.12%`, `Formula = 0.07%`, `Picture = 0.00%`).
- **Nguyên nhân:** Chỉ dùng 144 trang weak-supervision từ 1 đầu sách đơn lẻ, thiếu hoàn toàn lớp `Picture`, và cấu hình cứng `warmup_steps = 10` trong `trainer.py` trên tổng cộng chỉ `12` steps tối ưu.

### Gap 2 — Endpoint `/api/reader/layout` chưa được nối model thật trên Kaggle Worker
- **Bằng chứng:** [`src/serving_kaggle/finetune_server_reader_excerpt.py`](../src/serving_kaggle/finetune_server_reader_excerpt.py) cho thấy `_models["reader"]` chưa được nạp trong `load_hf_dual_gpu_cluster()` và `@app.post("/api/reader/layout")` chỉ trả `HTTP 501` hoặc stub `{"layouts": []}`.
- **Điểm nghẽn giao thức phụ:** [`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py#L50) chỉ gửi `"pdf_path": os.path.basename(pdf_path)` — nếu worker Kaggle không có sẵn tệp PDF đó trên đĩa (trường hợp user mới upload tệp ở local), worker từ xa không thể render ảnh trang cho LayoutLMv3 nếu không gửi kèm bytes/ảnh trang hoặc đồng bộ tệp trước.

### Gap 3 — Lệch tên Bộ nhãn 11 Lớp giữa Training và Docstring Production
- **Bằng chứng:**
  - Training [`src/config.py`](../training/round1_layoutlmv3/src/config.py#L10-L13) dùng chuẩn DocLayNet: `Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title`.
  - Docstring tại [`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py#L5) lại liệt kê: `Title, Text, Table, Figure, Equation, Header, Footer, Caption, List, Metadata, Footnote`.
- **Rủi ro:** Khi nối model LayoutLMv3 thật vào serving, bất kỳ code ánh xạ nhãn nào dựa vào tên chuỗi thay vì `label_map.json` chuẩn sẽ bị lệch (ví dụ `Picture` vs `Figure`, `Formula` vs `Equation`, `Metadata` không tồn tại).

### Gap 4 — Trang PDF Scan chỉ mới gắn cờ cảnh báo trong `parse_pdf_document`
- **Bằng chứng:** Tại [`src/agents/agent2_reader/tools/pdf_parser.py`](../src/agents/agent2_reader/tools/pdf_parser.py#L164-L166), khi `has_text_layer` là `False` (`len(page_text) <= 20`), hàm chỉ gắn `layout_type = "scanned_image"` và ghi `logger.warning(...)` mà chưa trực tiếp chạy OCR toàn trang để tạo `SourceUnit` văn bản bên trong `parse_pdf_document` (việc OCR hiện phụ thuộc vào pipeline index trước của Retrieval hoặc `.ocr_cache.json`).

### Gap 5 — Ngưỡng cắt cứng `max_seq_length = 512` trên các trang 2 cột dày đặc
- **Bằng chứng:** `generate_rich_doclaynet_data.py` cắt `tokens[:510]` và `data_loader.py` đặt `truncation=True, max_length=512`. Các trang bài báo khoa học 2 cột nhiều chữ hoặc bảng biểu có thể vượt 512 subword tokens, làm mất phần nửa cuối của cột phải khi huấn luyện lẫn suy luận.

### Gap 6 — Lệch Hợp đồng Báo lỗi giữa `parse_pdf_document()` và `ReaderAgent.run()`
- **Bằng chứng phát hiện qua kiểm thử thực tế:**
  - Tại [`src/agents/agent2_reader/tools/pdf_parser.py`](../src/agents/agent2_reader/tools/pdf_parser.py#L208-L224), `parse_pdf_document()` bắt trọn `(ImportError, Exception)` và **trả về** `({"parse_status": "PARSING_FAILED", "error": ...}, [])` thay vì ném exception.
  - Trong khi đó, [`src/agents/agent2_reader/node.py`](../src/agents/agent2_reader/node.py#L134-L158) lại bọc `parse_pdf_document(p)` trong `try ... except Exception` để ghi nhận `failed_pdfs`. Hệ quả là khi truyền trực tiếp 1 tệp `.pdf` hỏng, `ReaderAgent.run()` không lọt vào nhánh `except` nên vẫn trả `processing_status = "SUCCESS"` với `error_code = None` thay vì `PARTIAL_EXTRACTION_FAILURE` / `EXTRACTION_FAILED`.

---

## 8.2. Lộ trình Cải tiến Đề xuất (Roadmap)

| Ưu tiên | Hạng mục cải tiến | Giải pháp kỹ thuật cụ thể | Tiêu chí Nghiệm thu (Acceptance Criteria) |
| :---: | :--- | :--- | :--- |
| **P0** | Sửa lỗi Warmup & tái huấn luyện `02_agent2_reader` | Bỏ `warmup_steps=10` cứng trong `trainer.py`, thay bằng `warmup_ratio=0.08`; bổ sung dữ liệu **DocLayNet chuẩn (IBM DocLayNet)** tối thiểu 2.000–5.000 trang cân bằng cả 11 lớp (gồm `Picture`, `Formula`, `Caption`); thêm trọng số lớp $\alpha_c \propto 1/\sqrt{f_c}$ vào `FocalLossLayoutTrainer`. | `eval_macro_f1 >= 0.70` trên tập validation chuẩn DocLayNet, không có lớp nào `F1 = 0.0`. |
| **P1** | Hiện thực hóa `/api/reader/layout` trên GPU 1 | Viết loader `load_layout_reader()` nạp `02_agent2_reader` vào `_models["reader"]` trên `GPU_1`; đổi payload request sang gửi ảnh render PNG (hoặc base64 của tối đa 3 trang) thay vì chỉ `basename(pdf_path)`. | `POST /api/reader/layout` trả vùng `Table`/`Formula`/`Caption` thật kèm tọa độ; `GPUFinetuneReaderAgent` không rơi vào stub `{"layouts": []}`. |
| **P1** | Hợp nhất hợp đồng nhãn bằng `label_map.json` | Đồng bộ toàn bộ tài liệu, docstring và parser theo đúng 11 nhãn `DOCLAYNET_LABELS` trong `config.py`, tải trực tiếp từ `label_map.json` lúc runtime. | Không còn sai khác tên lớp giữa `training/` và `src/modes/gpu_finetune/reader.py`. |
| **P1** | Đồng bộ báo lỗi `PARSING_FAILED` trong `ReaderAgent` | Trong `ReaderAgent.run()`, kiểm tra thêm `if schema.get("parse_status") == "PARSING_FAILED": failed_pdfs.append(...)` (ngoài nhánh `except Exception`). | Truyền tệp `.pdf` hỏng thật vào `ReaderAgent.run()` trả đúng `EXTRACTION_FAILED` hoặc `PARTIAL_EXTRACTION_FAILURE` không cần mock. |
| **P2** | Cửa sổ trượt (Sliding Window) > 512 tokens | Kích hoạt `return_overflowing_tokens=True, stride=128` trong `data_loader.py` và suy luận theo từng cửa sổ ghép kết quả. | 100% token trên các trang > 512 subwords đều được gán nhãn bố cục. |
| **P2** | Tích hợp OCR fallback cho `scanned_image` | Khi `parse_pdf_document` gặp trang `scanned_image` và chế độ cho phép local OCR, gọi bộ đọc OCR (hoặc đọc từ `.ocr_cache.json`) để sinh `SourceUnit` gắn nhãn nguồn OCR. | File PDF scan thuần ảnh không còn trả `parse_status = "NO_TEXT"` rỗng khi đọc trực tiếp. |

---

⬅️ [Chương 7: Đánh giá & Kiểm chứng](./07_danh_gia_va_kiem_chung.md) | 📑 [Trang chủ Agent 2](../README.md)
