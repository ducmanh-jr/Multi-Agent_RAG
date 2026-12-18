# Chương 4: So sánh Độ tin cậy Vận hành, Bảo vệ API & Kiểm chứng Phần mềm

⬅️ [Chương 3: Huấn luyện LayoutLMv3 & Dữ liệu](./03_huan_luyen_layoutlmv3_va_du_lieu.md) | ➡️ [Chương 5: Kết luận Ưu thế IMS & Luận điểm Bảo vệ](./05_ket_luan_uu_the_ims_va_luan_diem_bao_ve.md)

---

> [!IMPORTANT]
> **Tóm tắt đối chiếu vận hành:**
> - **Môi trường Sản xuất & Phục hồi Lỗi (`ims` thắng rõ nét):** Có `agent2_manifest.json` (`v2.1.0`), checksum `SHA-256` khớp tới từng byte (`503,730,436` bytes), cờ an toàn `is_mandatory: false`, phân rã lỗi từng phần PDF (`PARTIAL_EXTRACTION_FAILURE`) và đường dự phòng Booktabs cục bộ chạy tức thì.
> - **Kiểm soát Gọi API Gemini Từ xa (`tng` làm bài bản):** Thiết kế 5 lớp bảo vệ đồng bộ trong `reader_policy.py` (`sdk_attempts = 1`, `30s/request`, ngân sách `240s`, backoff `1.0s → 4.0s`, allowlist log lỗi) và khung kiểm chứng 2 tầng (`31` tests + `23` subtests với Mock API).

---

## 1. Bảng Đối chiếu Tổng hợp Xác minh Từ Mã nguồn

![Bảng đối chiếu năng lực xác minh trực tiếp từ mã nguồn](./assets/fig04_ult_resilience_and_testing.png)
*Hình 4.1: Tổng hợp các hạng mục kỹ thuật đã xác minh trực tiếp trong mã nguồn và kết quả chạy thử nghiệm của hai nhánh.*

---

## 2. Cơ chế Sống sót Khi Gặp Sự cố (Resilience & Failure Isolation)

| Tình huống lỗi thực tế | Phản ứng của `ims` | Phản ứng của `tng` | So sánh thực chiến |
| :--- | :--- | :--- | :--- |
| **Thiếu model / Server GPU bận (`501`/`503`)** | Cờ `is_mandatory: false` không chặn cụm khởi động; timeout `2 × REMOTE_TIMEOUT_SECONDS` chuyển thẳng sang **bóc bảng Booktabs cục bộ (`6` trang, giữ `4` bảng)**. | Chuỗi `_DEFAULT_FALLBACK_CHAIN` hạ từ `alt_segmentation` → `ocr_fallback` → `layoutlmv3`. Nhưng nếu chạy `layoutlmv3` không có weights sẽ phụ thuộc hoàn toàn vào 2 công cụ cơ sở (chưa có Booktabs không kẻ dọc). | **`ims` giữ chất lượng bảng biểu ổn định hơn hẳn khi mất GPU** |
| **1 file PDF hỏng trong lô nhiều file** | Khối `try / except` riêng từng file → trả `SUCCESS` kèm cờ `PARTIAL_EXTRACTION_FAILURE` giữ trọn file tốt; hỏng hết mới trả `EXTRACTION_FAILED`. | Tầng `adapters.py` gói lỗi vào ngoại lệ `ReaderBatchError` để tách biệt tệp lỗi, kết hợp `recover_for_question` (`pdf_native_recovery` đọc `blocks(sort=True)`). | Cả hai đều cô lập lỗi tốt; `ims` có phân loại trạng thái chuẩn cho Pipeline 5 Agent |
| **Rủi ro nghẽn mạng / Bội retry API LLM** | Gọi HTTP từ xa tới worker riêng qua `llm_client.http_client.post` với timeout cứng `2 × REMOTE_TIMEOUT_SECONDS`. | Có **5 lớp bảo vệ API Gemini** (`sdk_attempts = 1`, `30.0s` timeout, `240.0s` budget `ReaderApiBudgetExceeded`, lọc log `safe_error_details`). | **`tng` mẫu mực ở tầng kỷ luật gọi API Gemini** |

---

## 3. Đối chiếu Bộ Kiểm thử Tự động (`pytest`)

Cả hai bộ kiểm thử đều đã được chạy lại sạch sẽ trên môi trường ngoại tuyến để đối chứng trực tiếp:

### 3.1. Nhánh `final/agent/2/ims` — **19/19 PASSED (`1.38s`)**
- `test_gpu_finetune_reader.py` (**4 tests**): Giới hạn `14` chunks, kích hoạt fallback Booktabs cục bộ khi mất server, và nhận bảng từ `/api/reader/layout`.
- `test_pdf_parser_and_columns.py` (**5 tests**): Chia cột bài báo 2 cột chuẩn, lọc `is_boilerplate`, phân biệt `scanned_image` với trang trắng.
- `test_reader_provenance_resilience.py` (**4 tests**): Gộp `content_hash` giữ đủ xuất xứ đa tài liệu, xử lý `PARTIAL_EXTRACTION_FAILURE` và `PARSING_FAILED`.
- `test_booktabs_and_tables.py` (**2 tests**): Tách bảng LaTeX Booktabs không đường kẻ dọc thành Markdown.
- `test_doclaynet_schema.py` (**4 tests**): Xác minh schema `144` trang (`53,896` tokens, bbox `[0, 1000]`) và hàm tính `Macro F1`.

### 3.2. Nhánh `final/agent/2/tng` — **31 PASSED + 23 subtests PASSED (`1.14s`)**
- `test_layout_windowing.py`: Kiểm tra cắt cửa sổ `512/64`, không lặp `seen_word_idx`, kẹp `[0, 1000]`.
- `test_reader_local.py`: Kiểm tra heuristic chọn tool và Guardrails `≤ 15`, `< 0.1`, `< 0.15`.
- `test_reader_api_retry.py`: Mô phỏng retry mã `408/429/5xx`, backoff `1s..4s`, ngắt `240s`, ẩn khóa API trong `safe_error_details`.
- `test_reader_reliability.py` *(kèm 23 subtests)* & `reader_smoke.py`: Kiểm tra `summarize_attempts`, `overall_exact_span_rate`, `mean_token_recall` và `replay_diagnostic`.

---

> [!WARNING]
> **Ranh giới cần nhớ khi so sánh số lượng test:** `tng` có tổng số ca test nhiều hơn (`31 + 23 subtests` so với `19`), nhưng phần lớn các ca đánh giá API Gemini và reliability của `tng` chạy bằng **giả lập (Mock)** do chưa đính kèm file `.safetensors` và lần thăm dò dịch vụ Kaggle ghi nhận mã `HTTP 503`. Trong khi đó, toàn bộ `19` ca test của `ims` khóa trực tiếp vào thuật toán bóc bảng Booktabs, đọc 2 cột, băm SHA-256 và schema dữ liệu thật trên đĩa (`layout_doclaynet_144.jsonl`).
