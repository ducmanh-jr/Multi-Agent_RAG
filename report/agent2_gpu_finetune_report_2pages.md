# Agent 2 — Document Reader trong Chế độ `gpu_finetune`

> **Báo cáo giới hạn 2 mặt giấy A4** (Word: *Times New Roman 12 pt*, giãn dòng `1.15`, lề `2.0–2.5 cm`; LaTeX: `11 pt`).

---

## MẶT 1 — Kiến trúc Vận hành & Thiết kế Mô hình `LayoutLMv3`

### 1. Vai trò của Agent 2 trong Chế độ `gpu_finetune`

Trong hệ thống Multi-Agent RAG 7 mô hình chuyên biệt trên hạ tầng **Kaggle Dual Tesla T4**, **Agent 2 (Reader Agent)** đóng vai trò là tầng chuẩn hóa cấu trúc tài liệu nằm giữa khâu truy xuất (`Agent 1 — Retrieval`) và khâu tổng hợp lập luận (`Agent 3 — Summarizer`). Khác với cách đọc văn bản phẳng truyền thống vốn dễ làm vỡ thứ tự cột trên bài báo hai cột và hỏng bảng biểu LaTeX không kẻ dọc, `GPUFinetuneReaderAgent` kết hợp mô hình nhận diện bố cục 2D **`02_agent2_reader` (`microsoft/layoutlmv3-base`)** trên **GPU 1** với bộ trích bảng Booktabs cục bộ để xuất ra tập **`SourceUnit`** chuẩn hóa. Mỗi `SourceUnit` mang đầy đủ số trang (`page_no`), vị trí ký tự (`character_offset`), mã băm ngữ cảnh SHA-256 (`context_hash`) và danh sách xuất xứ đa nguồn (`provenance`), bảo đảm khả năng kiểm chứng trích dẫn nguyên văn ở các tầng phía sau.

Luồng vận hành tổng thể của `GPUFinetuneReaderAgent` được minh họa trong **Hình 1**.

```mermaid
flowchart LR
    IN["retrieved_docs (top 14) + pdf_path"] --> SU["Tạo SourceUnit nền (page_no, offset, SHA-256)"]
    SU --> REM["POST /api/reader/layout (GPU 1 - LayoutLMv3, top 3 trang)"]
    REM -->|"Có kết quả"| AUG["Gắn bảng vào SourceUnit (tối đa 4 bảng)"]
    REM -->|"Timeout / 501 / Rỗng"| FB["Fallback cục bộ: Booktabs + find_tables (top 6 trang)"]
    FB --> AUG
    AUG --> DEDUP["Khử trùng theo content_hash & gộp full provenance"]
    DEDUP --> OUT["source_units + document_schema + extracted_tables"]
```

*Hình 1: Kiến trúc lai của `GPUFinetuneReaderAgent` kết hợp suy luận bố cục từ xa trên GPU 1 và cơ chế dự phòng trích bảng Booktabs cục bộ.*

---

### 2. Quy trình 4 Bước của `GPUFinetuneReaderAgent`

Quá trình chuẩn hóa tài liệu trong chế độ `gpu_finetune` thực thi khép kín theo 4 bước:

1. **Khởi tạo `SourceUnit` từ tập truy xuất:** Lấy tối đa **`14` đoạn văn bản** xếp hạng cao nhất từ Agent 1 qua `build_source_units_from_chunks`, đồng thời ghi nhận tập trang xuất hiện (`pages_covered`) và chỉ số `character_offset` tích lũy.
2. **Phân tích bố cục từ xa trên GPU 1:** Khi có `REMOTE_INFERENCE_URL`, agent gửi `POST /api/reader/layout` cho tối đa **`3` trang** trọng tâm tới worker chạy `02_agent2_reader` để bóc tách cấu trúc trang và bảng biểu.
3. **Cơ chế dự phòng bền vững (*Graceful Fallback*):** Nếu worker chưa nạp mô hình hoặc trả rỗng, hệ thống tự chuyển sang `extract_table_or_equations_tool` tại máy cục bộ: ưu tiên các trang chứa từ khóa bảng (`table`, `bảng`, `bleu`), duyệt tối đa **`6` trang** bằng bộ bóc bảng **LaTeX Booktabs** (tách bảng không kẻ dọc theo biên đường ngang `±14 pt`, tự làm phẳng tiêu đề gộp 2–3 tầng) kết hợp `page.find_tables()` có lọc trùng, và gắn tối đa **`4` bảng Markdown** vào `source_units`.
4. **Khử trùng bảo toàn xuất xứ:** Áp dụng `deduplicate_and_merge_source_units` theo mã băm nội dung `compute_content_hash(text)` để loại bỏ các đoạn trùng lặp nhưng vẫn gộp đầy đủ **toàn bộ bản ghi `provenance`** của mọi tài liệu nguồn, đồng thời cô lập lỗi theo từng tệp PDF.

---

### 3. Kiến trúc Mô hình `LayoutLMv3-base` & Dữ liệu 11 Nhãn DocLayNet

Để kết hợp đồng thời ngữ nghĩa văn bản và tọa độ hình học 2D của từng khối nội dung, `02_agent2_reader` tinh chỉnh kiến trúc **`microsoft/layoutlmv3-base`** với đầu phân loại token **`AutoModelForTokenClassification`** cho **11 nhãn chuẩn DocLayNet**: `Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Text` và `Title` (`classifier_dropout = 0.1`, `add_prefix_space = True`).

Dữ liệu huấn luyện thực nghiệm `layout_doclaynet_144.jsonl` được sinh tự động từ các khối văn bản PyMuPDF (`generate_rich_doclaynet_data.py`), chuẩn hóa toàn bộ hộp bao `[x0, y0, x1, y1]` về lưới số nguyên **`[0, 1000]`**. Tập dữ liệu gồm **`144` trang** (**`53,896` tokens**, toàn bộ tọa độ hợp lệ trong `[0, 1000]`), chia theo tỷ lệ `90/10` (`seed = 42`) thành **`130` trang huấn luyện** và **`14` trang kiểm định** với giới hạn `max_seq_length = 512`.

---

<!-- PAGE BREAK: Mặt 2 -->

## MẶT 2 — Huấn luyện Focal Loss, Triển khai Dual T4 & Kiểm chứng

### 4. Huấn luyện với Hàm Mất mát Multi-Class Focal Loss

Trong dữ liệu tài liệu khoa học, phân bố nhãn mất cân bằng rất mạnh: lớp `Text` chiếm **`61.12%`** (`32,939` tokens) và `Section-header` chiếm **`22.01%`**, trong khi các thành phần quan trọng cho truy vấn dữ liệu như `Table` (`6.94%`), `Footnote` (`1.80%`), `Caption` (`0.38%`) hay `Formula` (`0.07%`) chỉ chiếm tỷ lệ nhỏ. Để ngăn các token dễ thuộc lớp đa số áp đảo gradient, bộ huấn luyện `FocalLossLayoutTrainer` áp dụng **Multi-Class Focal Loss** ($\gamma = 2.0$) chỉ trên các token hợp lệ $M = \{i \mid y_i \neq -100\}$:

$$\mathcal{L}_{\text{focal}} = \frac{1}{|M|} \sum_{i \in M} (1 - p_{t,i})^{2.0} \cdot \text{CE}_i, \qquad p_{t,i} = \exp(-\text{CE}_i)$$

trong đó $\text{CE}_i = -\log p_{t,i}$ là mất mát Cross-Entropy và $p_{t,i}$ là xác suất dự đoán đúng nhãn thật tại token thứ $i$. Siêu tham số huấn luyện được tóm tắt trong **Bảng 1**.

| Nhóm cấu hình | Giá trị trong `Agent2TrainingConfig` & `Trainer` |
| :--- | :--- |
| **Mô hình & Nhiệm vụ** | `microsoft/layoutlmv3-base` — Token Classification `11` nhãn DocLayNet |
| **Lịch tối ưu hóa** | `epochs = 5`, `learning_rate = 3e-5`, `cosine` scheduler, `weight_decay = 0.01` |
| **Kích thước lô & Chuỗi** | `batch_size = 16`, `grad_accum = 2` (Effective Batch = `32`), `max_seq_length = 512`, `fp16` |
| **Tiêu chí chọn mô hình** | Đánh giá sau mỗi epoch qua `compute_layout_metrics`, lưu bản tốt nhất theo **`eval_macro_f1`** |

*Bảng 1: Siêu tham số huấn luyện mô hình `02_agent2_reader` trên nền `LayoutLMv3-base`.*

---

### 5. Triển khai Bất đối xứng trên Cụm Kaggle Dual Tesla T4

Để cụm 7 mô hình hoạt động ổn định trong giới hạn `2 × 15 GB` VRAM của Kaggle Dual Tesla T4, hệ thống phân tách tải bất đối xứng: **`GPU 0`** giữ xương sống `Qwen2.5-7B-Instruct` 4-bit cùng các adapter LoRA sinh ngôn ngữ, còn **`GPU 1`** đảm nhận **`02_agent2_reader`**. Đặc tả đóng gói trong `agent2_manifest.json` (`v2.1.0`) được trình bày ở **Bảng 2**.

| Thuộc tính Manifest | Đặc tả chính thức của `02_agent2_reader` |
| :--- | :--- |
| **Định danh & Vai trò** | `02_agent2_reader` — `layout_reader` (`document_layout_model`) |
| **GPU đích & Endpoint** | **`GPU 1`** — `POST /api/reader/layout` |
| **Trọng số & Kích thước** | `model.safetensors` (**`503,730,436` bytes ≈ `480.4 MiB`**) |
| **Kiểm toàn vẹn (SHA-256)** | `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1` |
| **Trạng thái sẵn sàng** | **`is_mandatory = false`** *(fallback tức thì sang Booktabs cục bộ khi chưa bật)* |

*Bảng 2: Đặc tả triển khai checkpoint `02_agent2_reader` trên GPU 1.*

---

### 6. Thực nghiệm, Kiểm chứng & Hướng Phát triển

- **Đánh giá thực nghiệm vòng đầu:** Trên tập `144` trang sinh từ block văn bản (khiến `Picture = 0.00%`, `Formula = 0.07%`, và tổng số bước chỉ có `12` steps với `warmup_steps = 10` chiếm `83.3%`), mô hình đạt **`eval_accuracy = 59.92%`** nhưng **`eval_macro_f1 = 8.46%`** do sụp đổ về lớp đa số `Text`. Kết quả này giải thích trực tiếp việc đặt `is_mandatory = false` và dựa vào đường fallback **LaTeX Booktabs + `find_tables()`** để bảo đảm độ tin cậy trong vận hành thực tế.
- **Kiểm chứng tự động (`pytest`):** Bộ kiểm thử độc lập gồm `5` module (**`19/19` test cases đạt `PASSED`** ở chế độ ngoại tuyến) xác nhận trọn vẹn: `GPUFinetuneReaderAgent` (cả remote mock lẫn fallback cục bộ), sắp xếp đọc 2 cột, bóc bảng Booktabs không kẻ dọc, khử trùng giữ `provenance`, toàn vẹn schema `144` trang (`53,896` tokens) và hàm `compute_layout_metrics`.
- **Ba hướng nâng cấp trọng tâm:**
  1. **Tái huấn luyện trên IBM DocLayNet cân bằng 11 lớp:** Mở rộng lên 2.000–5.000 trang có đủ `Picture` và `Formula`; thay `warmup_steps = 10` bằng `warmup_ratio` và thêm trọng số lớp $\alpha_c \propto 1/\sqrt{f_c}$ vào Focal Loss.
  2. **Truyền ảnh trang trực tiếp tới `/api/reader/layout`:** Gửi ảnh PNG/base64 của trang trọng tâm thay vì chỉ `basename(pdf_path)` để worker GPU 1 suy luận độc lập cho PDF mới tải lên.
  3. **Cửa sổ trượt (`stride`) vượt `512` tokens & đồng bộ `PARSING_FAILED`:** Tránh cắt cụt cột phải trên trang dày đặc và bắt lỗi `parse_status == "PARSING_FAILED"` ngay trong `ReaderAgent.run()`.
