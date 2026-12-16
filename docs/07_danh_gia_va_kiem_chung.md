# Chương 7: Đánh giá, Kiểm chứng & Kết quả Thực nghiệm của Agent 2

Chương này chỉ tổng hợp **các bằng chứng đo đạc trực tiếp dành riêng cho Agent 2** (tách bạch hoàn toàn với benchmark của Agent 1 Retrieval và Agent 4 NLI trên nhánh gốc).

---

## 7.1. Rạch ròi Phạm vi các Benchmark trong Dự án

Trong nhánh `experiment/model-training` (`b356ac7`), thư mục `training_lab/experiments/results/` có 2 tệp JSON dễ gây nhầm lẫn nếu không kiểm tra cấu trúc nội dung:
- `ablation_benchmark_results.json`: đo `recall_10`, `ndcg_10`, `mrr_10` qua 4 giai đoạn `A1 (BM25) → A2 (Hybrid BGE-M3) → A3 (+ Pretrained Reranker) → A4 (+ LoRA Reranker)` — đây là benchmark của **Agent 1 (Retrieval)**, **không phải Agent 2**.
- `world_class_benchmark_results.json`: đo `negative_rejection_rate`, `noise_robustness`, `groundedness_nli`, `end_to_end_latency` — đây là chỉ số **tổng thể cấp hệ thống**, không tách riêng hiệu năng Reader.

Vì vậy, đánh giá trung thực của **Agent 2** dựa trên **4 nhóm bằng chứng trực tiếp** dưới đây.

---

## 7.2. Bằng chứng 1 — Kết quả Huấn luyện `02_agent2_reader` trên Colab (Round 1)

Trích nguyên văn từ Cell 2 của [`training/notebooks/colab_agent1-agent2-agent4.ipynb`](../training/notebooks/colab_agent1-agent2-agent4.ipynb):

| Thông số / Chỉ số đo | Giá trị thực tế | Ghi chú |
| :--- | :--- | :--- |
| Tập dữ liệu (`layout_doclaynet_144.jsonl`) | `144` trang (`Train: 130`, `Val: 14`) | `53,896` tokens, 11 nhãn DocLayNet |
| Thời gian & tiến độ chạy | `179.036s` (`12` steps, `2.67` epochs) | `train_loss = 1.2329` |
| `eval_loss` (Epoch 2.0 → 2.67) | `0.8334` → `0.7143` | Có giảm loss nhưng chưa kịp hội tụ |
| `eval_accuracy` (Epoch 2.0 & 2.67) | `0.5992` (`59.92%`) | Bị chi phối bởi lớp đa số `Text` (`61.12%`) |
| `eval_f1_text` (Epoch 2.0 & 2.67) | `0.7494` | Duy nhất lớp `Text` có F1 > 0 tại các mốc log chi tiết |
| 10 lớp còn lại tại mốc Epoch 2.0 & 2.67 | `0.0000` | `Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Title` |
| **Best Validation Metric (`eval_macro_f1`)** | **`0.0846`** (`8.46%`) | Chưa đủ độ tin cậy để làm bộ tách cấu trúc bắt buộc (`is_mandatory: false`) |

---

## 7.3. Bằng chứng 2 — Kiểm toán Định lượng Dữ liệu Đầu vào

Kiểm tra tự động bằng [`analyze_doclaynet_distribution.py`](../training/data_engineering/analyze_doclaynet_distribution.py) xác nhận:
- `100%` tọa độ hộp bao hợp lệ (`0` box sai định dạng, `0` tọa độ vượt ngoài `[0, 1000]`, dải thực tế `[50, 954]`).
- Tuy nhiên, phân bố lớp mất cân bằng nặng (`Text = 61.12%`, `Section-header = 22.01%`, còn 9 lớp khác chỉ chiếm `16.87%` và riêng `Picture = 0.00%`), lý giải trực tiếp vì sao LayoutLMv3 chưa học được các lớp hiếm ở Round 1.

---

## 7.4. Bằng chứng 3 — Kiểm thử Trích xuất Bảng Production trên Nhánh Gốc (`final/multi`)

Trên nhánh gốc `final/multi` (`main/tests/test_retrieval_benchmark.py` dòng 341), bài test `extract_table_or_equations_tool(str(vaswani), 8)` kiểm chứng trực tiếp khả năng bóc bảng LaTeX booktabs đa tầng của bài báo *Attention Is All You Need* (Vaswani et al., 2017, trang 8 — bảng BLEU EN-DE / EN-FR không có đường kẻ dọc) thành Markdown sạch nhờ module [`src/core/pdf_booktabs.py`](../src/core/pdf_booktabs.py) kết hợp thuật toán gộp header nhiều dòng trong [`src/core/tools.py`](../src/core/tools.py).

---

## 7.5. Bằng chứng 4 — Bộ Kiểm thử Độc lập trên Nhánh `final/agent/2/ims` (`benchmarks/tests/`)

Để kiểm chứng tự động 100% các thành phần Agent 2 chạy ngoại tuyến (không cần GPU, không cần mạng, không cần API key), nhánh này bổ sung bộ `pytest` gồm **5 tệp / 19 test cases** trong [`benchmarks/tests/`](../benchmarks/tests/) (đã chạy qua `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest benchmarks/tests -v` — kết quả **`19 passed` in `1.87s`**):

| Tệp kiểm thử | Phạm vi kiểm chứng | Số test case | Trạng thái (`pytest`) |
| :--- | :--- | :---: | :--- |
| [`test_pdf_parser_and_columns.py`](../benchmarks/tests/test_pdf_parser_and_columns.py) | Sắp xếp 2 cột (`sort_blocks_column_aware`), 1 cột, lọc `is_boilerplate`, `.md`/`.txt`, PDF 2 cột tổng hợp, trang scan có ảnh (`layout_type="scanned_image"`) vs trang trống (`is_simple`), đường dẫn không tồn tại | **5** | **PASSED (`5/5`)** |
| [`test_reader_provenance_resilience.py`](../benchmarks/tests/test_reader_provenance_resilience.py) | Hợp nhất PDF + `retrieved_docs`, khử trùng giữ đa provenance (`merge_provenance`), lỗi cục bộ (`PARTIAL_EXTRACTION_FAILURE`) vs lỗi toàn bộ (`EXTRACTION_FAILED`), và kiểm chứng `parse_pdf_document` trả `PARSING_FAILED` khi gặp PDF hỏng | **4** | **PASSED (`4/4`)** |
| [`test_modes_and_sanitization.py`](../benchmarks/tests/test_modes_and_sanitization.py) | `clean_source_text` (tách `ThủĐô`, `trênĐường`, `báoĐiện`, giữ `proxy_pass`, `generateHosts`, `nginx.conf`, URL), `sanitize_unit_text`, `build_source_units_from_chunks`, chạy ngoại tuyến các mode Reader & fallback `GPUFinetuneReaderAgent` | **4** | **PASSED (`4/4`)** |
| [`test_booktabs_and_tables.py`](../benchmarks/tests/test_booktabs_and_tables.py) | Trích bảng LaTeX booktabs không kẻ dọc từ PDF tổng hợp, bảng Markdown trong `.md`, kiểm tra trang ngoài phạm vi | **2** | **PASSED (`2/2`)** |
| [`test_doclaynet_schema.py`](../benchmarks/tests/test_doclaynet_schema.py) | Toàn vẹn `layout_doclaynet_144.jsonl` (144 trang, khớp độ dài `tokens/bboxes/ner_tags`, bbox 4 số `[0, 1000]`, nhãn `0..10`), khớp thống kê `doclaynet_144_stats.json`, heuristic `classify_block`, và `compute_layout_metrics` bỏ qua `-100` *(dùng shim pure-Python cho `sklearn.metrics` khi `.venv` gặp lệch ABI `numpy 1.26.4` / `scipy`)* | **4** | **PASSED (`4/4`)** |

---

⬅️ [Chương 6: Vòng 2 & Hạ tầng Kaggle](./06_vong_2_va_ha_tang_kaggle.md) | ➡️ [Chương 8: Hạn chế Thực tế & Lộ trình Cải tiến](./08_han_che_va_lo_trinh_cai_tien.md)
