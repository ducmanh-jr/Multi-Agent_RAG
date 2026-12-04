# Báo cáo Evaluation & Benchmark 6 Nhóm Chỉ số (Blind/Holdout Real-PDF)

> [!IMPORTANT]
> - **Chế độ đánh giá:** `offline_deterministic_ci` (`uses_oracle_gold=False`)
> - **Tập dữ liệu:** `blind_holdout_real_pdf_v1` (30 câu trên 11 PDF học thuật thật đa lĩnh vực)
> - **Kiểm toán chống rò rỉ dữ liệu:** `disjoint=True` (đối chiếu 15 tài liệu & 204 câu hỏi cũ — 0 trùng lặp)
> - **Commit / Branch / Thời gian:** `5e06c24098` (`animotion-agent`) — 2026-12-04T08:08:47+00:00

## 1. Bảng Tổng hợp 6 Nhóm Chỉ số Theo Cấu hình

| Cấu hình | 1. Retrieval (Recall@10 / DocCov) | 2. Extraction (Schema / Hard Suite) | 3. Grounding (Grounded / CitF1 / Halluc / 5-State F1) | 4. Reasoning (Task Success 95% CI) | 5. Abstention (Acc / Over-Refusal) | 6. Latency & Cost (p50 / p95 / Tokens / USD / Handoff Eff.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu_min__pipeline` | 81.3% / 98.3% | 100.0% / 100.0% | 66.7% / 47.6% / 30.0% / 57.5% | 43.3% [30.4%, 54.8%] | 86.7% / 0.0% | 1.8856s / 26.751s / 80,479 / \$0.0000 / 100.0% |
| `cpu_min__hub` | 81.3% / 96.7% | 100.0% / 100.0% | 68.1% / 45.6% / 26.7% / 56.6% | 43.3% [30.4%, 54.8%] | 86.7% / 0.0% | 1.6732s / 2.3603s / 86,650 / \$0.0000 / 100.0% |

## 2. Nhóm 2 — Extraction Hard-PDF Benchmark (5 Họ Tài liệu Khó)

| Chỉ số Extraction | Điểm |
| :--- | ---: |
| `two_col_order_accuracy` | 1.0 |
| `multilevel_table_cell_recall` | 1.0 |
| `cross_page_stitch_accuracy` | 1.0 |
| `equation_recovery_rate` | 1.0 |
| `chart_and_diagram_accuracy` | 1.0 |
| `evidence_unit_schema_completeness` | 1.0 |
| `total_extracted_units` | 22 |

## 3. Nhóm 3 — Ma trận Nhầm lẫn 5 Trạng thái `VerificationStatus`

### `cpu_min__pipeline` (Accuracy = 56.7%, Macro-F1 = 57.5%)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SUPPORTED` | 13 | 0 | 9 | 0 | 0 |
| `CONTRADICTED` | 0 | 1 | 0 | 0 | 0 |
| `PARTIAL_EVIDENCE` | 0 | 0 | 1 | 0 | 0 |
| `INSUFFICIENT_EVIDENCE` | 1 | 1 | 2 | 1 | 0 |
| `VERIFICATION_FAILED` | 0 | 0 | 0 | 0 | 1 |

### `cpu_min__hub` (Accuracy = 53.3%, Macro-F1 = 56.6%)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SUPPORTED` | 12 | 0 | 10 | 0 | 0 |
| `CONTRADICTED` | 0 | 1 | 0 | 0 | 0 |
| `PARTIAL_EVIDENCE` | 0 | 0 | 1 | 0 | 0 |
| `INSUFFICIENT_EVIDENCE` | 1 | 1 | 2 | 1 | 0 |
| `VERIFICATION_FAILED` | 0 | 0 | 0 | 0 | 1 |

## 4. Phân rã Theo Loại Câu hỏi & Đường chạy Sạch vs Fallback

### `cpu_min__pipeline` — Token Source: `estimated_offline` | Clean Primary: `30/30` (Fallback: `0`)

| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` | 5 | 0.0% | 20.0% | 100.0% | 20.0% | 1.7476 |
| `cross_doc_comparison` | 5 | 0.0% | 60.6% | 40.0% | 80.0% | 1.5953 |
| `equation_and_derived` | 4 | 50.0% | 83.4% | 25.0% | 50.0% | 2.0019 |
| `multi_hop_synthesis` | 6 | 50.0% | 90.5% | 0.0% | 50.0% | 1.9957 |
| `single_hop_fact` | 6 | 66.7% | 86.8% | 16.7% | 50.0% | 9.3701 |
| `verification_5state_probe` | 4 | 100.0% | 50.0% | 0.0% | 100.0% | 0.0978 |

### `cpu_min__hub` — Token Source: `estimated_offline` | Clean Primary: `30/30` (Fallback: `0`)

| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` | 5 | 0.0% | 20.0% | 100.0% | 20.0% | 1.8168 |
| `cross_doc_comparison` | 5 | 0.0% | 76.8% | 20.0% | 60.0% | 1.3824 |
| `equation_and_derived` | 4 | 50.0% | 83.4% | 25.0% | 50.0% | 1.8154 |
| `multi_hop_synthesis` | 6 | 50.0% | 84.2% | 0.0% | 50.0% | 1.8161 |
| `single_hop_fact` | 6 | 66.7% | 86.8% | 16.7% | 50.0% | 2.0789 |
| `verification_5state_probe` | 4 | 100.0% | 50.0% | 0.0% | 100.0% | 0.0866 |

## 5. Đối chứng Chấm mù Theo Cặp (Blind Pairwise Scorecard)

| Cặp so sánh | A thắng | B thắng | Hòa | Win-rate A (trừ hòa) | Cận dưới 95% Không thua (Clopper-Pearson) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cpu_min__hub` vs `cpu_min__pipeline` | 2 | 1 | 27 | 66.7% | 85.1% |

## 6. Ranh giới Kết luận (Claim Boundary)

- Kết quả trong chế độ `offline_deterministic_ci` đo chính xác hiệu năng truy hồi Hybrid, trích xuất Document Intelligence, kiểm chứng 5 trạng thái và điều phối Multi-Agent Hub trên PDF thật với `cpu_min` (0 gọi API ngoài); **không** đại diện cho năng lực suy luận của LLM tạo sinh cỡ lớn.
- Để đo chất lượng LLM thật cùng token/chi phí thực từ provider, chạy cùng tập Holdout này với cờ `--live-llm --modes gemini hybrid --architectures pipeline hub --max-cost-usd 1.0`.
