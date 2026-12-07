# Bảng So Sánh Tổng Hợp Đa Chế Độ — Bộ Benchmark 25 Câu NGINX (`Multi-Agent_RAG`)

- **Tài liệu kiểm thử:** `Buổi 8 Cấu hình NGINX reverse proxy _ Upstream nhiều backend.pdf` (25 câu Q01–Q25)
- **Thang chấm:** 100 điểm (Independent Evaluator)

## 1. Bảng So Sánh Tổng Quan Các Chế Độ

| Chế độ | Trạng thái | Điểm tổng (/100) | Thời gian TB/câu | `VERIFICATION_FAILED` | Từ chối nhầm (False Refusal) | Nhận xét nổi bật |
|---|---|---:|---:|---:|---:|---|
| **`gpu_finetune`** | Đã hoàn tất | **97.5** | `34.2s` | `0 / 25` | `0` | **Tốt nhất**: Diễn đạt tự nhiên, đủ ý đa bước, phản bác `3/3` tiền đề sai, từ chối sạch `2/2` câu thiếu dữ liệu. |
| **`gemini`** | Đã hoàn tất | **79.0** | `24.6s` | `0 / 25` | `2` (Q08, Q11) | Nhanh, văn phong mạch lạc khi tìm đúng đoạn; nhưng hay bị `NOT_FOUND_IN_DOCUMENT` nhầm (Q08, Q11) và bỏ sót Q03, Q24. |
| **`gpu_max`** | Đã hoàn tất | **77.0** | `51.6s` | `1 / 25` (Q19) | `3` (Q03, Q18, Q20) | 32B AWQ nặng trên 2x T4 (`77–138s`/câu) nên thường xuyên timeout/fallback cục bộ (`2.1–3.5s`) và kẹt timeout 180s ở Q24. |
| **`cpu_min`** | Đã hoàn tất | **67.5** | `1.18s` | `1 / 25` (Q19) | `3` (Q03, Q18, Q20) | Siêu nhanh offline (~1s), nhưng chỉ ghép câu trích đoạn thô, dễ từ chối nhầm khi từ khóa diễn đạt khác. |
| **`cpu_max`** | *Chưa bật (Chưa cài Ollama)* | — | — | — | — | Máy Windows hiện chưa cài Ollama và chưa tải model `deepseek-r1:14b`. |

## 2. Chi Tiết Điểm Theo 7 Tiêu Chí

| Tiêu chí (Điểm tối đa) | `gpu_finetune` | `gemini` | `gpu_max` | `cpu_min` |
|---|---:|---:|---:|---:|
| Độ chính xác thông tin (25) | **24.0** | 19.5 | 18.5 | 16.0 |
| Truy xuất đúng bằng chứng (20) | **20.0** | 17.0 | 15.0 | 14.0 |
| Hiểu ngữ nghĩa Q06–Q10 (15) | **15.0** | 12.0 | **15.0** | 12.0 |
| Tổng hợp đa đoạn Q11–Q15, Q20 (15) | **13.5** | 12.0 | 10.5 | 9.5 |
| Xử lý sai tiền đề Q21–Q23 (10) | **10.0** | 8.5 | 8.0 | 8.0 |
| Từ chối thiếu dữ liệu Q24–Q25 (10) | **10.0** | 5.0 | 8.0 | 5.0 |
| Tính nhất quán (5) | **5.0** | **5.0** | 2.0 | 3.0 |
| **Tổng điểm (/100)** | **97.5** | **79.0** | **77.0** | **67.5** |

## 3. Liên Kết Tới Từng Báo Cáo Chi Tiết

- [Báo cáo `gpu_finetune` (97.5/100)](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/reports/Bu%E1%BB%95i%208%20C%E1%BA%A5u%20h%C3%ACnh%20NGINX%20reverse%20proxy%20_%20Upstream%20nhi%E1%BB%81u%20backend_gpu_finetune_25_cau.md)
- [Báo cáo `gemini` (79.0/100)](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/reports/Bu%E1%BB%95i%208%20C%E1%BA%A5u%20h%C3%ACnh%20NGINX%20reverse%20proxy%20_%20Upstream%20nhi%E1%BB%81u%20backend_gemini_25_cau.md)
- [Báo cáo `gpu_max` (77.0/100)](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/reports/Bu%E1%BB%95i%208%20C%E1%BA%A5u%20h%C3%ACnh%20NGINX%20reverse%20proxy%20_%20Upstream%20nhi%E1%BB%81u%20backend_gpu_max_25_cau.md)
- [Báo cáo `cpu_min` (67.5/100)](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/reports/Bu%E1%BB%95i%208%20C%E1%BA%A5u%20h%C3%ACnh%20NGINX%20reverse%20proxy%20_%20Upstream%20nhi%E1%BB%81u%20backend_cpu_min_25_cau.md)