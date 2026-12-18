# Agent 2 — Document Layout Reader (`final/agent/2/tng`)

> **Không gian làm việc độc lập cho Agent 2 (nguồn `tricong142/multi-agent-research-rag`):** gồm **báo cáo nộp 2 mặt (`report/`)**, **bộ tài liệu học & sổ tay vấn đáp đầy đủ (`docs/`)**, **mã nguồn chạy thật (`src/`)**, **pipeline huấn luyện LayoutLMv3 trên `DocLayNet-base` (`training/`)** và **bộ kiểm thử tự động (`tests/`)**.

---

## 1. Phân tách Hai Lớp Tài liệu: `report/` và `docs/`

| Thư mục | Mục đích sử dụng | Nội dung chính |
| :--- | :--- | :--- |
| **[`report/`](./report/agent2_tng_report_2pages.md)** | **Bản nộp báo cáo (đúng 2 mặt giấy A4)** | Trình bày cô đọng kiến trúc 3 công cụ + Self-Critique, `PdfReader` adapter, huấn luyện `LayoutLMv3` cấp dòng trên `DocLayNet-base`, chính sách an toàn API và kết quả kiểm chứng. |
| **[`docs/`](./docs/01_bai_toan_va_kien_truc_reader_agent.md)** | **Bộ tài liệu học sâu & bảo vệ đồ án** | Giải thích cặn kẽ từng thuật toán, ngưỡng Guardrails, cách xử lý `stride=64`, bẫy tọa độ `original_width/height`, cơ chế `reader_policy` và **Sổ tay Vấn đáp 1-1** ([Chương 6](./docs/06_so_tay_van_dap_va_anh_xa_bao_cao.md)). |

---

## 2. Mục lục Đọc & Ôn tập

### A. Báo cáo Nộp 2 Mặt
- [`report/agent2_tng_report_2pages.md`](./report/agent2_tng_report_2pages.md) — Bản báo cáo hoàn chỉnh đúng 2 mặt A4 (`Mặt 1`: Kiến trúc 3 công cụ, Guardrails & `PdfReader`; `Mặt 2`: Huấn luyện `LayoutLMv3`, Chính sách API & Kiểm chứng).

### B. Bộ Tài liệu Học & Bảo vệ Đầy đủ (`docs/`)
1. [Chương 1 — Bài toán, Kiến trúc 3 Công cụ & Vòng lặp Self-Critique (`ReaderAgent`)](./docs/01_bai_toan_va_kien_truc_reader_agent.md)
2. [Chương 2 — Thuật toán Trích xuất, Cửa sổ Trượt `LayoutLMv3`, Guardrails & Bảng Biểu](./docs/02_thuat_toan_trich_xuat_va_kiem_soat_loi.md)
3. [Chương 3 — Quy trình Huấn luyện `LayoutLMv3-base` trên `DocLayNet-base`](./docs/03_huan_luyen_layoutlmv3_doclaynet.md)
4. [Chương 4 — Điều phối Chính sách Gemini API & Cơ chế Dự phòng Bền vững](./docs/04_dieu_phoi_chinh_sach_va_du_phong.md)
5. [Chương 5 — Đánh giá, Kiểm chứng (`31/31`) & Lộ trình Cải tiến](./docs/05_danh_gia_kiem_chung_va_cai_tien.md)
6. [Chương 6 — Sổ tay Vấn đáp & Ánh xạ 1-1 từ Báo cáo 2 Mặt](./docs/06_so_tay_van_dap_va_anh_xa_bao_cao.md)

---

## 3. Cấu trúc Mã nguồn, Huấn luyện & Kiểm thử

```text
.
├── README.md
├── report/
│   └── agent2_tng_report_2pages.md            # Báo cáo nộp giới hạn 2 mặt A4
├── docs/                                      # 6 chương tài liệu học sâu & sổ tay vấn đáp 1-1
├── src/
│   ├── train_agent2_reader/                   # ReaderAgent, reader_policy, eval_reader & 3 tools
│   ├── research_rag/                          # PdfReader adapter, ruled/cell table extractors & evaluation
│   └── train_agent3_summarizer/               # Chỉ giữ SENTENCE_BREAK phục vụ research_rag.pdf_*_evidence
├── training/
│   └── notebooks/                             # 00_inspect, 01_process, 01_train_layoutlmv3, utils_zip
└── tests/                                     # 4 module test chạy ngoại tuyến (31/31 PASSED, 23 subtests)
```

---

## 4. Chạy Kiểm chứng Độc lập (`31 passed, 23 subtests passed`)

```powershell
$env:PYTHONPATH = "src"; C:\Users\Admin\.ng\.m\repositories\.Multi-Agent_RAG\.venv\Scripts\python.exe -m pytest tests -v
```
