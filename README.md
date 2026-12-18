# Agent 2 — Document Reader (`gpu_finetune`)

> **Không gian làm việc độc lập cho Agent 2 (Chế độ `gpu_finetune`):** gồm **báo cáo nộp 2 mặt (`report/`)**, **bộ tài liệu học & sổ tay vấn đáp đầy đủ (`docs/`)**, **mã nguồn chạy thật (`src/`)**, **pipeline huấn luyện LayoutLMv3 (`training/`)** và **bộ kiểm thử tự động (`tests/`)**.

---

## 1. Phân tách Hai Lớp Tài liệu: `report/` và `docs/`

| Thư mục | Mục đích sử dụng | Nội dung chính |
| :--- | :--- | :--- |
| **[`report/`](./report/agent2_gpu_finetune_report_2pages.md)** | **Bản nộp báo cáo (đúng 2 mặt giấy A4)** | Tóm gọn tinh hoa kiến trúc `GPUFinetuneReaderAgent`, `LayoutLMv3`, Focal Loss, Dual T4 GPU 1, kết quả kiểm chứng & hướng phát triển. |
| **[`docs/`](./docs/01_bai_toan_va_kien_truc_gpu_finetune.md)** | **Bộ tài liệu học sâu & bảo vệ đồ án** | Trình bày trọn vẹn bài toán, từng ngưỡng thuật toán hình học, cơ sở toán học, phân tích nguyên nhân thực nghiệm và **Sổ tay Vấn đáp 1-1** ([Chương 6](./docs/06_so_tay_van_dap_va_anh_xa_bao_cao.md)). |

---

## 2. Mục lục Đọc & Ôn tập

### A. Báo cáo Nộp 2 Mặt
- [`report/agent2_gpu_finetune_report_2pages.md`](./report/agent2_gpu_finetune_report_2pages.md) — Bản báo cáo hoàn chỉnh đúng 2 mặt A4 (`Mặt 1`: Kiến trúc & LayoutLMv3; `Mặt 2`: Focal Loss, Dual T4 GPU 1 & Kiểm chứng).

### B. Bộ Tài liệu Học & Bảo vệ Đầy đủ (`docs/`)
1. [Chương 1 — Bài toán, Vai trò & Kiến trúc `GPUFinetuneReaderAgent`](./docs/01_bai_toan_va_kien_truc_gpu_finetune.md)
2. [Chương 2 — Thuật toán Đọc PDF 2 Cột, Trích Bảng Booktabs & Đọc Hình](./docs/02_thuat_toan_pdf_va_booktabs.md)
3. [Chương 3 — Thiết kế Mô hình `LayoutLMv3`, Dữ liệu 144 Trang & Focal Loss](./docs/03_huan_luyen_layoutlmv3_focal_loss.md)
4. [Chương 4 — Kiến trúc Triển khai trên Cụm Kaggle Dual Tesla T4](./docs/04_trien_khai_kaggle_dual_t4.md)
5. [Chương 5 — Thực nghiệm, Kiểm chứng (`19/19`), Chẩn đoán & Lộ trình Cải tiến](./docs/05_thuc_nghiem_kiem_chung_va_cai_tien.md)
6. [Chương 6 — Sổ tay Vấn đáp & Ánh xạ 1-1 từ Báo cáo 2 Mặt](./docs/06_so_tay_van_dap_va_anh_xa_bao_cao.md)

---

## 3. Cấu trúc Mã nguồn, Dữ liệu & Kiểm thử

```text
.
├── README.md
├── report/
│   └── agent2_gpu_finetune_report_2pages.md   # Báo cáo nộp giới hạn 2 mặt A4
├── docs/                                      # 6 chương tài liệu học sâu & sổ tay vấn đáp 1-1
├── src/
│   ├── modes/gpu_finetune/reader.py           # GPUFinetuneReaderAgent (remote GPU 1 + Booktabs fallback)
│   ├── agents/agent2_reader/                  # Lõi ReaderAgent & bộ phân tích PDF theo cột
│   ├── core/                                  # SourceUnit, pdf_booktabs, tools, figure_reader, figure_geometry
│   ├── utils/                                 # Logger, LLM client & tiện ích runtime
│   └── serving/agent2_manifest.json           # Đặc tả checkpoint 02_agent2_reader trên GPU 1
├── training/
│   ├── layoutlmv3/                            # Pipeline huấn luyện microsoft/layoutlmv3-base (Focal Loss)
│   └── dataset/                               # Bộ sinh dữ liệu & tập layout_doclaynet_144.jsonl
└── tests/                                     # 5 module pytest chạy ngoại tuyến (19/19 PASSED)
```

---

## 4. Chạy Kiểm chứng Độc lập (`19/19 PASSED`)

```powershell
$env:PYTHONPATH = "src"; C:\Users\Admin\.ng\.m\repositories\.Multi-Agent_RAG\.venv\Scripts\python.exe -m pytest tests -v
```
