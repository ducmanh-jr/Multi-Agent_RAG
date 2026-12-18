# Agent 2 — Bộ Đọc Đa Công Cụ & Tự Kiểm Tra (`final/agent/2/tng`)

> [!IMPORTANT]
> **Agent 2 của nhánh này làm gì trong 15 giây?** Thay vì ép một công cụ đọc mọi loại PDF, Agent 2 trang bị **3 công cụ riêng** (PyMuPDF đọc nhanh, Tesseract OCR đọc trang scan, và LayoutLMv3 phân tích bố cục 2D) kết hợp **vòng lặp tự kiểm tra & sửa lỗi (Self-Critique)** để luôn chọn đúng cách đọc cho từng trang tài liệu.

---

## 1. Bức tranh Tổng thể

![Kiến trúc tổng quan Agent 2 nhánh tng](./docs/assets/fig00_tng_overview.png)
*Hình 1: Kiến trúc đa công cụ của `ReaderAgent` với vòng lặp tự kiểm tra và hạ cấp tối đa 3 lượt.*

---

## 2. Lộ trình Đọc Tài liệu (Tách biệt Bản Học & Bản Nộp)

> [!TIP]
> - **Muốn học sâu để hiểu bản chất & trả lời vấn đáp:** Đọc lần lượt 6 chương trong [`docs/`](./docs/01_bai_toan_va_kien_truc_reader_agent.md).
> - **Bản báo cáo nộp (2 mặt giấy A4):** Lưu cục bộ tại `report/agent2_tng_report_2pages.md` *(được giữ riêng trên máy, không đưa lên Git)*.

| Tài liệu | Nội dung cốt lõi bên trong | Mức độ ưu tiên |
| :--- | :--- | :---: |
| [Chương 1 — Kiến trúc 3 Công cụ & Self-Critique](./docs/01_bai_toan_va_kien_truc_reader_agent.md) | Vì sao tách 3 công cụ, chế độ chạy cục bộ mặc định vs gọi Gemini | **Bắt buộc** |
| [Chương 2 — Cửa sổ Trượt, Guardrails & Bảng Biểu](./docs/02_thuat_toan_trich_xuat_va_kiem_soat_loi.md) | Cách không mất chữ cuối trang dài và quy tắc chặn kết quả OCR rác | **Bắt buộc** |
| [Chương 3 — Huấn luyện LayoutLMv3 trên DocLayNet](./docs/03_huan_luyen_layoutlmv3_doclaynet.md) | Bẫy tọa độ ảnh COCO 1025×1025 và phòng thủ kép tránh chết GPU | **Quan trọng** |
| [Chương 4 — Chính sách API & Cơ chế Dự phòng](./docs/04_dieu_phoi_chinh_sach_va_du_phong.md) | Giới hạn retry, ngân sách thời gian, che giấu API key & fail-closed | **Quan trọng** |
| [Chương 5 — Đánh giá, Kiểm chứng & Cải tiến](./docs/05_danh_gia_kiem_chung_va_cai_tien.md) | Cách đo Router Accuracy / Recovery Rate và kết quả `31/31` bài test | **Bắt buộc** |
| [Chương 6 — Sổ tay Vấn đáp & Ánh xạ Báo cáo](./docs/06_so_tay_van_dap_va_anh_xa_bao_cao.md) | Bảng tra nhanh 1-1: *Thầy chỉ vào đâu → Trả lời thế nào* (12 câu hỏi tủ) | **Ôn thi** |

---

## 3. Cấu trúc Mã nguồn & Lệnh Kiểm thử

```text
.
├── README.md                  # Trang tổng quan này
├── docs/                      # 6 chương tài liệu học tập & sổ tay vấn đáp
├── report/                    # Báo cáo 2 mặt A4 (lưu cục bộ trên máy, gitignored)
├── src/
│   ├── train_agent2_reader/   # Lõi ReaderAgent, chính sách Gemini, 3 công cụ đọc & eval_reader
│   ├── research_rag/          # Bộ thích ứng PdfReader, bóc bảng kẻ ngang & kiểm định replay
│   └── train_agent3_summarizer/ # Chỉ giữ regex tách câu phục vụ trích bằng chứng
├── training/notebooks/        # 3 bước chuẩn hóa DocLayNet & fine-tune LayoutLMv3 trên Kaggle
└── tests/                     # 4 bộ kiểm thử tự động (chạy ngoại tuyến 100%)
```

Chạy kiểm tra toàn bộ chức năng trên máy (không cần GPU hay mạng):

```powershell
$env:PYTHONPATH = "src"; C:\Users\Admin\.ng\.m\repositories\.Multi-Agent_RAG\.venv\Scripts\python.exe -m pytest tests -v
```
