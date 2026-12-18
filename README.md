# Agent 2 — Bộ Đọc Tài liệu Thông minh (`gpu_finetune`)

> [!IMPORTANT]
> **Agent 2 làm gì trong 15 giây:** Khi người dùng hỏi về một bài báo PDF nhiều cột hoặc chứa bảng số liệu phức tạp, Agent 2 sẽ **đọc đúng thứ tự cột**, **bóc tách nguyên vẹn các bảng biểu**, và **gắn nhãn xuất xứ rõ ràng** cho từng đoạn văn bản trước khi chuyển cho các Agent phía sau viết câu trả lời.

Nhánh này tập trung trọn vẹn vào **chế độ `gpu_finetune`**: kết hợp mô hình AI phân tích bố cục trang (**LayoutLMv3** chạy trên GPU 1 của Kaggle) với bộ thuật toán xử lý PDF cục bộ (**LaTeX Booktabs** + **PyMuPDF**) để hệ thống vừa thông minh khi có GPU, vừa an toàn tuyệt đối khi mất mạng.

---

## 1. Bức tranh Tổng thể

```mermaid
flowchart LR
    IN["Tài liệu PDF + Đoạn tìm kiếm từ Agent 1"] --> A2["Agent 2: Bộ đọc tài liệu"]
    A2 --> REMOTE["Nhánh 1: Gọi LayoutLMv3 trên GPU 1"]
    A2 --> LOCAL["Nhánh 2: Bóc bảng Booktabs cục bộ (dự phòng)"]
    REMOTE --> MERGE["Gộp kết quả, bỏ trùng và giữ nguyên nguồn trang"]
    LOCAL --> MERGE
    MERGE --> OUT["Dữ liệu sạch chuyển sang Agent 3 tổng hợp"]

    classDef core fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef branch fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    classDef fallback fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d

    class A2 core
    class IN,REMOTE,MERGE branch
    class LOCAL fallback
    class OUT done
```

---

## 2. Lộ trình Đọc Tài liệu (Tách biệt Bản Học & Bản Nộp)

> [!TIP]
> - **Muốn học sâu để hiểu bản chất & trả lời vấn đáp:** Đọc lần lượt 6 chương trong [`docs/`](./docs/01_bai_toan_va_kien_truc_gpu_finetune.md).
> - **Bản báo cáo nộp (2 mặt giấy A4):** Lưu cục bộ tại `report/agent2_gpu_finetune_report_2pages.md` *(được giữ riêng trên máy, không đưa lên Git)*.

| Tài liệu | Nội dung cốt lõi bên trong | Mức độ ưu tiên |
| :--- | :--- | :---: |
| [Chương 1 — Bài toán & Kiến trúc](./docs/01_bai_toan_va_kien_truc_gpu_finetune.md) | Vì sao cần Agent 2, luồng chạy 4 bước và cách chống trùng lặp nguồn | **Bắt buộc** |
| [Chương 2 — Đọc PDF 2 Cột & Bảng Booktabs](./docs/02_thuat_toan_pdf_va_booktabs.md) | Cách xếp đúng cột báo khoa học và bóc bảng LaTeX không có đường kẻ dọc | **Bắt buộc** |
| [Chương 3 — Mô hình LayoutLMv3 & Focal Loss](./docs/03_huan_luyen_layoutlmv3_focal_loss.md) | Cách dạy AI nhận diện 11 thành phần trang và công thức Focal Loss | **Quan trọng** |
| [Chương 4 — Triển khai trên Kaggle Dual T4](./docs/04_trien_khai_kaggle_dual_t4.md) | Chia tải 2 GPU và cơ chế tự cứu khi server gặp sự cố | **Quan trọng** |
| [Chương 5 — Thực nghiệm, Kiểm chứng & Cải tiến](./docs/05_thuc_nghiem_kiem_chung_va_cai_tien.md) | Kết quả chạy thật (`Macro F1 = 8.46%`), nguyên nhân gốc & `19/19` bài test | **Bắt buộc** |
| [Chương 6 — Sổ tay Vấn đáp & Ánh xạ Báo cáo](./docs/06_so_tay_van_dap_va_anh_xa_bao_cao.md) | Bảng tra nhanh 1-1: *Thầy chỉ vào đâu → Trả lời thế nào* (12 câu hỏi tủ) | **Ôn thi** |

---

## 3. Cấu trúc Mã nguồn & Lệnh Kiểm thử

```text
.
├── README.md                  # Trang tổng quan này
├── docs/                      # 6 chương tài liệu học tập & sổ tay vấn đáp
├── report/                    # Báo cáo 2 mặt A4 (lưu cục bộ trên máy, gitignored)
├── src/                       # Mã nguồn chạy thực tế của chế độ gpu_finetune
│   ├── modes/gpu_finetune/    # Lớp điều phối chính GPUFinetuneReaderAgent
│   ├── agents/agent2_reader/  # Lõi đọc PDF 2 cột & hợp nhất đa nguồn
│   ├── core/                  # Bộ bóc bảng Booktabs, đọc hình/công thức & lưu vết SHA-256
│   └── serving/               # Cấu hình đóng gói model trên GPU 1
├── training/                  # Mã nguồn huấn luyện LayoutLMv3 & tập dữ liệu 144 trang
└── tests/                     # 5 bộ kiểm thử tự động (chạy ngoại tuyến 100%)
```

Chạy kiểm tra toàn bộ chức năng trên máy (không cần GPU hay mạng):

```powershell
$env:PYTHONPATH = "src"; C:\Users\Admin\.ng\.m\repositories\.Multi-Agent_RAG\.venv\Scripts\python.exe -m pytest tests -v
```
