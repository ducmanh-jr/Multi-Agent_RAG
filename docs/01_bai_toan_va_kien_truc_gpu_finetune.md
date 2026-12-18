# Chương 1: Bài toán Thực tế & Kiến trúc của Agent 2 (`gpu_finetune`)

> [!IMPORTANT]
> **3 ý quan trọng nhất cần nhớ trong chương này:**
> 1. **Mục tiêu sống còn:** Agent 2 biến dữ liệu PDF thô (hay bị lộn cột, vỡ bảng) thành các đoạn bằng chứng sạch có **số trang** và **dấu vết nguồn gốc** rõ ràng.
> 2. **Chiến lược thông minh:** Ưu tiên gọi AI phân tích bố cục từ xa (`LayoutLMv3` trên GPU 1), nhưng **luôn có phương án dự phòng cục bộ** (bóc bảng bằng thuật toán) nên không bao giờ làm chết luồng trả lời.
> 3. **Khử trùng không mất nguồn:** Nếu hai tài liệu cùng chứa một câu giống hệt nhau, hệ thống gộp lại thành 1 đoạn để tiết kiệm bộ nhớ cho LLM nhưng **vẫn giữ danh sách xuất xứ của cả hai tài liệu**.

---

## 1. Vì sao Hệ thống Cần Có Agent 2?

Nhiều người mới tìm hiểu thường hỏi: *"Agent 1 đã tìm được các đoạn văn bản liên quan rồi, sao không đưa thẳng cho Agent 3 tóm tắt luôn mà phải qua Agent 2?"*

Câu trả lời nằm ở **3 sự cố thực tế rất hay gặp** khi đọc tài liệu khoa học PDF:

| Vấn đề của PDF thô | Hậu quả nếu đưa thẳng cho LLM | Cách Agent 2 xử lý |
| :--- | :--- | :--- |
| **Bài báo chia 2 cột** | Máy đọc cắt ngang từ cột trái sang cột phải, ghép hai câu không liên quan thành một câu vô nghĩa. | Sắp xếp lại khối chữ theo đúng thứ tự cột: hết cột trái mới sang cột phải. |
| **Bảng biểu bị vỡ** | Các con số trong bảng bị dính liền thành một hàng dài, LLM đọc nhầm cột này sang cột khác. | Bóc tách bảng riêng thành định dạng Markdown có cột ngay ngắn. |
| **Trùng đoạn trích từ nhiều file** | Đưa lặp nhiều lần gây tốn token, hoặc xóa bừa một bản làm mất dấu vết tài liệu gốc. | Chỉ giữ 1 bản nội dung, nhưng gộp toàn bộ danh sách file và số trang gốc vào chung một thẻ nguồn. |

---

## 2. Vị trí trong Hệ thống & Luồng Chạy 4 Bước

Agent 2 (`GPUFinetuneReaderAgent`) đứng ngay giữa khâu tìm kiếm (Agent 1) và khâu tóm tắt (Agent 3):

```mermaid
flowchart LR
    A1["Agent 1: Tìm kiếm đoạn liên quan"] --> A2["Agent 2: Đọc cấu trúc và bóc bảng"]
    A2 --> A3["Agent 3: Tổng hợp câu trả lời"]
    A3 --> A4["Agent 4: Kiểm chứng sự thật"]
    A4 --> A5["Agent 5: Viết báo cáo"]

    classDef focus fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef other fill:#f1f5f9,stroke:#64748b,color:#1e293b
    class A2 focus
    class A1,A3,A4,A5 other
```

Khi nhận yêu cầu, bên trong `GPUFinetuneReaderAgent` ([`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py)) chạy lần lượt **4 bước rõ ràng**:

```mermaid
flowchart TD
    B1["Bước 1: Lấy tối đa 14 đoạn văn bản tốt nhất từ Agent 1"] --> B2{"Bước 2: Có kết nối tới worker GPU 1 không?"}
    B2 -->|"Có"| REM["Gửi 3 trang trọng tâm tới LayoutLMv3 trên GPU 1"]
    B2 -->|"Không"| CHK{"Đã lấy được bảng nào chưa?"}
    REM --> CHK
    CHK -->|"Chưa hoặc trả rỗng"| B3["Bước 3: Dự phòng tự bóc bảng cục bộ (tối đa 6 trang)"]
    CHK -->|"Đã có"| B4
    B3 --> B4["Bước 4: Chọn tối đa 4 bảng đẹp nhất, gộp nguồn và bỏ trùng"]

    classDef step fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef fallback fill:#fff7ed,stroke:#ea580c,color:#7c2d12
    classDef out fill:#dcfce7,stroke:#16a34a,color:#14532d

    class B1,REM step
    class B2,CHK decision
    class B3 fallback
    class B4 out
```

### Ý nghĩa của các con số giới hạn (hay được hỏi khi bảo vệ)
- **Tối đa `14` đoạn đầu vào:** Đủ thông tin phong phú nhưng không làm quá tải ngữ cảnh của mô hình `Qwen2.5-7B` phía sau.
- **Gửi `3` trang lên GPU 1:** Tránh nghẽn mạng khi gọi từ xa qua Internet/Tunnel.
- **Quét dự phòng `6` trang & giữ tối đa `4` bảng:** Khi chạy ở máy cục bộ rất nhanh nên mở rộng lên 6 trang, ưu tiên các trang có nhắc tới chữ `"table"`, `"bảng"`, hoặc `"bleu"`, và giữ tối đa 4 bảng để câu trả lời không bị loãng.

---

## 3. Thẻ Bằng chứng `SourceUnit` — "Chứng minh thư" của Mọi Trích dẫn

Mỗi đoạn văn bản hoặc bảng sau khi đi qua Agent 2 được đóng gói thành một **`SourceUnit`** ([`src/core/state.py`](../src/core/state.py)). Bạn có thể hình dung nó như một tấm thẻ gồm 2 phần:
- **Phần nội dung:** `text` (văn bản sạch hoặc bảng Markdown) và `id`.
- **Phần định vị & chống giả mạo:** `doc_id` (tên tài liệu), `page_no` (số trang), `bbox` (tọa độ khung chữ nhật trên trang), `character_offset` (vị trí ký tự), mã băm `context_hash` và danh sách `provenance`.

> [!TIP]
> **Phân biệt nhanh 2 loại mã băm (rất dễ nhầm khi trả lời thầy):**
> - **`context_hash`** (`băm Tên tài liệu + Số trang + Nội dung`): Dùng để khẳng định đoạn trích này **chính xác nằm ở trang này của tài liệu này**.
> - **`content_hash`** (`chỉ băm Nội dung`): Dùng để phát hiện **2 tài liệu khác nhau nhưng chép cùng 1 câu giống hệt nhau**. Khi thấy trùng `content_hash`, hệ thống giữ 1 thẻ `SourceUnit` nhưng nối thêm tên và số trang của tài liệu thứ hai vào danh sách `provenance` (`merge_provenance`).

---

## 4. Cô lập Lỗi Khi Đọc Nhiều Tài liệu Cùng Lúc

Nếu người dùng tải lên 3 file PDF mà 1 file bị hỏng định dạng, phần lõi [`ReaderAgent`](../src/agents/agent2_reader/node.py) sẽ không sập cả hệ thống:
- Mỗi file chạy trong khối kiểm soát lỗi riêng (`try / except`).
- **Hỏng 1 file, còn file khác hợp lệ:** Hệ thống vẫn trả trạng thái thành công (`SUCCESS`), giữ trọn dữ liệu của các file tốt và gắn thêm cờ cảnh báo `PARTIAL_EXTRACTION_FAILURE`.
- **Hỏng toàn bộ, không thu được gì:** Hệ thống mới báo thất bại hoàn toàn (`EXTRACTION_FAILED` / `PDF_EXTRACTION_FAILED`).

---

⬅️ [Trang chủ Dự án](../README.md) | ➡️ [Chương 2: Thuật toán Đọc PDF 2 Cột & Bảng Booktabs](./02_thuat_toan_pdf_va_booktabs.md)
