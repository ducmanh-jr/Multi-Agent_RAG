# Chương 4: Triển khai trên Cụm Kaggle Dual Tesla T4

> [!IMPORTANT]
> **3 điểm cần nắm khi triển khai:**
> 1. **Chia đôi tải 2 GPU:** Mô hình ngôn ngữ 7B nằm trên **GPU 0**, còn mô hình đọc bố cục `02_agent2_reader` (`503.73 MB`) đặt riêng ở **GPU 1** để không tranh chấp VRAM.
> 2. **Cờ an toàn `is_mandatory = false`:** Cho phép cụm worker vẫn khởi động bình thường ngay cả khi chưa nạp LayoutLMv3.
> 3. **Fallback tức thì (*Graceful Fallback*):** Dù server GPU 1 bận, mất mạng hay trả danh sách rỗng, Agent 2 vẫn tự động bóc bảng tại máy local bằng Booktabs nên người dùng không bao giờ thấy lỗi.

---

## 1. Bài toán Chia Tài nguyên trên 2 Card Tesla T4

Một cụm Kaggle Dual T4 chỉ có **2 GPU × 15 GB VRAM** (`30 GB` tổng cộng). Trên đó, xương sống `Qwen/Qwen2.5-7B-Instruct` 4-bit và các adapter LoRA sinh câu trả lời đã chiếm phần lớn bộ nhớ của **GPU 0**.

Để tránh tràn VRAM (*Out-Of-Memory*), hệ thống phân bổ **bất đối xứng**:
- **GPU 0:** Gánh mô hình sinh ngôn ngữ `Qwen2.5-7B-Instruct` và các adapter LoRA.
- **GPU 1:** Đảm nhận các mô hình phân loại nhẹ hơn, trong đó có **`02_agent2_reader` (`microsoft/layoutlmv3-base`)** phục vụ API `POST /api/reader/layout`.

---

## 2. Hồ sơ Đóng gói `agent2_manifest.json` (`v2.1.0`)

Mọi thông số kiểm tra trước khi nạp model lên Kaggle được khóa trong [`src/serving/agent2_manifest.json`](../src/serving/agent2_manifest.json):

| Thuộc tính | Giá trị quy định | Ý nghĩa thực tế |
| :--- | :--- | :--- |
| **Tên định danh** | `02_agent2_reader` (`layout_reader`) | Định danh checkpoint và năng lực quảng bá qua `/health`. |
| **GPU đích & Đường dẫn API** | `GPU 1` — `POST /api/reader/layout` | Tách hẳn khỏi GPU 0 đang chạy LLM 7B. |
| **Tệp trọng số chính** | `model.safetensors` (**`503,730,436` bytes ≈ `480.4 MiB`**) | Kích thước nhẹ, nạp nhanh trên GPU 1. |
| **Mã kiểm toàn vẹn (SHA-256)** | `69e08c29275a6335f893de4f6a9a3a1be9527755e289022ececb28d0a52113c1` | Bảo đảm file tải về không bị hỏng hay sai lệch. |
| **Cờ bắt buộc (`is_mandatory`)** | **`false`** | Tùy chọn — cụm server không bị chặn khởi động nếu tắt module này. |

---

## 3. Luồng Giao tiếp Thực tế & Cơ chế Tự cứu

```mermaid
sequenceDiagram
    participant App as Máy trạm Local
    participant Tun as Cloudflare Tunnel
    participant W as Worker Kaggle (GPU 1)
    participant Local as Bộ bóc bảng Booktabs

    App->>App: Chuẩn hóa 14 đoạn văn bản từ Agent 1
    App->>Tun: Gửi POST /api/reader/layout cho 3 trang đầu
    Tun->>W: Chuyển tiếp yêu cầu
    alt Server có sẵn model và trả bảng
        W-->>App: Trả về danh sách bảng và cấu trúc
    else Server chưa nạp model (501) hoặc mất mạng hoặc rỗng
        W-->>App: Báo chưa sẵn sàng hoặc trả rỗng
        App->>Local: Tự chuyển sang quét tối đa 6 trang cục bộ
        Local-->>App: Trả bảng Booktabs sạch gắn vào SourceUnit
    end
```

### Ba điểm chốt an toàn trong [`src/modes/gpu_finetune/reader.py`](../src/modes/gpu_finetune/reader.py)
1. **Không gửi đường dẫn nội bộ:** Chỉ gửi tên file ngắn (`basename`) và tối đa `3` số trang liên quan.
2. **Bảo vệ Timeout:** Đặt thời gian chờ bằng `2 × REMOTE_TIMEOUT_SECONDS` và bọc toàn bộ trong `try / except` để lỗi mạng không bao giờ làm chết luồng hỏi đáp.
3. **Ưu tiên đúng trang có bảng khi Fallback:** Tự động đẩy các trang có nhắc tới `"table"`, `"bảng"`, `"bleu"` lên đầu danh sách quét cục bộ (tối đa `6` trang, giữ tối đa `4` bảng).

---

⬅️ [Chương 3: Mô hình LayoutLMv3 & Focal Loss](./03_huan_luyen_layoutlmv3_focal_loss.md) | ➡️ [Chương 5: Thực nghiệm, Kiểm chứng & Cải tiến](./05_thuc_nghiem_kiem_chung_va_cai_tien.md)
