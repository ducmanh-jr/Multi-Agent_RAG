# Chương 3: Kiến trúc 6 Chế độ Thực thi và Chính sách Cô lập (`ModelGateway`)

## 3.1. Triết lý Cô lập Nhà cung cấp và Bài toán Kiểm soát Chính sách

Trong thực tế triển khai các ứng dụng AI đa mô hình, một lỗi thiết kế khá phổ biến là cho phép hệ thống tự động "fallback ngầm" sang API đám mây mỗi khi mô hình cục bộ gặp sự cố hoặc quá tải. Thoạt nhìn, cơ chế này có vẻ giúp tăng độ ổn định, nhưng về mặt kỹ thuật và vận hành lại kéo theo hai hệ quả nghiêm trọng: thứ nhất, dữ liệu tài liệu nhạy cảm của người dùng có thể bị gửi ra ngoài đám mây trái với ý muốn ban đầu; thứ hai, kết quả đo đạc hiệu năng giữa các cấu hình mô hình trở nên sai lệch vì không còn rạch ròi đâu là năng lực thực sự của mô hình cục bộ.

Để giải quyết tận gốc vấn đề này, dự án xây dựng tầng kiểm soát tập trung tại [model_gateway.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/model_gateway.py#L20-L168) xoay quanh lớp `ModelGateway` và tập **6 chế độ thực thi chính thức (`OFFICIAL_EXECUTION_MODES`)**: `cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, và `hybrid`.

```mermaid
flowchart TD
    IN["Yêu cầu từ Tác tử"] --> VAL["Kiểm tra Hợp lệ Chế độ (ModelGateway)"]
    VAL --> GATE{"Chế độ là gemini?"}
    GATE -->|"Có"| ALLOW["Cho phép Google Gemini API (Cô lập riêng)"]
    GATE -->|"Không"| NON["Chặn tuyệt đối Gemini (Ném ProviderPolicyError)"]
    NON --> SPLIT{"Phân tuyến Hạ tầng Thực thi"}
    SPLIT -->|"Ưu tiên 1"| FN["gpu_finetune: Cụm 7 Mô hình Chuyên biệt (Kaggle Dual T4)"]
    SPLIT -->|"Ưu tiên 2"| MAX["gpu_max: Qwen2.5-32B-AWQ (vLLM TP=2)"]
    SPLIT -->|"Lai thông minh"| HYB["hybrid: gpu_finetune tới gpu_max tới cpu_max"]
    SPLIT -->|"Cục bộ Offline"| CPU["cpu_min / cpu_max (Không phụ thuộc mạng)"]
```

Nguyên tắc bất biến của `ModelGateway` được thực thi ở cấp độ mã nguồn: chỉ duy nhất chế độ `gemini` (`GEMINI_ALLOWED_MODES`) được phép giao tiếp với Google Gemini API thông qua kiểm tra `assert_provider_allowed` và `is_gemini_allowed`. Mọi chế độ còn lại đều nằm trong `NON_GEMINI_MODES`; nếu bất kỳ thành phần nào cố tình gọi Gemini khi đang ở chế độ khác, hệ thống lập tức chặn đứng bằng ngoại lệ `ProviderPolicyError`. Nhờ vậy, tính cô lập về dữ liệu và tính minh bạch trong đánh giá thực nghiệm luôn được bảo toàn.

---

## 3.2. Phân tích Đối sánh 6 Chế độ Thực thi

Sáu chế độ thực thi được thiết kế để phủ trọn dải nhu cầu từ máy tính cá nhân không có GPU, môi trường doanh nghiệp yêu cầu chạy offline, cho tới môi trường nghiên cứu cần suy luận chuyên sâu trên GPU từ xa:

| Chế độ (`mode`) | Hạ tầng Vận hành | Kiến trúc Mô hình / Thuật toán | Kết nối Ngoài | Đặc tính & Ngữ cảnh Phù hợp |
|---|---|---|---|---|
| **`cpu_min`** | Cục bộ (Local CPU) | Truy xuất từ khóa / TF-IDF / BM25 nhẹ + Trích xuất nguyên văn (Extractive) | Không | Phản hồi cực nhanh (~1s), không phụ thuộc mạng hay GPU; phù hợp kiểm tra trích xuất thô, nhưng không có khả năng tổng hợp ngôn ngữ tự nhiên. |
| **`cpu_max`** | Cục bộ (Local CPU) | Hybrid Search + Reranker + Tóm tắt trích xuất nâng cao / Local CPU inference | Không | Cải thiện đáng kể độ chính xác truy xuất so với `cpu_min`, vận hành hoàn toàn ngoại tuyến trên phần cứng CPU. |
| **`gemini`** | Cloud API | Google Gemini API (sinh văn bản, tóm tắt, kiểm chứng và Vision đọc biểu đồ) | Gemini API | Tốc độ tốt, khả năng tổng hợp tiếng Việt và suy luận đa tài liệu mượt mà; có cơ chế ghi nhận quota qua `api_usage_logs`. |
| **`gpu_finetune` *(Ưu tiên hàng đầu)*** | Kaggle Dual T4 (Remote) | Cụm **7 mô hình chuyên biệt** trên nền `Qwen2.5-7B-Instruct` (4-bit NF4) + Multi-LoRA Hot-Swap + BGE-M3 & BGE-Reranker | Cloudflare Tunnel | **Chế độ trọng tâm của dự án:** chuyên biệt hóa cao theo từng vai trò tác tử, kiểm soát biên chặt chẽ, hỗ trợ tốt công thức LaTeX/KaTeX và tối ưu VRAM Dual T4. |
| **`gpu_max`** | Kaggle Dual T4 (Remote) | Mô hình đơn lớn `Qwen2.5-32B-Instruct-AWQ` chạy qua vLLM (`tensor_parallel_size = 2`) | Cloudflare Tunnel | Tận dụng toàn bộ 2 GPU T4 cho một mô hình 32B lượng tử hóa AWQ nhằm tối đa hóa năng lực suy luận phức hợp và ngữ cảnh dài. |
| **`hybrid`** | Kết hợp Động | Chuỗi ưu tiên `gpu_finetune` → `gpu_max` → `cpu_max` | Tùy trạng thái Kaggle | Tận dụng tối đa GPU Kaggle khi trực tuyến và tự động hạ cấp an toàn về `cpu_max` khi mất kết nối, **tuyệt đối không gọi Gemini**. |

---

## 3.3. Cơ chế Định tuyến Động trong Chế độ `hybrid`

Khác với năm chế độ đơn lẻ, chế độ `hybrid` được thiết kế như một chiến lược thích ứng theo trạng thái thực tế của hạ tầng từ xa (`capabilities`) và từng giai đoạn suy luận (`stage`), được hiện thực hóa qua hàm `get_hybrid_backend_chain` ([model_gateway.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/core/model_gateway.py#L135-L165)):

```mermaid
flowchart LR
    REQ["Yêu cầu Suy luận"] --> CHECK_FN{"gpu_finetune trực tuyến? (Ưu tiên 1)"}
    CHECK_FN -->|"Có"| USE_FN["Chọn gpu_finetune (Cụm 7 Mô hình)"]
    CHECK_FN -->|"Không"| CHECK_STAGE{"Giai đoạn nặng và gpu_max sẵn sàng? (Ưu tiên 2)"}
    CHECK_STAGE -->|"Có"| USE_MAX["Chọn gpu_max (Qwen2.5-32B-AWQ)"]
    CHECK_STAGE -->|"Không"| USE_CPU["Hạ cấp an toàn về cpu_max (Cục bộ)"]
```

Cách sắp xếp chuỗi ưu tiên này xuất phát từ hai cân nhắc kỹ thuật: đầu tiên, khi `gpu_finetune` đang trực tuyến, các adapter LoRA chuyên biệt cho từng tác tử thường cho kết quả bám sát định dạng trích dẫn của hệ thống nhất nên được xếp ở vị trí số một. Thứ hai, nếu `gpu_finetune` tạm ngưng nhưng `gpu_max` (vLLM 32B) đang sẵn sàng, hệ thống chỉ chuyển các tác vụ suy luận ngôn ngữ nặng (`summarizer`, `fact_checker`, `general`) sang `gpu_max`, còn `cpu_max` luôn đóng vai trò chốt chặn cuối cùng (`chain.append("cpu_max")`) để bảo đảm dịch vụ không bao giờ bị treo khi tunnel Kaggle gián đoạn.

---

## 3.4. Chuyên biệt hóa Đường ống Suy luận trong `gpu_finetune`

Bên cạnh việc tách biệt mô hình ở cấp hạ tầng, mỗi chế độ còn được tinh chỉnh riêng ở tầng logic tác tử trong `main/modes/`. Đáng chú ý nhất là đường ống `gpu_finetune` (`main/modes/gpu_finetune/`), nơi giải quyết ba bài toán thực tế thường gặp khi xử lý tài liệu Việt–Anh:

1. **Kiểm soát trang ngoài phạm vi tại `retrieval.py`:** Trước khi kích hoạt truy xuất ngữ nghĩa tốn thời gian, tác tử kiểm tra chỉ số trang người dùng yêu cầu. Những câu hỏi bất hợp lệ như *"Tóm tắt trang 0"* hoặc vượt quá tổng số trang PDF được phát hiện và phản hồi từ chối tự nhiên ngay tức thì (~`0.7s`), tránh lãng phí chu kỳ GPU.
2. **Phân bổ vòng tròn đa tài liệu (Multi-Document Round-Robin):** Khi người dùng chọn cùng lúc nhiều PDF (chẳng hạn so sánh hai bài báo khoa học), bộ truy xuất thực hiện lấy mẫu vòng tròn giữa các tài liệu thay vì xếp hạng thuần túy trên một tập chung, nhờ đó ngăn chặn tình trạng một tài liệu dài chiếm lĩnh toàn bộ ngữ cảnh đầu vào.
3. **Đồng nhất ngôn ngữ đầu ra (`summarizer.py`) và làm sạch KaTeX (`writer.py`):** Dựa trên cờ `force_vietnamese=is_vi_query`, bộ tổng hợp bảo đảm câu trả lời bằng tiếng Việt ngay cả khi tài liệu gốc viết bằng tiếng Anh; sau đó `writer.py` gọi `sanitize_answer_prose` ([prose_style.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/agents/agent3_summarizer/components/prose_style.py)) để loại bỏ các thẻ LaTeX không tương thích với KaTeX (như `\tag{...}`) và khử các gạch đầu dòng trùng lặp.

Ngoài chuyển đổi đồng bộ cả hệ thống, backend FastAPI còn cho phép cấu hình **chế độ riêng cho từng tác tử độc lập** (`retrieval`, `reader`, `summarizer`, `factchecker`, `writer`) thông qua `settings.set_agent_mode` và `POST /api/config/agents`, tạo điều kiện thuận lợi cho các thử nghiệm phối hợp lai trong nghiên cứu.

---

⬅️ [Chương 2: Kiến trúc StateGraph](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/02_kien_truc_he_thong_stategraph.md) | 📑 [Mục lục](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/README.md) | ➡️ [Chương 4: Huấn luyện & Cụm 7 Mô hình](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/docs/04_huan_luyen_va_cum_7_mo_hinh_kaggle.md)
