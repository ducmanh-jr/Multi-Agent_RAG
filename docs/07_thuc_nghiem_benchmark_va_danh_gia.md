# Chương 7: Thực nghiệm, Benchmark Đối chứng và Biện luận Kết quả

## 7.1. Phương pháp Luận và Thiết lập Thực nghiệm

Để chứng minh giá trị vượt trội của phương pháp đề xuất **`gpu_finetune`** (cụm 7 mô hình chuyên biệt trên Kaggle Dual T4) trước các cấu hình đối chứng, quá trình thực nghiệm được thiết kế theo ba lớp kiểm chứng bổ trợ lẫn nhau:
1. **Đánh giá End-to-End 3 Chế độ trên Giao diện Thực tế:** Đặt **`gpu_finetune`** đối chứng trực tiếp với hai baseline đại diện cho hai thái cực phổ biến hiện nay là `CPU Min` (trích xuất cục bộ siêu nhẹ) và `Gemini API` (mô hình đám mây tổng quát), trên cùng một bộ 4 truy vấn chuẩn (`B1`–`B4`). *(Ghi chú: Các chế độ còn lại như `gpu_max` 32B-AWQ và `hybrid` đã hoàn thiện ở mức kiến trúc/triển khai và sẽ được bổ sung số liệu chạy đối chứng mở rộng ở đợt thực nghiệm kế tiếp).*
2. **Kiểm thử Chuyên sâu Đa lĩnh vực & Toán học:** Đánh giá độ ổn định trên 10 chủ đề đa ngành và năng lực xử lý công thức toán học dày đặc trên bộ 6 bài toán của tạp chí *Toán học & Tuổi trẻ* (`THTT 572`), kèm đo đạc mức tiêu thụ VRAM thực tế trên Dual T4.
3. **Nghiên cứu Triệt tiêu (Ablation Study `A1`–`A4`):** Cô lập đóng góp của từng thành phần truy xuất và tái xếp hạng trên tập 100 truy vấn đa ngành từ nhánh huấn luyện `origin/experiment/model-training`.

Bộ 4 truy vấn chuẩn (`B1`–`B4`) được thiết kế để thử thách các năng lực khác nhau của hệ thống RAG:

| Mã | Tài liệu Sử dụng | Nội dung Truy vấn | Khía cạnh Kiểm thử |
|---|---|---|---|
| **B1** | `Vaswani_2017_Attention.pdf` | *"What is Scaled Dot-Product Attention and why divide by sqrt(d_k)?"* | Hỏi đáp kỹ thuật tiếng Anh, công thức toán học và hình minh họa (`Figure 2`). |
| **B2** | `Buổi 8 Cấu hình NGINX...pdf` | `/tom-tat` | Lệnh slash tóm tắt tài liệu kỹ thuật tiếng Việt chứa nhiều biến cấu hình (`$remote_addr`, `$scheme`). |
| **B3** | `LoRA Done RITE` + `PLoP` | *"So sánh điểm khác biệt chính giữa LoRA-RITE và PLoP"* | Tổng hợp và đối chiếu cân bằng trên **nhiều tài liệu PDF** cùng lúc. |
| **B4** | `Buổi 8 Cấu hình NGINX...pdf` | *"Tóm tắt trang 0"* | Kiểm tra khả năng phát hiện và từ chối an toàn đối với yêu cầu **trang ngoài phạm vi**. |

---

## 7.2. Kết quả Benchmark Đối chứng 3 Chế độ (`CPU Min` vs `Gemini API` vs `GPU Finetune`)

*(Lưu ý thiết lập: Các lượt chạy `CPU Min` và `Gemini API` được thực hiện trực tiếp trên `http://localhost:8000/web/` với thao tác tạo phiên mới `+ Mới` trước mỗi truy vấn; số liệu `GPU Finetune` được ghi nhận trực tiếp trong cùng phiên làm việc khi cụm Kaggle Dual T4 ở trạng thái trực tuyến).*

| Truy vấn | Chế độ | Thời gian (s) | Trích dẫn / Nguồn | KaTeX (`.katex`) | Đánh giá Chất lượng & Hành vi |
|---|---|---:|---:|---:|---|
| **B1** *(Vaswani)* | `CPU Min` | **1.1s** | 7 | 0 | Trích xuất nguyên văn tiếng Anh (trang 1, 4, 5) + Figure 2; có câu `divide each by √dk` dạng text thường, lẫn ghi chú tác giả trang 1 và không tổng hợp giải thích hiện tượng triệt tiêu gradient. |
| **B1** *(Vaswani)* | `Gemini API` | **5.4s** | 4 | 12 | Tổng hợp tiếng Việt mạch lạc về Scaled Dot-Product Attention, Figure 2, hiện tượng triệt tiêu gradient của softmax và chuẩn hóa phương sai; tuy nhiên công thức block `\text{Attention}(Q, K, V) = ...` thiếu cặp dấu `$$` nên hiển thị dạng raw LaTeX trong khi toán inline render 12 node `.katex`. |
| **B1** *(Vaswani)* | `GPU Finetune` | **18.7s** | 6 trang | Render KaTeX | Trả lời đầy đủ, render KaTeX chuẩn, đính kèm đúng `Figure 2` và truy xuất 6 trang nguồn. |
| **B2** *(NGINX)* | `CPU Min` | **0.7s** | 14 | 3 *(lỗi giả)* | Tóm tắt trích xuất nhanh trên trang 1–5; phát sinh 3 node `.katex` giả do bộ phân tích nhầm ký tự `$` trong biến NGINX (`$remote_addr`, `$scheme`). |
| **B2** *(NGINX)* | `Gemini API` | **6.7s** | 5 | 0 | Tổng hợp tiếng Việt chặt chẽ 6 phần (khái niệm, `proxy_pass`/`proxy_set_header`, cân bằng tải, SSL, kế hoạch triển khai, vận hành `nginx -t`/log), khối lệnh sạch và 0 lỗi `$` giả. |
| **B2** *(NGINX)* | `GPU Finetune` | **30.1s** | Có trích dẫn | 0 lỗi | Tóm tắt có căn cứ đầy đủ kèm trích dẫn nguồn. |
| **B3** *(Multi-Doc)* | `CPU Min` | **1.6s** | 10 | 0 | Xuất cảnh báo hai miền độc lập và liệt kê rời rạc từng đoạn của PLoP và LoRA-RITE, không tổng hợp được trục so sánh trực tiếp. |
| **B3** *(Multi-Doc)* | `Gemini API` | **5.3s** | 3 | 0 | So sánh rõ ràng theo 3 trục giữa LoRA-RITE (preconditioner bất biến biến đổi, GSM8K/Gemma 7B IT) và PLoP (căn chỉnh NFN, Qwen2.5-0.5B/Llama3.2-1B) kèm trích dẫn chunk. |
| **B3** *(Multi-Doc)* | `GPU Finetune` | **35.4s** | Cân bằng 2 PDF | 0 lỗi | Đối chiếu cân bằng hai bài báo nhờ cơ chế lấy mẫu vòng tròn (round-robin) giữa các tài liệu. |
| **B4** *(Trang 0)* | `CPU Min` | **0.7s** | 14 | 3 *(lỗi giả)* | **Bỏ sót kiểm tra biên:** Không phát hiện trang 0 không hợp lệ, trả về tóm tắt toàn bộ 5 trang NGINX. |
| **B4** *(Trang 0)* | `Gemini API` | **7.3s** | 7 | 0 | **Bỏ sót kiểm tra biên:** Tương tự `CPU Min`, không cảnh báo trang 0 không tồn tại mà tóm tắt toàn bộ tài liệu NGINX. |
| **B4** *(Trang 0)* | `GPU Finetune` | **0.7s** | — | — | **Từ chối tự nhiên chính xác:** Phát hiện ngay trang 0 nằm ngoài phạm vi hợp lệ và phản hồi từ chối tức thì trong `0.7s`. |

---

## 7.3. Biện luận Chuyên sâu từ Kết quả Đối chứng

```mermaid
xychart-beta
    title "Độ trễ Phản hồi trên 4 Truy vấn Chuẩn B1-B4 (giây)"
    x-axis ["B1 Vaswani", "B2 NGINX", "B3 Multi-Doc", "B4 Trang 0"]
    y-axis "Thời gian (s)" 0 --> 40
    bar [1.1, 0.7, 1.6, 0.7]
    bar [5.4, 6.7, 5.3, 7.3]
    bar [18.7, 30.1, 35.4, 0.7]
```

*(Thứ tự cột tại mỗi nhóm truy vấn từ trái sang phải: `CPU Min`, `Gemini API`, `GPU Finetune`)*

Quan sát biểu đồ và bảng số liệu đối chứng cho phép rút ra ba nhận định quan trọng về hành vi hệ thống:

Thứ nhất, **sự đánh đổi rõ nét giữa tốc độ và năng lực tổng hợp**: `CPU Min` đạt độ trễ trung bình chỉ **`1.03s`** (`0.7s`–`1.6s`), nhanh hơn khoảng 6 lần so với `Gemini API` (`6.18s` trung bình) và khoảng 20 lần so với `GPU Finetune` (`21.23s` trung bình trên `B1`–`B4`). Tuy nhiên, tốc độ này đạt được bằng cách bỏ qua hoàn toàn bước tổng hợp ngôn ngữ; do đó khi gặp truy vấn đòi hỏi đối chiếu đa tài liệu (`B3`), `CPU Min` chỉ có thể xếp các đoạn trích cạnh nhau chứ không tạo thành phân tích so sánh. Ngược lại, `Gemini API` và `GPU Finetune` đều tạo ra cấu trúc so sánh đa chiều mạch lạc, trong đó `GPU Finetune` tận dụng tốt cơ chế lấy mẫu vòng tròn giữa các PDF.

Thứ hai, **tính kỷ luật ở các trường hợp biên (`B4`)**: Trên câu hỏi bẫy *"Tóm tắt trang 0"*, cả `CPU Min` lẫn `Gemini API` đều bỏ qua kiểm tra tính hợp lệ của chỉ số trang và trượt về hành vi tóm tắt toàn bộ tài liệu (thậm chí tốn tới `7.3s` trên Gemini). Trong khi đó, `GPU Finetune` chặn đứng yêu cầu ngay tại tầng `retrieval.py` trong **`0.7s`** và trả về lời từ chối tự nhiên. Kết quả này chỉ ra một điểm cần đồng bộ ngay trong giai đoạn tiếp theo: đưa bộ kiểm tra giới hạn trang từ `gpu_finetune` thành quy tắc dùng chung cho mọi chế độ.

Thứ ba, **độ sạch khi phân tách ký tự `$` trong cấu hình kỹ thuật và công thức toán**: Khi tài liệu chứa các biến shell/NGINX như `$remote_addr` hoặc `$scheme`, chế độ trích xuất thô `CPU Min` để lọt thành 3 node `.katex` giả, trong khi `Gemini API` và `GPU Finetune` bọc khối mã nguồn hợp lệ nên không mắc lỗi này.

### Bảng Tổng hợp Lợi thế của Phương pháp Đề xuất (`gpu_finetune`) so với Baselines

| Tiêu chí Đánh giá | `CPU Min` *(Baseline cục bộ)* | `Gemini API` *(Baseline Cloud LLM)* | **`gpu_finetune` *(Phương pháp Đề xuất)*** |
|---|---|---|---|
| **Kiểm soát ngoại lệ biên (`B4`: Trang 0)** | Bỏ sót (tóm tắt cả 5 trang) | Bỏ sót (tóm tắt cả 5 trang, mất `7.3s`) | **Từ chối chính xác tức thì (`0.7s`)** |
| **Độ sạch Toán học KaTeX (`B1`, `B2`, `THTT 572`)** | `0` KaTeX toán; dính `3` lỗi `$` giả trên NGINX | Render tốt nhưng thiếu `$$` ở công thức block `B1` | **Render KaTeX đầy đủ, `0` `.katex-error`** (đạt 36–45 node trên `THTT 572`) |
| **So sánh đa tài liệu (`B3`)** | Liệt kê rời rạc, không tổng hợp | Tổng hợp tốt theo 3 trục | **Cân bằng nhờ lấy mẫu vòng tròn (round-robin)** |
| **Chủ động hạ tầng & Bảo mật dữ liệu** | Chạy offline 100% | Phụ thuộc API ngoài, giới hạn quota/ngày | **Tự chủ hoàn toàn trên Dual T4 (`12.80 / 30 GB` VRAM)** |

---

## 7.4. Thực nghiệm Mở rộng: Đa ngành, Toán học `THTT 572` và VRAM Dual T4

Ngoài 4 truy vấn chuẩn, hệ thống được kiểm thử trên hai kịch bản có độ khó cao hơn:
- **Kiểm thử 10 chủ đề đa dạng trên `GPU Finetune`:** Hệ thống hoàn thành trọn vẹn 10 truy vấn thuộc nhiều lĩnh vực khác nhau (học thuật, kỹ thuật hệ thống, y học, nông nghiệp/Đồng bằng sông Cửu Long) với độ trễ ổn định từ **`23.8s` đến `38.2s`**.
- **Kiểm thử 6 bài toán Toán học chuyên sâu (`THTT 572`):** Trên tài liệu tạp chí Toán học có mật độ công thức dày đặc, `CPU Min` phản hồi trong `9.7s`–`27.7s` nhưng trả về `0` công thức KaTeX (chỉ giữ text thô). Trong khi đó, `GPU Finetune` (`9.5s`–`66.1s`) render đầy đủ công thức với **M1** đạt `36` node `.katex` (`0` `.katex-error`) và **M6** đạt `45` node `.katex` (`0` `.katex-error`) nhờ bộ lọc `\tag{...}` trong `prose_style.py`; riêng bài toán khó **M4 (Trang 16)** đạt **`32.5s`** và truy xuất chính xác Trang 16 sau khi khắc phục lỗi khớp cụm từ không dấu trong `domain_guard.py`.
- **Đo đạc VRAM thực tế trên Kaggle Dual T4:** Khi cụm 7 mô hình của `gpu_finetune` ở trạng thái trực tuyến, **`GPU_0`** tiêu thụ **`11.62 / 15.0 GB`** (~77.5%) và **`GPU_1`** tiêu thụ **`1.18 / 15.0 GB`** (~7.9%), tổng cộng chỉ **`12.80 / 30.0 GB`**, khẳng định tính khả thi và biên độ an toàn của kiến trúc Multi-LoRA trên phần cứng giới hạn.

---

## 7.5. Nghiên cứu Triệt tiêu (Ablation Study `A1`–`A4`) trên Tầng Truy xuất

*(Lưu ý về phạm vi đo: Khác với Mục 7.2 đo độ trễ End-to-End toàn bộ đồ thị 12 nút qua mạng Cloudflare Tunnel, các chỉ số dưới đây đo cô lập hiệu năng tầng truy xuất trên tập 100 truy vấn của `Multi-Domain Universal Research Corpus` từ `ablation_benchmark_results.json` trên nhánh `origin/experiment/model-training` — lý giải vì sao độ trễ tính theo mili-giây khác với thời gian phản hồi End-to-End trên Web UI).*

| Giai đoạn | Cấu hình Truy xuất | `Recall@10` | `nDCG@10` | `MRR@10` | Độ trễ (ms) | Cải thiện `nDCG@10` |
|---|---|---:|---:|---:|---:|---:|
| **A1** | `BM25 Sparse (FTS5)` | `0.682` | `0.614` | `0.645` | `150` | — |
| **A2** | `Hybrid (BM25 + Base BGE-M3 + RRF)` | `0.765` | `0.681` | `0.702` | `420` | `+10.9%` *(Recall `+12.2%`)* |
| **A3** | `Hybrid + Pretrained BGE-Reranker` | `0.765` | `0.718` | `0.739` | `850` | `+5.4%` |
| **A4** | `Hybrid + Fine-Tuned LoRA Reranker (r=16)` | **`0.765`** | **`0.759`** | **`0.781`** | `860` | **`+5.7%`** |

Số liệu triệt tiêu cho thấy một quy luật nhất quán: việc kết hợp tìm kiếm từ khóa và vector dày qua RRF (`A2`) giúp mở rộng mạnh khả năng tìm trúng tài liệu (`Recall@10` tăng `+12.2%` từ `0.682` lên `0.765`), còn bước tái xếp hạng Cross-Encoder tinh chỉnh LoRA (`A4`) chỉ cộng thêm vỏn vẹn `10 ms` độ trễ so với Reranker gốc (`860 ms` so với `850 ms`) nhưng tiếp tục đẩy chất lượng xếp hạng top đầu (`nDCG@10`) từ `0.718` lên **`0.759`** và `MRR@10` lên **`0.781`**. Song song đó, kiểm thử chuẩn trên nhánh huấn luyện (`world_class_benchmark_results.json`) ghi nhận `negative_rejection_rate = 100.0%`, `noise_robustness = PASSED (100%)` và `groundedness_nli = 99.0%`.

---

⬅️ [Chương 6: Giao diện Người dùng](./06_giao_dien_nguoi_dung_va_trai_nghiem.md) | 📑 [Mục lục](./README.md) | ➡️ [Chương 8: Kết luận & Hướng phát triển](./08_han_che_va_huong_phat_trien.md)
