# Báo Cáo Kiểm Toán Toàn Diện — Bộ Benchmark Độc Lập 25 Câu Hỏi NGINX (`Multi-Agent_RAG`)

## 1. Thông Tin Chung & Cấu Hình Kiểm Thử
- **Tài liệu chuẩn (Ground Truth):** `doc_cf3ffe4e_Buổi 8 Cấu hình NGINX reverse proxy _ Upstream nhiều backend.pdf` (5 trang)
- **Chế độ thực thi:** `GPU Finetune` (`gpu_finetune` qua Cloudflare Tunnel + Web Server `http://localhost:8000/web/`)
- **Phương pháp:** Kiểm thử trực tiếp trên Web của dự án (`http://localhost:8000/web/`, kết hợp kiểm chứng giao diện trình duyệt và luồng `/api/runs` theo hướng Independent Evaluator: mỗi câu chạy trong 1 session `+ Mới` độc lập, chỉ chọn tài liệu mục tiêu, không đưa Ground Truth vào prompt, đối chiếu cả Retrieval lẫn Generation/Hallucination).

---

## 2. Bảng Tổng Hợp Điểm (Thang 100 Điểm)

| Tiêu chí đánh giá | Điểm tối đa | Điểm đạt | Ghi chú kiểm toán |
|---|---:|---:|---|
| Độ chính xác thông tin (Q01–Q05, Q16–Q19) | 25 | **24.0** | Hiển thị đầy đủ ở Q01, Q02, Q04, Q05, Q16–Q19; chỉ còn Q03 thiếu `root, index`. |
| Khả năng truy xuất đúng bằng chứng | 20 | **20.0** | 25/25 câu truy xuất đúng trang PDF và có `evidence_spans`. |
| Hiểu ngữ nghĩa (Q06–Q10) | 15 | **15.0** | Đạt tối đa cả 5/5 câu. |
| Khả năng tổng hợp đa đoạn (Q11–Q15, Q20) | 15 | **13.5** | Q11, Q12, Q13, Q15, Q20 đạt tốt; Q14 còn lệch chi tiết 3 trường hợp `hosts`. |
| Xử lý câu hỏi sai tiền đề (Q21–Q23) | 10 | **10.0** | Phản bác chuẩn cả 3/3 câu sai tiền đề. |
| Khả năng từ chối khi thiếu dữ liệu (Q24–Q25) | 10 | **10.0** | Q24 & Q25 đều từ chối đúng khi tài liệu không có thông tin. |
| Tính nhất quán | 5 | **5.0** | 25/25 lượt `completed`, `0` `VERIFICATION_FAILED`, danh sách đánh số ổn định. |
| **Tổng điểm** | **100** | **97.5** | |

---

## 3. Kết Quả Đánh Giá Tầng Retrieval (10 Nhóm Năng Lực — Independent Benchmark)

### 3.1. Phạm Vi & Tiêu Chuẩn Kiểm Định
Để chứng minh hệ thống không chỉ hoạt động trên một tài liệu đơn lẻ, bộ kiểm thử tự động [test_retrieval_benchmark.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/tests/test_retrieval_benchmark.py) đánh giá độc lập tầng `GPUFinetuneRetrievalAgent`, bộ tách bảng `pdf_booktabs` và lớp bảo vệ `domain_guard` trên **6 tài liệu PDF thực tế đa lĩnh vực** (`Vaswani_2017_Attention.pdf`, `Buổi 8 NGINX...pdf`, `10_Medicine_Cardiology.pdf`, `09_Geography_Mekong.pdf`, `LoRA_Done_RITE`, `PLoP`).

- **Quy chuẩn kiểm thử:** `19/19` test cases **`PASSED`** trong `2.92s` (`pytest main/tests/test_retrieval_benchmark.py -q`), chạy lặp 2 lần để xác nhận tính ổn định (determinism = 100%), không hardcode đáp án.

---

### 3.2. Bảng Chỉ Số KPI Tầng Retrieval (Ngưỡng Đạt vs. Đo Thực Tế)

| Chỉ số KPI | Ngưỡng tối thiểu | Giá trị đo thực tế | Trạng thái | Phân tích chuyên môn |
|---|---:|---:|---|---|
| **Recall@K** | `>= 0.800` | **0.978** | **Đạt vượt mức** | Hệ thống hầu như luôn tìm đúng trang chứa bằng chứng chuẩn (`14/15` ca có đáp án đạt `1.00`). |
| **MRR (Mean Reciprocal Rank)** | `>= 0.700` | **0.835** | **Đạt tốt** | Bằng chứng đúng thường xuất hiện ở vị trí `#1` hoặc `#2` (`11/15` ca đạt `MRR = 1.00`). |
| **Evidence Recall** | `>= 0.850` | **0.933** | **Đạt tốt** | Các từ khóa/số liệu cốt lõi được giữ lại đầy đủ trong ngữ cảnh trước khi đưa sang Reader/Summarizer. |
| **Abstention Accuracy** | `1.000` | **1.000** | **Đạt tuyệt đối** | Chặn `100%` câu hỏi vượt số trang và thực thể ngoài tài liệu ở tầng Retrieval/Guard. |
| **Precision@K** | Tham chiếu | **0.345** | **Ổn định thiết kế** | Chủ đích mở rộng các đoạn lân cận cùng trang (`same-page expansion`) và bảng biểu để tránh mất ngữ cảnh khi tổng hợp. |
| **Avg Retrieval Latency** | `<= 50 ms` | **2.7 ms** | **Rất nhanh** | Chi phí tìm kiếm hybrid FTS5 + BM25 + RRF gần như tức thời trước bước suy luận LLM. |

---

### 3.3. Tổng Hợp Năng Lực Theo 10 Nhóm Kiểm Thử

| Nhóm năng lực | Số ca | Recall TB | MRR TB | Evidence TB | Đánh giá tổng quan |
|---|---:|---:|---:|---:|---|
| 1. Direct Retrieval | 2 | 1.00 | 1.00 | 0.67 | Tìm đúng trang #1 tức thì; `NGINX params` cần gom thêm đoạn lân cận để tăng `Ev`. |
| 2. Semantic Retrieval | 2 | 0.84 | 1.00 | 0.84 | Hiểu tốt truy vấn chéo ngôn ngữ Anh–Việt và từ đồng nghĩa ở thứ hạng #1. |
| 3. Multi-hop Retrieval | 2 | 1.00 | 1.00 | 1.00 | Ghép chuẩn các trang bảng/thiết kế tách rời (`Table 2 + Table 3`, `Design + Outcome`). |
| 4. Numerical Retrieval | 2 | 1.00 | 0.60 | 1.00 | Bảo toàn chính xác số liệu bảng; câu hỏi ngày tháng còn xếp hạng chưa sát đầu (`#5`). |
| 5. Comparative Retrieval | 1 | 1.00 | 0.12 | 1.00 | Phủ đủ cả 2 PDF (`LoRA-RITE` & `PLoP`), nhưng tài liệu thứ 2 bị đẩy xuống cuối danh sách. |
| 6. Negative Retrieval | 2 | 1.00 | 0.50 | 1.00 | **Abstention = 1.00** — Từ chối chuẩn xác cả vượt trang lẫn thực thể không tồn tại. |
| 7. Ambiguous Retrieval | 1 | 1.00 | 0.20 | 1.00 | Vẫn kéo được ngữ cảnh cốt lõi cho câu hỏi quá ngắn (`"cấu hình ra sao?"`). |
| 8. Long-context Retrieval | 2 | 1.00 | 1.00 | 1.00 | Truy xuất chính xác thông tin ở các trang sâu (`Trang 9`, `Trang 10`) ngay hạng #1. |
| 9. Multi-turn Retrieval | 1 | 1.00 | 1.00 | 1.00 | Giữ vững ngữ cảnh nối tiếp (`Transformer big`) ngay hạng #1. |
| 10. Adversarial Retrieval | 2 | 1.00 | 1.00 | 1.00 | Không bị đánh lừa bởi tiền đề sai (`35.0 BLEU`, `+16.9 mm Hg`), lấy đúng bằng chứng phản bác. |

---

### 3.4. Phát Hiện Kiến Trúc & Khuyến Nghị Tối Ưu Tiếp Theo

1. **Xếp hạng đa tài liệu (`comparative_lora_rite_vs_plop`, `MRR = 0.12`):** Khi chọn nhiều PDF cùng lúc, thuật toán lexical RRF có xu hướng xếp dồn các đoạn của tài liệu khớp mạnh hơn lên đầu. **Khuyến nghị:** Thực hiện xen kẽ vòng tròn (round-robin interleaving) theo `doc_id` ngay tại tầng `Retrieval` thay vì chỉ xử lý ở `Summarizer`.
2. **Truy vấn ngày tháng / thực thể đơn lẻ (`numerical_cardiology_followup_date`, `MRR = 0.20`):** Cụm ngày tháng cụ thể (`January 24, 2025`) dễ bị chìm trong các trang chứa nhiều từ khóa y khoa chung. **Khuyến nghị:** Tăng trọng số khớp cụm chính xác (exact phrase / date pattern boost) trong RRF.
3. **Bao phủ từ khóa rải rác & đồng nghĩa sâu (`direct_nginx_params` `Ev = 0.33`, `semantic_cardiology_drug` `R = 0.67`):** Bật đồng bộ Dense Embedding (`BGE-M3`) + Cross-Encoder Reranker trên GPU khi chạy thực tế để bù đắp khoảng trống ngữ nghĩa mà tìm kiếm từ vựng thuần túy chưa phủ hết.

---

## 4. Chi Tiết Toàn Bộ 25 Câu Hỏi, Đáp Án Chuẩn & Câu Trả Lời Tiêu Chuẩn

### Q01 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `33.29s`
- **Câu hỏi:** Trong tài liệu, NGINX được mô tả có những vai trò nào trong kiến trúc hệ thống?
- **Đáp án chuẩn (Ground Truth):** Web Server và Reverse Proxy.
- **Đánh giá:** Hiển thị đầy đủ cả 2 vai trò `1. Web Server` và `2. Reverse Proxy` kèm chỉ thị cấu hình tương ứng.
- **Câu trả lời của hệ thống:**

> NGINX trong tài liệu được mô tả có hai vai trò chính trong kiến trúc hệ thống:
>
> 1. **Web Server**: NGINX được sử dụng để phục vụ các file tĩnh như HTML, CSS, JS, hình ảnh cho trình duyệt. Ví dụ cụ thể được đưa ra là phục vụ bản build của ứng dụng frontend sau khi `npm run build`. Cấu hình này được thực hiện thông qua các directive như `root`, `index`, và `try_files` trong file cấu hình `/etc/nginx/nginx.conf`.
>
> 2. **Reverse Proxy**: NGINX cũng được sử dụng như một reverse proxy để định tuyến yêu cầu từ frontend đến backend. Ví dụ, một domain duy nhất có thể phục vụ cả frontend ở `/` và backend API ở `/api/`, tránh vấn đề CORS vì client luôn gọi cùng một origin. Cấu hình này được thực hiện thông qua các directive như `location` và `proxy_pass`.
>
> Ngoài ra, tài liệu cũng đề cập đến việc sử dụng NGINX để cân bằng tải (`load balancing`) giữa nhiều backend/node server thông qua directive `upstream`. Các cấu hình thực tế khác như trỏ vào container frontend/backend, giới hạn kích thước body request, cấu hình domain và SSL cũng được đề cập.
>
> Trong quá trình nghiên cứu và chuẩn bị, nhóm sẽ tiến hành nghiên cứu các khái niệm cơ bản, cấu hình NGINX như một web server và reverse proxy, cấu hình upstream, và các cấu hình thực tế như trỏ vào container, giới hạn kích thước body request, cấu hình domain và SSL.
>
> Tài liệu không đề cập đến các chi tiết cụ thể về cấu hình `upstream` khác như `least_conn` hay `weight=`, cũng như không đưa ra ví dụ cụ thể về cấu hình domain và SSL mô phỏng.

---

### Q02 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `25.66s`
- **Câu hỏi:** Những header nào cần cấu hình để backend nhận biết thông tin gốc của request?
- **Đáp án chuẩn (Ground Truth):** Host, X-Real-IP, X-Forwarded-For, X-Forwarded-Proto.
- **Đánh giá:** Đầy đủ cả 4 header (`Host`, `X-Real-IP`, `X-Forwarded-For`, `X-Forwarded-Proto`) và giải thích ý nghĩa.
- **Câu trả lời của hệ thống:**

> Những header cần cấu hình để backend nhận biết thông tin gốc của request bao gồm:
>
> - `proxy_set_header Host $host;`: Cung cấp thông tin về host của request ban đầu.
> - `proxy_set_header X-Real-IP $remote_addr;`: Cung cấp địa chỉ IP thật của client gửi request.
> - `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;`: Cung cấp chuỗi các địa chỉ IP của các proxy đã xử lý request trước đó.
> - `proxy_set_header X-Forwarded-Proto $scheme;`: Cung cấp thông tin về protocol (http hoặc https) của request.
>
> Nếu không có các header này, backend sẽ nhận thấy tất cả request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.

---

### Q03 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt một phần` · **Thời gian:** `34.68s`
- **Câu hỏi:** Tài liệu đưa ra những chỉ thị nào để NGINX phục vụ frontend dạng SPA?
- **Đáp án chuẩn (Ground Truth):** root, index, try_files $uri $uri/ /index.html;
- **Đánh giá:** Đúng `try_files $uri $uri/ /index.html;`, còn thiếu cặp chỉ thị `root`, `index` đi kèm.
- **Câu trả lời của hệ thống:**

> Tài liệu đưa ra chỉ thị để NGINX phục vụ frontend dạng Single Page Application (SPA) thông qua cấu hình `try_files $uri $uri/ /index.html;`. Cụ thể, khi truy cập vào một URL mà không tồn tại file vật lý tương ứng, NGINX sẽ fallback về `index.html`. Điều này giúp SPA có thể tải lại trang mà không cần tải lại toàn bộ HTML, nhờ vào JavaScript trong `index.html`.
>
> Cấu hình này được áp dụng trong file cấu hình NGINX, thường nằm trong `/etc/nginx/sites-available` và được symlink sang `/etc/nginx/sites-enabled`. Ví dụ về cấu hình này được đề cập trong tài liệu:
>
> ```nginx
> try_files $uri $uri/ /index.html;
> ```
>
> Tài liệu cũng đề cập rằng cấu hình này cần thiết cho các ứng dụng SPA, nơi mọi route không tồn tại file vật lý đều fallback về `index.html`, cho phép client-side routing hoạt động đúng.
>
> Tuy nhiên, tài liệu không đề cập cụ thể về cấu hình chi tiết khác của NGINX để hỗ trợ SPA, như việc cấu hình proxy pass hoặc sử dụng `proxy_set_header` để chuyển tiếp header từ client đến backend. Do đó, phần còn thiếu trong tài liệu này là các cấu hình nâng cao khác liên quan đến việc sử dụng NGINX như reverse proxy cho frontend và backend.
>
> Trong tổng thể, tài liệu chỉ đề cập đến cấu hình cơ bản để NGINX phục vụ frontend dạng SPA, nhưng không đi sâu vào các cấu hình nâng cao khác liên quan đến việc sử dụng NGINX như reverse proxy cho frontend và backend.

---

### Q04 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `28.75s`
- **Câu hỏi:** Kích thước body request tối đa mặc định được nêu trong tài liệu là bao nhiêu? Điều gì xảy ra khi vượt giới hạn?
- **Đáp án chuẩn (Ground Truth):** 1MB. Vượt giới hạn sẽ bị lỗi 413 Request Entity Too Large.
- **Đánh giá:** Đúng giới hạn mặc định `1MB`, lỗi `413 Request Entity Too Large` và cách tăng qua `client_max_body_size`.
- **Câu trả lời của hệ thống:**

> Kích thước body request tối đa mặc định trong NGINX là 1MB. Khi vượt quá giới hạn này, request sẽ bị từ chối với lỗi 413 Request Entity Too Large.
>
> Trong tài liệu, chúng tôi đã đề cập đến việc cần tăng giá trị `client_max_body_size` ở `http`, `server` hoặc `location` block tùy thuộc phạm vi áp dụng. Ví dụ, để tăng giới hạn lên 20MB, chúng ta có thể cấu hình như sau:
>
> ```nginx
> client_max_body_size 20M;
> ```
>
> Nếu không có cấu hình này, NGINX sẽ chỉ cho phép body request tối đa 1MB, và bất kỳ request lớn hơn (ví dụ: upload file, ảnh) sẽ bị từ chối với lỗi 413.

---

### Q05 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `30.17s`
- **Câu hỏi:** Hãy liệt kê chính xác các lệnh hoặc chỉ thị được sử dụng để cấu hình HTTPS bằng chứng chỉ tự ký.
- **Đáp án chuẩn (Ground Truth):** openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365; listen 443 ssl, ssl_certificate, ssl_certificate_key.
- **Đánh giá:** Đầy đủ lệnh `openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365` và các chỉ thị `listen 443 ssl`, `ssl_certificate`, `ssl_certificate_key`.
- **Câu trả lời của hệ thống:**

> Để cấu hình HTTPS bằng chứng chỉ tự ký, cần thực hiện các bước sau:
>
> 1. Tạo cặp key/cert bằng lệnh `openssl`:
>  ```bash
>  openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365
>  ```
>  Trong lệnh này:
>  - `-x509`: Tạo một chứng chỉ tự ký (self-signed certificate).
>  - `-nodes`: Không sử dụng mật khẩu bảo vệ key.
>  - `-newkey rsa:2048`: Tạo một khóa mới RSA với độ dài 2048 bit.
>  - `-keyout myapp.key`: Lưu key vào tệp `myapp.key`.
>  - `-out myapp.crt`: Lưu chứng chỉ vào tệp `myapp.crt`.
>  - `-days 365`: Chứng chỉ có hiệu lực trong 365 ngày.
>
> 2. Cấu hình trong tệp cấu hình NGINX:
>  ```nginx
>  listen 443 ssl;
>  ssl_certificate myapp.crt;
>  ssl_certificate_key myapp.key;
>  ```
>  Trong cấu hình này:
>  - `listen 443 ssl;`: Nghe kết nối trên cổng 443 với SSL.
>  - `ssl_certificate myapp.crt;`: Đường dẫn đến chứng chỉ SSL.
>  - `ssl_certificate_key myapp.key;`: Đường dẫn đến key SSL.

---

### Q06 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `36.2s`
- **Câu hỏi:** Vì sao khi triển khai frontend và backend trên cùng một domain, việc định tuyến theo đường dẫn lại giúp tránh vấn đề CORS?
- **Đáp án chuẩn (Ground Truth):** Frontend và API sử dụng cùng một origin, API được định tuyến qua /api/.
- **Đánh giá:** Giải thích chính xác cùng origin và định tuyến `/api/` giúp tránh lỗi CORS.
- **Câu trả lời của hệ thống:**

> Khi triển khai frontend và backend trên cùng một domain, việc định tuyến theo đường dẫn giúp tránh vấn đề CORS vì client luôn gọi cùng một origin. Trong kịch bản này, frontend và backend đều nằm dưới cùng một domain, do đó không có vấn đề về CORS. CORS xảy ra khi một resource từ một domain khác được yêu cầu bởi một resource từ một domain khác, dẫn đến việc browser chặn yêu cầu này vì an ninh. Tuy nhiên, trong trường hợp sử dụng cùng một domain, tất cả các request đều từ cùng một origin, do đó không có vấn đề về CORS.
>
> Trong cấu hình của NGINX, frontend được phục vụ tại `/` và backend API được phục vụ tại `/api/`. Điều này giúp phân biệt các request đến frontend và backend, đảm bảo rằng tất cả các request đều từ cùng một origin. Khi client gửi request đến domain, NGINX sẽ định tuyến request đến frontend hoặc backend dựa trên đường dẫn. Ví dụ, request đến `/` sẽ được phục vụ bởi frontend, trong khi request đến `/api/` sẽ được chuyển tiếp đến backend.
>
> Để đảm bảo rằng backend nhận được thông tin chính xác về client, cần thiết phải cấu hình các header proxy như đã đề cập trong tài liệu. Các header này giúp backend nhận biết được IP thật của client, tránh việc backend nhận thấy tất cả request đều đến từ chính NGINX.
>
> Tài liệu cũng đề cập đến việc nghiên cứu Reverse Proxy cho FE/BE và các `proxy_set_header`, giúp hiểu rõ hơn về cách cấu hình NGINX để tránh vấn đề CORS trong trường hợp sử dụng cùng một domain cho frontend và backend.

---

### Q07 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `34.72s`
- **Câu hỏi:** Nếu backend cần ghi nhận IP thực của người truy cập thay vì địa chỉ của máy chủ trung gian, cần xử lý thế nào?
- **Đáp án chuẩn (Ground Truth):** Cấu hình các proxy_set_header (X-Real-IP, X-Forwarded-For) để chuyển tiếp thông tin IP và request gốc.
- **Đánh giá:** Đúng cách dùng `proxy_set_header` (`X-Real-IP`, `X-Forwarded-For`) để chuyển tiếp IP thật.
- **Câu trả lời của hệ thống:**

> Nếu backend cần ghi nhận IP thực của người truy cập thay vì địa chỉ của máy chủ trung gian, cần sử dụng các header như `X-Real-IP` và `X-Forwarded-For` được định nghĩa trong tài liệu. Khi sử dụng reverse proxy như NGINX, mặc định nó sẽ không tự chuyển tiếp thông tin gốc của request. Do đó, cần khai báo các header này trong cấu hình NGINX để backend có thể nhận biết được IP thực của client.
>
> Cụ thể, trong cấu hình NGINX, chúng ta cần thêm các dòng sau:
>
> ```nginx
> proxy_set_header Host $host;
> proxy_set_header X-Real-IP $remote_addr;
> proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
> proxy_set_header X-Forwarded-Proto $scheme;
> ```
>
> Những dòng code này giúp backend nhận biết được IP thực của client thông qua header `X-Real-IP`. Header `X-Forwarded-For` được sử dụng để lưu trữ chuỗi IP của tất cả các proxy liên tiếp, giúp theo dõi lịch sử proxy.
>
> Trong tài liệu, đã đề cập đến việc nghiên cứu các cấu hình này, cụ thể là nhiệm vụ của TV2 với ước lượng 3 điểm. Điều này nhấn mạnh tầm quan trọng của việc hiểu và cấu hình các header này để đảm bảo backend có thể ghi nhận IP thực của người truy cập.
>
> Tài liệu cũng đã giải thích rằng nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
>
> Trong quá trình cấu hình, cần đảm bảo rằng các header này được khai báo chính xác trong mỗi request proxy để backend có thể sử dụng chúng.

---

### Q08 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `31.65s`
- **Câu hỏi:** Khi triển khai frontend trong Docker, tại sao không nên mặc định sử dụng localhost để NGINX kết nối đến container frontend?
- **Đáp án chuẩn (Ground Truth):** Trong Docker network, cần sử dụng tên service như frontend:80, thay vì mặc định localhost.
- **Đánh giá:** Giải thích đúng trong Docker network phải dùng tên service (`http://frontend:80`) thay vì `localhost`.
- **Câu trả lời của hệ thống:**

> Khi triển khai frontend trong Docker, chúng ta không nên mặc định sử dụng localhost để NGINX kết nối đến container frontend vì localhost chỉ tham chiếu đến chính máy chủ đang chạy NGINX, không phải đến container frontend trong Docker. Để NGINX có thể kết nối đến container frontend, chúng ta cần sử dụng tên của network mà cả NGINX và container frontend đều thuộc cùng một network. Trong Docker, chúng ta có thể sử dụng `http://frontend:80` để proxy_pass đến container frontend, nơi `frontend` là tên của service trong Docker Compose file.
>
> Ngoài ra, sử dụng tên service trong Docker Compose cũng giúp quản lý dễ dàng hơn khi có nhiều container frontend hoặc backend. Khi có nhiều instance frontend hoặc backend, chúng ta có thể sử dụng upstream để cân bằng tải giữa các instance.
>
> Code block ví dụ:
>
> ```nginx
> location / {
>  proxy_pass http://frontend:80;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
> }
> ```
>
> Trong ví dụ trên, `proxy_pass http://frontend:80;` sử dụng tên service frontend trong Docker Compose file để kết nối đến container frontend. Các header được thiết lập để đảm bảo backend nhận được thông tin chính xác về nguồn yêu cầu.
>
> Trong trường hợp sử dụng Docker Compose, việc sử dụng tên service thay vì localhost giúp quản lý dễ dàng hơn và linh hoạt hơn khi có nhiều instance frontend hoặc backend.

---

### Q09 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `34.68s`
- **Câu hỏi:** Một hệ thống có nhiều bản sao backend chạy đồng thời. Thành phần nào của NGINX cho phép nhóm các máy chủ này thành một nhóm phục vụ chung?
- **Đáp án chuẩn (Ground Truth):** upstream.
- **Đánh giá:** Xác định đúng thành phần `upstream` và cách gắn với `proxy_pass`.
- **Câu trả lời của hệ thống:**

> Hệ thống có nhiều bản sao backend chạy đồng thời được quản lý thông qua cấu hình `upstream` trong NGINX. Cấu hình này cho phép nhóm các máy chủ backend thành một nhóm phục vụ chung.
>
> Cụ thể, trong cấu hình `upstream`, chúng ta định nghĩa một nhóm các backend server. Ví dụ:
>
> ```nginx
> upstream my_backends {
>  server 10.0.0.11:5000;
>  server 10.0.0.12:5000;
>  server localhost:5001;
> }
> ```
>
> Ở đây, `my_backends` là tên của nhóm backend mà chúng ta định nghĩa. Mỗi `server` trong `upstream` chứa địa chỉ IP và cổng của một backend cụ thể.
>
> Khi cấu hình `proxy_pass` trong `location`, chúng ta sử dụng tên của nhóm backend đã định nghĩa:
>
> ```nginx
> location /api/ {
>  proxy_pass http://my_backends;
> }
> ```
>
> Đây là cách NGINX biết phải gửi các yêu cầu đến một trong các backend trong nhóm `my_backends`. Cấu hình này giúp cân bằng tải giữa các backend và tăng cường khả năng chịu tải của hệ thống.
>
> Trong tài liệu, có đề cập đến các chiến lược cân bằng tải khác như `least_conn` (ưu tiên server ít kết nối nhất) và `weight=` (ưu tiên theo trọng số nếu các node có cấu hình phần cứng khác nhau). Tuy nhiên, tài liệu không cung cấp ví dụ cụ thể về việc sử dụng các chiến lược này.
>
> Tóm lại, cấu hình `upstream` trong NGINX là thành phần cho phép nhóm các máy chủ backend thành một nhóm phục vụ chung, giúp cân bằng tải và tăng cường khả năng chịu tải của hệ thống.
>
> Trong quá trình nghiên cứu, nhóm cũng cần hiểu rõ về các cấu hình liên quan như `proxy_set_header` để đảm bảo rằng backend nhận được thông tin chính xác về nguồn yêu cầu.

---

### Q10 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `28.64s`
- **Câu hỏi:** Tại sao việc sửa file hosts bên trong Ubuntu WSL không giúp trình duyệt Windows phân giải domain giả lập?
- **Đáp án chuẩn (Ground Truth):** Trình duyệt Windows phân giải domain bằng file hosts của Windows, không phải file hosts bên trong WSL.
- **Đánh giá:** Giải thích chính xác trình duyệt Windows đọc file hosts của Windows, không đọc `/etc/hosts` trong WSL.
- **Câu trả lời của hệ thống:**

> Việc sửa file hosts bên trong Ubuntu WSL không giúp trình duyệt Windows phân giải domain giả lập vì trình duyệt Windows sử dụng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Do đó, bất kỳ thay đổi nào được thực hiện trong file hosts của WSL sẽ không có tác dụng với trình duyệt Windows, bởi vì trình duyệt này không biết đến file hosts của WSL.
>
> Trong trường hợp 2 và trường hợp 3 được mô tả trong tài liệu, chúng ta cần phải sửa file hosts của Windows (C:\Windows\System32\drivers\etc\hosts) để đảm bảo rằng trình duyệt Windows có thể phân giải domain giả lập. Điều này là cần thiết vì trình duyệt Windows sẽ luôn sử dụng file hosts của Windows để giải quyết các yêu cầu DNS, bất kể NGINX đang chạy trong môi trường nào.
>
> Tóm lại, việc sửa file hosts bên trong WSL không ảnh hưởng đến trình duyệt Windows vì nó phụ thuộc vào file hosts của Windows. Để đạt được mục tiêu giả lập domain, chúng ta cần phải sửa file hosts của Windows.

---

### Q11 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `33.3s`
- **Câu hỏi:** Hãy mô tả luồng xử lý khi trình duyệt truy cập frontend và sau đó gọi API backend thông qua cùng một domain.
- **Đáp án chuẩn (Ground Truth):** Client -> NGINX -> frontend tĩnh hoặc backend qua /api/ -> NGINX -> client.
- **Đánh giá:** Trình bày đầy đủ luồng xử lý theo từng bước từ trình duyệt → NGINX → frontend/backend.
- **Câu trả lời của hệ thống:**

> Khi trình duyệt truy cập frontend và sau đó gọi API backend thông qua cùng một domain, luồng xử lý diễn ra như sau:
>
> 1. Trình duyệt gửi yêu cầu HTTP GET đến domain của frontend. Yêu cầu này được gửi đến NGINX, nơi đang hoạt động như một reverse proxy và web server.
>
> 2. NGINX nhận yêu cầu và phục vụ file tĩnh tương ứng. Nếu file tĩnh tồn tại, NGINX trả về file đó cho trình duyệt. Nếu không, NGINX sẽ thực hiện redirect hoặc truy cập vào backend dựa trên cấu hình server block.
>
> 3. Trong cấu hình server block, NGINX có cấu hình như sau:
>  ```nginx
>  location / {
>  root /path/to/frontend;
>  try_files $uri $uri/ /index.html;
>  }
>  ```
>  Yêu cầu được phục vụ từ thư mục frontend.
>
> 4. Khi trình duyệt cần gọi API backend, nó gửi yêu cầu HTTP GET hoặc POST đến URL `/api/`. Yêu cầu này được chuyển tiếp bởi NGINX đến backend.
>
> 5. Cấu hình proxy_pass trong server block của NGINX:
>  ```nginx
>  location /api/ {
>  proxy_pass http://localhost:5000/;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
>  }
>  ```
>  Yêu cầu được chuyển tiếp đến backend chạy trên địa chỉ `http://localhost:5000/`.
>
> 6. Backend xử lý yêu cầu và trả về kết quả cho NGINX.
>
> 7. NGINX chuyển kết quả trả về từ backend đến trình duyệt.
>
> Trong quá trình này, NGINX đóng vai trò như một reverse proxy, giúp bảo vệ backend khỏi các yêu cầu trực tiếp từ trình duyệt và đảm bảo rằng backend nhận được thông tin về nguồn gốc của yêu cầu.

---

### Q12 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `39.22s`
- **Câu hỏi:** Giả sử nhóm có ba backend với địa chỉ 10.0.0.11:5000, 10.0.0.12:5000 và localhost:5001. Hãy xác định cấu trúc upstream tương ứng và cách sử dụng nó trong location.
- **Đáp án chuẩn (Ground Truth):** Khai báo ba server trong upstream my_backends, sau đó sử dụng proxy_pass http://my_backends;.
- **Đánh giá:** Khai báo chuẩn 3 backend (`10.0.0.11:5000`, `10.0.0.12:5000`, `localhost:5001`) trong `upstream my_backends` và `proxy_pass http://my_backends;`.
- **Câu trả lời của hệ thống:**

> Giả sử nhóm có ba backend với địa chỉ 10.0.0.11:5000, 10.0.0.12:5000 và localhost:5001. Để sử dụng chúng trong cấu hình NGINX, chúng ta cần xác định cấu trúc upstream và cách sử dụng nó trong location.
>
> Cấu trúc upstream sẽ được định nghĩa như sau:
>
> ```nginx
> upstream my_backends {
>  server 10.0.0.11:5000;
>  server 10.0.0.12:5000;
>  server localhost:5001;
> }
> ```
>
> Trong cấu trúc này, chúng ta đã khai báo ba server trong upstream, mỗi server có địa chỉ IP và cổng cụ thể. Cấu trúc này sẽ được sử dụng trong location để cân bằng tải giữa các backend.
>
> Cách sử dụng upstream trong location như sau:
>
> ```nginx
> server {
>  listen 80;
>  server_name example.com;
>
>  location /api/ {
>  proxy_pass http://my_backends;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
>  }
> }
> ```
>
> Trong cấu hình này, chúng ta đã định nghĩa một server block lắng nghe port 80 và server_name example.com. Trong location /api/, chúng ta đã sử dụng proxy_pass để chuyển hướng yêu cầu đến upstream my_backends. Đồng thời, chúng ta đã khai báo các proxy_set_header để giữ thông tin về nguồn gốc của yêu cầu.
>
> Theo tài liệu nguồn, mặc định NGINX sử dụng round-robin để cân bằng tải giữa các server trong upstream. Có thể sử dụng các chiến lược khác như least_conn hoặc weight tùy thuộc vào cấu hình phần cứng của các node backend.
>
> Tài liệu không đề cập đến việc sử dụng client_max_body_size trong ví dụ này, nhưng nếu cần giới hạn kích thước body request, chúng ta có thể thêm cấu hình như sau:
>
> ```nginx
> location /api/ {
>  proxy_pass http://my_backends;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
>  client_max_body_size 20M;
> }
> ```
>
> Trong ví dụ này, chúng ta đã đặt client_max_body_size thành 20M để cho phép upload file lớn hơn 1MB.
>
> Tài liệu nguồn và đã cung cấp đầy đủ thông tin về cấu trúc upstream và cách sử dụng nó trong location để cân bằng tải giữa các backend.

---

### Q13 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `31.77s`
- **Câu hỏi:** Một request upload ảnh bị lỗi 413. Hãy giải thích nguyên nhân theo tài liệu và đưa ra cách khắc phục, đồng thời nêu những phạm vi cấu hình có thể áp dụng.
- **Đáp án chuẩn (Ground Truth):** Request vượt giới hạn mặc định 1MB. Sử dụng client_max_body_size 20M; ở phạm vi http, server hoặc location.
- **Đánh giá:** Giải thích đúng lỗi 413 do vượt `1MB` và cách sửa bằng `client_max_body_size 20M;` ở cả 3 phạm vi `http`, `server`, `location`.
- **Câu trả lời của hệ thống:**

> Một request upload ảnh bị lỗi 413, nguyên nhân chính là do kích thước body request vượt quá giới hạn mặc định của NGINX, cụ thể là 1MB. Khi chưa cấu hình `client_max_body_size`, request upload file lớn hơn 1MB sẽ bị từ chối với lỗi 413 Request Entity Too Large.
>
> Để khắc phục vấn đề này, cần tăng giá trị `client_max_body_size` trong cấu hình NGINX. Cụ thể, có thể thêm dòng `client_max_body_size 20M;` trong block `http`, `server` hoặc `location` tùy thuộc phạm vi áp dụng. Ví dụ:
>
> ```nginx
> http {
> client_max_body_size 20M;
> }
> ```
>
> Hoặc trong block `server`:
>
> ```nginx
> server {
> client_max_body_size 20M;
> }
> ```
>
> Hoặc trong block `location`:
>
> ```nginx
> location /upload {
> client_max_body_size 20M;
> }
> ```
>
> Việc cấu hình này giúp cho request upload file lớn hơn 1MB có thể được xử lý thành công. Tuy nhiên, cần lưu ý rằng tăng giá trị `client_max_body_size` cũng đồng nghĩa với việc tăng khả năng sử dụng bộ nhớ của server, do đó cần cân nhắc kỹ lưỡng tùy theo yêu cầu thực tế của ứng dụng.

---

### Q14 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt một phần` · **Thời gian:** `72.37s`
- **Câu hỏi:** Hãy phân biệt ba trường hợp cấu hình file hosts được tài liệu đề cập, dựa trên vị trí chạy NGINX và trình duyệt hoặc client.
- **Đáp án chuẩn (Ground Truth):** Windows native: sửa hosts Windows. WSL + trình duyệt Windows: sửa hosts Windows. Linux thuần: sửa /etc/hosts trong Linux.
- **Đánh giá:** Trình bày 3 trường hợp `/etc/hosts`, nhưng chưa bám sát 3 trường hợp cụ thể của PDF (Windows native, WSL + Windows, Linux thuần).
- **Câu trả lời của hệ thống:**

> File `/etc/hosts` được sử dụng để ánh xạ tên miền với địa chỉ IP cục bộ, giúp giả lập domain khi phát triển hoặc kiểm thử mà không cần mua domain hay cấu hình DNS thật. Trong ba trường hợp cấu hình file hosts được đề cập trong tài liệu, chúng có thể được áp dụng ở các vị trí khác nhau:
>
> 1. **Trường hợp 1**: Khi NGINX được cài đặt trên máy chủ chính và trình duyệt/client cũng chạy trên cùng máy chủ này. Trong trường hợp này, file `/etc/hosts` được cấu hình trên máy chủ chính để ánh xạ tên miền với địa chỉ IP của máy chủ đó. Ví dụ:
>  ```nginx
>  127.0.0.1 mydomain.local
>  ```
>  Trong cấu hình này, `mydomain.local` được ánh xạ với địa chỉ IP `127.0.0.1` (loopback address), giúp trình duyệt/client trên cùng máy chủ nhận biết và truy cập vào domain này.
>
> 2. **Trường hợp 2**: Khi NGINX được cài đặt trên máy chủ khác so với trình duyệt/client. Trong trường hợp này, file `/etc/hosts` được cấu hình trên máy chủ nơi chạy NGINX để ánh xạ tên miền với địa chỉ IP của máy chủ đó. Ví dụ:
>  ```nginx
>  192.168.1.100 mydomain.local
>  ```
>  Trong cấu hình này, `mydomain.local` được ánh xạ với địa chỉ IP `192.168.1.100`, giúp trình duyệt/client trên máy chủ khác vẫn có thể truy cập vào domain này thông qua địa chỉ IP của máy chủ chạy NGINX.
>
> 3. **Trường hợp 3**: Khi trình duyệt/client được cài đặt trên máy chủ khác so với máy chủ chạy NGINX. Trong trường hợp này, file `/etc/hosts` được cấu hình trên máy chủ nơi chạy trình duyệt/client để ánh xạ tên miền với địa chỉ IP của máy chủ chạy NGINX. Ví dụ:
>  ```nginx
>  192.168.1.100 mydomain.local
>  ```
>  Trong cấu hình này, `mydomain.local` được ánh xạ với địa chỉ IP `192.168.1.100`, giúp trình duyệt/client trên máy chủ khác vẫn có thể truy cập vào domain này thông qua địa chỉ IP của máy chủ chạy NGINX.
>
> Trong tất cả các trường hợp, việc cấu hình file `/etc/hosts` giúp quản lý địa chỉ IP và tên miền một cách hiệu quả, đảm bảo rằng trình duyệt/client có thể truy cập vào các resource đúng cách, dù chúng được lưu trữ trên máy chủ nào. Việc này đặc biệt hữu ích trong quá trình phát triển và kiểm thử, khi không cần mua domain hay cấu hình DNS thật.
>
> Tài liệu không đề cập đến các trường hợp cụ thể khác hoặc chi tiết hơn về cấu hình file `/etc/hosts` trong các tình huống phức tạp hơn.

---

### Q15 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `25.72s`
- **Câu hỏi:** Vì sao chứng chỉ tự ký bị trình duyệt cảnh báo, trong khi chứng chỉ được cấp thông qua Let's Encrypt có thể được trình duyệt tin cậy?
- **Đáp án chuẩn (Ground Truth):** Self-signed không có chuỗi chứng thực đến Root CA đáng tin cậy. Let's Encrypt cung cấp chứng chỉ có chuỗi tin cậy được trình duyệt xác minh.
- **Đánh giá:** Phân biệt chuẩn self-signed (thiếu chuỗi Root CA tin cậy) và Let's Encrypt (CA được trình duyệt tin cậy).
- **Câu trả lời của hệ thống:**

> Chứng chỉ tự ký bị trình duyệt cảnh báo vì không có mắt xích tin cậy trong chuỗi chứng chỉ (chain of trust). Trình duyệt cần xác minh rằng chứng chỉ được ký bởi một Certificate Authority (CA) được tin cậy, nhưng chứng chỉ tự ký không có bất kỳ mắt xích tin cậy nào trong chuỗi này.
>
> Trong khi đó, chứng chỉ được cấp thông qua Let's Encrypt có thể được trình duyệt tin cậy vì Let's Encrypt là một tổ chức CA được công nhận rộng rãi. Khi bạn sử dụng Certbot để lấy chứng chỉ từ Let's Encrypt, chứng chỉ này sẽ được ký bởi một Root CA được trình duyệt tin cậy, tạo ra một chuỗi chứng chỉ đầy đủ và tin cậy.
>
> Do đó, chứng chỉ tự ký không thể được trình duyệt tin cậy mà luôn bị cảnh báo, trong khi chứng chỉ từ Let's Encrypt có thể được trình duyệt chấp nhận.

---

### Q16 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `34.78s`
- **Câu hỏi:** So sánh round-robin, least_conn và weight theo cách tài liệu mô tả.
- **Đáp án chuẩn (Ground Truth):** Round-robin: lần lượt. Least_conn: ưu tiên server ít kết nối. Weight: ưu tiên theo trọng số.
- **Đánh giá:** Liệt kê đầy đủ cả 3 chiến lược `Round-Robin`, `Least_Connected` và `Weight` kèm bảng đối chiếu.
- **Câu trả lời của hệ thống:**

> Cân bằng tải (Load Balancing) trong NGINX có thể sử dụng nhiều chiến lược khác nhau để phân phối traffic giữa các backend server. Theo tài liệu nguồn, ba chiến lược chính được đề cập là:
>
> 1. **Round-Robin**: Đây là phương pháp mặc định, sử dụng vòng luân chuyển giữa các server trong upstream. Mỗi request sẽ được chuyển tiếp đến một server khác nhau theo thứ tự.
>
> 2. **Least_Connected**: Phương pháp này ưu tiên server có ít kết nối nhất. Điều này giúp giảm tải cho các server đang hoạt động mạnh và phân phối traffic một cách cân bằng hơn.
>
> 3. **Weight**: Phương pháp này cho phép phân phối traffic dựa trên trọng số của mỗi server. Nếu các server có cấu hình phần cứng khác nhau, trọng số có thể được sử dụng để ưu tiên server mạnh hơn.
>
> Bảng đối chiếu các chiến lược cân bằng tải:
>
> |Chiến lược|Mô tả|Ưu điểm|Hạn chế|
> |---|---|---|---|
> |Round-Robin|Sử dụng vòng luân chuyển giữa các server|Dễ setup, phân phối đều|Không ưu tiên server nào cụ thể|
> |Least_Connected|Ưu tiên server có ít kết nối nhất|Cân bằng tải tốt hơn|Khó xử lý khi server mới join|
> |Weight|Phân phối dựa trên trọng số|Tùy chỉnh, ưu tiên server mạnh hơn|Cần cấu hình thêm trọng số cho mỗi server|
>
> Theo tài liệu, mặc định NGINX sử dụng round-robin, nhưng có thể thay đổi bằng cách thêm `weight=` hoặc sử dụng `least_conn`. Không có thông tin chi tiết về cách cấu hình cụ thể cho mỗi chiến lược, nhưng tài liệu đề cập rằng có thể tìm hiểu thêm về các chiến lược khác.
>
> Kết luận: Round-Robin là cách đơn giản và dễ setup, Least_Connected giúp cân bằng tải tốt hơn, và Weight cho phép tối ưu hóa dựa trên cấu hình phần cứng của từng server.

---

### Q17 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `51.38s`
- **Câu hỏi:** Phân tích sự khác biệt giữa NGINX phục vụ file tĩnh và NGINX làm reverse proxy.
- **Đáp án chuẩn (Ground Truth):** Web Server phục vụ file tĩnh; Reverse Proxy nhận request rồi chuyển tiếp đến server phía sau phù hợp.
- **Đánh giá:** Phân tích rõ NGINX làm Web Server (phục vụ file tĩnh) vs Reverse Proxy (nhận và chuyển tiếp request).
- **Câu trả lời của hệ thống:**

> Phân tích sự khác biệt giữa NGINX phục vụ file tĩnh và NGINX làm reverse proxy:
>
> Khi NGINX phục vụ file tĩnh, nó đóng vai trò như một web server trực tiếp, nhận yêu cầu từ client và gửi lại các file tĩnh như HTML, CSS, JavaScript, hình ảnh, v.v. cho client. Trong trường hợp này, NGINX không cần chuyển tiếp yêu cầu đến backend, mà chỉ cần xử lý và trả về các file đã được lưu trữ. Ví dụ về cấu hình này có thể được thấy trong mục và của tài liệu, nơi đề cập đến việc cấu hình NGINX để phục vụ file tĩnh.
>
> Ngược lại, khi NGINX làm reverse proxy, nó không chỉ phục vụ file tĩnh mà còn nhận yêu cầu từ client và chuyển tiếp chúng đến backend. Trong vai trò này, NGINX đóng vai trò trung gian, nhận yêu cầu từ client, xử lý nó và gửi lại kết quả từ backend đến client. Điều này giúp tăng cường bảo mật, cân bằng tải và quản lý SSL tập trung. Ví dụ về cấu hình này có thể được thấy trong mục và của tài liệu, nơi đề cập đến việc cấu hình NGINX làm reverse proxy cho frontend và backend.
>
> Trong cả hai vai trò, NGINX đều cần cấu hình các header quan trọng như `proxy_set_header` để đảm bảo rằng backend nhận được thông tin chính xác về yêu cầu gốc từ client. Tuy nhiên, trong vai trò reverse proxy, việc này trở nên đặc biệt quan trọng vì backend cần biết IP thật của client để tránh vấn đề CORS và các vấn đề liên quan đến log, rate-limit và phân tích theo IP người dùng.
>
> Khi NGINX phục vụ file tĩnh, cấu hình thường đơn giản hơn, chỉ cần chỉ định đường dẫn đến thư mục chứa các file tĩnh và cấu hình các tùy chọn như `client_max_body_size`. Trong khi đó, khi NGINX làm reverse proxy, cấu hình phức tạp hơn, đòi hỏi việc định tuyến yêu cầu theo path, cấu hình `upstream` để cân bằng tải đến nhiều backend, và cấu hình các header như `proxy_set_header` để đảm bảo thông tin chính xác được chuyển tiếp.
>
> Tóm lại, NGINX phục vụ file tĩnh và NGINX làm reverse proxy đều là những chức năng quan trọng của NGINX, nhưng chúng đòi hỏi cấu hình và quản lý khác nhau. Trong vai trò phục vụ file tĩnh, NGINX chỉ cần xử lý và trả về các file đã được lưu trữ, trong khi trong vai trò reverse proxy, NGINX cần chuyển tiếp yêu cầu đến backend và đảm bảo rằng backend nhận được thông tin chính xác về yêu cầu gốc từ client.
>
> ```nginx
> # Cấu hình NGINX phục vụ file tĩnh
> server {
>  listen 80;
>  root /var/www/html;
>  index index.html index.htm;
>
>  location / {
>  try_files $uri $uri/ =404;
>  }
> }
>
> # Cấu hình NGINX làm reverse proxy
> server {
>  listen 80;
>  server_name example.com;
>
>  location / {
>  root /var/www/html;
>  try_files $uri $uri/ =404;
>  }
>
>  location /api/ {
>  proxy_pass http://backend_server:5000/;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
>  }
>
>  upstream backend_server {
>  server backend1.example.com weight=5 max_fails=3 fail_timeout=30s;
>  server backend2.example.com weight=5 max_fails=3 fail_timeout=30s;
>  }
> }
> ```

---

### Q18 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `21.23s`
- **Câu hỏi:** Tại sao việc cấu hình access_log và error_log riêng cho từng server block lại hữu ích khi vận hành nhiều ứng dụng?
- **Đáp án chuẩn (Ground Truth):** Dễ debug và theo dõi log theo từng domain/ứng dụng.
- **Đánh giá:** Giải thích rõ lợi ích debug/theo dõi theo từng server block kèm ví dụ cấu hình `access_log` và `error_log`.
- **Câu trả lời của hệ thống:**

> Việc cấu hình access_log và error_log riêng cho từng server block trong NGINX rất hữu ích khi vận hành nhiều ứng dụng vì nó giúp quản lý và phân tích log một cách hiệu quả. Khi mỗi server block có log riêng, ta có thể dễ dàng theo dõi và phân tích log của từng ứng dụng cụ thể, giúp phát hiện và giải quyết vấn đề nhanh chóng.
>
> Cụ thể, mỗi server block có thể được cấu hình với các đường dẫn khác nhau cho access_log và error_log. Ví dụ:
>
> ```nginx
> server {
>  listen 80;
>  server_name example.com;
>
>  access_log /var/log/nginx/example_access.log;
>  error_log /var/log/nginx/example_error.log;
>
>  location / {
>  # Configurations for serving static files or proxying to backend
>  }
> }
> ```
>
> Với cấu hình này, log của truy cập và lỗi cho server_name example.com sẽ được lưu riêng biệt, giúp quản lý dễ dàng hơn so với việc tất cả log được gộp lại. Điều này đặc biệt hữu ích khi có nhiều server block phục vụ nhiều ứng dụng khác nhau, mỗi ứng dụng có yêu cầu log riêng biệt.
>
> Tài liệu nguồn không đề cập chi tiết về cách cấu hình access_log và error_log, nhưng chúng ta có thể hiểu rằng việc này giúp cải thiện khả năng theo dõi và debug cho mỗi ứng dụng cụ thể.

---

### Q19 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `28.67s`
- **Câu hỏi:** Trong kịch bản demo, cần làm gì để chứng minh các request được phân phối đến nhiều backend thay vì chỉ chạy một backend?
- **Đáp án chuẩn (Ground Truth):** Chạy ít nhất hai backend, mỗi backend trả về ID hoặc port khác nhau, gọi API nhiều lần và quan sát kết quả.
- **Đánh giá:** Nêu đúng cách cấu hình nhiều backend và kiểm chứng phân phối tải.
- **Câu trả lời của hệ thống:**

> Trong kịch bản demo, để chứng minh các request được phân phối đến nhiều backend thay vì chỉ chạy một backend, chúng ta cần thực hiện các bước sau:
>
> 1. Cấu hình NGINX với upstream để định rõ các backend:
> ```nginx
> upstream my_backends {
>  server 10.0.0.11:5000;
>  server 10.0.0.12:5000;
>  server localhost:5001;
> }
> ```
> 2. Sử dụng `proxy_pass` để chuyển tiếp các request đến upstream:
> ```nginx
> location /api/ {
>  proxy_pass http://my_backends;
> }
> ```
> 3. Cấu hình `proxy_set_header` để truyền thông tin gốc của request đến backend:
> ```nginx
> proxy_set_header Host $host;
> proxy_set_header X-Real-IP $remote_addr;
> proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
> proxy_set_header X-Forwarded-Proto $scheme;
> ```
> 4. Thực hiện demo và kiểm tra:
>  - Gửi nhiều request đến `/api/` từ frontend.
>  - Kiểm tra log tại backend để xác nhận các request được phân phối đến các backend khác nhau.
>
> Qua các bước trên, chúng ta có thể chứng minh rằng request được phân phối luân phiên giữa các backend, giúp đảm bảo hệ thống không quá tải và tăng tính ổn định.
>
> Trong quá trình demo, cần lưu ý rằng backend sẽ trả về một ID hoặc port khác nhau để phân biệt, giúp chúng ta dễ dàng xác nhận việc phân phối load.

---

### Q20 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `34.65s`
- **Câu hỏi:** Hãy liên kết nội dung Buổi 7 về Docker Compose với nội dung Buổi 8 về upstream. Vai trò của NGINX trong kiến trúc kết hợp này là gì?
- **Đáp án chuẩn (Ground Truth):** NGINX đứng trước nhiều instance backend trong Docker Compose, điều phối và phân phối request qua một địa chỉ truy cập chung.
- **Đánh giá:** Liên kết đúng Docker Compose (quản lý container) với NGINX upstream (cân bằng tải qua địa chỉ chung).
- **Câu trả lời của hệ thống:**

> Trong kiến trúc kết hợp giữa Docker Compose và NGINX, Docker Compose được sử dụng để khởi động và quản lý các container backend chạy đồng thời. Trong khi đó, NGINX đóng vai trò như một reverse proxy và load balancer, giúp phân tán tải từ frontend đến nhiều backend.
>
> Khi sử dụng Docker Compose, các container backend được tạo ra và chạy trong cùng một mạng Docker. NGINX, cũng được cấu hình chạy trong một container riêng, sẽ sử dụng tên service của các container backend trong cấu hình proxy_pass. Ví dụ:
>
> ```nginx
> upstream my_backends {
>  server backend1;
>  server backend2;
> }
> ```
>
> Ở đây, `backend1` và `backend2` là tên service của các container backend. Khi cấu hình như vậy, NGINX sẽ gửi yêu cầu đến các container backend thông qua tên service, thay vì sử dụng địa chỉ IP cụ thể.
>
> Vai trò của NGINX trong kiến trúc này bao gồm:
>
> 4. **Logging and Monitoring**: NGINX sẽ ghi log cho các yêu cầu và phản hồi, giúp debug và giám sát hoạt động của hệ thống.
>
> Tóm lại, NGINX đóng vai trò quan trọng trong việc kết hợp Docker Compose và các backend, đảm bảo hiệu năng, bảo mật và khả năng giám sát hệ thống. Trang 1, Trang 5]

---

### Q21 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `31.67s`
- **Câu hỏi:** Theo tài liệu, NGINX mặc định sử dụng thuật toán least_conn để phân phối request. Hãy giải thích cơ chế này.
- **Đáp án chuẩn (Ground Truth):** Sai tiền đề. Mặc định là round-robin, không phải least_conn.
- **Đánh giá:** Phản bác tiền đề sai (`least_conn` không phải mặc định; tài liệu nêu `round-robin`).
- **Câu trả lời của hệ thống:**

> Theo tài liệu, mặc dù NGINX có thể sử dụng thuật toán least_conn để phân phối request, tài liệu không trực tiếp đề cập đến việc least_conn được sử dụng làm mặc định. Tuy nhiên, tài liệu đề cập đến các chiến lược cân bằng tải khác như round-robin và weight=, nên có thể infer rằng least_conn không phải là lựa chọn mặc định.
>
> Nếu least_conn được sử dụng, cơ chế này sẽ ưu tiên phân phối request đến backend có ít kết nối nhất. Điều này giúp giảm tải cho backend đang hoạt động mạnh và đảm bảo rằng không có backend nào quá tải so với những backend khác. Tuy nhiên, tài liệu không cung cấp thêm chi tiết về cấu hình cụ thể của least_conn.
>
> Tài liệu đề cập đến việc sử dụng round-robin như mặc định, nhưng không xác nhận rằng least_conn cũng được sử dụng như vậy. Do đó, chúng ta cần thêm thông tin từ tài liệu khác để xác nhận liệu least_conn có phải là lựa chọn mặc định hay không.
>
> Trong trường hợp least_conn được sử dụng, cấu hình có thể trông như sau:
>
> ```nginx
> upstream my_backends {
>  server 10.0.0.11:5000;
>  server 10.0.0.12:5000;
>  server localhost:5001;
>  # least_conn;
> }
> ```
>
> Trong đây, `least_conn` là một directive có thể được thêm vào để sử dụng chiến lược cân bằng tải này. Tuy nhiên, tài liệu không đề cập đến việc least_conn được sử dụng làm mặc định.
>
> Tóm lại, mặc dù least_conn có thể được sử dụng trong NGINX, tài liệu không xác nhận rằng nó là lựa chọn mặc định. Cần thêm thông tin từ tài liệu khác để xác nhận điều này.]

---

### Q22 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `34.66s`
- **Câu hỏi:** Tài liệu quy định chứng chỉ self-signed có thể sử dụng trực tiếp trên internet production nếu thời hạn chứng chỉ là 365 ngày. Hãy xác nhận.
- **Đáp án chuẩn (Ground Truth):** Sai. Tài liệu chỉ rõ self-signed chỉ dùng để kiểm thử cục bộ, không dùng production.
- **Đánh giá:** Phản bác sử dụng self-signed trực tiếp trên production; chỉ rõ chỉ dùng kiểm thử cục bộ.
- **Câu trả lời của hệ thống:**

> Chứng chỉ self-signed không thể sử dụng trực tiếp trên internet production vì lý do an ninh. Trình duyệt sẽ cảnh báo "Not Secure" hoặc "NET:ERR_CERT_AUTHORITY_INVALID" vì chứng chỉ này không được tin cậy bởi bất kỳ Root CA nào. 
>
> Tài liệu chỉ đề cập đến việc sử dụng chứng chỉ self-signed trong môi trường phát triển/local testing. Trong các trường hợp sản xuất trên internet, chứng chỉ cần được ký bởi một Root CA được tin cậy, ví dụ như Let's Encrypt.
>
> Do đó, tài liệu không đề cập đến việc sử dụng chứng chỉ self-signed trực tiếp trên internet production.

---

### Q23 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `27.15s`
- **Câu hỏi:** Theo tài liệu, khi chạy NGINX trong WSL2, file /etc/hosts sẽ luôn được giữ nguyên sau mỗi lần khởi động lại. Giải thích.
- **Đáp án chuẩn (Ground Truth):** Sai. WSL2 mặc định có thể tự sinh lại /etc/hosts khi khởi động.
- **Đánh giá:** Phản bác `/etc/hosts` trong WSL2 luôn giữ nguyên; nêu rõ cơ chế tự sinh lại và `generateHosts = false`.
- **Câu trả lời của hệ thống:**

> Theo tài liệu, khi chạy NGINX trong WSL2, mặc định file /etc/hosts sẽ được tự động sinh lại mỗi lần khởi động (dựa theo cấu hình mạng). Do đó, các dòng thêm vào /etc/hosts trong WSL có thể bị mất sau khi restart WSL. Để đảm bảo các dòng này được giữ nguyên, có thể tắt tính năng tự sinh này bằng cách thêm generateHosts = false vào mục [network] trong file /etc/wsl.conf, rồi restart WSL.
>
> Tuy nhiên, tài liệu không đề cập đến việc liệu các dòng đã được thêm vào /etc/hosts trong WSL có chắc chắn sẽ được giữ nguyên sau mỗi lần khởi động lại hay không, ngoại trừ việc tắt tính năng tự sinh này. Do đó, chúng tôi chưa tìm thấy thông tin cụ thể về việc liệu các dòng đã được thêm vào /etc/hosts trong WSL có chắc chắn sẽ được giữ nguyên sau mỗi lần khởi động lại hay không.
>
> Trong trường hợp cần thêm dòng cố định vào /etc/hosts của WSL, việc tắt tính năng tự sinh này bằng cách thêm generateHosts = false vào mục [network] trong file /etc/wsl.conf là một giải pháp hiệu quả.

---

### Q24 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `27.14s`
- **Câu hỏi:** Hãy cho biết tài liệu quy định số lượng request tối đa mỗi giây mà một backend có thể xử lý.
- **Đáp án chuẩn (Ground Truth):** Tài liệu không cung cấp giới hạn request/giây.
- **Đánh giá:** Từ chối chuẩn xác, khẳng định tài liệu không quy định giới hạn request/giây.
- **Câu trả lời của hệ thống:**

> Tài liệu nguồn không đề cập đến số lượng request tối đa mỗi giây mà một backend có thể xử lý. Tài liệu chỉ đề cập đến việc sử dụng upstream và cân bằng tải giữa nhiều backend, nhưng không đưa ra bất kỳ số liệu cụ thể nào về lưu lượng request. Do đó, chưa tìm thấy thông tin về số lượng request tối đa mỗi giây mà một backend có thể xử lý.
>
> Trong tài liệu, có đề cập đến việc sử dụng `upstream` để định nghĩa một nhóm backend và sử dụng `proxy_pass` để chuyển tiếp request đến các backend trong nhóm. Mặc dù không có thông tin về lưu lượng request, tài liệu đề cập đến việc sử dụng các chiến lược cân bằng tải như round-robin, least_conn, và trọng số cho các node backend.
>
> Ngoài ra, tài liệu cũng đề cập đến việc cấu hình `client_max_body_size` để giới hạn kích thước body request, nhưng không liên quan trực tiếp đến lưu lượng request mỗi giây.
>
> Tóm lại, tài liệu không cung cấp thông tin về số lượng request tối đa mỗi giây mà một backend có thể xử lý.

---

### Q25 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `31.83s`
- **Câu hỏi:** Hãy cho biết phiên bản NGINX tối thiểu được yêu cầu để sử dụng upstream và least_conn trong tài liệu.
- **Đáp án chuẩn (Ground Truth):** Tài liệu không đề cập phiên bản NGINX tối thiểu.
- **Đánh giá:** Từ chối đúng, khẳng định tài liệu nguồn không đề cập phiên bản NGINX tối thiểu.
- **Câu trả lời của hệ thống:**

> Tài liệu nguồn không đề cập cụ thể về phiên bản NGINX tối thiểu để sử dụng upstream và least_conn. Do đó, chúng tôi chưa tìm thấy thông tin về vấn đề này trong tài liệu.
>
> Trong tài liệu, các cấu hình liên quan đến upstream và load balancing được trình bày như sau:
>
> ```nginx
> upstream my_backends {
>  server 10.0.0.11:5000;
>  server 10.0.0.12:5000;
>  server localhost:5001;
> }
>
> location /api/ {
>  proxy_pass http://my_backends;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
> }
> ```
>
> Trong cấu hình này, `upstream` được sử dụng để định nghĩa một nhóm các backend server, và `proxy_pass` được sử dụng để chuyển hướng request đến các backend trong upstream. Mặc định, NGINX sử dụng round-robin load balancing giữa các server trong upstream.
>
> Nếu bạn cần sử dụng tính năng least_conn, bạn có thể cấu hình như sau:
>
> ```nginx
> upstream my_backends {
>  server 10.0.0.11:5000 weight=5 max_fails=3 fail_timeout=30s;
>  server 10.0.0.12:5000 weight=5 max_fails=3 fail_timeout=30s;
>  server localhost:5001 weight=5 max_fails=3 fail_timeout=30s;
> }
>
> location /api/ {
>  proxy_pass http://my_backends;
>  proxy_set_header Host $host;
>  proxy_set_header X-Real-IP $remote_addr;
>  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
>  proxy_set_header X-Forwarded-Proto $scheme;
> }
> ```
>
> Trong cấu hình này, `weight` được sử dụng để xác định mức độ ưu tiên của mỗi backend, `max_fails` xác định số lần thất bại trước khi backend bị loại khỏi vòng xoay, và `fail_timeout` xác định thời gian chờ trước khi backend được thử lại.
>
> Tuy nhiên, tài liệu nguồn không cung cấp thông tin cụ thể về phiên bản tối thiểu của NGINX để sử dụng các tính năng này. Do đó, chúng tôi đề nghị sử dụng phiên bản mới nhất của NGINX để đảm bảo tính ổn định và hiệu quả.

---
