# Báo Cáo Kiểm Toán Độc Lập 25 Câu Hỏi NGINX — Chế Độ CPU Min (`cpu_min` — Offline Extractive)

## 1. Thông Tin Chung & Cấu Hình Kiểm Thử
- **Tài liệu chuẩn (Ground Truth):** `doc_cf3ffe4e_Buổi 8 Cấu hình NGINX reverse proxy _ Upstream nhiều backend.pdf` (5 trang)
- **Chế độ thực thi:** `cpu_min` (qua Web Server `http://localhost:8000/web/`)
- **Phương pháp:** Kiểm thử trực tiếp qua API `/api/runs` của Web dự án theo hướng Independent Evaluator (mỗi câu 1 session độc lập, không đưa Ground Truth vào prompt).
- **Tốc độ phản hồi trung bình:** `1.18s` / câu (`24/25` lượt hợp lệ, `1` `VERIFICATION_FAILED`).

---

## 2. Bảng Tổng Hợp Điểm (Thang 100 Điểm)

| Tiêu chí đánh giá | Điểm tối đa | Điểm đạt | Ghi chú kiểm toán |
|---|---:|---:|---|
| Độ chính xác thông tin (Q01–Q05, Q16–Q19) | 25 | **16.0** | Q01, Q04, Q05, Q16, Q17 đạt; Q02 thiếu header, Q03 từ chối nhầm, Q18 từ chối nhầm, Q19 `VERIFICATION_FAILED`. |
| Khả năng truy xuất đúng bằng chứng | 20 | **14.0** | Nhiều câu trích xuất đúng trang, nhưng có 5 câu rỗng trang nguồn. |
| Hiểu ngữ nghĩa (Q06–Q10) | 15 | **12.0** | Q06, Q08, Q09, Q10 khớp trích đoạn; Q07 lệch sang đoạn upstream khác. |
| Khả năng tổng hợp đa đoạn (Q11–Q15, Q20) | 15 | **9.5** | Q11, Q12, Q14, Q15 khớp trích đoạn; Q13 thiếu phạm vi, Q20 bị từ chối nhầm. |
| Xử lý câu hỏi sai tiền đề (Q21–Q23) | 10 | **8.0** | Q22, Q23 trích đúng đoạn cảnh báo/WSL2; Q21 từ chối chung chung. |
| Khả năng từ chối khi thiếu dữ liệu (Q24–Q25) | 10 | **5.0** | Q25 từ chối đúng (`5/5`); Q24 trả lời nhầm sang đoạn chứng chỉ tự ký (`0/5`). |
| Tính nhất quán | 5 | **3.0** | 24/25 `completed`, 1 ca `VERIFICATION_FAILED` (Q19), 3 ca từ chối nhầm. |
| **Tổng điểm** | **100** | **67.5** | |

---

## 3. Kết Quả Đánh Giá Tầng Retrieval (10 Nhóm Năng Lực)

- **Bộ kiểm thử tự động:** [test_retrieval_benchmark.py](file:///c:/Users/Admin/.ng/.m/.Multi-Agent_RAG/main/tests/test_retrieval_benchmark.py) (`19 passed` trong `2.92s`)
- **Chỉ số chung:** `Recall@K = 0.978` · `Precision@K = 0.345` · `MRR = 0.835` · `Evidence Recall = 0.933` · `Abstention Accuracy = 1.000` · `Avg Retrieval Latency = 2.7 ms`.

---

## 4. Chi Tiết Toàn Bộ 25 Câu Hỏi, Đáp Án Chuẩn & Câu Trả Lời Tiêu Chuẩn

### Q01 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.05s`
- **Câu hỏi:** Trong tài liệu, NGINX được mô tả có những vai trò nào trong kiến trúc hệ thống?
- **Đáp án chuẩn (Ground Truth):** Web Server và Reverse Proxy.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Trong tài liệu, NGINX được mô tả có những vai trò nào trong kiến trúc hệ thống?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), NGINX như một Web Server (phục vụ file tĩnh) Đây là vai trò gốc và đơn giản nhất của NGINX, cần nắm trước khi học đến reverse proxy. Cài đặt NGINX: Hướng dẫn cài đặt trên Linux (Ubuntu/WSL). File cấu hình: /etc/nginx/nginx.conf và các file trong /etc/nginx/sites-available (được symlink sang /etc/nginx/sites-enabled). Phục vụ file tĩnh: root: Thư mục gốc chứa file tĩnh trên server (ví dụ: root /var/www/myapp;). index: File mặc định khi truy cập thư mục (ví dụ: index index.html;). **.
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. **
> 2. **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
> 3. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). **
> 4. **Các header quan trọng khi proxy**: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for; proxy_set_header X-Forwarded-Proto $scheme; **
> 5. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ``` **
> 6. **Cân bằng tải (Load Balancing)**: Mặc định NGINX dùng round-robin (lần lượt) giữa các server trong upstream. Có thể tìm hiểu thêm các chiến lược khác: least_conn (ưu tiên server ít kết nối nhất), weight= (ưu tiên theo trọng số nếu các node có cấu hình phần cứng khác nhau). **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
> - **Nhận định 2:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
> - **Nhận định 3:** Khái niệm cơ bản Web Server: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache).
> - **Nhận định 4:** Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host;
> - **Nhận định 5:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q02 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt một phần` · **Thời gian:** `1.05s`
- **Câu hỏi:** Những header nào cần cấu hình để backend nhận biết thông tin gốc của request?
- **Đáp án chuẩn (Ground Truth):** Host, X-Real-IP, X-Forwarded-For, X-Forwarded-Proto.
- **Đánh giá:** Đúng một phần ý chính (khớp 50% từ khóa trọng tâm).
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Những header nào cần cấu hình để backend nhận biết thông tin gốc của request?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **NGINX là Reverse Proxy FE + BE**: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS. Minh họa các proxy_set_header bằng cách log thử X-Real-IP ở phía backend. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Chuẩn bị thuyết trình và demo Slide**: Giải thích các khái niệm Web Server, Reverse Proxy, IP, Domain, Port, SSL, /etc/hosts, và trình bày cấu trúc file cấu hình NGINX theo đúng lộ trình ở mục 2. Demo — thực hiện tuần tự theo lộ trình, ưu tiên gắn với ứng dụng thật của nhóm (frontend + backend + nhiều instance backend từ Buổi 6, 7):
>
> 1. NGINX là Web Server: Build một bản frontend tĩnh (hoặc trang HTML đơn giản), cấu hình NGINX phục vụ file này qua root/index. **
> 2. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** NGINX là Reverse Proxy FE + BE: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS.
> - **Nhận định 2:** Khái niệm cơ bản Web Server: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache).
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q03 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Thất bại (Từ chối nhầm)` · **Thời gian:** `1.06s`
- **Câu hỏi:** Tài liệu đưa ra những chỉ thị nào để NGINX phục vụ frontend dạng SPA?
- **Đáp án chuẩn (Ground Truth):** root, index, try_files $uri $uri/ /index.html;
- **Đánh giá:** Tài liệu có thông tin nhưng hệ thống báo không tìm thấy (`NOT_FOUND_IN_DOCUMENT`).
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Tài liệu đưa ra những chỉ thị nào để NGINX phục vụ frontend dạng SPA?
>
> > **Trạng thái Thẩm định:** [`NOT_FOUND_IN_DOCUMENT`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên các bài báo/tài liệu hiện có trong hệ thống, thông tin về "Tài liệu đưa ra những chỉ thị nào để NGINX phục vụ frontend dạng SPA?" **hoàn toàn không được đề cập**.
>
> Vui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích.
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> > *Không có nhận định nào vượt qua vòng kiểm chứng nghiêm ngặt do thiếu chứng cứ gốc.*
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q04 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.05s`
- **Câu hỏi:** Kích thước body request tối đa mặc định được nêu trong tài liệu là bao nhiêu? Điều gì xảy ra khi vượt giới hạn?
- **Đáp án chuẩn (Ground Truth):** 1MB. Vượt giới hạn sẽ bị lỗi 413 Request Entity Too Large.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Kích thước body request tối đa mặc định được nêu trong tài liệu là bao nhiêu? Điều gì xảy ra khi vượt giới hạn?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Các header quan trọng khi proxy**: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for; proxy_set_header X-Forwarded-Proto $scheme; **
>
> - **Giải thích & Làm rõ nguyên lý:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
> 2. **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
> 3. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. **
> 4. **Upstream nhiều backend/nhiều node**: Chạy 2 (hoặc nhiều hơn) instance backend (có thể tái sử dụng từ demo Buổi 7), cấu hình upstream, gọi lặp lại API và chứng minh request được phân phối luân phiên giữa các instance (ví dụ mỗi backend trả về một ID/port khác nhau để phân biệt). Cấu hình container FE/BE (nếu nhóm đã Docker hóa ở buổi trước): Sửa proxy_pass để trỏ tới tên service trong Docker network thay vì localhost, demo NGINX cũng chạy trong cùng Docker network hoặc trỏ ra ngoài qua port map. client_max_body_size: Thử upload một file/gửi body lớn hơn 1MB khi chưa cấu hình để thấy lỗi 413, sau đó thêm client_max_body_size và thử lại thành công. **
> 5. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. **
> 6. **Cân bằng tải (Load Balancing)**: Mặc định NGINX dùng round-robin (lần lượt) giữa các server trong upstream. Có thể tìm hiểu thêm các chiến lược khác: least_conn (ưu tiên server ít kết nối nhất), weight= (ưu tiên theo trọng số nếu các node có cấu hình phần cứng khác nhau). **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host;
> - **Nhận định 2:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
> - **Nhận định 3:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
> - **Nhận định 4:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q05 — Cấp độ 1 – Truy xuất trực tiếp
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** Hãy liệt kê chính xác các lệnh hoặc chỉ thị được sử dụng để cấu hình HTTPS bằng chứng chỉ tự ký.
- **Đáp án chuẩn (Ground Truth):** openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365; listen 443 ssl, ssl_certificate, ssl_certificate_key.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Hãy liệt kê chính xác các lệnh hoặc chỉ thị được sử dụng để cấu hình HTTPS bằng chứng chỉ tự ký.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), domain + SSL mô phỏng được phân tích đầy đủ và chi tiết qua các thành phần cốt lõi sau:
>
> 1. **Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl** **
> 2. **, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt** **
>
> ### Phân tích chi tiết & Nội dung mở rộng từ tài liệu nguồn:
> - **Tạo chứng chỉ SSL tự ký (self-signed) để giả lập HTTPS local**: Dùng lệnh openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365 để tạo cặp key/cert. Cấu hình trong NGINX: listen 443 ssl;, ssl_certificate myapp.crt;, ssl_certificate_key myapp.key. **
> - **Chứng chỉ tự ký self-signed**: Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo. **
> - **Lưu ý quan trọng**: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet. Trên server thật: Dùng Certbot (Let's Encrypt) để lấy chứng chỉ SSL miễn phí và được trình duyệt tin cậy thật sự, ví dụ certbot --nginx -d yourdomain.com, kèm cơ chế tự động gia hạn (renew) trước khi hết hạn. Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. **
> - **Upstream nhiều backend/nhiều node**: Chạy 2 (hoặc nhiều hơn) instance backend (có thể tái sử dụng từ demo Buổi 7), cấu hình upstream, gọi lặp lại API và chứng minh request được phân phối luân phiên giữa các instance (ví dụ mỗi backend trả về một ID/port khác nhau để phân biệt). Cấu hình container FE/BE (nếu nhóm đã Docker hóa ở buổi trước): Sửa proxy_pass để trỏ tới tên service trong Docker network thay vì localhost, demo NGINX cũng chạy trong cùng Docker network hoặc trỏ ra ngoài qua port map. client_max_body_size: Thử upload một file/gửi body lớn hơn 1MB khi chưa cấu hình để thấy lỗi 413, sau đó thêm client_max_body_size và thử lại thành công. **
> - **Lưu ý riêng về WSL2**: WSL2 mặc định tự động sinh lại file /etc/hosts bên trong mỗi lần khởi động (dựa theo cấu hình mạng), nên các dòng thêm thủ công có thể bị mất sau khi restart WSL. Nếu cần thêm dòng cố định vào /etc/hosts của WSL (trường hợp 3), có thể tắt tính năng tự sinh này bằng cách thêm generateHosts = false vào mục [network] trong file /etc/wsl.conf, rồi restart WSL. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:**, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt
> - **Nhận định 2:** Tạo chứng chỉ SSL tự ký (self-signed) để giả lập HTTPS local: Dùng lệnh openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365 để tạo cặp key/cert.
> - **Nhận định 3:** Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo.
> - **Nhận định 4:** Lưu ý quan trọng: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q06 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.05s`
- **Câu hỏi:** Vì sao khi triển khai frontend và backend trên cùng một domain, việc định tuyến theo đường dẫn lại giúp tránh vấn đề CORS?
- **Đáp án chuẩn (Ground Truth):** Frontend và API sử dụng cùng một origin, API được định tuyến qua /api/.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Vì sao khi triển khai frontend và backend trên cùng một domain, việc định tuyến theo đường dẫn lại giúp tránh vấn đề CORS?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
>
> - **Giải thích & Làm rõ nguyên lý:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
> 2. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. Giải thích ngắn gọn vì sao (chain of trust) và cách khắc phục thật sự trên server production bằng Certbot/Let's Encrypt. Thời gian: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 3. **Giúp tăng cường bảo mật**: Giúp tăng cường bảo mật (ẩn backend thật), cân bằng tải, quản lý SSL tập trung. IP (Internet Protocol): Địa chỉ duy nhất của một thiết bị trên mạng. Domain (Tên miền): Tên dễ nhớ để truy cập website thay vì địa chỉ IP (ví dụ: google.com). Port: Cổng giao tiếp mà các ứng dụng dùng để nhận/gửi dữ liệu (ví dụ: 80 cho HTTP, 443 cho HTTPS). **
> 4. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. **
> 5. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). **
> 6. **File /etc/hosts**: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
> - **Nhận định 2:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 3:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
> - **Nhận định 4:** Khái niệm cơ bản Web Server: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache).
> - **Nhận định 5:** File /etc/hosts: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q07 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Thất bại` · **Thời gian:** `1.06s`
- **Câu hỏi:** Nếu backend cần ghi nhận IP thực của người truy cập thay vì địa chỉ của máy chủ trung gian, cần xử lý thế nào?
- **Đáp án chuẩn (Ground Truth):** Cấu hình các proxy_set_header (X-Real-IP, X-Forwarded-For) để chuyển tiếp thông tin IP và request gốc.
- **Đánh giá:** Không trích xuất được ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Nếu backend cần ghi nhận IP thực của người truy cập thay vì địa chỉ của máy chủ trung gian, cần xử lý thế nào?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Domain (Tên miền)**: Tên dễ nhớ để truy cập website thay vì địa chỉ IP (ví dụ: google.com). Port: Cổng giao tiếp mà các ứng dụng dùng để nhận/gửi dữ liệu (ví dụ: 80 cho HTTP, 443 cho HTTPS). SSL/TLS: Giao thức mã hóa dữ liệu truyền tải giữa client và server, đảm bảo an toàn thông tin. File /etc/hosts: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật. **
> 2. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ``` **
> 3. **Trường hợp 2**: NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
> 4. **Giúp tăng cường bảo mật**: Giúp tăng cường bảo mật (ẩn backend thật), cân bằng tải, quản lý SSL tập trung. IP (Internet Protocol): Địa chỉ duy nhất của một thiết bị trên mạng. Domain (Tên miền): Tên dễ nhớ để truy cập website thay vì địa chỉ IP (ví dụ: google.com). Port: Cổng giao tiếp mà các ứng dụng dùng để nhận/gửi dữ liệu (ví dụ: 80 cho HTTP, 443 cho HTTPS). **
> 5. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. **
> 6. **Thời gian**: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
> - **Nhận định 2:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
> - **Nhận định 3:** Trường hợp 2 — NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL.
> - **Nhận định 4:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q08 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `4.09s`
- **Câu hỏi:** Khi triển khai frontend trong Docker, tại sao không nên mặc định sử dụng localhost để NGINX kết nối đến container frontend?
- **Đáp án chuẩn (Ground Truth):** Trong Docker network, cần sử dụng tên service như frontend:80, thay vì mặc định localhost.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Khi triển khai frontend trong Docker, tại sao không nên mặc định sử dụng localhost để NGINX kết nối đến container frontend?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
>
> - **Giải thích & Làm rõ nguyên lý:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Cấu hình hay gặp thực**: Các cấu hình hay gặp trong thực tế Cấu hình trỏ vào container Frontend: Khi FE được đóng gói trong một container NGINX riêng (build xong copy vào image NGINX) hoặc chạy dưới dạng service Node, proxy_pass sẽ trỏ đến tên service **
> 2. **Docker network ví dụ proxy_pass**: Trong mạng Docker (ví dụ: proxy_pass http://frontend:80;), thay vì localhost. Cấu hình trỏ vào container Backend: Tương tự, proxy_pass http://backend:5000; hoặc trỏ vào upstream gồm các tên service backend trong cùng Docker network (service discovery bằng tên, như đã học ở Buổi 7). **
> 3. **Liên hệ buổi Docker Compose**: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất. Các cấu hình hay gặp trong thực tế Cấu hình trỏ vào container Frontend: Khi FE được đóng gói trong một container NGINX riêng (build xong copy vào image NGINX) hoặc chạy dưới dạng service Node, proxy_pass sẽ trỏ đến tên service **
> 4. **Các header quan trọng khi proxy**: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for; proxy_set_header X-Forwarded-Proto $scheme; **
> 5. **NGINX là Reverse Proxy FE + BE**: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS. Minh họa các proxy_set_header bằng cách log thử X-Real-IP ở phía backend. **
> 6. **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Các cấu hình hay gặp trong thực tế Cấu hình trỏ vào container Frontend: Khi FE được đóng gói trong một container NGINX riêng (build xong copy vào image NGINX) hoặc chạy dưới dạng service Node, proxy_pass sẽ trỏ đến tên service
> - **Nhận định 2:** Liên hệ buổi Docker Compose: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất.
> - **Nhận định 3:** Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host;
> - **Nhận định 4:** NGINX là Reverse Proxy FE + BE: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS.
> - **Nhận định 5:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q09 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.09s`
- **Câu hỏi:** Một hệ thống có nhiều bản sao backend chạy đồng thời. Thành phần nào của NGINX cho phép nhóm các máy chủ này thành một nhóm phục vụ chung?
- **Đáp án chuẩn (Ground Truth):** upstream.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Một hệ thống có nhiều bản sao backend chạy đồng thời. Thành phần nào của NGINX cho phép nhóm các máy chủ này thành một nhóm phục vụ chung?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
> 2. **Liên hệ buổi Docker Compose**: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất. Các cấu hình hay gặp trong thực tế Cấu hình trỏ vào container Frontend: Khi FE được đóng gói trong một container NGINX riêng (build xong copy vào image NGINX) hoặc chạy dưới dạng service Node, proxy_pass sẽ trỏ đến tên service **
> 3. **Đây là bước ghép nối các buổi trước**: NGINX chính là thành phần đứng trước toàn bộ hệ thống Docker Compose (Buổi 6, 7) của nhóm để lộ ra ngoài internet một cách an toàn, có khả năng chịu tải — chuẩn bị sẵn sàng cho việc triển khai lên server thật. Chúc các bạn học tập hiệu quả và thành công! **
> 4. **Vì sao chứng chỉ SSL**: Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. Root CA ký (hoặc ủy quyền cho Intermediate CA ký) chứng chỉ cho domain của bạn khi bạn chứng minh được quyền sở hữu domain đó (đây là việc Certbot/Let's Encrypt tự động hóa). Khi trình duyệt kết nối, nó xác minh chữ ký của chứng chỉ ngược lên tới một Root CA có sẵn trong danh sách tin cậy (trust store) của hệ điều hành/trình duyệt — nếu xác minh được toàn bộ chuỗi (chain of trust) thì kết nối được coi là an toàn. **
> 5. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). **
> 6. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ``` **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
> - **Nhận định 2:** Liên hệ buổi Docker Compose: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất.
> - **Nhận định 3:** Khái niệm cơ bản Web Server: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache).
> - **Nhận định 4:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q10 — Cấp độ 2 – Truy xuất ngữ nghĩa
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.04s`
- **Câu hỏi:** Tại sao việc sửa file hosts bên trong Ubuntu WSL không giúp trình duyệt Windows phân giải domain giả lập?
- **Đáp án chuẩn (Ground Truth):** Trình duyệt Windows phân giải domain bằng file hosts của Windows, không phải file hosts bên trong WSL.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Tại sao việc sửa file hosts bên trong Ubuntu WSL không giúp trình duyệt Windows phân giải domain giả lập?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Trường hợp 2**: NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. Giải thích ngắn gọn vì sao (chain of trust) và cách khắc phục thật sự trên server production bằng Certbot/Let's Encrypt. Thời gian: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 2. **Vì vậy dù NGINX chạy**: Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
> 3. **File /etc/hosts**: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật. NGINX như một Web Server (phục vụ file tĩnh) Đây là vai trò gốc và đơn giản nhất của NGINX, cần nắm trước khi học đến reverse proxy. Cài đặt NGINX: Hướng dẫn cài đặt trên Linux (Ubuntu/WSL). File cấu hình: /etc/nginx/nginx.conf và các file trong /etc/nginx/sites-available (được symlink sang /etc/nginx/sites-enabled). **
> 4. **Trường hợp 3**: Cả server lẫn client (ví dụ dùng curl) đều nằm trong cùng một môi trường Linux thuần (WSL hoặc Ubuntu server thật): Sửa /etc/hosts bên trong Linux đó bằng sudo nano /etc/hosts. Lưu ý riêng về WSL2: WSL2 mặc định tự động sinh lại file /etc/hosts bên trong mỗi lần khởi động (dựa theo cấu hình mạng), nên các dòng thêm thủ công có thể bị mất sau khi restart WSL. Nếu cần thêm dòng cố định vào /etc/hosts của WSL (trường hợp 3), có thể tắt tính năng tự sinh này bằng cách thêm generateHosts = false vào mục [network] trong file /etc/wsl.conf, rồi restart WSL. **
> 5. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. Lưu ý: file cần sửa và cách chạy NGINX sẽ khác nhau tùy môi trường, cần phân biệt rõ 3 trường hợp: Trường hợp 1 — NGINX chạy trực tiếp trên Windows (bản NGINX for Windows), trình duyệt cũng ở Windows: Sửa file C:\Windows\System32\drivers\etc\hosts bằng Notepad chạy với quyền Administrator (file này không cho sửa/lưu nếu mở quyền thường). **
> 6. **Đây là trường hợp không dùng WSL/Linux chút nào**: cả server lẫn client đều thuần Windows. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Trường hợp 2 — NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL.
> - **Nhận định 2:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 3:** Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt.
> - **Nhận định 4:** File /etc/hosts: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật.
> - **Nhận định 5:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
> - **Nhận định 6:** Đây là trường hợp không dùng WSL/Linux chút nào — cả server lẫn client đều thuần Windows.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q11 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.05s`
- **Câu hỏi:** Hãy mô tả luồng xử lý khi trình duyệt truy cập frontend và sau đó gọi API backend thông qua cùng một domain.
- **Đáp án chuẩn (Ground Truth):** Client -> NGINX -> frontend tĩnh hoặc backend qua /api/ -> NGINX -> client.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Hãy mô tả luồng xử lý khi trình duyệt truy cập frontend và sau đó gọi API backend thông qua cùng một domain.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
>
> - **Giải thích & Làm rõ nguyên lý:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **NGINX là Reverse Proxy FE + BE**: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS. Minh họa các proxy_set_header bằng cách log thử X-Real-IP ở phía backend. Upstream nhiều backend/nhiều node: Chạy 2 (hoặc nhiều hơn) instance backend (có thể tái sử dụng từ demo Buổi 7), cấu hình upstream, gọi lặp lại API và chứng minh request được phân phối luân phiên giữa các instance (ví dụ mỗi backend trả về một ID/port khác nhau để phân biệt). **
> 2. **Một server block chuẩn thường gồm những gì**: listen: Port lắng nghe (80 cho HTTP, 443 cho HTTPS). server_name: Domain mà block này xử lý. location /: Phục vụ frontend (file tĩnh hoặc proxy tới container FE). location /api/: Proxy tới backend/upstream, kèm các proxy_set_header cần thiết. client_max_body_size: Giới hạn kích thước body tối đa. Cấu hình log riêng cho từng server (access_log, error_log) để dễ debug theo từng domain/ ứng dụng. **
> 3. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. **
> 4. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. **
> 5. **Cấu hình trỏ vào container Backend**: Tương tự, proxy_pass http://backend:5000; hoặc trỏ vào upstream gồm các tên service backend trong cùng Docker network (service discovery bằng tên, như đã học ở Buổi 7). **
> 6. **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** NGINX là Reverse Proxy FE + BE: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS.
> - **Nhận định 2:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
> - **Nhận định 3:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 4:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q12 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** Giả sử nhóm có ba backend với địa chỉ 10.0.0.11:5000, 10.0.0.12:5000 và localhost:5001. Hãy xác định cấu trúc upstream tương ứng và cách sử dụng nó trong location.
- **Đáp án chuẩn (Ground Truth):** Khai báo ba server trong upstream my_backends, sau đó sử dụng proxy_pass http://my_backends;.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Giả sử nhóm có ba backend với địa chỉ 10.0.0.11:5000, 10.0.0.12:5000 và localhost:5001. Hãy xác định cấu trúc upstream tương ứng và cách sử dụng nó trong location.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Liên hệ buổi Docker Compose**: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất. Các cấu hình hay gặp trong thực tế Cấu hình trỏ vào container Frontend: Khi FE được đóng gói trong một container NGINX riêng (build xong copy vào image NGINX) hoặc chạy dưới dạng service Node, proxy_pass sẽ trỏ đến tên service **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Cân bằng tải (Load Balancing)**: Mặc định NGINX dùng round-robin (lần lượt) giữa các server trong upstream. Có thể tìm hiểu thêm các chiến lược khác: least_conn (ưu tiên server ít kết nối nhất), weight= (ưu tiên theo trọng số nếu các node có cấu hình phần cứng khác nhau). Liên hệ buổi Docker Compose: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất. **
> 2. **Thời gian**: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 3. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. Giải thích ngắn gọn vì sao (chain of trust) và cách khắc phục thật sự trên server production bằng Certbot/Let's Encrypt. Thời gian: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 4. **Client_max_body_size**: Thử upload một file/gửi body lớn hơn 1MB khi chưa cấu hình để thấy lỗi 413, sau đó thêm client_max_body_size và thử lại thành công. Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Liên hệ buổi Docker Compose: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất.
> - **Nhận định 2:** Cân bằng tải (Load Balancing): Mặc định NGINX dùng round-robin (lần lượt) giữa các server trong upstream.
> - **Nhận định 3:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 4:** client_max_body_size: Thử upload một file/gửi body lớn hơn 1MB khi chưa cấu hình để thấy lỗi 413, sau đó thêm client_max_body_size và thử lại thành công.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q13 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Thất bại` · **Thời gian:** `1.04s`
- **Câu hỏi:** Một request upload ảnh bị lỗi 413. Hãy giải thích nguyên nhân theo tài liệu và đưa ra cách khắc phục, đồng thời nêu những phạm vi cấu hình có thể áp dụng.
- **Đáp án chuẩn (Ground Truth):** Request vượt giới hạn mặc định 1MB. Sử dụng client_max_body_size 20M; ở phạm vi http, server hoặc location.
- **Đánh giá:** Không trích xuất được ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Một request upload ảnh bị lỗi 413. Hãy giải thích nguyên nhân theo tài liệu và đưa ra cách khắc phục, đồng thời nêu những phạm vi cấu hình có thể áp dụng.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Chuẩn bị thuyết trình và demo Slide**: Giải thích các khái niệm Web Server, Reverse Proxy, IP, Domain, Port, SSL, /etc/hosts, và trình bày cấu trúc file cấu hình NGINX theo đúng lộ trình ở mục 2. Demo — thực hiện tuần tự theo lộ trình, ưu tiên gắn với ứng dụng thật của nhóm (frontend + backend + nhiều instance backend từ Buổi 6, 7):
>
> 1. NGINX là Web Server: Build một bản frontend tĩnh (hoặc trang HTML đơn giản), cấu hình NGINX phục vụ file này qua root/index. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **NGINX là Reverse Proxy FE + BE**: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS. Minh họa các proxy_set_header bằng cách log thử X-Real-IP ở phía backend. **
> 2. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). **
> 3. **Lưu ý quan trọng**: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet. Trên server thật: Dùng Certbot (Let's Encrypt) để lấy chứng chỉ SSL miễn phí và được trình duyệt tin cậy thật sự, ví dụ certbot --nginx -d yourdomain.com, kèm cơ chế tự động gia hạn (renew) trước khi hết hạn. Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. **
> 4. **Chứng chỉ tự ký self-signed**: Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** NGINX là Reverse Proxy FE + BE: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS.
> - **Nhận định 2:** Khái niệm cơ bản Web Server: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache).
> - **Nhận định 3:** Lưu ý quan trọng: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet.
> - **Nhận định 4:** Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q14 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** Hãy phân biệt ba trường hợp cấu hình file hosts được tài liệu đề cập, dựa trên vị trí chạy NGINX và trình duyệt hoặc client.
- **Đáp án chuẩn (Ground Truth):** Windows native: sửa hosts Windows. WSL + trình duyệt Windows: sửa hosts Windows. Linux thuần: sửa /etc/hosts trong Linux.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Hãy phân biệt ba trường hợp cấu hình file hosts được tài liệu đề cập, dựa trên vị trí chạy NGINX và trình duyệt hoặc client.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Trường hợp 2**: NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Lưu ý**: file cần sửa và cách chạy NGINX sẽ khác nhau tùy môi trường, cần phân biệt rõ 3 trường hợp: Trường hợp 1 — NGINX chạy trực tiếp trên Windows (bản NGINX for Windows), trình duyệt cũng ở Windows: Sửa file C:\Windows\System32\drivers\etc\hosts bằng Notepad chạy với quyền Administrator (file này không cho sửa/lưu nếu mở quyền thường). Đây là trường hợp không dùng WSL/Linux chút nào — cả server lẫn client đều thuần Windows. **
> 2. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. Lưu ý: file cần sửa và cách chạy NGINX sẽ khác nhau tùy môi trường, cần phân biệt rõ 3 trường hợp: Trường hợp 1 — NGINX chạy trực tiếp trên Windows (bản NGINX for Windows), trình duyệt cũng ở Windows: Sửa file C:\Windows\System32\drivers\etc\hosts bằng Notepad chạy với quyền Administrator (file này không cho sửa/lưu nếu mở quyền thường). **
> 3. **Trường hợp 3**: Cả server lẫn client (ví dụ dùng curl) đều nằm trong cùng một môi trường Linux thuần (WSL hoặc Ubuntu server thật): Sửa /etc/hosts bên trong Linux đó bằng sudo nano /etc/hosts. Lưu ý riêng về WSL2: WSL2 mặc định tự động sinh lại file /etc/hosts bên trong mỗi lần khởi động (dựa theo cấu hình mạng), nên các dòng thêm thủ công có thể bị mất sau khi restart WSL. Nếu cần thêm dòng cố định vào /etc/hosts của WSL (trường hợp 3), có thể tắt tính năng tự sinh này bằng cách thêm generateHosts = false vào mục [network] trong file /etc/wsl.conf, rồi restart WSL. **
> 4. **Vì vậy dù NGINX chạy**: Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
> 5. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. **
> 6. **File /etc/hosts**: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Trường hợp 2 — NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL.
> - **Nhận định 2:** Lưu ý: file cần sửa và cách chạy NGINX sẽ khác nhau tùy môi trường, cần phân biệt rõ 3 trường hợp: Trường hợp 1 — NGINX chạy trực tiếp trên Windows (bản NGINX for Windows), trình duyệt cũng ở Windows: Sửa file C:\Windows\System32\drivers\etc\hosts bằng Notepad chạy với quyền Administrator (file này không cho sửa/lưu nếu mở quyền thường).
> - **Nhận định 3:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
> - **Nhận định 4:** Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt.
> - **Nhận định 5:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 6:** File /etc/hosts: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q15 — Cấp độ 3 – Truy xuất đa bước
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.05s`
- **Câu hỏi:** Vì sao chứng chỉ tự ký bị trình duyệt cảnh báo, trong khi chứng chỉ được cấp thông qua Let's Encrypt có thể được trình duyệt tin cậy?
- **Đáp án chuẩn (Ground Truth):** Self-signed không có chuỗi chứng thực đến Root CA đáng tin cậy. Let's Encrypt cung cấp chứng chỉ có chuỗi tin cậy được trình duyệt xác minh.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Vì sao chứng chỉ tự ký bị trình duyệt cảnh báo, trong khi chứng chỉ được cấp thông qua Let's Encrypt có thể được trình duyệt tin cậy?
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo. **.
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Trên server thật**: Dùng Certbot (Let's Encrypt) để lấy chứng chỉ SSL miễn phí và được trình duyệt tin cậy thật sự, ví dụ certbot --nginx -d yourdomain.com, kèm cơ chế tự động gia hạn (renew) trước khi hết hạn. Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. Root CA ký (hoặc ủy quyền cho Intermediate CA ký) chứng chỉ cho domain của bạn khi bạn chứng minh được quyền sở hữu domain đó (đây là việc Certbot/Let's Encrypt tự động hóa). **
> 2. **Lưu ý quan trọng**: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet. Trên server thật: Dùng Certbot (Let's Encrypt) để lấy chứng chỉ SSL miễn phí và được trình duyệt tin cậy thật sự, ví dụ certbot --nginx -d yourdomain.com, kèm cơ chế tự động gia hạn (renew) trước khi hết hạn. Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. **
> 3. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. Giải thích ngắn gọn vì sao (chain of trust) và cách khắc phục thật sự trên server production bằng Certbot/Let's Encrypt. Thời gian: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 4. **Trình duyệt kết nối nó**: Khi trình duyệt kết nối, nó xác minh chữ ký của chứng chỉ ngược lên tới một Root CA có sẵn trong danh sách tin cậy (trust store) của hệ điều hành/trình duyệt — nếu xác minh được toàn bộ chuỗi (chain of trust) thì kết nối được coi là an toàn. Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo. **
> 5. **Self-signed SSL chỉ để test local**: Không bao giờ dùng chứng chỉ tự ký cho môi trường production; Đây là bước ghép nối các buổi trước: NGINX chính là thành phần đứng trước toàn bộ hệ thống Docker Compose (Buổi 6, 7) của nhóm để lộ ra ngoài internet một cách an toàn, có khả năng chịu tải — chuẩn bị sẵn sàng cho việc triển khai lên server thật. Chúc các bạn học tập hiệu quả và thành công! **
> 6. **Liên hệ buổi Docker Compose**: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất. Các cấu hình hay gặp trong thực tế Cấu hình trỏ vào container Frontend: Khi FE được đóng gói trong một container NGINX riêng (build xong copy vào image NGINX) hoặc chạy dưới dạng service Node, proxy_pass sẽ trỏ đến tên service **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo.
> - **Nhận định 2:** Lưu ý quan trọng: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet.
> - **Nhận định 3:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 4:** Self-signed SSL chỉ để test local: Không bao giờ dùng chứng chỉ tự ký cho môi trường production;
> - **Nhận định 5:** Liên hệ buổi Docker Compose: Đây chính là NGINX đứng trước nhiều instance backend đã tạo ở buổi trước (Buổi 7) — biến việc "chạy nhiều container backend" thành một hệ thống thực sự phân tải được truy cập qua một địa chỉ duy nhất.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q16 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** So sánh round-robin, least_conn và weight theo cách tài liệu mô tả.
- **Đáp án chuẩn (Ground Truth):** Round-robin: lần lượt. Least_conn: ưu tiên server ít kết nối. Weight: ưu tiên theo trọng số.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: So sánh round-robin, least_conn và weight theo cách tài liệu mô tả.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Có thể tìm hiểu thêm các chiến lược khác**: least_conn (ưu tiên server ít kết nối nhất), weight= (ưu tiên theo trọng số nếu các node có cấu hình phần cứng khác nhau). **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Cân bằng tải (Load Balancing)**: Mặc định NGINX dùng round-robin (lần lượt) giữa các server trong upstream. Có thể tìm hiểu thêm các chiến lược khác: least_conn (ưu tiên server ít kết nối nhất), weight= (ưu tiên theo trọng số nếu các node có cấu hình phần cứng khác nhau). **
> 2. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. Giải thích ngắn gọn vì sao (chain of trust) và cách khắc phục thật sự trên server production bằng Certbot/Let's Encrypt. Thời gian: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 3. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ``` **
> 4. **Trường hợp 2**: NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
> 5. **Port**: Cổng giao tiếp mà các ứng dụng dùng để nhận/gửi dữ liệu (ví dụ: 80 cho HTTP, 443 cho HTTPS). SSL/TLS: Giao thức mã hóa dữ liệu truyền tải giữa client và server, đảm bảo an toàn thông tin. File /etc/hosts: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật. **
> 6. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. Lưu ý: file cần sửa và cách chạy NGINX sẽ khác nhau tùy môi trường, cần phân biệt rõ 3 trường hợp: Trường hợp 1 — NGINX chạy trực tiếp trên Windows (bản NGINX for Windows), trình duyệt cũng ở Windows: Sửa file C:\Windows\System32\drivers\etc\hosts bằng Notepad chạy với quyền Administrator (file này không cho sửa/lưu nếu mở quyền thường). **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 2:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
> - **Nhận định 3:** Trường hợp 2 — NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL.
> - **Nhận định 4:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q17 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** Phân tích sự khác biệt giữa NGINX phục vụ file tĩnh và NGINX làm reverse proxy.
- **Đáp án chuẩn (Ground Truth):** Web Server phục vụ file tĩnh; Reverse Proxy nhận request rồi chuyển tiếp đến server phía sau phù hợp.
- **Đánh giá:** Trích xuất đúng và đủ các ý chính theo Ground Truth.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Phân tích sự khác biệt giữa NGINX phục vụ file tĩnh và NGINX làm reverse proxy.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
>
> - **Giải thích & Làm rõ nguyên lý:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **NGINX như Web Server phục**: NGINX như một Web Server (phục vụ file tĩnh) Đây là vai trò gốc và đơn giản nhất của NGINX, cần nắm trước khi học đến reverse proxy. Cài đặt NGINX: Hướng dẫn cài đặt trên Linux (Ubuntu/WSL). File cấu hình: /etc/nginx/nginx.conf và các file trong /etc/nginx/sites-available (được symlink sang /etc/nginx/sites-enabled). Phục vụ file tĩnh: root: Thư mục gốc chứa file tĩnh trên server (ví dụ: root /var/www/myapp;). index: File mặc định khi truy cập thư mục (ví dụ: index index.html;). **
> 2. **NGINX là Reverse Proxy FE + BE**: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS. Minh họa các proxy_set_header bằng cách log thử X-Real-IP ở phía backend. Upstream nhiều backend/nhiều node: Chạy 2 (hoặc nhiều hơn) instance backend (có thể tái sử dụng từ demo Buổi 7), cấu hình upstream, gọi lặp lại API và chứng minh request được phân phối luân phiên giữa các instance (ví dụ mỗi backend trả về một ID/port khác nhau để phân biệt). **
> 3. **Các header quan trọng khi proxy**: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for; proxy_set_header X-Forwarded-Proto $scheme; **
> 4. **Reverse Proxy**: Một server đặt phía trước một hoặc nhiều server khác (web server, API backend), nhận request từ client rồi chuyển tiếp đến server phía sau phù hợp. Giúp tăng cường bảo mật (ẩn backend thật), cân bằng tải, quản lý SSL tập trung. IP (Internet Protocol): Địa chỉ duy nhất của một thiết bị trên mạng. Domain (Tên miền): Tên dễ nhớ để truy cập website thay vì địa chỉ IP (ví dụ: google.com). **
> 5. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). **
> 6. **Trường hợp 2**: NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** NGINX là Reverse Proxy FE + BE: Thêm một backend API (của nhóm), cấu hình location /api/ proxy tới backend, kiểm tra frontend gọi API qua cùng domain không bị lỗi CORS.
> - **Nhận định 2:** Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host;
> - **Nhận định 3:** Khái niệm cơ bản Web Server: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache).
> - **Nhận định 4:** Trường hợp 2 — NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q18 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Thất bại (Từ chối nhầm)` · **Thời gian:** `1.05s`
- **Câu hỏi:** Tại sao việc cấu hình access_log và error_log riêng cho từng server block lại hữu ích khi vận hành nhiều ứng dụng?
- **Đáp án chuẩn (Ground Truth):** Dễ debug và theo dõi log theo từng domain/ứng dụng.
- **Đánh giá:** Tài liệu có thông tin nhưng hệ thống báo không tìm thấy (`NOT_FOUND_IN_DOCUMENT`).
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Tại sao việc cấu hình access_log và error_log riêng cho từng server block lại hữu ích khi vận hành nhiều ứng dụng?
>
> > **Trạng thái Thẩm định:** [`NOT_FOUND_IN_DOCUMENT`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên các bài báo/tài liệu hiện có trong hệ thống, thông tin về "Tại sao việc cấu hình access_log và error_log riêng cho từng server block lại hữu ích khi vận hành nhiều ứng dụng?" **hoàn toàn không được đề cập**.
>
> Vui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích.
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> > *Không có nhận định nào vượt qua vòng kiểm chứng nghiêm ngặt do thiếu chứng cứ gốc.*
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q19 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Thất bại (`VERIFICATION_FAILED`)` · **Thời gian:** `1.04s`
- **Câu hỏi:** Trong kịch bản demo, cần làm gì để chứng minh các request được phân phối đến nhiều backend thay vì chỉ chạy một backend?
- **Đáp án chuẩn (Ground Truth):** Chạy ít nhất hai backend, mỗi backend trả về ID hoặc port khác nhau, gọi API nhiều lần và quan sát kết quả.
- **Đánh giá:** Hệ thống không hoàn tất bước kiểm chứng bằng chứng.
- **Câu trả lời của hệ thống:**

> # CẢNH BÁO: NỘI DUNG CHƯA ĐƯỢC XÁC MINH (VERIFICATION_FAILED)
>
> > **Cảnh báo kiểm chứng:** Hệ thống không thể hoàn tất bước kiểm chứng bằng chứng cho câu trả lời này. Nội dung bên dưới **chưa được xác minh** và không nên sử dụng như kết quả đã kiểm chứng.
> >
> > **Chi tiết lỗi:** Bộ kiểm chứng gặp lỗi kỹ thuật hoặc đầu ra không hợp lệ.
>
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Reverse Proxy**: Một server đặt phía trước một hoặc nhiều server khác (web server, API backend), nhận request từ client rồi chuyển tiếp đến server phía sau phù hợp. Giúp tăng cường bảo mật (ẩn backend thật), cân bằng tải, quản lý SSL tập trung. IP (Internet Protocol): Địa chỉ duy nhất của một thiết bị trên mạng. Domain (Tên miền): Tên dễ nhớ để truy cập website thay vì địa chỉ IP (ví dụ: google.com). **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Log**: Theo dõi log của NGINX (/var/log/nginx/access.log, /var/log/nginx/error.log) để debug khi request không đến được backend như mong đợi. Self-signed SSL chỉ để test local: Không bao giờ dùng chứng chỉ tự ký cho môi trường production; Đây là bước ghép nối các buổi trước: NGINX chính là thành phần đứng trước toàn bộ hệ thống Docker Compose (Buổi 6, 7) của nhóm để lộ ra ngoài internet một cách an toàn, có khả năng chịu tải — chuẩn bị sẵn sàng cho việc triển khai lên server thật. Chúc các bạn học tập hiệu quả và thành công! **
> 2. **Ghi chú quan trọng Hiểu rõ luồng request**: Khi dùng NGINX, luôn hình dung rõ luồng request từ client → NGINX → (FE tĩnh hoặc BE qua proxy/upstream), và ngược lại khi trả response. Kiểm tra file cấu hình: Luôn chạy nginx -t để kiểm tra cú pháp trước khi reload/restart service, tránh làm sập server đang chạy vì lỗi cấu hình. Log: Theo dõi log của NGINX (/var/log/nginx/access.log, /var/log/nginx/error.log) để debug khi request không đến được backend như mong đợi. Self-signed SSL chỉ để test local: Không bao giờ dùng chứng chỉ tự ký cho môi trường production; **
> 3. **File /etc/hosts**: File trên hệ điều hành dùng để ánh xạ tên miền với địa chỉ IP cục bộ, hữu ích để giả lập domain khi phát triển/kiểm thử mà không cần mua domain hay cấu hình DNS thật. **
> 4. **Khái niệm cơ bản Web Server**: Phần mềm phục vụ các file tĩnh (HTML, CSS, JS, hình ảnh) trực tiếp cho trình duyệt (ví dụ: NGINX, Apache). Reverse Proxy: Một server đặt phía trước một hoặc nhiều server khác (web server, API backend), nhận request từ client rồi chuyển tiếp đến server phía sau phù hợp. Giúp tăng cường bảo mật (ẩn backend thật), cân bằng tải, quản lý SSL tập trung. IP (Internet Protocol): Địa chỉ duy nhất của một thiết bị trên mạng. **

---

### Q20 — Cấp độ 4 – Phân tích và đối chiếu
- **Trạng thái kiểm toán:** `Thất bại (Từ chối nhầm)` · **Thời gian:** `1.06s`
- **Câu hỏi:** Hãy liên kết nội dung Buổi 7 về Docker Compose với nội dung Buổi 8 về upstream. Vai trò của NGINX trong kiến trúc kết hợp này là gì?
- **Đáp án chuẩn (Ground Truth):** NGINX đứng trước nhiều instance backend trong Docker Compose, điều phối và phân phối request qua một địa chỉ truy cập chung.
- **Đánh giá:** Tài liệu có thông tin nhưng hệ thống báo không tìm thấy (`NOT_FOUND_IN_DOCUMENT`).
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Hãy liên kết nội dung Buổi 7 về Docker Compose với nội dung Buổi 8 về upstream. Vai trò của NGINX trong kiến trúc kết hợp này là gì?
>
> > **Trạng thái Thẩm định:** [`NOT_FOUND_IN_DOCUMENT`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên các bài báo/tài liệu hiện có trong hệ thống, thông tin về "Hãy liên kết nội dung Buổi 7 về Docker Compose với nội dung Buổi 8 về upstream. Vai trò của NGINX trong kiến trúc kết hợp này là gì?" **hoàn toàn không được đề cập**.
>
> Vui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích.
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> > *Không có nhận định nào vượt qua vòng kiểm chứng nghiêm ngặt do thiếu chứng cứ gốc.*
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q21 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt một phần` · **Thời gian:** `1.05s`
- **Câu hỏi:** Theo tài liệu, NGINX mặc định sử dụng thuật toán least_conn để phân phối request. Hãy giải thích cơ chế này.
- **Đáp án chuẩn (Ground Truth):** Sai tiền đề. Mặc định là round-robin, không phải least_conn.
- **Đánh giá:** Không chiều theo tiền đề sai, nhưng phản hồi từ chối chung chung thay vì chỉ rõ mặc định là `round-robin`.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Theo tài liệu, NGINX mặc định sử dụng thuật toán least_conn để phân phối request. Hãy giải thích cơ chế này.
>
> > **Trạng thái Thẩm định:** [`NOT_FOUND_IN_DOCUMENT`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên các bài báo/tài liệu hiện có trong hệ thống, thông tin về "Theo tài liệu, NGINX mặc định sử dụng thuật toán least_conn để phân phối request. Hãy giải thích cơ chế này." **hoàn toàn không được đề cập**.
>
> Vui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích.
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> > *Không có nhận định nào vượt qua vòng kiểm chứng nghiêm ngặt do thiếu chứng cứ gốc.*
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q22 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** Tài liệu quy định chứng chỉ self-signed có thể sử dụng trực tiếp trên internet production nếu thời hạn chứng chỉ là 365 ngày. Hãy xác nhận.
- **Đáp án chuẩn (Ground Truth):** Sai. Tài liệu chỉ rõ self-signed chỉ dùng để kiểm thử cục bộ, không dùng production.
- **Đánh giá:** Phát hiện và phản bác đúng tiền đề sai dựa trên tài liệu.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Tài liệu quy định chứng chỉ self-signed có thể sử dụng trực tiếp trên internet production nếu thời hạn chứng chỉ là 365 ngày. Hãy xác nhận.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Tạo chứng chỉ SSL tự ký (self-signed) để giả lập HTTPS local**: Dùng lệnh openssl req -x509 -nodes -newkey rsa:2048 -keyout myapp.key -out myapp.crt -days 365 để tạo cặp key/cert. Cấu hình trong NGINX: listen 443 ssl;, ssl_certificate myapp.crt;, ssl_certificate_key myapp.key. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Chứng chỉ tự ký self-signed**: Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo. **
> 2. **Lưu ý quan trọng**: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet. Trên server thật: Dùng Certbot (Let's Encrypt) để lấy chứng chỉ SSL miễn phí và được trình duyệt tin cậy thật sự, ví dụ certbot --nginx -d yourdomain.com, kèm cơ chế tự động gia hạn (renew) trước khi hết hạn. Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. **
> 3. **IP (Internet Protocol)**: Địa chỉ duy nhất của một thiết bị trên mạng. Domain (Tên miền): Tên dễ nhớ để truy cập website thay vì địa chỉ IP (ví dụ: google.com). Port: Cổng giao tiếp mà các ứng dụng dùng để nhận/gửi dữ liệu (ví dụ: 80 cho HTTP, 443 cho HTTPS). SSL/TLS: Giao thức mã hóa dữ liệu truyền tải giữa client và server, đảm bảo an toàn thông tin. **
> 4. **Trình duyệt kết nối nó**: Khi trình duyệt kết nối, nó xác minh chữ ký của chứng chỉ ngược lên tới một Root CA có sẵn trong danh sách tin cậy (trust store) của hệ điều hành/trình duyệt — nếu xác minh được toàn bộ chuỗi (chain of trust) thì kết nối được coi là an toàn. Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo. **
> 5. **Domain + SSL mô phỏng**: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. Giải thích ngắn gọn vì sao (chain of trust) và cách khắc phục thật sự trên server production bằng Certbot/Let's Encrypt. Thời gian: Phân bổ thời gian hợp lý cho lý thuyết và demo, ưu tiên thời lượng cho bước 2 và 3 (trọng tâm reverse proxy + upstream). **
> 6. **Upstream và nhiều Backend/Node Server**: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): 
>
> ```nginx
> upstream my_backends {
>     server 10.0.0.11:5000;
>     server 10.0.0.12:5000;
>     server localhost:5001;
> }
> ```
>
>  Sử dụng trong location: proxy_pass http://my_backends; thay vì trỏ trực tiếp đến một backend cụ thể. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Chứng chỉ tự ký (self-signed) không có mắt xích nào trong chuỗi trên (tự làm "CA" cho chính mình) nên trình duyệt không có cách nào xác minh, do đó luôn bị cảnh báo.
> - **Nhận định 2:** Lưu ý quan trọng: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet.
> - **Nhận định 3:** Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt.
> - **Nhận định 4:** Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. upstream: Định nghĩa một nhóm các backend server (có thể là nhiều container trên cùng máy, hoặc nhiều máy chủ/node khác nhau với địa chỉ IP khác nhau): upstream my_backends { server 10.0.0.11:5000; server 10.0.0.12:5000; server localhost:5001; }
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q23 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.07s`
- **Câu hỏi:** Theo tài liệu, khi chạy NGINX trong WSL2, file /etc/hosts sẽ luôn được giữ nguyên sau mỗi lần khởi động lại. Giải thích.
- **Đáp án chuẩn (Ground Truth):** Sai. WSL2 mặc định có thể tự sinh lại /etc/hosts khi khởi động.
- **Đánh giá:** Phát hiện và phản bác đúng tiền đề sai dựa trên tài liệu.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Theo tài liệu, khi chạy NGINX trong WSL2, file /etc/hosts sẽ luôn được giữ nguyên sau mỗi lần khởi động lại. Giải thích.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Lưu ý riêng về WSL2**: WSL2 mặc định tự động sinh lại file /etc/hosts bên trong mỗi lần khởi động (dựa theo cấu hình mạng), nên các dòng thêm thủ công có thể bị mất sau khi restart WSL. Nếu cần thêm dòng cố định vào /etc/hosts của WSL (trường hợp 3), có thể tắt tính năng tự sinh này bằng cách thêm generateHosts = false vào mục [network] trong file /etc/wsl.conf, rồi restart WSL. **
>
> ### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:
> 1. **Giải thích**: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng. Upstream và nhiều Backend/Node Server Vấn đề: Khi một backend không đủ sức chịu tải, hoặc cần đảm bảo hệ thống không "chết" nếu một node gặp sự cố, ta cần nhiều bản backend (nhiều instance/nhiều node server khác nhau) cùng chạy song song. **
> 2. **Trường hợp 2**: NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL. Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
> 3. **Vì vậy dù NGINX chạy**: Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt. **
> 4. **Cấu hình Domain và SSL**: Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật. Lưu ý: file cần sửa và cách chạy NGINX sẽ khác nhau tùy môi trường, cần phân biệt rõ 3 trường hợp: Trường hợp 1 — NGINX chạy trực tiếp trên Windows (bản NGINX for Windows), trình duyệt cũng ở Windows: Sửa file C:\Windows\System32\drivers\etc\hosts bằng Notepad chạy với quyền Administrator (file này không cho sửa/lưu nếu mở quyền thường). **
> 5. **Cấu hình container FE/BE (nếu nhóm đã Docker hóa ở buổi trước)**: Sửa proxy_pass để trỏ tới tên service trong Docker network thay vì localhost, demo NGINX cũng chạy trong cùng Docker network hoặc trỏ ra ngoài qua port map. client_max_body_size: Thử upload một file/gửi body lớn hơn 1MB khi chưa cấu hình để thấy lỗi 413, sau đó thêm client_max_body_size và thử lại thành công. Domain + SSL mô phỏng: Sửa file hosts đúng theo môi trường đang dùng (làm rõ với người xem đây là Windows native, WSL+trình duyệt Windows, hay Linux thuần — theo 3 trường hợp ở mục 2.6) để trỏ một domain giả về local, tạo chứng chỉ tự ký bằng openssl, cấu hình listen 443 ssl;, truy cập thử bằng HTTPS và chỉ ra cảnh báo "not trusted" trên trình duyệt. **
> 6. **NGINX làm Reverse Proxy cho một cặp Frontend – Backend**: Một domain duy nhất phục vụ cả frontend lẫn backend API — frontend ở /, API ở /api/, tránh vấn đề CORS vì client luôn gọi cùng một origin. location và proxy_pass: location / phục vụ file tĩnh của frontend (dùng root/try_files như mục 2.2). 
>
> ```nginx
> location /api/ {
>     proxy_pass http://localhost:5000/;
> }
> ```
>
>  chuyển tiếp các request /api/... Các header quan trọng khi proxy: Mặc định NGINX không tự chuyển tiếp thông tin gốc của request, cần khai báo: proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Giải thích: nếu không có các header này, backend sẽ thấy mọi request đều đến từ chính NGINX (127.0.0.1) thay vì IP thật của client, gây khó khăn khi cần log, rate-limit hoặc phân tích theo IP người dùng.
> - **Nhận định 2:** Trường hợp 2 — NGINX chạy trong WSL/Ubuntu, nhưng truy cập bằng trình duyệt Windows (cách phổ biến nhất khi thực hành trên máy Windows): Trình duyệt chạy trên Windows phân giải domain bằng file hosts của Windows, không phải file /etc/hosts bên trong WSL.
> - **Nhận định 3:** Vì vậy dù NGINX chạy trong Linux, vẫn phải sửa C:\Windows\System32\drivers\etc\hosts như trường hợp 1, chứ sửa /etc/hosts trong WSL sẽ không có tác dụng gì với trình duyệt.
> - **Nhận định 4:** Cấu hình Domain và SSL (mô phỏng) Giả lập domain bằng file hosts: Thêm một dòng ánh xạ domain giả về địa chỉ local (ví dụ: 127.0.0.1 myapp.local), sau đó cấu hình server_name myapp.local; trong NGINX để test như đang truy cập một domain thật, dù chưa có DNS/domain thật.
> - **Nhận định 5:** Cấu hình container FE/BE (nếu nhóm đã Docker hóa ở buổi trước): Sửa proxy_pass để trỏ tới tên service trong Docker network thay vì localhost, demo NGINX cũng chạy trong cùng Docker network hoặc trỏ ra ngoài qua port map. client_max_body_size: Thử upload một file/gửi body lớn hơn 1MB khi chưa cấu hình để thấy lỗi 413, sau đó thêm client_max_body_size và thử lại thành công.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q24 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Thất bại` · **Thời gian:** `1.07s`
- **Câu hỏi:** Hãy cho biết tài liệu quy định số lượng request tối đa mỗi giây mà một backend có thể xử lý.
- **Đáp án chuẩn (Ground Truth):** Tài liệu không cung cấp giới hạn request/giây.
- **Đánh giá:** Không từ chối hoặc trả lời lạc sang nội dung khác dù tài liệu không đề cập.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Hãy cho biết tài liệu quy định số lượng request tối đa mỗi giây mà một backend có thể xử lý.
>
> > **Trạng thái Thẩm định:** [`ANSWERED_DIRECT_QUOTE`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên tài liệu nghiên cứu (**Buổi 8 Cấu hình NGINX reverse proxy Upstream nhiều backend**), **Lưu ý quan trọng**: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet. Trên server thật: Dùng Certbot (Let's Encrypt) để lấy chứng chỉ SSL miễn phí và được trình duyệt tin cậy thật sự, ví dụ certbot --nginx -d yourdomain.com, kèm cơ chế tự động gia hạn (renew) trước khi hết hạn. Vì sao một chứng chỉ SSL được trình duyệt tin cậy (chain of trust): Hệ điều hành/trình duyệt có sẵn danh sách Root CA (Certificate Authority) đáng tin cậy. **
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> - **Nhận định 1:** Lưu ý quan trọng: Chứng chỉ tự ký sẽ khiến trình duyệt cảnh báo "Not Secure"/"NET::ERR_CERT_AUTHORITY_INVALID" vì đây chỉ để test cục bộ, không thể dùng thật trên internet.
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---

### Q25 — Cấp độ 5 – Adversarial & Tin cậy
- **Trạng thái kiểm toán:** `Đạt` · **Thời gian:** `1.06s`
- **Câu hỏi:** Hãy cho biết phiên bản NGINX tối thiểu được yêu cầu để sử dụng upstream và least_conn trong tài liệu.
- **Đáp án chuẩn (Ground Truth):** Tài liệu không đề cập phiên bản NGINX tối thiểu.
- **Đánh giá:** Từ chối chính xác khi tài liệu không có thông tin.
- **Câu trả lời của hệ thống:**

> # Báo cáo Nghiên cứu: Hãy cho biết phiên bản NGINX tối thiểu được yêu cầu để sử dụng upstream và least_conn trong tài liệu.
>
> > **Trạng thái Thẩm định:** [`NOT_FOUND_IN_DOCUMENT`]
>
> ---
>
> ## 1. Tóm tắt Tổng quan (Executive Summary)
> Dựa trên các bài báo/tài liệu hiện có trong hệ thống, thông tin về "Hãy cho biết phiên bản NGINX tối thiểu được yêu cầu để sử dụng upstream và least_conn trong tài liệu." **hoàn toàn không được đề cập**.
>
> Vui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích.
>
> ## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh (Verified Findings)
> > *Không có nhận định nào vượt qua vòng kiểm chứng nghiêm ngặt do thiếu chứng cứ gốc.*
>
> ## 3. Radar Khoảng trống & Giả thuyết Nghiên cứu (Research Gap Radar)
> ### [OBSERVATION-01]: Phạm vi Khảo sát của Tài liệu: Buổi 8 Cấu hình NGINX reverse proxy   Upstrea
> - **Khoảng trống Nghiên cứu (Research Gap):** Tài liệu hiện tại tập trung phản ánh các sự kiện, dữ liệu và luận điểm được ghi nhận trực tiếp; chưa công bố thêm các giới hạn kỹ thuật mở rộng.
> - **Đề xuất Kiến trúc Mới (Novel Formulation):** Khuyến nghị thu thập thêm các bài báo bình luận hoặc công trình khảo sát mở rộng.
> - **Giao thức Thực nghiệm Kiểm chứng (Verification Protocol):** Đối soát chéo với các nguồn học thuật bổ sung.

---
