# Đối chiếu Chuyên sâu Agent 2 — Nhánh `ims` vs Nhánh `tng` (`final/agent/2/ult`)

> [!IMPORTANT]
> **Kết luận cốt lõi trong 20 giây:**
> Khi soi trực tiếp mã nguồn của cả hai nhánh, **nhánh `final/agent/2/ims` vượt trội rõ rệt về độ hoàn thiện ở cấp độ hệ thống sản phẩm**: sở hữu lõi xử lý PDF `7,375` dòng code (`25` tệp Python), thuật toán **đọc 2 cột** (`sort_blocks_column_aware`), bộ **bóc bảng LaTeX Booktabs không kẻ dọc** (`pdf_booktabs.py`), đọc **hình ảnh & biểu đồ** (`figure_reader.py`, `figure_geometry.py`), cơ chế **khử trùng đa nguồn bảo toàn xuất xứ** (`content_hash` + `merge_provenance`), và gói **serving Dual-T4 + manifest SHA-256** sẵn sàng vận hành.
>
> Trong khi đó, **nhánh `final/agent/2/tng`** nhẹ hơn (`4,594` dòng code), và **khi kiểm toán sâu vào luồng chạy mặc định lại lộ rõ bất cập thiếu chuyên nghiệp nghiêm trọng**: dù có file `adapters.py` (dòng 112–113) truyền đường dẫn `layoutlmv3_doclaynet_model`, chính `reader_agent.py` (dòng 130, 230, 282) lại khóa cứng không cho chạy `layoutlmv3` khi `allow_remote = False`, đồng thời bỏ qua luôn bước kiểm tra thứ tự cột/bảng (dòng 197), biến mô hình AI được huấn luyện thành **trọng số chết (unused weight)** trong vận hành mặc định.

---

## 1. Bức tranh Tổng thể Hai Nhánh

![So sánh tổng quan nhánh ims và nhánh tng](./docs/assets/fig00_ult_verdict_overview.png)
*Hình 1: Đối chiếu trực tiếp nền tảng sản phẩm hoàn thiện của `ims` với bộ khung điều phối & điểm nhấn phòng thủ của `tng`.*

---

## 2. Bảng Điểm Đối chiếu Nhanh Theo Trụ cột Kỹ thuật

| Trụ cột đánh giá | Nhánh `final/agent/2/ims` | Nhánh `final/agent/2/tng` | Nhánh vượt trội |
| :--- | :--- | :--- | :---: |
| **Quy mô & Độ hoàn thiện lõi `src/`** | **`7,375` dòng** (`25` tệp `.py`) — đủ parsing, bảng, hình/toán, DB, gateway, serving | `4,594` dòng (`28` tệp `.py`) — tập trung điều phối + bằng chứng bảng có kẻ | **`ims`** |
| **Đọc bài báo PDF 2 cột & Lọc rác** | **Có thuật toán tách cột (`75%`, `± 25 pt`)** + `is_boilerplate` lọc cookie/URL/số trang | Đọc tuần tự thô `page.get_text("blocks")` — dễ trộn ngang nếu PDF lỗi thứ tự block | **`ims`** |
| **Bóc bảng biểu khoa học** | **Xử lý cả Booktabs 3 gạch ngang không kẻ dọc** + làm phẳng tiêu đề gộp 2–3 tầng | Hỗ trợ bảng có kẻ ngang gắn tiêu đề `Table N` (`pdf_ruled_table.py`) | **`ims`** |
| **Đọc Biểu đồ & Công thức Toán** | **Có** (`figure_reader.py` 37 KB + `figure_geometry.py` đo pixel cột) | **Không có** module đọc biểu đồ / đo hình học | **`ims`** |
| **Quản trị Nguồn gốc & Khử trùng** | **`SourceUnit` băm kép** (`context_hash` + `content_hash`) gộp `provenance` đa tài liệu | `SourceChunk` truy vết định danh theo từng khối đơn lẻ | **`ims`** |
| **Sử dụng Trọng số & Serving Thực** | **Tách GPU 0 / GPU 1**, có `agent2_manifest.json` v2.1.0 + `SHA-256`; không có GPU vẫn chạy Booktabs chuẩn | **Khóa cứng `layoutlmv3` khi chạy mặc định** (`adapters.py` để `allow_remote=False` → `L282` chặn luôn), Git thiếu file weights, probe Kaggle `HTTP 503` | **`ims`** |
| **Xử lý trang dài (> 512 token)** | Giới hạn `512` token tại `data_loader.py` | **Có cửa sổ trượt `stride = 64` + `seen_word_idx`** phủ 100% dòng trang dài | **`tng`** |
| **Dữ liệu Training & Sửa lỗi Tọa độ** | Tập `144` trang tự sinh (`Picture = 0%`) + `warmup_steps=10/12` → `Macro F1 = 8.46%` | Dùng `pierreguillou/DocLayNet-base` thật + vá `original_width/height` + kẹp `[0,1000]` *(chưa có log F1)* | **Ngang / Bổ trợ** |
| **Kiểm soát API & Kiểm thử (`pytest`)** | `19/19 PASSED` (kiểm tra thật cả parsing, Booktabs, SHA-256, Focal Loss) | `31 + 23 subtests PASSED` (Mock API) + 5 lớp chặn retry (`30s` / `240s` / `sdk_attempts=1`) | **Ngang / Bổ trợ** |

---

## 3. Lộ trình Đọc Hệ thống So sánh Chuyên sâu (`docs/`)

> [!TIP]
> Nhánh `final/agent/2/ult` được tổ chức thành **5 chương phân tích đối chiếu thẳng vào mã nguồn** — không lặp lại lý thuyết chung chung, không hợp nhất hai nhánh, chỉ tập trung làm rõ **vì sao `ims` vượt trội áp đảo `tng` ở từng lớp kỹ thuật** kèm bằng chứng cụ thể để bảo vệ trước hội đồng.

| Chương | Trọng tâm so sánh chuyên sâu | Tài liệu |
| :---: | :--- | :--- |
| **01** | Kiến trúc tổng thể, quy mô mã nguồn (`7,375` vs `4,594`), `SourceUnit` vs `SourceChunk` & Dual-T4 | [Chương 1 — Kiến trúc & Phạm vi Hệ thống](./docs/01_kien_truc_va_pham_vi_he_thong.md) |
| **02** | Thuật toán đọc 2 cột, lọc rác `is_boilerplate`, bóc bảng Booktabs vs `pdf_ruled_table` & đọc biểu đồ | [Chương 2 — Đọc PDF 2 Cột & Bóc tách Bảng](./docs/02_doc_pdf_2_cot_va_boc_tach_bang.md) |
| **03** | Pipeline huấn luyện LayoutLMv3: Package Focal Loss (`ims`) vs Notebook DocLayNet rời (`tng`) | [Chương 3 — Huấn luyện LayoutLMv3 & Dữ liệu](./docs/03_huan_luyen_layoutlmv3_va_du_lieu.md) |
| **04** | Serving, chính sách API 5 lớp, cô lập lỗi lô, bảng so sánh `pytest` (`19` vs `31+23`) & minh bạch thực nghiệm | [Chương 4 — Độ tin cậy, Kiểm thử & Vận hành](./docs/04_do_tin_cay_kiem_thu_va_van_hanh.md) |
| **05** | **5 Trụ cột khẳng định ưu thế của `ims`** & 10 câu hỏi phản biện khi bảo vệ | [Chương 5 — Kết luận Ưu thế IMS & Luận điểm Bảo vệ](./docs/05_ket_luan_uu_the_ims_va_luan_diem_bao_ve.md) |

---

## 4. Cấu trúc Nhánh So sánh `final/agent/2/ult`

```text
.
├── .gitignore                                    # Giữ /report/ cục bộ nếu cần xuất bản in
├── README.md                                     # Tổng quan & Bảng điểm đối chiếu nhanh
└── docs/
    ├── assets/                                   # 6 sơ đồ PNG trắng–đen + Cobalt điểm nhấn
    ├── 01_kien_truc_va_pham_vi_he_thong.md       # So sánh kiến trúc, SourceUnit vs SourceChunk
    ├── 02_doc_pdf_2_cot_va_boc_tach_bang.md      # So sánh thuật toán PDF 2 cột, Booktabs & VLM
    ├── 03_huan_luyen_layoutlmv3_va_du_lieu.md    # So sánh Focal Loss, DocLayNet & Cửa sổ trượt
    ├── 04_do_tin_cay_kiem_thu_va_van_hanh.md     # So sánh Serving, API Policy & kết quả pytest
    └── 05_ket_luan_uu_the_ims_va_luan_diem_bao_ve.md # 5 lợi thế chiến lược của ims & 10 Q&A
```
