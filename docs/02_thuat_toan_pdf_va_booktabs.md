# Chương 2: Thuật toán Đọc PDF 2 Cột & Bóc Tách Bảng Booktabs

> [!IMPORTANT]
> **3 điểm đắt giá nhất trong chương này:**
> 1. **Đọc đúng cột báo khoa học:** Tự động tách tiêu đề trải dài toàn trang, đọc hết cột trái rồi mới sang cột phải (không bao giờ trộn dòng 2 cột).
> 2. **Bóc được bảng LaTeX "khó tính" (Booktabs):** Những bảng chỉ có 3 đường kẻ ngang mà **không có đường kẻ dọc** vẫn được dựng lại thành bảng Markdown chuẩn, tách được cả 2 bảng đặt cạnh nhau.
> 3. **Làm phẳng tiêu đề gộp nhiều tầng:** Những tiêu đề nhóm kiểu *BLEU → EN-DE / EN-FR* được tự động ghép thành *BLEU (EN-DE)* và *BLEU (EN-FR)* để không mất ngữ nghĩa.

---

## 1. Cách Xếp Thứ tự Đọc Cho Bài báo 2 Cột (`sort_blocks_column_aware`)

### Minh họa trực quan vấn đề

```text
[   Tiêu đề bài báo trải rộng toàn trang (Header)   ]   <-- Đọc thứ 1

[ Cột trái - Đoạn A ]    |    [ Cột phải - Đoạn C ]     <-- Đọc sai: A -> C -> B -> D
[ Cột trái - Đoạn B ]    |    [ Cột phải - Đoạn D ]     <-- Đọc đúng: A -> B -> C -> D

[       Chú thích cuối trang rộng (Footer)          ]   <-- Đọc cuối cùng
```

### Quy tắc chia vùng hình học ([`pdf_parser.py`](../src/agents/agent2_reader/tools/pdf_parser.py))

```mermaid
flowchart TD
    IN["Từng khối chữ trên trang PDF"] --> W{"Chiều rộng khối lớn hơn 75% bề rộng trang?"}
    W -->|"Có"| FS["Khối toàn chiều ngang"]
    W -->|"Không"| POS{"Khối nằm bên trái hay phải trục giữa trang?"}
    POS -->|"Bên trái (lệch tối đa 25 pt)"| L["Nhóm cột trái"]
    POS -->|"Bên phải (lệch tối đa 25 pt)"| R["Nhóm cột phải"]

    FS --> CHK{"Trang có cả 2 cột trái và phải không?"}
    L --> CHK
    R --> CHK

    CHK -->|"Có (Trang 2 cột)"| OUT2["Thứ tự chuẩn: Tiêu đề → Hết cột trái → Hết cột phải → Chân trang"]
    CHK -->|"Không (Trang 1 cột)"| OUT1["Thứ tự chuẩn: Xếp đơn giản từ trên xuống dưới"]

    classDef q fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef grp fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    classDef out fill:#dcfce7,stroke:#16a34a,color:#14532d

    class W,POS,CHK q
    class IN,FS,L,R grp
    class OUT2,OUT1 out
```

- **Tại sao chọn ngưỡng `75%` chiều rộng trang?** Mỗi cột của bài báo khoa học thường chỉ rộng khoảng 40–45% trang. Một khối rộng trên 75% chắc chắn là tiêu đề lớn, tóm tắt trải ngang hoặc chú thích cuối trang.
- **Tại sao cho phép dung sai `± 25 pt` quanh tâm trang?** Đôi khi một công thức hoặc từ dài ở cột trái hơi nhô nhẹ vào khoảng trống giữa hai cột. Cộng thêm `25 pt` giúp khối đó không bị nhận nhầm sang cột phải.

---

## 2. Lọc Rác Ngữ cảnh & Nhận diện Trang Scan

Trước khi lưu thành bằng chứng, mọi đoạn văn bản đều đi qua 2 bộ lọc trong `pdf_parser.py`:

- **Bộ lọc rác (`is_boilerplate`):** Tự động bỏ qua những dòng vô nghĩa khi đưa vào RAG như: thông báo cookie/quyền riêng tư, nút bấm web (`"Từ chối"`, `"Đồng ý tất cả"`), đường link URL đứng trơ trọi, số trang kiểu `3/15` và dấu giờ in trang.
- **Phân loại trạng thái trang:** Hệ thống kiểm tra trang có lớp chữ số hay không (`has_text_layer`: dài trên `20` ký tự) và tỷ lệ diện tích ảnh (`image_area_ratio`). Từ đó gắn nhãn `simple` (đơn giản), `complex` (phức tạp nhiều khối/ảnh), hoặc `scanned_image` (trang scan cần OCR).

> [!WARNING]
> **Bẫy logic nhỏ trong code thực tế:** Trong `pdf_parser.py`, điều kiện `is_simple` (ít khối chữ và ít hơn 10% ảnh) được xét **trước** điều kiện `has_text_layer`. Vì vậy, một trang trắng trơn hoàn toàn (0 chữ, 0 ảnh) sẽ mang nhãn `simple` chứ không phải `scanned_image`; chỉ trang có ảnh phủ từ `10%` diện tích trở lên và không có chữ mới mang nhãn `scanned_image`.

---

## 3. Thuật toán Bóc Bảng LaTeX Booktabs (`pdf_booktabs.py`)

### Tại sao `find_tables()` có sẵn của thư viện PDF hay bị thua bảng khoa học?
Hầu hết bài báo AI/CS viết bằng LaTeX dùng kiểu bảng **Booktabs**: chỉ có 3 nét gạch ngang (`\toprule` ở đỉnh, `\midrule` dưới tiêu đề, `\bottomrule` ở đáy) và **tuyệt đối không có nét gạch dọc chia cột**. Khi gặp loại bảng này, hàm `find_tables()` mặc định rất hay sinh ra thẻ `<br>` hoặc tên cột rác kiểu `|Col1|`.

### Cách thuật toán tự viết giải quyết theo 4 bước ([`src/core/pdf_booktabs.py`](../src/core/pdf_booktabs.py))

1. **Gom nhóm đường kẻ ngang để tách từng bảng:**
   - Các đường ngang có chung mép trái–phải `(x0, x1)` trong sai số **`± 14 pt`** được gom thành 1 bảng.
   - Nhờ vậy, nếu trang có **2 bảng đặt cạnh nhau** (mép X hoàn toàn khác nhau), hệ thống tách thành 2 bảng độc lập; nếu 2 bảng **xếp chồng dọc** nhưng cách nhau hơn **`180 pt`**, hệ thống cũng tách làm đôi.
   - Một bảng Booktabs hợp lệ cần ít nhất **`3` đường ngang** và ít hơn **`2` đường dọc cao** (nếu có lưới dọc đầy đủ thì nhường lại cho `find_tables()`).
2. **Gom từ thành hàng mà không cắt qua đường kẻ:**
   - Các từ có tung độ gần nhau (`≤ 4.2 pt`) được gom vào cùng 1 hàng, **với điều kiện tuyệt đối không vượt qua bất kỳ đường kẻ ngang nào** — đảm bảo dòng tiêu đề không bao giờ bị trộn với dòng số liệu đầu tiên.
3. **Tự tính khoảng cách để tách cột (không cần vạch dọc):**
   - Trong một ô, khoảng cách giữa các chữ thường chỉ `2.0 – 3.5 pt`; còn khoảng cách giữa hai cột luôn rộng hơn. Thuật toán đo trung vị khoảng trắng bình thường (`med_space`) rồi đặt ngưỡng tách ô tự động:
     $$\text{gap\_thr} = \max\left(3.8,\; \min\left(6.2,\; 1.75 \times \text{med\_space}\right)\right)$$
4. **Khám phá cột & Làm phẳng tiêu đề gộp nhiều tầng:**
   - Các ô tiêu đề nhóm (ví dụ ô `"BLEU"` trải rộng đè lên cả 2 cột `"EN-DE"` và `"EN-FR"`) được **tạm gác sang một bên** khi chiếu lên trục hoành để hai cột con không bị dính làm một.
   - Sau đó, hàm [`extract_table_or_equations_tool`](../src/core/tools.py) ghép hàng tiêu đề nhóm với hàng con bên dưới thành `BLEU (EN-DE)` và `BLEU (EN-FR)` rồi xuất ra bảng Markdown sạch đẹp.

---

## 4. Hỗ trợ Đọc Biểu đồ & Công thức Toán (`figure_reader.py`, `figure_geometry.py`)

Bên cạnh chữ và bảng, chế độ `gpu_finetune` còn có sẵn 2 công cụ phụ trợ khi cần đọc sâu:
- **[`figure_reader.py`](../src/core/figure_reader.py):** Điều phối đọc ảnh hình minh họa hoặc phiên âm công thức LaTeX qua VLM từ xa (`kaggle_vlm`) hoặc bộ OCR cục bộ (`RapidOCR`, `LaTeX OCR`).
- **[`figure_geometry.py`](../src/core/figure_geometry.py):** Đo trực tiếp chiều cao từng cột bằng pixel trên biểu đồ cột đứng, giúp đối chiếu số liệu thuần hình học mà không phụ thuộc suy đoán của mô hình ngôn ngữ.

---

⬅️ [Chương 1: Bài toán & Kiến trúc](./01_bai_toan_va_kien_truc_gpu_finetune.md) | ➡️ [Chương 3: Mô hình LayoutLMv3 & Focal Loss](./03_huan_luyen_layoutlmv3_focal_loss.md)
