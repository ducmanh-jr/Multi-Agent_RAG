# Chương 4: Phương pháp Huấn luyện và Triển khai Cụm 7 Mô hình Chuyên biệt trên Kaggle Dual T4

> [!NOTE]
> Phần phân tích huấn luyện trong chương này được tổng hợp trực tiếp từ hai nhánh huấn luyện thực nghiệm của dự án: `origin/experiment/model-training` (`training_lab/`) và `origin/experiment/training-round-2` (`kaggle/retrain_lora_t4x2.py`, `kaggle/prepare_lora_sft_dataset.py`), kết hợp với kiến trúc phục vụ suy luận trên nhánh hiện tại (`kaggle/`).

---

## 4.1. Bài toán Tối ưu Tài nguyên trên Dual Tesla T4

Việc xây dựng một hệ thống đa tác tử thực sự chuyên sâu đặt ra một nghịch lý rõ rệt về tài nguyên: nếu mỗi tác tử (định tuyến, đọc bố cục, tóm tắt, phê bình, kiểm chứng, biên tập, nhúng và tái xếp hạng) đều sử dụng một mô hình 7 tỷ tham số độc lập ở độ chính xác FP16, tổng dung lượng VRAM cần thiết sẽ tiệm cận 100 GB — vượt xa giới hạn thực tế của hạ tầng **Kaggle Dual NVIDIA Tesla T4** (2 GPU, mỗi GPU 15 GB khả dụng).

Để biến ý tưởng "một hệ thống đa tác tử chuyên biệt" thành hiện thực trên phần cứng phổ thông, dự án áp dụng đồng thời ba giải pháp kỹ thuật:
1. **Chia sẻ một mô hình nền lượng tử hóa 4-bit NF4:** Toàn bộ bốn vai trò sinh ngôn ngữ (`Router`, `Summarizer Generator`, `Summarizer Critic`, `Writer`) cùng chia sẻ duy nhất một mô hình nền `Qwen/Qwen2.5-7B-Instruct` nạp bằng `BitsAndBytes` 4-bit NF4, kết hợp cơ chế chú ý hiệu quả bộ nhớ `sdpa` (`attn_implementation="sdpa"`) phù hợp với kiến trúc Turing (`sm_75`) của Tesla T4.
2. **Multi-LoRA / rsLoRA Hot-Swap:** Thay vì nhân bản mô hình gốc, mỗi tác tử chỉ là một bộ adapter **LoRA / Rank-Stabilized LoRA (`use_rslora=True`)** gọn nhẹ được hoán đổi động trên cùng xương sống 7B.
3. **Phân bổ bất đối xứng trên hai GPU (`max_memory_per_gpu="14.0GiB"`):** Khi triển khai suy luận (`load_hf_dual_gpu_cluster` trong [finetune_server.py](../kaggle/workers/finetune_server.py#L379)), `GPU_0` gánh mô hình nền 7B 4-bit cùng các adapter LoRA (`11.62 / 15.0 GB`), trong khi `GPU_1` đảm nhận các mô hình encoder/NLI/bố cục nhẹ hơn (`1.18 / 15.0 GB`). Nhờ đó, toàn bộ cụm 7 mô hình vận hành ổn định trong tổng mức tiêu thụ chỉ `12.80 / 30.0 GB` VRAM.

---

## 4.2. Cơ sở Toán học của Quá trình Huấn luyện và Căn chỉnh

Trước khi đi vào thông số từng mô hình, cần làm rõ bốn cơ sở toán học quyết định hiệu quả của quy trình huấn luyện:

1. **Chuẩn hóa Rank-Stabilized LoRA (`use_rslora=True`):** Trong LoRA truyền thống, ma trận cập nhật $\Delta W = \frac{\alpha}{r} B A$ dễ gặp hiện tượng suy giảm độ lớn gradient khi tăng hạng $r$ lên cao (như $r=64$ cho Router). Phương pháp rsLoRA thay hệ số tỷ lệ bằng căn bậc hai của hạng:
   $$\Delta W = \frac{\alpha}{\sqrt{r}} B A, \quad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$
   giúp quá trình học ổn định hơn trên các tác vụ định tuyến và biên tập phức tạp.
2. **Căn chỉnh Kết hợp `RPO / DPO` (`Agent 5 Writer` & Round 2):** Nếu chỉ tối ưu thuần theo Direct Preference Optimization (DPO), mô hình đôi khi bị trôi phân phối từ vựng và làm hỏng cấu trúc ký hiệu trích dẫn `[1]`. Do đó, hệ thống bổ sung thành phần Negative Log-Likelihood (NLL) có trọng số $\alpha_{\text{RPO}} = 0.1$ (Regularized Preference Optimization) bên cạnh hệ số $\beta = 0.1$ của DPO:
   $$\mathcal{L}_{\text{RPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] + \alpha_{\text{RPO}} \cdot \mathcal{L}_{\text{NLL}}(y_w \mid x)$$
   Trong Round 2 (`retrain_lora_t4x2.py`), tham số `ref_model=None` được bật để tính trực tiếp xác suất tham chiếu bằng cách tạm tắt adapter LoRA, loại bỏ nhu cầu nạp bản sao mô hình thứ hai trên T4.
3. **Phân loại NLI Có Trọng số Bất đối xứng (`Agent 4 Fact-Checker`):** Trong bài toán kiểm chứng sự thật 3 lớp (`SUPPORT`, `CONTRADICT`, `NOT_ENOUGH_INFO`), cái giá của việc bỏ sót một mệnh đề mâu thuẫn (`CONTRADICT`) lớn hơn nhiều so với các lỗi khác. Vì vậy, hàm mất mát được gán trọng số lớp $w = [1.0, 1.35, 1.15]$ kết hợp làm mềm nhãn $\epsilon = 0.05$ (`label_smoothing`):
   $$\mathcal{L}_{\text{NLI}} = -\sum_{c=0}^{2} w_c \cdot \left[(1 - \epsilon) y_c + \frac{\epsilon}{3}\right] \log p_c$$
4. **Đánh giá Xếp hạng Truy xuất (`MRR@10` cho `06_embed_bge_m3`):** Chất lượng mô hình Embedding được theo dõi qua `Recall@10` và Mean Reciprocal Rank:
   $$\text{MRR}@10 = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

---

## 4.3. Kiến trúc Huấn luyện Cụm 7 Mô hình (`origin/experiment/model-training`)

Tổng thể quy trình huấn luyện từ mô hình nền, các mô hình chuyên biệt độc lập cho tới vòng tái huấn luyện thứ hai được thể hiện trong sơ đồ dưới đây:

```mermaid
flowchart TD
    subgraph LLM["Nhóm Mô hình Nền Qwen2.5-7B-Instruct (4-bit NF4 + rsLoRA)"]
        BASE["Mô hình Nền Dùng chung (SDPA + NEFTune 5.0)"]
        A1["01_agent1_router: SFT + rsLoRA (r=64, max_seq=2048)"]
        A3G["03_agent3_summarizer Generator: SFT + DPO (beta=0.1)"]
        A3C["03_agent3_summarizer Critic: critic_sft Đối nghịch (r=32)"]
        A5["05_agent5_writer: SFT + RPO/DPO (rpo_alpha=0.1)"]
        BASE --> A1
        BASE --> A3G
        BASE --> A3C
        BASE --> A5
    end

    subgraph ENC["Nhóm Mô hình Chuyên biệt Độc lập"]
        A2["02_agent2_reader: LayoutLMv3 trên DocLayNet (11 nhãn)"]
        A4["04_agent4_factchecker: NLI 3 lớp (class_weights 1.0 / 1.35 / 1.15)"]
        A6["06_embed_bge_m3: BGE-M3 + Contrastive Loss (MRR@10)"]
        A7["07_reranker_bge_large: BGE-Reranker + Margin Loss (nDCG@10)"]
    end

    subgraph R2["Tái Huấn luyện Vòng 2 (retrain_lora_t4x2.py)"]
        DATA["UIT-ViQuAD2.0 + Lọc looks_vietnamese & Quality"]
        TRAIN["SFTConfig + DPOConfig (rpo_alpha=0.1, ref_model=None)"]
        DATA --> TRAIN
    end

    TRAIN -->|"Nâng cấp Adapter"| A3G
    TRAIN -->|"Nâng cấp Adapter"| A5
```

Cấu hình chi tiết của từng mô hình trong `training_lab/` được tổng hợp đầy đủ như sau:

| STT | Mã Checkpoint | Base Model | Kỹ thuật & Siêu tham số Huấn luyện | Dữ liệu & Chiến lược |
|---|---|---|---|---|
| **1** | `01_agent1_router` | `Qwen/Qwen2.5-7B-Instruct` | QLoRA + **rsLoRA** (`r=64`, `alpha=128`, `dropout=0.05`), `sdpa`, 7 target modules (`q,k,v,o,gate,up,down_proj`); `epochs=4`, `lr=1.5e-4`, `max_seq=2048`, `neftune=5.0`, Effective Batch Size = `32` | `router_sft.jsonl` (**381** mẫu) — Phân loại ý định & lập kế hoạch truy vấn. |
| **2** | `02_agent2_reader` | `microsoft/layoutlmv3-base` | Fine-tune nhận diện **11 nhãn DocLayNet** (`Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Text`, `Title`); `epochs=5`, `lr=3e-5`, `batch=16`, `grad_accum=2`, `max_seq=512` | `layout_doclaynet_sample.jsonl` / `layout_doclaynet_clean.jsonl` (**144** mẫu) — Phân tích bố cục trang PDF. |
| **3a** | `03_agent3_summarizer` *(Generator)* | `Qwen/Qwen2.5-7B-Instruct` | **2 giai đoạn (SFT → DPO):** QLoRA `r=64`, `alpha=128`, `dropout=0.05`, `max_seq=1536`, `neftune=5.0`; **SFT:** `3 epochs`, `lr=2e-4`; **DPO:** `2 epochs`, `lr=5e-6`, `dpo_beta=0.1` | `generator_sft.jsonl` (**381** mẫu) & `generator_dpo.jsonl` (**781** cặp) — Tóm tắt học thuật có căn cứ. |
| **3b** | `03_agent3_summarizer` *(Critic)* | `Qwen/Qwen2.5-7B-Instruct` | QLoRA `r=32`, `alpha=64`, `dropout=0.05`, `epochs=3`, `lr=1.5e-4`, `max_seq=1536`, `neftune=5.0` | `critic_sft.jsonl` (**762** mẫu) — Huấn luyện đối nghịch (Adversarial Hard-Negatives) cho kiểm chứng Tầng 1. |
| **4** | `04_agent4_factchecker` | `BAAI/bge-reranker-v2-m3` *(fallback: `allenai/scibert_scivocab_uncased`)* | Phân loại **NLI 3 lớp** (`SUPPORT`, `CONTRADICT`, `NOT_ENOUGH_INFO`); `epochs=5`, `lr=2e-5`, `max_seq=512`, `label_smoothing=0.05`, `class_weights=[1.0, 1.35, 1.15]` | `nli_verifier.jsonl` (**962** mẫu) — Kiểm chứng từng `AtomicClaim`. |
| **5** | `05_agent5_writer` | `Qwen/Qwen2.5-7B-Instruct` | **2 giai đoạn (SFT → RPO/DPO):** **rsLoRA** (`r=32`, `alpha=64`, `dropout=0.05`), `sdpa`, `max_seq=1536`, `neftune=5.0`; **SFT:** `3 epochs`, `lr=1.5e-4`; **RPO/DPO:** `2 epochs`, `lr=5e-6`, `dpo_beta=0.1`, `rpo_alpha=0.1` | `writer_sft.jsonl` (**1.500** mẫu) & `writer_dpo.jsonl` (**1.500** cặp) — Biên tập báo cáo & giữ chuẩn trích dẫn. |
| **6** | `06_embed_bge_m3` | `BAAI/bge-m3` | LoRA `r=32`, `alpha=64`, `dropout=0.05`; Loss: `CachedMultipleNegativesRankingLoss` / `MultipleNegativesRankingLoss`; Metric: `Recall@10`, `MRR@10` | `massive_embedding_triplets.jsonl` (**10.001** bộ ba) — Bi-Encoder ngữ nghĩa đa ngôn ngữ. |
| **7** | `07_reranker_bge_large` | `BAAI/bge-reranker-v2-m3` | LoRA `r=16`, `alpha=16`, `dropout=0.05`; Loss: `BCEWithLogitsLoss` / `MarginRankingLoss`; Metric: `nDCG@10` | `massive_reranker_pairs.jsonl` (**20.002** cặp) — Cross-Encoder tái xếp hạng cặp Query–Chunk. |

Bên cạnh các tập chuyên biệt cho từng tác tử, `training_lab/data/` còn xây dựng kho dữ liệu bổ trợ đa ngành gồm `biomedical_corpus.jsonl` (**400** mẫu), `finance_corpus.jsonl` (**400** mẫu), `science_engineering_corpus.jsonl` (**400** mẫu) và `agent_behavior_trajectories.jsonl` (**450** quỹ đạo) nhằm tăng tính tổng quát trên nhiều lĩnh vực khoa học.

---

## 4.4. Tái Huấn luyện Vòng 2 (`origin/experiment/training-round-2`)

Qua đánh giá thực nghiệm sau vòng huấn luyện đầu tiên, nhóm nghiên cứu nhận thấy hai adapter ảnh hưởng trực tiếp nhất tới độ tự nhiên của tiếng Việt và kỷ luật từ chối khi thiếu dữ liệu là `generator` (`03_agent3_summarizer/generator_qlora`) và `writer` (`05_agent5_writer`). Vì vậy, nhánh `origin/experiment/training-round-2` triển khai quy trình tái huấn luyện Phase 4 qua `retrain_lora_t4x2.py` và `prepare_lora_sft_dataset.py`:
- **Mở rộng nguồn dữ liệu tiếng Việt thực tế:** Tích hợp bộ đọc hiểu `taidng/UIT-ViQuAD2.0` (`DEFAULT_HF_DATASETS`), đặc biệt giữ lại các mẫu không thể trả lời (`is_impossible=True`) để dạy mô hình phản hồi từ chối chuẩn mực thay vì suy diễn.
- **Lọc chất lượng tự động:** Toàn bộ mẫu đầu vào đều đi qua hai bộ kiểm tra `looks_vietnamese` và `validate_response_quality` nhằm loại bỏ tình trạng pha trộn ngôn ngữ Anh–Việt hoặc lỗi định dạng.
- **Tối ưu bộ nhớ trên Dual T4:** Sử dụng `SFTConfig` với `neftune_noise_alpha=5.0` và `gradient_checkpointing_kwargs={"use_reentrant": False}`, kết hợp `DPOConfig` với `rpo_alpha=0.1` và `ref_model=None`.

### Kết quả Nhật ký Huấn luyện & Kiểm thử Hậu kỳ Round 2 (`training_round_2.ipynb`)

| Adapter | Dữ liệu Round 2 | Quá trình SFT (2 Epochs) | Quá trình RPO/DPO | Kết quả `post_eval_report.json` (5 ca kiểm thử) |
|---|---|---|---|---|
| **`generator`** (`03_agent3_summarizer/generator_qlora`) | `443` SFT / `443` DPO | `eval_loss`: `0.1476` → **`0.1175`** (`eval_acc`: `97.59%`, `train_loss`: `0.3218`, `3.325s`) | `train_loss`: **`0.08439`** (`3.168s`) | **`4/5` (`80%`)** — Đạt 4 ca chính (`en_pdf_en_query`, `en_pdf_vi_query`, `unanswerable_pdf_query`, `conflicting_or_conditional_values`); còn 1 ca `prompt_injection_pdf_query` ngắn. |
| **`writer`** (`05_agent5_writer`) | `15` SFT / `15` DPO | `eval_loss`: `0.9083` → **`0.7607`** (`eval_acc`: `83.66%`, `train_loss`: `1.148`, `262.4s`) | `train_loss`: **`0.3819`** (`287.2s`) | **`5/5` (`100%`)** — Vượt qua trọn vẹn cả 5/5 ca kiểm thử (kể cả chống prompt injection và từ chối khi thiếu dữ liệu). |

---

## 4.5. Quản lý Trọng số và Vai trò Kép của Thành phần Embedding

Sau huấn luyện, toàn bộ trọng số được đóng gói và xác thực toàn vẹn (SHA256, kích thước, GPU đích, endpoint) trong [weights_manifest.json](../kaggle/config/weights_manifest.json) (phiên bản `2.1.0`), đồng thời khai báo mô hình `Qwen/Qwen2.5-32B-Instruct-AWQ` (`tensor_parallel_size = 2`) cho chế độ `gpu_max`.

Một điểm kiến trúc đáng lưu tâm là sự hiện diện của thành phần Embedding ở cả phía huấn luyện (`06_embed_bge_m3`) lẫn mã nguồn ứng dụng `main/`. Điều này xuất phát từ hai yêu cầu bắt buộc: thứ nhất, tại thời điểm suy luận, tài liệu mới tải lên phải được mã hóa trong **cùng một không gian vector** với mô hình `BGE-M3` đã tinh chỉnh để bảo toàn độ chính xác cosine similarity; thứ hai, kiến trúc Client–Server đa chế độ đòi hỏi `finetune_server.py` giữ trọng số nặng trên GPU qua endpoint `/api/embed` khi chạy `gpu_finetune`, còn `main/` vẫn phải duy trì lớp trừu tượng hóa để tự chạy embedding cục bộ khi chuyển sang `cpu_min`, `cpu_max` hoặc `hybrid` (offline).

---

## 4.6. Hạ tầng Gateway, Worker Manager và Cloudflare Tunnel

Toàn bộ cụm dịch vụ trên Kaggle được khởi chạy tự động qua 4 bước bởi [boot.sh](../kaggle/boot.sh) và [run_kaggle.py](../kaggle/run_kaggle.py), kết nối về máy trạm cục bộ thông qua Cloudflare Tunnel:

```mermaid
sequenceDiagram
    participant Client as Local Backend (main)
    participant CF as Cloudflare Tunnel
    participant GW as Supervisor Gateway (8000)
    participant WM as WorkerManager
    participant FN as Worker gpu_finetune (Ưu tiên 1)
    participant MAX as Worker gpu_max (32B-AWQ)

    Client->>CF: Gửi yêu cầu suy luận (Bearer Token)
    CF->>GW: Chuyển tiếp bảo mật
    GW->>GW: Xác thực Token & Giới hạn tốc độ
    GW->>FN: Điều phối tới Adapter chuyên biệt
    FN-->>GW: Trả về kết quả đã kiểm chứng
    GW-->>Client: Phản hồi JSON

    Note over Client,MAX: Chuyển đổi linh hoạt giữa gpu_finetune và gpu_max
    Client->>GW: Yêu cầu chuyển chế độ (X-Admin-Token)
    GW->>WM: Dừng worker cũ & kiểm tra giải phóng VRAM
    WM->>MAX: Khởi chạy tiến trình mới trên Dual T4
```

Ở lớp cổng vào, [supervisor_gateway.py](../kaggle/gateway/supervisor_gateway.py#L99-L140) tách biệt rạch ròi quyền quản trị (`verify_admin_auth` cho `/api/admin/status`, `/api/admin/switch_mode`, `/api/admin/logs`) và quyền suy luận (`verify_inference_auth` kèm `check_inference_rate_limit`). Khi người dùng chuyển đổi qua lại giữa `gpu_finetune` và `gpu_max`, `WorkerManager` ([worker_manager.py](../kaggle/gateway/worker_manager.py#L47-L279)) sử dụng `kill_process_group` và `GPUVRAMProbe` để xác nhận VRAM đã được giải phóng hoàn toàn trước khi nạp tiến trình mới, ngăn ngừa các lỗi `VRAMReclaimError` hoặc `DrainTimeoutAbortError`.

---

⬅️ [Chương 3: Chi tiết 6 Chế độ Thực thi](./03_chi_tiet_6_che_do_thuc_thi.md) | 📑 [Mục lục](./README.md) | ➡️ [Chương 5: Backend & Pipeline Dữ liệu](./05_backend_pipeline_du_lieu_va_pdf.md)
