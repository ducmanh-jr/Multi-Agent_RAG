# -*- coding: utf-8 -*-
"""
Verbatim excerpts from final/multi:kaggle/workers/finetune_server.py (commit 100dde0eab29aa36049636a09d7f4331a27da92e).
Note: _models["reader"] is checked in capabilities and /api/reader/layout, but load_hf_dual_gpu_cluster() only loads
qwen_cluster / qwen_cluster_gpu1 (and factcheck/embedding/reranker loaders), leaving /api/reader/layout as a 501/stub.
"""

# --- Lines 572-576: Request Schema ---
class LayoutRequest(BaseModel):
    pdf_path: str
    pages: list[int] = []

ReaderLayoutRequest = LayoutRequest

# --- Lines 690-695: Worker Capabilities Advertisement ---
        "writer": ("writer" in _loaded_adapters) and ("qwen_cluster" in _models),
        "fact_checker_nli": "factcheck" in _models,
        "layout_reader": "reader" in _models,
        "embedding": "embedding" in _models,
        "reranker": "reranker" in _models,
    }

# --- Lines 899-906: /api/reader/layout Endpoint ---
@app.post("/api/reader/layout")
def reader_layout_endpoint(req: ReaderLayoutRequest):
    if "reader" not in _models:
        raise HTTPException(
            status_code=501,
            detail="Capability 'layout_reader' (02_agent2_reader LayoutLMv3) chưa được nạp trên worker này.",
        )
    return {"layouts": []}
