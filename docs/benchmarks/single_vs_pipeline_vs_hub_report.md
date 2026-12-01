# Fair 4-Baseline Benchmark: Single-Agent vs Pipeline vs Hub-and-Spoke (Research V2)

- **Dataset:** 20 labeled ground-truth tasks across 5 categories (`single_doc_metric_formula`, `multi_doc_synthesis`, `gap_table_recovery`, `unanswerable_trap`, `identity_partial_failure`).
- **Fairness Controls:**
  - Identical 20-task labeled ground-truth multi-document dataset across all 4 baselines
  - Identical local retrieval/extractive engine and zero-external-API deterministic execution
  - Baselines 2, 3, and 4 share the EXACT SAME Fact-Checker, Citation Audit, and Hard Publication Gate
  - Baselines 3 & 4 execute REAL compiled LangGraph `StateGraph` (`build_research_rag_graph` in `pipeline` vs `hub` mode), including `SupervisorHub`, `parallel_dispatch_node`, `AgentTaskExecutor`, `TaskScheduler`, and `apply_publication_gate`

## Overall Metrics Comparison (9 Metrics)

| Architecture | Evidence Recall | Doc Coverage | Citation Precision | Claim Verif Acc | Hallucination Rate | Task Success Rate | Handoff Efficiency | Latency avg / p95 (ms) | Est. Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Single-Agent Basic | 92.5% | 95.8% | 80.0% | 76.2% | 20.0% | **65.0%** | 100.0% (0/0) | 63.6 / 127.4 | 9413 |
| 2. Single-Agent + Verification | 92.5% | 95.8% | 100.0% | 96.2% | 0.0% | **85.0%** | 100.0% (0/0) | 43.9 / 76.0 | 17359 |
| 3. Multi-Agent Pipeline (+ Same Audit) | 96.7% | 96.7% | 100.0% | 98.3% | 0.0% | **90.0%** | 100.0% (0/0) | 361.6 / 465.4 | 27726 |
| 4. Multi-Agent Hub-and-Spoke (Research V2) | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | **100.0%** | 71.4% (5/7) | 543.4 / 999.8 | 41732 |

## Per-Category Task Success & Document Coverage

| Category | Single Basic | Single + Verif | MA Pipeline | MA Hub (V2) |
| :--- | :---: | :---: | :---: | :---: |
| `single_doc_metric_formula` | 100% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |
| `multi_doc_synthesis` | 67% (cov 94%) | 67% (cov 94%) | 83% (cov 97%) | **100%** (cov 100%) |
| `gap_table_recovery` | 100% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |
| `unanswerable_trap` | 0% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |
| `identity_partial_failure` | 50% (cov 75%) | 50% (cov 75%) | 50% (cov 75%) | **100%** (cov 100%) |

## Per-Agent Estimated Token Distribution (Multi-Agent Hub)

| Agent Role | Estimated Tokens |
| :--- | :---: |
| `fact_checker` | 5694 |
| `reader` | 7616 |
| `retrieval` | 14604 |
| `summarizer` | 6095 |
| `supervisor` | 3292 |
| `writer` | 4431 |

## Key Findings & Honest Limitations

1. **Verification vs Orchestration Separation:** Comparing `Single-Agent Basic` vs `Single-Agent + Verification` isolates the drop in Hallucination Rate achieved by Fact-Checker + Hard Publication Gate alone.
2. **Pipeline vs Hub Orchestration Value (Real LangGraph Runtime):** Both `Multi-Agent Pipeline` and `Multi-Agent Hub-and-Spoke` execute the real compiled LangGraph `StateGraph` (`build_research_rag_graph`) with identical specialist verification & Publication Gate — isolating the real orchestration gain from `SupervisorHub`, controlled parallel fan-out via `AgentTaskExecutor`, canonical per-PDF Reader coverage, duplicate-filename disambiguation, and gap-driven `TaskProposal` replanning.
3. **Limitations:** This suite runs deterministically offline using local retrieval + extractive synthesis + deterministic verification so every CI run is 100% reproducible with zero API flake; live cloud LLM latency, generative phrasing variance, and remote model costs are NOT captured here (the prior `1819c5c` live Kaggle run is tracked separately in `docs/benchmarks/live_25q_regression_baseline.json`).
