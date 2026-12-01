# Fair 4-Baseline Benchmark: Single-Agent vs Pipeline vs Hub-and-Spoke (Research V2)

- **Dataset:** 20 labeled ground-truth tasks across 5 categories (`single_doc_metric_formula`, `multi_doc_synthesis`, `gap_table_recovery`, `unanswerable_trap`, `identity_partial_failure`).
- **Fairness Controls:**
  - Identical 20-task labeled ground-truth multi-document dataset across all 4 baselines
  - Identical local retrieval/extractive engine and zero-external-API deterministic execution
  - Baselines 2, 3, and 4 share the EXACT SAME Fact-Checker, Citation Audit, and Hard Publication Gate
  - Multi-Agent Pipeline vs Hub isolates orchestration & per-PDF coverage / TaskProposal gains rather than verification presence

## Overall Metrics Comparison (9 Metrics)

| Architecture | Evidence Recall | Doc Coverage | Citation Precision | Claim Verif Acc | Hallucination Rate | Task Success Rate | Handoff Efficiency | Latency avg / p95 (ms) | Est. Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Single-Agent Basic | 92.5% | 95.8% | 80.0% | 76.2% | 20.0% | **65.0%** | 100.0% (0/0) | 13.0 / 19.1 | 9413 |
| 2. Single-Agent + Verification | 92.5% | 95.8% | 100.0% | 96.2% | 0.0% | **85.0%** | 100.0% (0/0) | 10.5 / 16.1 | 17359 |
| 3. Multi-Agent Pipeline (+ Same Audit) | 95.4% | 96.7% | 100.0% | 97.7% | 0.0% | **90.0%** | 100.0% (0/0) | 11.0 / 15.4 | 26808 |
| 4. Multi-Agent Hub-and-Spoke (Research V2) | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | **100.0%** | 100.0% (1/1) | 20.4 / 43.1 | 30096 |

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
| `fact_checker` | 4761 |
| `reader` | 7481 |
| `retrieval` | 7820 |
| `summarizer` | 5098 |
| `supervisor` | 471 |
| `writer` | 4465 |

## Key Findings & Honest Limitations

1. **Verification vs Orchestration Separation:** Comparing `Single-Agent Basic` vs `Single-Agent + Verification` isolates the drop in Hallucination Rate achieved by Fact-Checker + Hard Publication Gate alone.
2. **Pipeline vs Hub Orchestration Value:** Comparing `Multi-Agent Pipeline` (with the EXACT SAME Fact-Checker & Citation Audit) vs `Multi-Agent Hub-and-Spoke` isolates the true architectural gain from controlled parallel per-PDF fan-out, canonical per-PDF Reader coverage, duplicate-filename disambiguation, and gap-driven `TaskProposal` replanning.
3. **Limitations:** This suite executes deterministically offline using the local C-Engine retrieval + extractive synthesis + deterministic verification layer so every CI run is 100% reproducible with zero API flake; live cloud LLM latency and generative phrasing variance are tracked separately in `docs/benchmarks/live_25q_regression_baseline.json`.
