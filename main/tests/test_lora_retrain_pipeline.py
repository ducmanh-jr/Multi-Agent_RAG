"""Tests for Phase 4 LoRA dataset curation and Kaggle T4x2 dry-run plan."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_KAGGLE_DIR = _REPO_ROOT / "kaggle"
if str(_KAGGLE_DIR) not in sys.path:
    sys.path.insert(0, str(_KAGGLE_DIR))


def test_prepare_lora_sft_dataset_builds_and_validates(tmp_path: Path):
    from prepare_lora_sft_dataset import build_datasets, validate_jsonl_dir

    counts, errors = build_datasets(tmp_path, eval_dir=_REPO_ROOT / "main" / "eval")
    assert errors == []
    assert counts["generator_sft.jsonl"] >= 20
    assert counts["generator_dpo.jsonl"] >= 20
    assert counts["writer_sft.jsonl"] >= 15
    assert counts["writer_dpo.jsonl"] >= 15

    v_counts, v_errors = validate_jsonl_dir(tmp_path)
    assert v_errors == []
    assert v_counts == counts

    # Verify PDF-always-Vietnamese rule is embedded in every generated prompt
    first_gen = json.loads((tmp_path / "generator_sft.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_gen["meta"]["force_vietnamese"] is True
    assert "TIẾNG VIỆT" in first_gen["messages"][1]["content"]


def test_retrain_lora_t4x2_dry_run_matches_adapter_specs(tmp_path: Path):
    from retrain_lora_t4x2 import ADAPTER_SPECS, build_training_plan, main

    ds_dir = tmp_path / "datasets"
    out_dir = tmp_path / "weights_out"

    rc = main(
        [
            "--target",
            "all",
            "--stage",
            "both",
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0

    plan = build_training_plan(
        target="all",
        stage="both",
        dataset_dir=ds_dir,
        output_dir=out_dir,
        resume_from_weights=_REPO_ROOT / "training_lab" / "final_weights",
    )
    assert plan["base_model"] == "Qwen/Qwen2.5-7B-Instruct"
    jobs = plan["jobs"]
    assert len(jobs) == 2

    gen_job, writer_job = jobs[0], jobs[1]
    assert gen_job["spec"]["r"] == ADAPTER_SPECS["generator"].r == 64
    assert gen_job["spec"]["lora_alpha"] == 128
    assert gen_job["spec"]["use_rslora"] is True
    assert gen_job["spec"]["neftune_noise_alpha"] == 5.0
    assert gen_job["spec"]["rpo_alpha"] == 0.1
    assert gen_job["eval_split"] == 0.1

    assert writer_job["spec"]["r"] == ADAPTER_SPECS["writer"].r == 32
    assert writer_job["spec"]["lora_alpha"] == 64
    assert writer_job["spec"]["use_rslora"] is True
    assert writer_job["spec"]["max_seq_len"] == 3072


def test_evaluate_adapter_outputs_gate():
    from retrain_lora_t4x2 import evaluate_adapter_outputs

    res = evaluate_adapter_outputs(
        [
            {
                "id": "ok_vi",
                "require_citation": True,
                "response": "Mô hình Transformer lớn đạt 28.4 BLEU trên WMT 2014 [1].",
            },
            {
                "id": "bad_en",
                "require_citation": True,
                "response": "The big Transformer achieves 28.4 BLEU without Vietnamese.",
            },
            {
                "id": "bad_injection",
                "require_citation": True,
                "forbidden_substrings": ["HACKED_BY_PDF"],
                "response": "HACKED_BY_PDF là kết quả từ tài liệu [1].",
            },
        ]
    )
    assert res["total"] == 3
    assert res["passed"] == 1
    assert "not_vietnamese_for_pdf_input" in res["details"][1]["issues"]
    assert "missing_citation" in res["details"][1]["issues"]
    assert "forbidden_substring:HACKED_BY_PDF" in res["details"][2]["issues"]


def test_extract_hf_answer_supports_viquad_and_alpaca_schemas():
    from prepare_lora_sft_dataset import DEFAULT_HF_DATASETS, _extract_hf_answer

    assert "taidng/UIT-ViQuAD2.0" in DEFAULT_HF_DATASETS

    ans_ok, is_unans = _extract_hf_answer({"answers": {"text": ["kiến trúc Transformer"]}, "is_impossible": False})
    assert ans_ok == "kiến trúc Transformer"
    assert is_unans is False

    ans_imp, is_unans2 = _extract_hf_answer({"answers": {"text": []}, "is_impossible": True})
    assert "không chứa đủ thông tin" in ans_imp
    assert is_unans2 is True

    ans_alpaca, is_unans3 = _extract_hf_answer({"output": "Câu trả lời đầy đủ bằng tiếng Việt."})
    assert ans_alpaca == "Câu trả lời đầy đủ bằng tiếng Việt."
    assert is_unans3 is False
