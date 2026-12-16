"""Standalone schema, class-distribution, heuristic, and metric tests for Agent 2 LayoutLMv3."""

from __future__ import annotations

import importlib
import json
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LAYOUT_ROOT = REPO_ROOT / "training" / "layoutlmv3"
DATASET_ROOT = REPO_ROOT / "training" / "dataset"
for _p in (str(LAYOUT_ROOT), str(DATASET_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from generate_rich_doclaynet_data import LABEL2ID, classify_block  # noqa: E402
from src.config import DOCLAYNET_LABELS, Agent2TrainingConfig  # noqa: E402


def test_doclaynet_144_jsonl_schema_integrity():
    ds_path = DATASET_ROOT / "layout_doclaynet_144.jsonl"
    assert ds_path.is_file()

    lines = [l for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 144

    for idx, line in enumerate(lines):
        row = json.loads(line)
        tokens = row["tokens"]
        bboxes = row["bboxes"]
        tags = row["ner_tags"]
        assert len(tokens) == len(bboxes) == len(tags), f"Row {idx} length mismatch"
        assert len(tokens) > 0
        for box in bboxes:
            assert isinstance(box, list) and len(box) == 4
            assert all(isinstance(c, int) and 0 <= c <= 1000 for c in box)
        assert all(isinstance(t, int) and 0 <= t < len(DOCLAYNET_LABELS) for t in tags)


def test_doclaynet_144_class_distribution_and_bbox_bounds():
    ds_path = DATASET_ROOT / "layout_doclaynet_144.jsonl"
    lines = [l for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 144

    total_tokens = 0
    tag_counts: Counter[int] = Counter()
    min_coord, max_coord = 1000, 0

    for line in lines:
        row = json.loads(line)
        total_tokens += len(row["tokens"])
        tag_counts.update(int(t) for t in row["ner_tags"])
        for box in row["bboxes"]:
            for coord in box:
                c = int(coord)
                assert 0 <= c <= 1000
                min_coord = min(min_coord, c)
                max_coord = max(max_coord, c)

    assert total_tokens == 53896
    assert tag_counts[9] == 32939  # Text
    assert tag_counts[6] == 0      # Picture
    assert 0 <= min_coord <= max_coord <= 1000


def test_doclaynet_config_and_classify_block_heuristics():
    cfg = Agent2TrainingConfig()
    assert len(DOCLAYNET_LABELS) == 11
    assert cfg.base_model_id == "microsoft/layoutlmv3-base"
    assert cfg.max_seq_length == 512

    h = 1000.0
    assert classify_block("Chapter 1 Overview", (50, 20, 400, 60), h) == LABEL2ID["Page-header"]
    assert classify_block("Copyright 2026", (50, 930, 400, 970), h) == LABEL2ID["Page-footer"]
    assert classify_block("Figure 2: System overview.", (50, 300, 500, 340), h) == LABEL2ID["Caption"]
    assert classify_block("Model 1 2 3\nBase 4 5 6\nOurs 7 8 9", (50, 300, 500, 450), h) == LABEL2ID["Table"]
    assert classify_block("L = ∑ x_i", (50, 300, 300, 340), h) == LABEL2ID["Formula"]
    assert classify_block("1. First bullet item in list.", (50, 300, 500, 340), h) == LABEL2ID["List-item"]
    assert classify_block("1 Footnote explanation at bottom.", (50, 860, 500, 895), h) == LABEL2ID["Footnote"]
    assert classify_block("DEEP RESEARCH RAG", (50, 110, 500, 150), h) == LABEL2ID["Title"]
    assert classify_block("Method Architecture", (50, 250, 300, 280), h) == LABEL2ID["Section-header"]
    assert classify_block(
        "This is a standard body text paragraph explaining the full experimental setup in detail.",
        (50, 300, 550, 420),
        h,
    ) == LABEL2ID["Text"]


def _install_pure_python_sklearn_metrics(monkeypatch):
    def accuracy_score(y_true, y_pred):
        return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

    def precision_recall_fscore_support(y_true, y_pred, average=None, labels=None, zero_division=0):
        precs, recs, f1s, sups = [], [], [], []
        for lbl in labels:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
            sup = sum(1 for t in y_true if t == lbl)
            prec = tp / (tp + fp) if (tp + fp) > 0 else float(zero_division)
            rec = tp / (tp + fn) if (tp + fn) > 0 else float(zero_division)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else float(zero_division)
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
            sups.append(sup)
        return np.array(precs), np.array(recs), np.array(f1s), np.array(sups)

    def f1_score(y_true, y_pred, average="macro", zero_division=0):
        present = sorted(set(y_true) | set(y_pred))
        _, _, f1s, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=present, zero_division=zero_division
        )
        return float(np.mean(f1s)) if len(f1s) else float(zero_division)

    sk_mod = types.ModuleType("sklearn")
    metrics_mod = types.ModuleType("sklearn.metrics")
    metrics_mod.accuracy_score = accuracy_score
    metrics_mod.f1_score = f1_score
    metrics_mod.precision_recall_fscore_support = precision_recall_fscore_support
    sk_mod.metrics = metrics_mod
    monkeypatch.setitem(sys.modules, "sklearn", sk_mod)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", metrics_mod)


def test_compute_layout_metrics_ignores_pad_tokens(monkeypatch):
    try:
        evaluator_mod = importlib.import_module("src.evaluator")
    except (AttributeError, ImportError):
        sys.modules.pop("src.evaluator", None)
        _install_pure_python_sklearn_metrics(monkeypatch)
        evaluator_mod = importlib.import_module("src.evaluator")

    logits = np.zeros((1, 4, 11), dtype=np.float32)
    logits[0, 0, 9] = 10.0  # pred Text (true Text=9 -> TP)
    logits[0, 1, 9] = 10.0  # pred Text (true Table=8 -> FP for Text, FN for Table)
    logits[0, 2, 0] = 10.0  # ignored (-100)
    logits[0, 3, 0] = 10.0  # ignored (-100)
    labels = np.array([[9, 8, -100, -100]], dtype=np.int64)

    metrics = evaluator_mod.compute_layout_metrics((logits, labels))
    assert metrics["accuracy"] == 0.5
    assert metrics["f1_text"] == 0.6667
    assert metrics["f1_table"] == 0.0
