# -*- coding: utf-8 -*-
"""Analyze exact token/page/label/bbox statistics for layout_doclaynet_144.jsonl."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
import sys

_ROUND1_ROOT = Path(__file__).resolve().parents[1] / "round1_layoutlmv3"
if str(_ROUND1_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROUND1_ROOT))

from src.config import DOCLAYNET_LABELS  # noqa: E402


def analyze_dataset(dataset_path: Path, out_path: Path) -> dict:
    raw_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    lines = [line for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    total_pages = len(lines)

    token_counts_per_page: list[int] = []
    label_token_counter: Counter[int] = Counter()
    label_page_presence: Counter[int] = Counter()

    min_coord = None
    max_coord = None
    invalid_box_count = 0
    out_of_range_coords_count = 0

    for line in lines:
        item = json.loads(line)
        tokens = item.get("tokens", [])
        bboxes = item.get("bboxes", [])
        tags = item.get("ner_tags", [])
        token_counts_per_page.append(len(tokens))

        present_in_page: set[int] = set()
        for tag in tags:
            t_int = int(tag)
            label_token_counter[t_int] += 1
            present_in_page.add(t_int)
        for t_int in present_in_page:
            label_page_presence[t_int] += 1

        for box in bboxes:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                invalid_box_count += 1
                continue
            for coord in box:
                c_val = int(coord)
                min_coord = c_val if min_coord is None else min(min_coord, c_val)
                max_coord = c_val if max_coord is None else max(max_coord, c_val)
                if c_val < 0 or c_val > 1000:
                    out_of_range_coords_count += 1

    total_tokens = sum(token_counts_per_page)
    pages_exceeding_512 = sum(1 for n in token_counts_per_page if n > 512)

    per_label = []
    for idx, label_name in enumerate(DOCLAYNET_LABELS):
        tok_cnt = int(label_token_counter.get(idx, 0))
        pct = round((tok_cnt / total_tokens) * 100.0, 2) if total_tokens else 0.0
        per_label.append(
            {
                "id": idx,
                "label": label_name,
                "token_count": tok_cnt,
                "token_pct": pct,
                "pages_present": int(label_page_presence.get(idx, 0)),
            }
        )

    stats = {
        "dataset_file": dataset_path.name,
        "dataset_sha256": dataset_sha256,
        "total_pages": total_pages,
        "total_tokens": total_tokens,
        "tokens_per_page": {
            "min": min(token_counts_per_page) if token_counts_per_page else 0,
            "median": statistics.median(token_counts_per_page) if token_counts_per_page else 0,
            "mean": round(statistics.mean(token_counts_per_page), 2) if token_counts_per_page else 0.0,
            "max": max(token_counts_per_page) if token_counts_per_page else 0,
        },
        "pages_exceeding_512_tokens": pages_exceeding_512,
        "pages_exceeding_512_pct": round((pages_exceeding_512 / total_pages) * 100.0, 2) if total_pages else 0.0,
        "bbox_stats": {
            "min_coord": min_coord,
            "max_coord": max_coord,
            "invalid_box_count": invalid_box_count,
            "out_of_range_coords_count": out_of_range_coords_count,
        },
        "per_label_breakdown": per_label,
    }

    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    result = analyze_dataset(
        base_dir / "layout_doclaynet_144.jsonl",
        base_dir / "doclaynet_144_stats.json",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
