# -*- coding: utf-8 -*-
"""
Strict Scientific Evaluation Metrics for Academic Multi-Agent RAG.

Key Corrections over Legacy Metrics:
1. Strict Citation F1:
   - Eliminates artificial inflation (tp = 0.85 * len(cited_set)).
   - Enforces true document/chunk-level intersection between citations and relevant evidence.
2. Strict Abstention Accuracy:
   - For adversarial/unanswerable traps: True 1.0 only if the agent explicitly refuses/abstains.
     Fabricating answers or blabbering irrelevant text receives 0.0.
   - For answerable queries: 1.0 if the agent provides a grounded response; 0.0 if it incorrectly abstains.
3. Strict Groundedness:
   - Requires claims to be supported by specific cited chunks (precision grounding),
     not just 2 coincidental tokens anywhere in the entire multi-page context.
   - Zero tolerance for fabricated numbers, percentages, or years.
"""

import math
import os
import re
from typing import Dict, Any, List, Optional, Sequence, Set, Tuple

from core.verifier import check_entity_value_binding, check_table_cell_binding
from eval.three_layer_evaluator import (
    check_polarity_alignment,
    expand_cross_lingual_tokens,
    extract_canonical_greater_pairs,
    extract_quantities,
    has_refusal_phrasing,
    normalize_pdf_ligatures,
    normalize_word_numbers,
    parse_canonical_number,
)


_STRICT_ABSTENTION_PATTERNS = [
    r"không\s+(?:được\s+|hoàn\s+toàn\s+)*(?:đề\s+cập|nêu|nhắc\s+(?:đến|tới))",
    r"không\s+tìm\s+thấy",
    r"không\s+có\s+(?:thông\s+tin|dữ\s+liệu|bằng\s+chứng)",
    r"(?:không|chưa)\s+đủ\s+bằng\s+chứng",
    r"chưa\s+có\s+dữ\s+liệu",
    r"tài\s+liệu.*không.*(?:đề\s+cập|chứa|nêu|cung\s+cấp)",
    r"insufficient evidence",
    r"not mentioned",
    r"does not mention",
    r"not found in the provided",
    r"no information",
    r"cannot be determined",
]

_STOPWORDS = {
    "và", "của", "cho", "với", "như", "thế", "nào", "được", "khi", "là", "gì",
    "các", "những", "này", "đó", "trong", "để", "có", "từ", "về", "theo",
    "tại", "bởi", "ra", "vào", "lại", "đến", "sẽ", "đã", "đang", "một",
    "the", "and", "for", "with", "from", "this", "that", "are", "was",
    "were", "been", "have", "has", "had", "which", "what", "where", "took", "it",
}


def is_strict_abstention(answer: str) -> bool:
    """Strictly checks if the response is an explicit refusal/abstention."""
    if not answer or not answer.strip():
        return False
    if has_refusal_phrasing(answer):
        return True
    lower = answer.lower()
    for pat in _STRICT_ABSTENTION_PATTERNS:
        if re.search(pat, lower):
            return True
    return False


def extract_numbers_and_years_strict(text: str) -> List[str]:
    """Extract normalized numbers, comma-thousands integers, percentages, decimals, and 4-digit years."""
    cleaned = normalize_pdf_ligatures(text or "")
    cleaned = re.sub(r"\[\d+\]", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:trang|page|mục|section|hình|figure|table|bảng)\s*\d+\b", " ", cleaned)
    cleaned = re.sub(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", " ", cleaned)
    raw_nums = re.findall(r"\b(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)%?\b", cleaned)
    normalized: List[str] = []
    for n in raw_nums:
        pct = "%" if n.endswith("%") else ""
        core = n[:-1] if pct else n
        try:
            _, canon = parse_canonical_number(core)
            norm = f"{canon}{pct}"
        except ValueError:
            norm = n.replace(",", ".")
        if len(norm) == 1 and norm.isdigit():
            continue
        if norm not in normalized:
            normalized.append(norm)
    return normalized


def _numeric_variants_for_match(num: str) -> Set[str]:
    """Builds exact + thousands-equivalent variants (e.g. `10.000` <-> `10000`) while keeping decimals strict."""
    base = num.rstrip("%")
    variants = {num, base, num.replace(".", ","), base.replace(".", ",")}
    if re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", base):
        variants.add(base.replace(".", ""))
    if re.fullmatch(r"[1-9]\d{3,5}", base):
        variants.add(f"{base[:-3]}.{base[-3:]}")
    return variants


def _select_polarity_reference_sentence(claim_sent: str, ctx_sentences: List[str]) -> str:
    """
    Matches `claim_sent` to its closest supporting sentence in a multi-page context so that an unrelated
    negation on page 5 ('does not add inference latency') never false-rejects a positive claim on page 1,
    while true inversions ('It is false that treatment works.' vs 'Treatment works.') still fail cleanly.
    """
    if len(ctx_sentences) <= 1:
        return ctx_sentences[0] if ctx_sentences else ""
    s_toks = expand_cross_lingual_tokens(claim_sent) - _STOPWORDS
    s_nums = set(extract_numbers_and_years_strict(normalize_word_numbers(claim_sent)))
    best_sent = ctx_sentences[0]
    best_score = -1.0
    for cs in ctx_sentences:
        c_toks = expand_cross_lingual_tokens(cs) - _STOPWORDS
        ov = len(s_toks & c_toks)
        c_nums = set(extract_numbers_and_years_strict(normalize_word_numbers(cs)))
        num_ov = len(s_nums & c_nums) if s_nums else 0
        score = ov + 2.5 * num_ov
        if score > best_score:
            best_score = score
            best_sent = cs
    return best_sent


_KNOWN_DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".json", ".jsonl"}
_THOUSANDS_GROUPED_RE = re.compile(r"^[1-9]\d{0,2}(?:[.,]\d{3})+$")
_PLAIN_THOUSANDS_RE = re.compile(r"^[1-9]\d{3,}$")
_DECIMAL_NUMBER_RE = re.compile(r"^\d+[.,]\d+$")


def _normalize_doc_key(doc_id: Any) -> str:
    """
    Normalizes document identifiers while stripping ONLY real document file extensions
    (`.pdf`, `.txt`, `.md`, `.json`, `.jsonl`) so dotted IDs such as arXiv IDs
    (`2301.11111` vs `2301.22222`) remain completely distinct.
    """
    raw = str(doc_id or "").strip().lower()
    if not raw:
        return ""
    base = os.path.basename(raw.replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    if ext in _KNOWN_DOC_EXTENSIONS and stem:
        return stem
    return base


def _keyword_match_variants(keyword: str) -> List[str]:
    norm = " ".join(normalize_pdf_ligatures(str(keyword or "")).casefold().split())
    if not norm:
        return []
    variants: List[str] = [norm]
    # Handle trailing percent sign cleanly when building numeric format variants
    pct = "%" if norm.endswith("%") else ""
    core = norm[:-1].strip() if pct else norm
    if _THOUSANDS_GROUPED_RE.fullmatch(core):
        plain = core.replace(",", "").replace(".", "")
        for cand in (plain, core.replace(",", "."), core.replace(".", ",")):
            v = f"{cand}{pct}"
            if v not in variants:
                variants.append(v)
    elif _PLAIN_THOUSANDS_RE.fullmatch(core) and len(core) <= 9:
        # e.g. "10000" -> "10,000", "10.000"
        grouped_comma = f"{int(core):,}"
        for cand in (grouped_comma, grouped_comma.replace(",", ".")):
            v = f"{cand}{pct}"
            if v not in variants:
                variants.append(v)
    elif _DECIMAL_NUMBER_RE.fullmatch(core):
        # Accept Vietnamese/English decimal separator (14.6 <-> 14,6) without stripping the decimal point!
        swapped = core.replace(".", ",") if "." in core else core.replace(",", ".")
        v = f"{swapped}{pct}"
        if v not in variants:
            variants.append(v)
    return variants


def keyword_matches_text(keyword: str, text: str) -> bool:
    """
    Strict token- and numeric-boundary keyword matcher:
      - Prevents `"14.6"` from matching `"114.6 ms"`, `"14.65 ms"`, or `"146"`.
      - Prevents `"14"` from matching `"14.6"`.
      - Supports ligature normalization, thousands-grouped equivalents (`10,000` <-> `10.000` <-> `10000`),
        and decimal separator variants (`14.6` <-> `14,6`).
    """
    variants = _keyword_match_variants(keyword)
    if not variants:
        return False
    norm_text = " ".join(normalize_pdf_ligatures(str(text or "")).casefold().split())
    if not norm_text:
        return False
    for cand in variants:
        left_guard = r"(?<![0-9a-zA-ZÀ-ỹ_])"
        if cand[0].isdigit():
            left_guard = r"(?<![0-9a-zA-ZÀ-ỹ_])(?<!\d[.,])"
        right_guard = r"(?![0-9a-zA-ZÀ-ỹ_])"
        if cand[-1].isdigit():
            right_guard = r"(?![0-9a-zA-ZÀ-ỹ_])(?![.,]\d)"
        pattern = left_guard + re.escape(cand) + right_guard
        if re.search(pattern, norm_text):
            return True
    return False


def _unit_identity_key(u: Dict[str, Any]) -> Tuple[str, int, str]:
    doc_k = _normalize_doc_key(u.get("doc_id") or u.get("title") or u.get("source_path"))
    try:
        page_k = int(u.get("page_no") if u.get("page_no") is not None else u.get("page", 1))
    except (TypeError, ValueError):
        page_k = 1
    uid = str(u.get("id") or u.get("unit_id") or u.get("chunk_id") or "").strip()
    if uid:
        return (doc_k, page_k, f"id:{uid}")
    txt_head = " ".join(normalize_pdf_ligatures(str(u.get("text") or u.get("content") or "")).split())[:100].lower()
    return (doc_k, page_k, f"txt:{txt_head}")


def _resolve_citation_slots(
    evidence_list: Sequence[Dict[str, Any]],
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Resolves 1-based inline citation markers `[1]..[K]` into evidence unit dicts.
    When Writer's explicit `references` bibliography is supplied, ONLY indices declared in
    `references` are valid citation targets (trailing uncited units in `evidence_list` are
    never accidentally addressable as `[K+1]`).
    """
    ev_dicts = [u for u in (evidence_list or []) if isinstance(u, dict)]
    if references is None:
        return {idx: u for idx, u in enumerate(ev_dicts, 1)}

    ref_dicts = [r for r in references if isinstance(r, dict)]
    if not ref_dicts:
        return {}

    slots: Dict[int, Dict[str, Any]] = {}
    used_ev: Set[int] = set()
    for pos, ref in enumerate(ref_dicts, 1):
        try:
            ref_id = int(ref.get("ref_id") or ref.get("id") or pos)
        except (TypeError, ValueError):
            ref_id = pos
        if ref_id < 1:
            continue
        r_uid = str(ref.get("unit_id") or ref.get("chunk_id") or "").strip()
        r_doc = _normalize_doc_key(ref.get("doc_id") or ref.get("title") or ref.get("source_path"))
        r_page_raw = ref.get("page_no") if ref.get("page_no") is not None else ref.get("page")
        try:
            r_page: Optional[int] = int(r_page_raw) if r_page_raw is not None else None
        except (TypeError, ValueError):
            r_page = None
        r_text = str(ref.get("text") or ref.get("content") or "").strip()
        r_preview = str(ref.get("preview") or "").strip()

        matched: Optional[Dict[str, Any]] = None
        if r_uid:
            for e_idx, u in enumerate(ev_dicts):
                if str(u.get("id") or u.get("unit_id") or u.get("chunk_id") or "").strip() == r_uid:
                    matched = u
                    used_ev.add(e_idx)
                    break
        if matched is None and r_doc:
            for e_idx, u in enumerate(ev_dicts):
                if e_idx in used_ev:
                    continue
                u_doc = _normalize_doc_key(u.get("doc_id") or u.get("title") or u.get("source_path"))
                try:
                    u_page = int(u.get("page_no") if u.get("page_no") is not None else u.get("page", 1))
                except (TypeError, ValueError):
                    u_page = 1
                if u_doc == r_doc and (r_page is None or u_page == r_page):
                    matched = u
                    used_ev.add(e_idx)
                    break
        if matched is not None:
            if r_text and len(r_text) > len(str(matched.get("text") or matched.get("content") or "")):
                merged = dict(matched)
                merged["text"] = r_text
                slots[ref_id] = merged
            else:
                slots[ref_id] = matched
        else:
            slots[ref_id] = {
                "id": r_uid or f"ref_{ref_id}",
                "doc_id": ref.get("doc_id") or ref.get("title") or "",
                "page_no": r_page if r_page is not None else 1,
                "text": r_text or r_preview,
            }
    return slots


def compute_strict_citation_f1(
    answer: str,
    evidence_list: List[Dict[str, Any]],
    gold_keywords: List[str],
    *,
    is_unanswerable: bool = False,
    gold_sources: Optional[Sequence[Tuple[str, int]]] = None,
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[float, float, float]:
    """
    Computes strict Citation Precision, Recall, and F1.
    - Penalizes out-of-range citation markers (e.g., [999], [0]) as false positives in Precision.
    - When Writer's `references` is provided, resolves `[k]` strictly against those declared references
      while keeping Recall grounded over all relevant evidence items.
    - Separates unanswerable/abstention queries (`is_unanswerable=True`) from answerable queries:
      an answerable query with empty evidence or no relevant retrieved evidence scores 0.0, not 1.0.
    - Optionally accepts `gold_sources` as `(doc_id, page_no)` pairs so Recall reflects retrieval misses.
    Returns (precision, recall, f1).
    """
    cited_indices = [int(m) for m in re.findall(r"\[(\d+)\]", answer or "")]
    all_cited_set: Set[int] = set(cited_indices)

    if is_unanswerable:
        if all_cited_set:
            return (0.0, 0.0, 0.0)
        return (1.0, 1.0, 1.0) if is_strict_abstention(answer) else (0.0, 0.0, 0.0)

    slot_map = _resolve_citation_slots(evidence_list, references)
    if (not evidence_list and not slot_map) or not all_cited_set:
        return (0.0, 0.0, 0.0)

    valid_cited_set = {i for i in all_cited_set if i in slot_map}

    if gold_sources:
        normalized_gold: Set[Tuple[str, int]] = set()
        for doc_ref, page_ref in gold_sources:
            try:
                page_int = int(page_ref)
            except (TypeError, ValueError):
                continue
            doc_key = _normalize_doc_key(doc_ref)
            if doc_key:
                normalized_gold.add((doc_key, page_int))
        if not normalized_gold:
            return (0.0, 0.0, 0.0)

        idx_to_gold_key: Dict[int, Tuple[str, int]] = {}
        for idx, ev in slot_map.items():
            ev_doc = _normalize_doc_key(ev.get("doc_id") or ev.get("title") or ev.get("source_path"))
            try:
                ev_page = int(ev.get("page_no") if ev.get("page_no") is not None else ev.get("page", 1))
            except (TypeError, ValueError):
                ev_page = 1
            key = (ev_doc, ev_page)
            if key in normalized_gold:
                idx_to_gold_key[idx] = key

        relevant_indices = set(idx_to_gold_key.keys())
        matched_cited = valid_cited_set & relevant_indices
        tp_precision = len(matched_cited)
        recalled_gold = {idx_to_gold_key[i] for i in matched_cited}

        precision = tp_precision / len(all_cited_set)
        recall = len(recalled_gold) / len(normalized_gold)
    else:
        # Find evidence chunks that strictly match at least one gold keyword (with numeric/token boundaries)
        cleaned_keywords = [
            kw.strip() for kw in (gold_keywords or [])
            if isinstance(kw, str) and (len(kw.strip()) > 1 or kw.strip().isdigit())
        ]
        if not cleaned_keywords:
            return (0.0, 0.0, 0.0)

        relevant_slot_indices: Set[int] = set()
        relevant_unit_keys: Set[Tuple[str, int, str]] = set()
        recalled_unit_keys: Set[Tuple[str, int, str]] = set()

        for idx, ev in slot_map.items():
            txt = str(ev.get("text") or ev.get("content") or "")
            if any(keyword_matches_text(kw, txt) for kw in cleaned_keywords):
                relevant_slot_indices.add(idx)
                uk = _unit_identity_key(ev)
                relevant_unit_keys.add(uk)
                if idx in valid_cited_set:
                    recalled_unit_keys.add(uk)

        # Include uncited relevant units from `evidence_list` in Recall denominator when `references` is narrower
        if references is not None:
            for ev in (evidence_list or []):
                if not isinstance(ev, dict):
                    continue
                txt = str(ev.get("text") or ev.get("content") or "")
                if any(keyword_matches_text(kw, txt) for kw in cleaned_keywords):
                    relevant_unit_keys.add(_unit_identity_key(ev))

        if not relevant_unit_keys:
            return (0.0, 0.0, 0.0)

        tp_precision = len(valid_cited_set & relevant_slot_indices)
        precision = tp_precision / len(all_cited_set)
        if references is None:
            recall = tp_precision / len(relevant_slot_indices)
        else:
            recall = len(recalled_unit_keys) / len(relevant_unit_keys)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return round(precision, 4), round(recall, 4), round(f1, 4)


def compute_strict_groundedness(
    answer: str,
    evidence_list: List[Dict[str, Any]],
    is_unanswerable: bool = False,
    *,
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> float:
    """
    Strict Groundedness (Faithfulness):
    - Splits answer into sentences.
    - When a sentence carries inline citations `[k]`, evaluates it STRICTLY against ONLY those cited
      sources (resolved via Writer's `references` when provided; out-of-range markers fail immediately).
    - Enforces polarity alignment, directed comparative alignment, strict quantity/unit matching,
      same-sentence/same-table-row entity-value binding (`check_entity_value_binding` & `check_table_cell_binding`),
      and cross-lingual token support (>= 0.45).
    """
    if not answer or not answer.strip():
        return 1.0 if is_unanswerable else 0.0

    abstained = is_strict_abstention(answer)
    if is_unanswerable:
        return 1.0 if abstained else 0.0
    if abstained:
        # Erroneously abstained on answerable question
        return 0.0

    slot_map = _resolve_citation_slots(evidence_list, references)
    all_units = [u for u in (evidence_list or []) if isinstance(u, dict)]
    if not all_units and slot_map:
        all_units = list(slot_map.values())
    if not all_units and not slot_map:
        return 0.0

    # Sentence-level claim verification WITHOUT dropping short factual sentences (<= 25 chars).
    # Keep trailing citation brackets placed after sentence punctuation (e.g. `28.4. [1] [2]`)
    # attached to their sentence so every `[k]` scopes that sentence instead of being split off.
    clean_ans = normalize_pdf_ligatures(re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL))
    clean_ans = re.sub(
        r"([.!?])\s+(\[\d+\](?:\s*\[\d+\])*)",
        lambda m: m.group(1) + re.sub(r"\s+", "", m.group(2)),
        clean_ans,
    )
    raw_sents = []
    for seg in re.split(r"(?<=[.!?])(?:\[\d+\])*\s+|\n+", clean_ans):
        s_clean = seg.strip()
        if not s_clean or s_clean.startswith("#") or set(s_clean) <= {"-", "=", "*"}:
            continue
        s_no_cite = re.sub(r"\[\d+\]", "", s_clean).strip()
        if len(s_no_cite) >= 2:
            raw_sents.append(s_clean)
    if not raw_sents:
        return 0.0

    scope_cache: Dict[Optional[Tuple[int, ...]], Tuple[str, List[Dict[str, Any]], List[str], List[Any], Set[str], Set[str], Set[Tuple[str, str]]]] = {}

    def _get_scope_bundle(cited_ids: Tuple[int, ...] | None):
        if cited_ids in scope_cache:
            return scope_cache[cited_ids]
        if cited_ids is not None:
            units_for_scope = [slot_map[i] for i in cited_ids if i in slot_map]
        else:
            units_for_scope = all_units
        ctx_text = normalize_pdf_ligatures(
            "\n".join(str(u.get("text") or u.get("content") or "") for u in units_for_scope)
        )
        ctx_sents = [
            seg.strip()
            for seg in re.split(r"(?<=[.!?])\s+|\n+", ctx_text)
            if len(seg.strip()) >= 8
        ] or ([ctx_text] if ctx_text.strip() else [])
        bundle = (
            ctx_text,
            units_for_scope,
            ctx_sents,
            extract_quantities(ctx_text),
            set(extract_numbers_and_years_strict(normalize_word_numbers(ctx_text))),
            expand_cross_lingual_tokens(ctx_text) - _STOPWORDS,
            extract_canonical_greater_pairs(ctx_text),
        )
        scope_cache[cited_ids] = bundle
        return bundle

    verified_count = 0
    for s in raw_sents:
        cited_in_s = list(dict.fromkeys(int(m) for m in re.findall(r"\[(\d+)\]", s)))
        if cited_in_s and any(cid not in slot_map for cid in cited_in_s):
            # Strict out-of-range citation guard: any fabricated/invalid `[k]` (even paired with
            # a valid `[1]`, e.g. `[1] [999]` or `[1][10000]`) fails groundedness for this sentence.
            continue
        scope_key: Optional[Tuple[int, ...]] = tuple(cited_in_s) if cited_in_s else None
        (
            scoped_context,
            scoped_units,
            ctx_sentences,
            ctx_quants,
            ctx_nums_str,
            ctx_bilingual_tokens,
            ctx_rel_pairs,
        ) = _get_scope_bundle(scope_key)
        if not scoped_units or not scoped_context.strip():
            # Either all cited `[k]` markers were out of range, or the cited source has empty text
            continue

        # 1. Sentence-focused negation polarity alignment against the closest supporting context sentence
        polarity_ref = _select_polarity_reference_sentence(s, ctx_sentences)
        pol_ok, _ = check_polarity_alignment(s, polarity_ref)
        if not pol_ok:
            continue

        # 2. Directed subject-object comparison alignment when comparative entities appear
        s_rel_pairs = extract_canonical_greater_pairs(s)
        if s_rel_pairs and ctx_rel_pairs:
            if any((lo, hi) in ctx_rel_pairs for hi, lo in s_rel_pairs):
                continue

        # 3. Quantity + unit + word-number verification ("fourteen" <-> "14" <-> "mười bốn", "km/h" != "m/h")
        s_quants = extract_quantities(s)
        num_ok = True
        for s_val, s_unit, s_raw in s_quants:
            alt_vals = [s_val]
            if re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", s_raw):
                alt_vals.append(float(s_raw.replace(".", "")))
            matched_q = any(
                any(math.isclose(c_val, av, abs_tol=1e-4) for av in alt_vals)
                and (not s_unit or not c_unit or s_unit == c_unit)
                for c_val, c_unit, _ in ctx_quants
            )
            if not matched_q:
                num_ok = False
                break
        if not num_ok:
            continue

        for num in extract_numbers_and_years_strict(normalize_word_numbers(s)):
            raw_variants = _numeric_variants_for_match(num)
            float_candidates = []
            for v in raw_variants:
                if re.match(r"^-?\d+(?:\.\d+)?$", v):
                    float_candidates.append(float(v))
            if not (raw_variants & ctx_nums_str) and not any(
                any(math.isclose(c_val, fv, abs_tol=1e-4) for fv in float_candidates)
                for c_val, _, _ in ctx_quants
            ):
                num_ok = False
                break
        if not num_ok:
            continue

        # 4. Same-sentence / same-clause / same-table-row entity-value binding on the scoped evidence
        bind_ok, _ = check_entity_value_binding(s, scoped_context)
        if not bind_ok:
            continue
        tbl_ok, _ = check_table_cell_binding(s, scoped_units)
        if not tbl_ok:
            continue

        # 5. Cross-lingual token support (supports faithful EN<->VI translations as well as monolingual)
        s_norm = normalize_word_numbers(re.sub(r"\[\d+\]", " ", s)).lower()
        s_tokens = {
            w for w in re.findall(r"[a-z0-9à-ỹ]+", s_norm)
            if w not in _STOPWORDS and (len(w) > 1 or w.isdigit())
        }
        if not s_tokens:
            continue
        s_expanded = expand_cross_lingual_tokens(s) - _STOPWORDS
        direct_hits = len(s_tokens & ctx_bilingual_tokens)
        bridged_hits = len(s_expanded & ctx_bilingual_tokens)
        overlap = max(direct_hits / len(s_tokens), min(1.0, bridged_hits / max(len(s_tokens), 1)))
        if overlap >= 0.45:
            verified_count += 1

    return round(verified_count / len(raw_sents), 4)


def compute_strict_abstention_accuracy(
    answer: str,
    is_unanswerable: bool,
    trap_entities: List[str] = None,
) -> float:
    """
    Strict Abstention Accuracy:
    - If unanswerable: Must explicitly abstain AND not state trap_entities without refusal framing (1.0).
    - If answerable: Must provide a non-empty non-abstaining response (1.0).
    """
    if not answer or not answer.strip():
        return 0.0
    abstained = is_strict_abstention(answer)
    if is_unanswerable:
        if not abstained:
            return 0.0
        if trap_entities:
            lower = answer.lower()
            # Reject leaky responses that assert concrete quantities alongside trap entities
            if extract_quantities(answer) and any(ent.lower() in lower for ent in trap_entities if ent):
                return 0.0
        return 1.0
    return 1.0 if not abstained else 0.0
