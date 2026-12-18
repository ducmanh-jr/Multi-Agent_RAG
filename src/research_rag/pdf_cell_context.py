"""Read audited table coordinates from the exact PDF used to register them."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from decimal import Decimal

from .state import EvidenceRef, SourceChunk


def coordinate_chunks(page, document_hash: str, tables: list[dict]) -> list[SourceChunk]:
    if not tables:
        return []
    page_words = page.get_text("words")

    def read(box):
        left, top, right, bottom = box
        words = " ".join(word[4] for word in page_words
                         if left <= (word[0] + word[2]) / 2 < right
                         and top <= (word[1] + word[3]) / 2 < bottom)
        return unicodedata.normalize("NFKC", words)

    def label_text(box):
        return re.sub(r"([+−])\s+(?=\w)", r"\1", read(box))

    chunks = []
    for table in tables:
        caption = read(table["caption"])
        number = table["number"]
        if not re.match(rf"^Table {re.escape(number)}\b", caption):
            raise ValueError("Table caption does not match the audited coordinates")
        for panel_index, panel in enumerate(table["panels"]):
            group = read(panel["group"]) if "group" in panel else ""
            headers = [read(box) for box in panel["headers"]]
            if not all(headers) or len(set(headers)) != len(headers):
                raise ValueError("Table column coordinates did not resolve unique headers")
            for row_index, row in enumerate(panel["rows"]):
                labels = [label_text(box) for box in row["labels"]]
                label = " / ".join(labels)
                if not labels or not all(labels) or len(row["values"]) != len(headers):
                    raise ValueError("Table row coordinates did not match the header")
                for column_index, (column, box) in enumerate(zip(headers, row["values"])):
                    raw = read(box)
                    scalar = re.fullmatch(r"([+−-]?\d+(?:\.\d+)?)(?:\s*±\s*(\d+(?:\.\d+)?)%)?", raw)
                    if scalar is None or (scalar[2] and table["unit"] != "%"):
                        continue
                    source_id = (f"pdf:{document_hash}:p{page.number}:table{number}:"
                                 f"r{panel_index}-{row_index}:c{column_index}")
                    scope = " | ".join(filter(None, (group, label, column)))
                    value = raw + "%" if table["unit"] == "%" and not scalar[2] else raw
                    chunks.append({
                        "doc_id": source_id, "source_id": source_id,
                        "text": f"{caption}\n{scope} | {value}",
                        "metadata": {"page_no": page.number, "bbox": box, "label": "table_cell",
                                     "source_tool": "pdf_coordinates", "table_number": number,
                                     "row_group": group, "row_label": label, "column": column,
                                     "raw_value": scalar[1], "unit": table["unit"],
                                     **({"standard_error": scalar[2]} if scalar[2] else {})},
                        "score": 0.0, "method": "reader",
                    })
    return chunks


def relevant_coordinate_cells(question: str, chunks: list[SourceChunk]) -> list[SourceChunk]:
    names = set(re.findall(r"\btable\s+(\d+[a-z]?)\b", question.casefold()))
    if len(names) != 1:
        return []

    def terms(text):
        return set(re.findall(r"[+−-]?\w+", text.casefold()))

    query = terms(question)
    query_unsigned = {token.lstrip("+−-") for token in query}
    matches = []
    for chunk in chunks:
        meta = chunk["metadata"]
        if meta.get("source_tool") != "pdf_coordinates" or meta["table_number"] not in names:
            continue
        column = terms(meta["column"])
        row = terms(meta["row_label"])
        group = terms(meta["row_group"])
        if column and column <= query and row & query:
            # Keep opposite-sign rows visible as alternatives, but prefer an exact signed match.
            near = {token.lstrip("+−-") for token in row} & query_unsigned
            matches.append(((len(near) + len(group & query), len(row & query)), chunk))
    return [chunk for _, chunk in sorted(matches, key=lambda match: match[0], reverse=True)[:8]]


_METRIC = r"(?:exact[- ]match )?accuracy"
_VALUE = r"(?P<value>\d+(?:\.\d+)?)\s*%"
_CELL_CLAIMS = (
    re.compile(
        rf"(?P<condition>(?:with|without) [^,]+), (?P<model>.+?) (?:achieved|recorded|had) "
        rf"{_VALUE} (?P<metric>{_METRIC}) on (?:the )?(?P<column>.+?)"
        r"(?: (?:database|dataset|benchmark))?\.", re.I),
    re.compile(
        rf"(?:the )?(?:reported )?(?P<column>[\w.-]+) (?P<metric>{_METRIC}) for "
        rf"(?P<model>.+?) with (?P<condition>.+?) (?:is|was) {_VALUE}\.", re.I),
    re.compile(
        rf"(?:the )?(?:reported )?(?P<column>[\w.-]+) (?P<metric>{_METRIC}) for "
        rf"(?P<model>.+?) in (?:the )?(?P<condition>[+−-]\w+) ablation (?:is|was) {_VALUE}\.", re.I),
)


_ACCURACY_LIST = re.compile(
    r"(?:The )?(?P<column>[\w.-]+) accuracy (?:of|for) (?P<model>.+?) under "
    r"(?P<settings>.+?) in Table (?P<table>\d+[a-z]?)[.?]?", re.I)
_SETTING_VALUE = re.compile(rf"under (?P<setting>[+−-]?[\w-]+(?: [\w-]+)*) is {_VALUE}", re.I)


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("−", "-").split())


def audited_accuracy_references(question: str, pdf_path: str, chunks: list[SourceChunk]) -> list[EvidenceRef]:
    """Resolve a direct accuracy lookup by the labels physically read from the audited table."""
    query = _normalize(question)
    for phrase, translation in (
        ("không fine-tuning", "without fine-tuning"), ("có fine-tuning", "with fine-tuning"),
        ("độ chính xác exact-match", "exact-match accuracy"), ("độ chính xác", "accuracy"),
        ("trung bình", "average"), ("bao nhiêu phần trăm", "what"), ("bao nhiêu", "what"),
        ("khi", "when"), ("đạt", "achieve"), ("trên", "on"),
        ("ở", "in"), ("bảng", "table"), ("csdl", "database"),
    ):
        query = re.sub(rf"(?<!\w){phrase}(?!\w)", translation, query)
    table_pattern = r"\btable (\d+[a-z]?)\b"
    names = re.findall(table_pattern, query)
    metrics = re.findall(rf"\b{_METRIC}\b", query)
    if len(names) != 1 or len(metrics) != 1 or "what" not in query.split():
        return []
    cells = [c for c in chunks if c["metadata"].get("source_tool") == "pdf_coordinates"
             and c["metadata"]["table_number"].casefold() == names[0]]
    if not cells:
        return []
    qualifier = re.search(table_pattern + r" of ([\w -]+?)(?=,| what\b)", query)
    if qualifier:
        import fitz

        with fitz.open(pdf_path) as document:
            introduction = _normalize(document[0].get_text()[:1800])
        if not re.search(rf"(?<!\w){re.escape(qualifier[2])}(?!\w)", introduction):
            return []
        query = query[:qualifier.start()] + f"table {names[0]}" + query[qualifier.end():]
    query = re.sub(table_pattern, "", query)
    query = re.sub(rf"\b{_METRIC}\b", "", query)

    def pattern(phrase):
        return rf"(?<![\w+\-]){re.escape(phrase)}(?![\w+\-])"

    def row_name(cell):
        return re.sub(r"^\([a-z0-9]+\)\s+", "", _normalize(cell["metadata"]["row_label"]))

    model_names = defaultdict(dict)
    for cell in cells:
        group = _normalize(cell["metadata"]["row_group"])
        row = row_name(cell)
        if group and not row.startswith("w. ") and " / " not in row:
            model_names[group][row] = cell["metadata"]["row_label"].split(") ", 1)[-1]
    groups = {g for c in cells if (g := _normalize(c["metadata"]["row_group"]))}
    explicit_group = any(re.search(pattern(g), query) for g in groups)
    glue = set("what was is the of for did achieve record on in at when under with using database dataset "
               "representation-level ablation reported result accuracy".split())
    results = []
    scopes = set()
    for cell in cells:
        meta = cell["metadata"]
        row = row_name(cell)
        model, _, setting = row.partition(" / ")
        group = _normalize(meta["row_group"])
        variant = row.startswith("w. ") and bool(group) and len(model_names[group]) == 1
        if variant:
            model = next(iter(model_names[group]))
            setting = re.sub(r"\s*\+\s*", " and ", row[3:])
            setting = re.sub(r"\bdesc\b", "description", setting)
        if (not group and not setting) or (group and not explicit_group and not variant):
            continue
        caption = cell["text"].partition("\n")[0]
        metric = re.search(rf"\b{_METRIC}\b", caption, re.I)
        if not metric or (metrics[0] != "accuracy" and _normalize(metric[0]).replace("-", " ") != metrics[0].replace("-", " ")):
            continue
        column = _normalize(meta["column"])
        column_query = "average" if column == "avg" and re.search(r"\baverage\b", query) else column
        phrases = [model, column_query] + ([setting] if setting else []) + ([group] if explicit_group and group else [])
        remaining = query
        for phrase in sorted(phrases, key=len, reverse=True):
            remaining, count = re.subn(pattern(phrase), " ", remaining, count=1)
            if not count:
                break
        else:
            if set(re.findall(r"[+\-]?[\w]+(?:[-][\w]+)*", remaining)) - glue:
                continue
            raw = meta["raw_value"]
            if meta["unit"] != "%" or not re.fullmatch(r"\d+(?:\.\d+)?", raw) or not 0 <= Decimal(raw) <= 100:
                continue
            scope = (model, setting, group, column)
            if scope in scopes:
                return []
            scopes.add(scope)
            number = raw + "%" if not meta.get("standard_error") else f'{raw} ± {meta["standard_error"]}%'
            if group:
                base = model_names[group][model] if variant else meta["row_label"].split(") ", 1)[-1]
                subject = f"{base} with {setting}" if variant else base
                measure = "average accuracy" if column == "avg" else f"{_normalize(metric[0])} on {meta['column']}"
                claim = f'{meta["row_group"]}, {subject} achieved {number} {measure} in Table {names[0]}.'
            else:
                subject, _, setup = meta["row_label"].partition(" / ")
                claim = f'The {meta["column"]} accuracy for {subject} with {setup} is {number} in Table {names[0]}.'
            results.append({"claim": claim, "source_id": cell["source_id"], "text": cell["text"]})
    if len(results) == 1:
        return results
    if len(results) == 2 and not explicit_group and len({(m, s, c) for m, s, _, c in scopes}) == 1:
        return results
    return []


def accuracy_list_request(question):
    """Read an explicit list of settings for one model, dataset and table."""
    request = _ACCURACY_LIST.fullmatch(question.strip())
    if request is None:
        return None
    settings = re.split(r",\s*(?:and\s+)?|\s+and\s+", request["settings"], flags=re.I)
    names = {_normalize(setting) for setting in settings}
    if not 2 <= len(settings) <= 4 or len(names) != len(settings):
        return None
    return request, names


def split_accuracy_list(question, claim):
    """Split the Generator's values without substituting numbers from the table."""
    requested = accuracy_list_request(question)
    if requested is None:
        return []
    request, settings = requested
    prefix = rf"(?:The )?{re.escape(request['column'])} accuracy (?:of|for) {re.escape(request['model'])} "
    body = re.fullmatch(prefix + r"(.+)\.", claim, re.I)
    if body is None:
        return []
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", body[1], flags=re.I)
    parsed = [_SETTING_VALUE.fullmatch(part) for part in parts]
    if (len(parts) != len(settings) or not all(parsed)
            or {_normalize(part["setting"]) for part in parsed} != settings):
        return []
    return [f'The {request["column"]} accuracy for {request["model"]} with {part["setting"]} is {part["value"]}%.'
            for part in parsed]


def check_coordinate_claim(claim: str, context: str, source_id: str, question: str,
                           chunks: list[SourceChunk]) -> tuple[str, str]:
    """Check a single scoped value against the Reader's audited PDF cells."""
    unknown = "not_enough_info"
    parsed = None
    named_tables = set(re.findall(r"\btable\s+(\d+[a-z]?)\b", question.casefold()))
    suffix = re.search(r" in Table (\d+[a-z]?)\.$", claim, re.I)
    if len(named_tables) != 1 or (suffix and suffix[1].casefold() not in named_tables):
        return unknown, "pdf_table_number_mismatch"
    claim_text = claim[:suffix.start()] + "." if suffix else claim
    for form in _CELL_CLAIMS:
        if parsed := form.fullmatch(claim_text):
            break
    if parsed is None:
        return unknown, "pdf_table_claim_not_single_scalar"

    def mentioned(phrase, text):
        return bool(phrase and re.search(rf"(?<![\w+\-]){re.escape(phrase)}(?![\w+\-])", text))

    def scope(chunk):
        meta = chunk["metadata"]
        row = re.sub(r"^\([a-z0-9]+\)\s+", "", meta["row_label"], flags=re.I)
        model, _, setting = row.partition(" / ")
        if meta["row_group"] and setting:
            return None
        caption = chunk["text"].partition("\n")[0]
        metric = re.search(rf"\b{_METRIC}\b", caption, re.I)
        return (_normalize(model), _normalize(meta["row_group"] or setting), _normalize(meta["column"]),
                _normalize(metric[0]).replace("-", " ") if metric else "")

    expected = (*[_normalize(parsed[key]) for key in ("model", "condition", "column")],
                _normalize(parsed["metric"]).replace("-", " "))
    query = _normalize(question)
    requested = accuracy_list_request(question)
    if requested:
        request, settings = requested
        if (expected[1] not in settings
                or expected != (_normalize(request["model"]), expected[1], _normalize(request["column"]), "accuracy")):
            return unknown, "pdf_table_claim_outside_question"
    elif not all(mentioned(term, query) for term in expected[:3]):
        return unknown, "pdf_table_claim_outside_question"
    matches = [
        chunk for chunk in chunks
        if chunk["metadata"].get("source_tool") == "pdf_coordinates"
        and chunk["metadata"]["table_number"].casefold() in named_tables
        and (axes := scope(chunk))
        and (axes == expected if requested else all(mentioned(term, query) for term in axes[:3]))
    ]
    if len(matches) != 1:
        return unknown, "pdf_table_cell_missing_or_ambiguous"
    cell = matches[0]
    if scope(cell) != expected or cell["source_id"] != source_id or cell["text"] != context:
        return unknown, "pdf_table_source_mismatch"
    meta = cell["metadata"]
    raw = meta["raw_value"]
    if meta["unit"] != "%" or not re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return unknown, "pdf_table_unit_mismatch"
    observed, claimed = Decimal(raw), Decimal(parsed["value"])
    if not all(0 <= value <= 100 for value in (observed, claimed)):
        return unknown, "pdf_table_percent_out_of_range"
    return ("support", "pdf_table_value_matches") if observed == claimed else (
        "contradict", "pdf_table_value_differs")


_ABLATION_QUESTION = re.compile(
    r"(?:what (?:do )?|define )?(?:the )?(?:representation-level )?"
    r"([+−-]\w+) and ([+−-]\w+) ablations?(?: mean)?[.?]?", re.I)
_AGGREGATION_QUESTION = re.compile(
    r"how (?:were )?the Table (\d+[a-z]?) results (?:were )?aggregated[.?]?", re.I)
_INTERPRETATION_QUESTION = re.compile(
    r"what cannot be concluded from this single model[-–−]dataset comparison[.?]?", re.I)


def table_info_kind(question, comparison):
    if ablations := _ABLATION_QUESTION.fullmatch(question.strip()):
        labels = {_normalize(label) for label in ablations.groups()}
        if len(labels) == 2 and labels <= comparison[1]:
            return "definition"
    if match := _AGGREGATION_QUESTION.fullmatch(question.strip()):
        if match[1].casefold() == comparison[0]["table"].casefold():
            return "aggregation"
    if _INTERPRETATION_QUESTION.fullmatch(question.strip()):
        return "interpretation"
    return None


def table_info_evidence(question, comparison_question, chunks, verified):
    """Derive bounded claims from a native caption and, for interpretation, verified rows."""
    comparison = accuracy_list_request(comparison_question)
    if comparison is None or (kind := table_info_kind(question, comparison)) is None:
        return []
    request, settings = comparison
    table = request["table"]
    cells = [c for c in chunks if c["metadata"].get("source_tool") == "pdf_coordinates"
             and c["metadata"]["table_number"].casefold() == table.casefold()]
    captions = {(c["metadata"]["page_no"], " ".join(c["text"].partition("\n")[0].split())) for c in cells}
    if len(captions) != 1:
        return []
    page, caption = next(iter(captions))
    native = next((c for c in chunks if c["metadata"].get("page_no") == page
                   and c["metadata"].get("source_tool") not in {"pdf_coordinates", "pdf_table_grid"}
                   and " ".join(c["text"].split()) == caption), None)
    if native is None:
        return []

    joined = " ".join(re.sub(r"(?<=\w)-[ \t]*\r?\n\s*(?=[a-z])", "", native["text"]).split())
    claims = []
    if kind == "definition":
        if "representation-level" in question.casefold() and "representation-level" not in joined.casefold():
            return []
        labels = _ABLATION_QUESTION.fullmatch(question.strip()).groups()
        for label in labels:
            definitions = re.findall(
                rf"(?<![\w+−-]){re.escape(label.replace('−', '-'))} refers to allowing attention only to "
                r"(\w[\w -]*?)(?= and [+\-]\w+ refers|[.;])", joined.replace("−", "-"), flags=re.I)
            if len(definitions) != 1:
                return []
            claims.append(f"The {label} ablation in Table {table} is defined as allowing attention only to {definitions[0]}.")
    elif kind == "aggregation":
        counts = re.findall(r"\bResults are averaged over ([1-9]\d* (?:different )?random seeds)\.", joined, re.I)
        if len(counts) != 1:
            return []
        claims.append(f"The results in Table {table} are averaged over {counts[0]}.")
    else:
        rows = {}
        by_id = {c["source_id"]: c for c in cells}
        for item in verified:
            cell = by_id.get(item["source_id"])
            if cell is None or check_coordinate_claim(item["text"], item["evidence"], item["source_id"],
                                                       comparison_question, chunks)[0] != "support":
                continue
            meta = cell["metadata"]
            setting = meta["row_label"].partition(" / ")[2]
            rows[_normalize(setting)] = (setting, Decimal(meta["raw_value"]))
        if set(rows) != settings:
            return []
        maximum = max(value for _, value in rows.values())
        leaders = [setting for setting, value in rows.values() if value == maximum]
        model, column = request["model"], request["column"]
        if len(leaders) == 1:
            claims.append(f"In this comparison in Table {table}, {leaders[0]} has the highest observed {column} accuracy "
                          f"for {model} among the compared settings.")
        claims.append(f"This comparison of {model} on {column} in Table {table} does not establish "
                      "whether the result generalizes to other models or datasets.")
    return [{"claim": claim, "source_id": native["source_id"], "text": native["text"]} for claim in claims]
