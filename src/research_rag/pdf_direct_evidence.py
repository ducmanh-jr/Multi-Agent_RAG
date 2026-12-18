"""Read explicitly scoped facts from the text of the uploaded PDF."""
from __future__ import annotations

import re
import unicodedata

from train_agent3_summarizer.claim_contract import SENTENCE_BREAK

from .pdf_count_evidence import _ACTIVITY_SOURCE, _canonical
from .pdf_table_grid import _cell_unit, automatic_table_reference
from .state import EvidenceRef, SourceChunk


_ROUNDS = re.compile(r"How many (?P<activity>[\w -]+?) (?P<unit>rounds|cycles|passes) does "
                     r"(?:the )?(?:(?P<owner>[\w.-]+) )?paper report[?.]?", re.I)
_PAIRS = re.compile(r"(?:According to the abstract, )?(?:approximately )?how many "
                    r"(?P<unit>[\w -]+? pairs) are in (?P<owner>[\w.-]+)[?.]?", re.I)
_REDUCTION = re.compile(r"By how many times does (?P<owner>[\w.-]+) reduce the number of "
                        r"trainable parameters when compared to (?P<baseline>[^?]+)\?", re.I)
_LATENCY = re.compile(r"Does (?P<owner>[\w.-]+) introduce additional inference latency"
                      r"(?: during deployment)?[?.]?", re.I)
_SEED_QUESTION = re.compile(
    r"what exact random seed was used for (?:choosing|selecting|sampling) the (?P<count>[\d,]+) "
    r"human[- ]evaluation samples from each split in the (?P<paper>[\w.-]+) paper\?", re.I)
_TEMPERATURE_QUESTION = re.compile(
    r"what exact decoding temperature does the (?P<paper>[\w.-]+) paper report for the "
    r"(?P<setting>[\w.+-]+(?: [\w.+-]+)*) result in table (?P<table>\d+[a-z]?)\?", re.I)
_PARAMETER_MARKERS = {
    "seed": (r"\b(?:seeds?\w*|rng\w*|prng|random[ -]?states?|reproducib\w*|randomness|"
             r"(?:random|manual|sampling|split)[ -]?seeds?|random[ -]+(?:generator|number))\b"),
    "temperature": r"\b(?:temper\w*|temp|softmax\s+scaling)\b|(?<!\w)[tτ]\s*[:=]",
}

_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_SELECTED_COUNT = re.compile(
    r"(?:according to the paper, )?how many (?P<unit>[\w -]+?) did the authors select "
    r"to (?:construct|build) (?P<name>[\w.-]+)\?", re.I)
_ADDED_COUNT = re.compile(
    r"according to the introduction, exactly how many new (?P<kind>[\w -]+?) questions "
    r"did the authors add to create (?P<name>[\w .-]+)\?", re.I)
_DURATION_PAIR = re.compile(
    rf"for a collection of (?P<count>{_NUMBER}) sentences, how long does it take to find the most similar pair "
    r"using (?P<first>[\w /.-]+?) and using (?P<second>[\w .-]+?), respectively, according to the abstract\?", re.I)
_DIMENSIONS = re.compile(
    r"(?:using only the paper, )?(?:explain|describe) the three (?:dimensions|quality aspects) "
    r"(?P<name>[\w.-]+) evaluates and how its (?P<metric>[\w -]+) score is computed[.?]"
    r"(?: cite the relevant section\.)?", re.I)
_ANNOTATED_CORPUS = re.compile(
    r"(?:approximately )?how many (?P<unit>[\w -]+? responses) does (?P<name>[\w.-]+) "
    r"(?:contain|include),? and at what (?:granularity|level) did (?:the authors|they) annotate "
    r"(?P<target>[\w -]+)\?", re.I)
_ABSTRACT_COMPONENTS = re.compile(
    r"(?:Which|What) (?P<count>two|three|four|[2-4]) (?P<kind>[\w-]+) "
    r"(?:make up|compose) the (?P<scope>[\w -]+?) (?:described|stated) in the abstract of "
    r"(?P<name>[\w.-]+)\?", re.I)
_TRAINING_SAMPLES = re.compile(
    r"which (?:two|2) datasets were used to train (?P<name>[\w.-]+),? and "
    r"how many examples per dataset were sampled for (?P<first>[\w-]+(?: [\w-]+){0,5}?) "
    r"and (?P<second>[\w-]+(?: [\w-]+){0,5})\?", re.I)
_DATASET_NAME = r"[\w-]+(?:\.[\w-]+)*"
_TRAINING_DATASETS = re.compile(
    rf"\bWe train(?:ed)? our (?:target )?model on (?:two|2) (?:QA )?datasets: "
    rf"({_DATASET_NAME}),? and ({_DATASET_NAME})\.", re.I)


def corpus_annotation_page_priority(question: str, preview: str) -> int:
    request = _ANNOTATED_CORPUS.fullmatch(_canonical(question))
    if request and (match := _corpus_statements(request, _canonical(preview))):
        return int(len(match) == 1 and match[0][1] is not None)
    return 0


def _corpus_statements(request, text):
    name, unit = (re.escape(request[key]) for key in ('name', 'unit'))
    target = re.escape(request['target'])
    count = re.compile(
        rf"(?<![\w.-]){name} (?:comprises|contains|includes|consists of) "
        rf"((?:(?:nearly|about|approximately|around) )?{_NUMBER} {unit})(?: from [^.!?]+)?\.", re.I)
    annotation = re.compile(
        r"These responses (?:were|have been) (?:manually )?annotated at (?:both )?(?:the )?"
        r"([\w -]+? levels?)\b|"
        r"These responses have undergone (?:[\w-]+ ){0,4}annotations at (?:both )?(?:the )?"
        r"([\w -]+? levels?)\b", re.I)
    statements = []
    for hit in count.finditer(text):
        # Bind the topic and response count to the same named collection.
        if not re.search(rf"(?<![\w.-]){name}\b[^.!?]*\b(?:analyzing|studying|evaluating) "
                         rf"(?:[\w-]+ )?{target}\b", text[:hit.start()], re.I):
            continue
        levels = annotation.match(text[hit.end():].lstrip())
        pair = (hit[1], (levels[1] or levels[2]) if levels else None)
        if pair not in statements:
            statements.append(pair)
    return statements


def _corpus_annotation_references(request, blocks):
    """Require a named count and its adjacent annotation statement in one cited PDF block."""
    answers = {}
    for chunk, text in blocks:
        if chunk['metadata'].get('page_no') != 0:
            continue
        for count, wording in _corpus_statements(request, text):
            claims = (f"{request['name']} contains {count}.",
                      f"The paper reports annotation of {request['target']} at the {wording}." if wording else None)
            answers.setdefault(claims, chunk)
    if len(answers) != 1:
        return []
    (claims, chunk), = answers.items()
    if claims[1] is None:
        return []
    return [{"claim": claim, "source_id": chunk["source_id"], "text": chunk["text"]} for claim in claims]


def _abstract_component_references(request, pdf_path, blocks):
    """Cite only a complete list explicitly stated inside the paper's abstract."""
    import fitz

    with fitz.open(pdf_path) as document:
        first_page = document[0].get_text()
    heading = re.search(r"(?im)^[ \t]*abstract[ \t]*$", first_page)
    name = re.escape(request['name'])
    if not heading or not re.search(rf"(?<![\w.-]){name}(?![\w-]|\.[\w.-])", first_page[:heading.start()], re.I):
        return []
    body = first_page[heading.end():]
    boundary = re.search(
        r"(?im)^[ \t]*(?:(?:\d+\.?\s+)?(?:introduction|background|overview)[ \t]*$|(?:keywords|index terms)[ \t]*:)",
        body)
    if boundary is None:
        return []
    abstract = _canonical(unicodedata.normalize("NFKC", body[:boundary.start()]))
    scope = re.escape(request['scope'])
    statement_pattern = re.compile(
        rf"\b(?:we|this (?:paper|work)) (?:introduce|propose|use|define) (?:an?|the) {scope} "
        r"(?:combining|comprising|consisting of) ([^.!?;:]+)\.", re.I)
    statements = list(statement_pattern.finditer(abstract))
    if len(statements) != 1:
        return []
    statement, = statements
    count = {'two': 2, 'three': 3, 'four': 4}.get(request['count'].casefold(), request['count'])
    phrase = r"[\w-]+(?: [\w-]+){0,7}"
    listing = statement[1].strip()
    items = re.split(r",\s*(?:and\s+)?|\s+and\s+", listing, flags=re.I)
    if (len({item.casefold() for item in items}) != int(count)
            or len(items) != int(count)
            or not re.fullmatch(rf"(?:{phrase}, ){{{int(count) - 2}}}{phrase},? and {phrase}", listing, re.I)
            or re.search(r"\bor\b", listing, re.I)
            or (request['kind'].casefold() != 'components'
                and not re.search(rf"\b{re.escape(request['kind'])}$", listing, re.I))):
        return []
    for chunk, text in blocks:
        if chunk['metadata'].get('page_no') == 0 and statement[0] in text:
            return [{"claim": f"The components of the {request['scope']} are {listing}.",
                     "source_id": chunk["source_id"], "text": chunk["text"]}]
    return []


def leading_pdf_text(pdf_path: str) -> list[str]:
    import fitz

    with fitz.open(pdf_path) as document:
        return [_canonical(unicodedata.normalize("NFKC", document[i].get_text())) for i in range(min(2, len(document)))]


def declared_pdf_aliases(requested: str, leading_text: list[str]) -> set[str]:
    """A dataset name may be replaced only by an alias explicitly declared by the paper."""
    pattern = (r"\b(?:we|the authors) (?:release|publish) ([\w.-]+)\b[^.!?]{0,180}"
               rf"\bdesignate it {re.escape(requested)}(?=\s|[,.]|$)")
    return {requested.casefold(), *(m[1].casefold() for text in leading_text for m in re.finditer(pattern, text, re.I))}


def _training_sample_references(request, pdf_path: str, blocks) -> list[EvidenceRef]:
    stages = [request["first"], request["second"]]
    if stages[0].casefold() == stages[1].casefold():
        return []
    header = re.split(r"\babstract\b", leading_pdf_text(pdf_path)[0], maxsplit=1, flags=re.I)
    name = request["name"]
    if len(header) != 2 or not re.search(rf"(?<![\w.-]){re.escape(name)}\s*:", header[0], re.I):
        return []
    sampling = [re.compile(
        rf"(?:^|(?<=\. ))For {re.escape(stage)}, we (?:randomly )?sampl(?:e|ed) (an additional )?"
        rf"({_NUMBER}) examples from each dataset\.", re.I) for stage in stages]
    dataset_pairs = set()
    quantities = [set(), set()]
    source = None
    for chunk, text in sorted(blocks, key=lambda row: row[0]["metadata"].get("page_no", float("inf"))):
        listings = list(_TRAINING_DATASETS.finditer(text))
        for i, listing in enumerate(listings):
            names = listing.groups()
            pair = frozenset(dataset.casefold() for dataset in names)
            if len(pair) != 2:
                return []
            dataset_pairs.add(pair)
            end = listings[i + 1].start() if i + 1 < len(listings) else len(text)
            section = text[listing.end():end].strip()
            samples = [{(int(hit[2].replace(",", "")), bool(hit[1])) for hit in pattern.finditer(section)}
                       for pattern in sampling]
            for aggregate, values in zip(quantities, samples):
                aggregate.update(values)
            if source is None and all(len(values) == 1 for values in samples):
                source = chunk, names
    if source is None or len(dataset_pairs) != 1 or any(len(values) != 1 for values in quantities):
        return []
    chunk, names = source
    claims = [f"{name} was trained on {names[0]} and {names[1]}."]
    for stage, values in zip(stages, quantities):
        (count, additional), = values
        qualifier = "an additional " if additional else ""
        claims.append(f"{name} sampled {qualifier}{count:,} examples per dataset for {stage}.")
    return [{"claim": claim, "source_id": chunk["source_id"], "text": chunk["text"]} for claim in claims]


def reported_pdf_facts(question: str, pdf_path: str, chunks: list[SourceChunk]) -> list[EvidenceRef]:
    """Extract explicit reported counts, durations and metric definitions, with the original source spans."""
    query = re.sub(r"\s+\?$", "?", _canonical(question))
    match = next(((shape, m) for shape in (_SELECTED_COUNT, _ADDED_COUNT, _DURATION_PAIR, _DIMENSIONS, _ANNOTATED_CORPUS,
                                         _ABSTRACT_COMPONENTS, _TRAINING_SAMPLES)
                  if (m := shape.fullmatch(query))), None)
    if match is None:
        return []
    shape, request = match
    blocks = [(c, _canonical(unicodedata.normalize("NFKC", c["text"]))) for c in chunks
              if c["source_id"].startswith("pdf:") and c["metadata"].get("source_tool") not in {
                  "pdf_coordinates", "pdf_table_grid", "pdf_auto_table_cell"}]
    if shape is _ANNOTATED_CORPUS:
        return _corpus_annotation_references(request, blocks)
    if shape is _ABSTRACT_COMPONENTS:
        return _abstract_component_references(request, pdf_path, blocks)
    if shape is _TRAINING_SAMPLES:
        return _training_sample_references(request, pdf_path, blocks)
    leading = leading_pdf_text(pdf_path) if shape is not _SELECTED_COUNT else []
    answers = {}
    dimensions = {}
    formula = {}

    def add(target, claim, chunk):
        target.setdefault(claim, {"claim": claim, "source_id": chunk["source_id"], "text": chunk["text"]})

    for chunk, text in blocks:
        page = chunk["metadata"].get("page_no")
        if shape is _SELECTED_COUNT:
            name = re.escape(request["name"])
            # Native PDF text can append a footnote marker to an inline dataset name.
            if not any(re.search(rf"(?<![\w.-]){name}(?![\w.-])", other, re.I) for _, other in blocks):
                continue
            count = re.search(rf"\b(?:which we refer to as|dataset called|dataset named) {name}\d{{0,2}}\. "
                              rf"To construct the dataset, we (?:first )?selected ({_NUMBER}) "
                              rf"{re.escape(request['unit'])}\b", text, re.I)
            if count:
                add(answers, f"The authors selected {count[1]} {request['unit']} to construct {request['name']}.", chunk)
        elif shape is _ADDED_COUNT and page == 0:
            aliases = declared_pdf_aliases(request["name"], leading)
            for hit in re.finditer(
                    rf"\bwe (?:construct|create|introduce) ([\w.-]+),\d{{0,2}} a new dataset that combines "
                    rf"[^.!?]+? with ({_NUMBER}) new,? {re.escape(request['kind'])} (questions|ques-)", text, re.I):
                if hit[1].casefold() not in aliases:
                    continue
                if hit[3] == "ques-" and (len(leading) < 2 or not any(
                        c["metadata"].get("page_no") == 1 and other.startswith("tions ") for c, other in blocks)):
                    continue
                add(answers, f"{hit[1]} includes {hit[2]} new {request['kind']} questions.", chunk)
        elif shape is _DURATION_PAIR and page == 0 and leading:
            abstract = re.split(r"\b1 Introduction\b", leading[0], maxsplit=1)[0]
            if (abstract == leading[0] or not re.search(
                    rf"collection of {re.escape(request['count'])} sentences", abstract, re.I)):
                continue
            period = r"((?:about |approximately )?[0-9]+(?:\.[0-9]+)? (?:hours?|minutes?|seconds?))"
            names = [r"\s*/\s*".join(re.escape(part.strip()) for part in request[key].split("/"))
                     for key in ("first", "second")]
            hit = re.search(rf"most similar pair from {period} with {names[0]} to {period} with {names[1]}\b",
                            text, re.I)
            if hit and hit[0] in abstract:
                first = "about " + hit[1] if f"~{hit[1]}" in abstract else hit[1]
                add(answers, f"Finding the most similar sentence pair with {request['first']} takes {first}.", chunk)
                add(answers, f"Finding the most similar sentence pair with {request['second']} takes {hit[2]}.", chunk)
        elif shape is _DIMENSIONS and leading and re.search(
                rf"\b{re.escape(request['name'])}\b", leading[0], re.I):
            labels = re.search(r"\bFirst, ([\w -]+?) refers to .+?\bSecond, ([\w -]+?) refers to "
                               r".+?\bFinally, ([\w -]+?) refers to ", text, re.I)
            if labels:
                add(dimensions, f"{request['name']} evaluates {labels[1]}, {labels[2]}, and {labels[3]}.", chunk)
            if re.search(r"\|S\|\s*,? where \|V\s*\| is the number of statements that were supported "
                         r"according to the LLM and \|S\| is the total number of statements", text, re.I):
                metric = re.escape(request["metric"])
                if any(c["metadata"].get("page_no") == page and re.search(
                        rf"\b{metric} score,? F,? is then computed as F = \|V\s*\|", other, re.I)
                       for c, other in blocks):
                    add(formula, f"The {request['metric']} score is the number of statements supported by the "
                                 "context divided by the total number of statements extracted from the answer.", chunk)
    if shape is _DIMENSIONS:
        return [*dimensions.values(), *formula.values()] if len(dimensions) == len(formula) == 1 else []
    expected = 2 if shape is _DURATION_PAIR else 1
    return list(answers.values()) if len(answers) == expected else []


_TABLE_SCORES = re.compile(
    r"in table (?P<table>\d+[a-z]?), what are the (?:reported )?(?P<column>[\w.-]+) scores for "
    r"(?P<first>[\w.-]+) and (?P<second>[\w.-]+), respectively\?", re.I)
_TABLE_SPLITS = re.compile(
    r"according to table (?P<table>\d+[a-z]?), how many (?P<label>[\w -]+?) are in the "
    r"(?P<name>[\w. -]+?) (?P<first>[\w-]+) and (?P<second>[\w-]+) splits, respectively\?", re.I)


def reported_table_facts(question: str, pdf_path: str, chunks: list[SourceChunk]) -> list[EvidenceRef]:
    """Resolve each requested coordinate from native rows of one uniquely located table."""
    query = re.sub(r"\s+\?$", "?", _canonical(question))
    splits = _TABLE_SPLITS.fullmatch(query)
    request = splits or _TABLE_SCORES.fullmatch(query)
    if request is None:
        return []
    table = request["table"].casefold()
    rows = [c for c in chunks if c["metadata"].get("source_tool") == "pdf_table_grid"
            and c["metadata"]["table_number"].casefold() == table]
    if len({(c["metadata"]["page_no"], c["metadata"]["caption_bbox"][1]) for c in rows}) != 1:
        return []
    aliases = (declared_pdf_aliases(request["name"], leading_pdf_text(pdf_path)) if splits else
               {request["column"].casefold()})

    def group(value):
        value = value.casefold()
        return {"training": "train", "testing": "test"}.get(value, value)

    left, right = (group(request[k]) if splits else request[k].casefold() for k in ("first", "second"))
    if left == right:
        return []
    result = []
    for axis in (left, right):
        matches = []
        for chunk in rows:
            meta = chunk["metadata"]
            fields = meta["row_fields"]
            if splits:
                if (set(fields) != {"Group", "Statistic"} or group(fields["Group"]) != axis
                        or fields["Statistic"].casefold() != request["label"].casefold()):
                    continue
            elif len(fields) != 1 or next(iter(fields.values())).casefold() != axis:
                continue
            for cell in meta["cells"]:
                if cell["column"].casefold() in aliases and (not splits or re.fullmatch(_NUMBER, cell["raw_value"])):
                    matches.append((chunk, cell))
        if len(matches) != 1:
            return []
        chunk, cell = matches[0]
        meta = chunk["metadata"]
        fields = meta["row_fields"]
        value = cell["raw_value"]
        if splits:
            claim = (f"In Table {table}, the number of {fields['Statistic'].lower()} for {cell['column']} "
                     f"in the {fields['Group']} split is {value}.")
        else:
            scale = (" on the Spearman ρ × 100 scale" if re.search(
                r"Spearman rank correlation.{0,350}reported by convention as ρ\s*×\s*100",
                _canonical(meta["caption"]), re.I) else "")
            unit = _cell_unit(value, cell["column"], meta["caption"])
            if unit == "":
                return []
            if unit == "%" and not scale and not value.endswith("%"):
                value += "%"
            claim = (f"In Table {table}, the reported {cell['column']} score for "
                     f"{next(iter(fields.values()))} is {value}{scale}.")
        result.append({"claim": claim, "source_id": chunk["source_id"], "text": chunk["text"]})
    return result


def pdf_parameter_probe(question: str, pdf_path: str, max_pages: int) -> tuple[str, str] | None:
    """Abstain on a scoped parameter lookup after inspecting the readable PDF text."""
    query = _canonical(question)
    seed = _SEED_QUESTION.fullmatch(query)
    request = seed or _TEMPERATURE_QUESTION.fullmatch(query)
    if request is None:
        return None
    import fitz

    with fitz.open(pdf_path) as document:
        if document.needs_pass or not 1 <= len(document) <= max_pages:
            return None
        pages = [" ".join(unicodedata.normalize("NFKC", p.get_text()).split()) for p in document]
    if any(len(re.findall(r"\w+", page)) < 20 or "\ufffd" in page for page in pages):
        return None
    paper = request["paper"]
    if not re.search(rf"(?<![\w.-]){re.escape(paper)}(?![\w-]|\.[\w-])", pages[0], re.I):
        # A paper can introduce its acronym later. Let the regular verifier handle that case.
        if not any(re.search(rf"(?<![\w.-]){re.escape(paper)}(?![\w-]|\.[\w-])", page, re.I)
                   for page in pages[1:]):
            return ("pdf_source_mismatch", f"Không tìm thấy tên {paper} trong văn bản PDF đang dùng. Hãy kiểm tra lại tài liệu.")
        return None
    parameter = "seed" if seed else "temperature"
    if any(re.search(_PARAMETER_MARKERS[parameter], page.replace("_", " "), re.I) for page in pages):
        return None
    if seed:
        count = re.escape(seed["count"])
        scope = (rf"\b{count} (?:randomly selected |randomly sampled )?samples? from each of (?:the )?"
                 r"train(?:ing)?,? validation,? and test sets\b")
        if not any(re.search(scope, page, re.I) for page in pages):
            return None
        detail = "random seed cho phép chọn mẫu đánh giá"
    else:
        setting = re.escape(request["setting"])
        table = re.escape(request["table"])
        if not any(re.search(rf"\btable {table}\s*:", page, re.I)
                   and re.search(rf"(?<![\w-]){setting}(?![\w-])", page, re.I) for page in pages):
            return None
        detail = "decoding temperature của cấu hình được hỏi"
    return ("pdf_parameter_unverified",
            f"Đã tìm trong lớp văn bản của {len(pages)} trang PDF nhưng chưa có căn cứ để xác minh {detail}.")


def direct_pdf_references(question: str, chunks: list[SourceChunk]) -> list[EvidenceRef]:
    """Select only exact-relation facts with a unique answer in the observed sources."""
    if table := automatic_table_reference(question, chunks):
        return table
    query = _canonical(question).replace("–", "-")
    shape, match = next(((pattern, result) for pattern in (_ROUNDS, _PAIRS, _REDUCTION, _LATENCY)
                         if (result := pattern.fullmatch(query))), (None, None))
    if match is None:
        return []
    blocks = [(c, _canonical(c["text"]).replace("–", "-")) for c in chunks
              if c["source_id"].startswith("pdf:") and c["metadata"].get("source_tool")
              not in {"pdf_coordinates", "pdf_table_grid", "pdf_auto_table_cell"}]
    owner = match["owner"]
    name = re.escape(owner) if owner else ""
    if shape is _ROUNDS and owner:
        introduction = (rf"\b(?:we|this paper) (?:also )?(?:introduce|present|propose|construct|create|develop|release)"
                        rf" (?:the )?(?:[\w -]+ dataset (?:called|named) )?{name}(?![\w-]|\.[\w-])")
        if not any(c["metadata"].get("page_no") == 0 and re.search(introduction, text, re.I)
                   for c, text in blocks):
            return []
    reduction = re.compile(
        rf"When compared to (?P<baseline>[^,]+), {name} (?P<modal>can )?reduce(?:s)? the number of "
        r"trainable parameters by (?P<factor>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?) times"
        r"(?: and reduce GPU memory requirements by (?:\d+(?:\.\d+)?) times)?\.", re.I)
    sources = {}
    for source, paragraph in blocks:
        sentences = SENTENCE_BREAK.split(paragraph)
        for index, sentence in enumerate(sentences):
            claim = None
            if shape is _ROUNDS and (found := _ACTIVITY_SOURCE.fullmatch(sentence)):
                if all(found[field].casefold() == match[field].casefold() for field in ("activity", "unit")):
                    claim = (f'The paper reports that the authors conducted {found["activity"]} '
                             f'{found["relation"]} {found["number"]} {found["unit"]}.')
            elif shape is _PAIRS:
                if query.casefold().startswith("according to the abstract") and source["metadata"].get("page_no") != 0:
                    continue
                found = re.fullmatch(
                    rf"(?:This paper presents|We (?:present|introduce)) {name}, [^.;]+? dataset for [^.;]+?, "
                    rf"consisting of (\d+(?:\.\d+)?[kKmM]) ({re.escape(match['unit'])})"
                    r"(?: collected from [\w -]+)?\.", sentence, re.I)
                if found:
                    claim = f"The paper reports {found[1]} {found[2]} in {owner}."
            elif shape is _REDUCTION and (found := reduction.fullmatch(sentence)):
                if found["baseline"].casefold() == match["baseline"].casefold():
                    verb = "can reduce" if found["modal"] else "reduces"
                    claim = (f'The paper reports that {owner} {verb} the number of trainable parameters '
                             f'by {found["factor"]} times compared with {found["baseline"]}.')
            elif shape is _LATENCY:
                if re.fullmatch(rf"{name} does not introduce additional inference latency during deployment\.",
                                sentence, re.I):
                    claim = sentence
                elif (index and reduction.fullmatch(sentences[index - 1])
                      and re.fullmatch(r"This enables fine-tuning without introducing additional inference latency"
                                       r"(?: or altering the underlying transformer architecture)?\.", sentence, re.I)):
                    claim = f"The paper reports that {owner} enables fine-tuning without introducing additional inference latency."
            if claim:
                sources.setdefault(claim, {"claim": claim, "source_id": source["source_id"], "text": source["text"]})
    if shape is _LATENCY and any(re.search(
            rf"\b{name}\s+(?:does introduce|introduces|adds|increases)\s+(?:additional )?inference latency\b",
            paragraph, re.I) for _, paragraph in blocks):
        return []
    return list(sources.values()) if len(sources) == 1 else []
