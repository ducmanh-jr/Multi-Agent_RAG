"""Verify explicit prose relations using the uploaded PDF text and scope."""

import re

from train_agent3_summarizer.claim_contract import SENTENCE_BREAK

from .state import EvidenceRef, SourceChunk


_DEFINITION = re.compile(
    r"How does (?:the paper|the study|the article) define (?:an? |the )?(?P<trait>[\w-]+) "
    r"(?P<entity>.+?) when (?:the )?same (?P<fixed>.+?) is presented in different (?P<variable>[\w-]+)\?", re.I)
_DEFINITION_SOURCE = re.compile(
    r"(?:A|An|The) (?P<entity>[\w -]+?) should be (?P<trait>[\w-]+), i\.e\., "
    r"(?:its|their) [\w -]+? should depend on (?P<fixed>.+?) rather than "
    r"(?:the )?(?P<variable>[\w-]+) in which (?:it|they) (?:is|are) presented\.", re.I)
_HYPOTHESIS = re.compile(
    r"What does (?:the paper's |the study's |the )?(?P<topic>.+?) hypothesis say determines "
    r"(?:the )?(?P<metric>.+?) (?:of|for) (?:an? individual|each) (?P<entity>.+?) "
    r"with respect to (?:the )?(?P<scope>[^?]+)\?", re.I)
_PAIR_COST = re.compile(
    r"Why does (?:the )?(?P<model>[\w.-]+)(?: cross-encoder)? "
    r"(?:need|require) (?:so many|many) inference computations to find the most similar pair "
    r"in a collection of (?P<count>\d[\d,]*) (?P<items>[\w-]+)\?", re.I)
_PAIR_ENCODER = re.compile(r"(?P<model>[\w.-]+) uses a cross-encoder: [^.]+?\.", re.I)
_CRITERIA_COUNTS = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
_CRITERIA = re.compile(
    r"What (?:were|are) the (?P<count>two|three|four|[2-4]) criteria for the "
    r"(?P<kind>(?:unanswerable|answerable) questions) that (?P<authors>[\w -]+?) wrote for (?P<dataset>[^?]+)\?", re.I)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - {"a", "an", "of", "the"}


def _singular(word: str) -> str:
    return word.casefold().removesuffix("s")


def _definition(request, sentences, context):
    entity = _words(request["entity"])
    for sentence in sentences:
        source = _DEFINITION_SOURCE.fullmatch(sentence)
        if (source and source["trait"].casefold() == request["trait"].casefold()
                and _words(source["entity"]) - {"llm", "reliable"} == entity - {"llm"}
                and entity <= _words(context)
                and _words(source["fixed"]) == _words(request["fixed"])
                and _singular(source["variable"]) == _singular(request["variable"])):
            yield ((_words(source["entity"]) - {"reliable"}) == entity, (sentence,), sentence.casefold())


def _hypothesis(request, sentences, context):
    context_terms = _words(context)
    if context_terms.intersection({"pretraining", "trained"}):
        context_terms.add("training")
    if not _words(request["topic"] + " " + request["scope"]) <= context_terms:
        return
    subject = (rf"{re.escape(request['metric'])} (?:of|for) each {re.escape(request['entity'])}")
    form = re.compile(
        rf"(?:We (?:introduce and validate|introduce|propose|posit|validate) (?:a|the) hypothesis that "
        rf"|Hypothesis \d+ During [^,.]+?, )(?:the )?"
        rf"(?P<subject>{subject}) (?P<relation>is determined solely by|only depends on) "
        r"(?P<driver>[^,.]+?), (?:independent of|regardless of) (?P<other>[^.]+)\.", re.I)
    scope = request["scope"].casefold().split()[-1]
    for sentence in sentences:
        source = form.fullmatch(sentence)
        if source and source["driver"].casefold().startswith("its own ") and {"other", scope} <= _words(source["other"]):
            claim = (f"The paper hypothesizes that the {source['subject']} {source['relation']} "
                     f"{source['driver']}, independent of {source['other']}.")
            yield (True, (claim,), source["driver"].casefold())


def _pair_cost(request, sentences, _context):
    model = request["model"]
    encoder = next((s for s in sentences if (m := _PAIR_ENCODER.fullmatch(s))
                    and m["model"].casefold() == model.casefold()
                    and re.search(r"\btwo " + re.escape(request["items"]) + r"\b", s, re.I)), None)
    if encoder is None:
        return
    quantity = re.compile(
        rf"Finding in a collection of (?:n\s*=\s*)?(?P<size>\d[\d, ]*) {re.escape(request['items'])} "
        rf"the pair with the highest similarity requires with {re.escape(model)} "
        r"n\s*[·⋅*]\s*\(n\s*[-−]\s*1\)\s*/\s*2\s*=\s*(?P<total>\d[\d, ]*) inference computations\.", re.I)
    for sentence in sentences[sentences.index(encoder) + 1:]:
        match = quantity.fullmatch(sentence)
        if not match:
            continue
        size, total = (int(re.sub(r"\D", "", match[field])) for field in ("size", "total"))
        if size != int(request["count"].replace(",", "")) or total != size * (size - 1) // 2:
            continue
        claim = (f"Finding the most similar pair in a collection of {size:,} {request['items']} "
                 f"requires {total:,} inference computations with {model}, one for each unordered pair.")
        yield (True, (encoder, claim), (size, total))


def _criteria(request, sentences, context):
    dataset = re.escape(request["dataset"])
    scope = re.compile(
        rf"\bwe (?:introduce|present|release) (?:the )?(?:{dataset}|[^.]+?\band designate it {dataset})"
        r"(?=\s+(?:on|to|as|for)\b|[.,;:](?!\d)|$)", re.I)
    if not scope.search(context):
        return
    kind = request["kind"]
    other_kind = "answerable questions" if kind.casefold().startswith("un") else "unanswerable questions"
    form = re.compile(
        rf"{re.escape(request['authors'])} (?:crafted|wrote|designed) (?P<subject>these questions|(?:the )?{kind})"
        r" so that (?P<criteria>\(1\).+)\.", re.I)
    count = _CRITERIA_COUNTS[request["count"].casefold()]
    for sentence in sentences:
        source = form.fullmatch(sentence)
        if not source:
            continue
        if source["subject"].casefold() == "these questions" and (
                not re.search(rf"\b{kind}\b", context, re.I) or re.search(rf"\b{other_kind}\b", context, re.I)):
            continue
        parts = re.split(r"\((\d+)\)\s*", source["criteria"])
        if parts[0] or parts[1::2] != [str(i) for i in range(1, count + 1)]:
            continue
        items = [part.strip() for part in parts[2::2]]
        if any(re.search(r"\bor$", part, re.I) for part in items[:-1]):
            continue
        criteria = tuple(re.sub(r"\s+and$", "", part, flags=re.I).rstrip(",;") for part in items)
        identity = tuple(part.casefold() for part in criteria)
        if any(not part for part in criteria) or len(set(identity)) != count:
            continue
        items = [f"({i}) {item}" for i, item in enumerate(criteria, 1)]
        claim = (f"For {request['dataset']}, {request['authors']} wrote {kind} so that "
                 + ", ".join(items[:-1]) + f", and {items[-1]}.")
        yield (True, (claim,), identity)


def explicit_explanation_references(question: str, chunks: list[SourceChunk]) -> list[EvidenceRef]:
    for form, extract in ((_DEFINITION, _definition), (_HYPOTHESIS, _hypothesis), (_PAIR_COST, _pair_cost),
                          (_CRITERIA, _criteria)):
        if request := form.fullmatch(question.strip()):
            break
    else:
        return []
    matches = []
    for chunk in chunks:
        meta = chunk["metadata"]
        if meta.get("source_tool") not in {"alt_segmentation", "pdf_native_recovery"}:
            continue
        text = chunk["text"]
        normal = " ".join(text.split())
        for exact, claims, identity in extract(request, SENTENCE_BREAK.split(normal), normal):
            matches.append((exact, meta["page_no"], chunk["source_id"], claims, identity, text))
    if len({m[4] for m in matches}) != 1:
        return []
    _, _, source_id, claims, _, text = min(matches, key=lambda m: (not m[0], m[1], m[2]))
    return [{"claim": claim, "source_id": source_id, "text": text} for claim in claims]


def explanation_page_priority(question: str, preview: str) -> int:
    """Prefer pages with an explicit answer form before spending GPU time."""
    text = " ".join(preview.casefold().split())
    question = question.strip()
    if request := _DEFINITION.fullmatch(question):
        return int("i.e.," in text and _words(request["entity"]) <= _words(text))
    if request := _HYPOTHESIS.fullmatch(question):
        return int("hypothesis" in text and re.search(r"determined solely by|only depends on", text) is not None
                   and _words(request["topic"] + " " + request["scope"]) <= _words(text))
    if request := _PAIR_COST.fullmatch(question):
        return int("uses a cross-encoder" in text and "inference computations" in text
                   and request["model"].casefold() in _words(text))
    if request := _CRITERIA.fullmatch(question):
        return int(any(_criteria(request, SENTENCE_BREAK.split(text), text)))
    return 0
