"""Resolve explicit PDF lookups from complete source rows or enumerated prose."""

import re
import unicodedata

from train_agent3_summarizer.claim_contract import SENTENCE_BREAK


_LOOKUP = re.compile(
    r"In Table (?P<table>\w+), what (?P<metric>[^?]+?) score did (?P<row>[^?]+?) "
    r"achieve on (?P<dataset>[^?]+?) with (?P<group>[^?]+?)\?", re.I)
_COMPARISON = re.compile(
    r"In Table (?P<table>\w+), did (?P<row>[^?]+?) improve (?:the )?(?P<metric>[^?]+?) over "
    r"(?:its |the )?(?P<baseline>[^?]+?)(?: base model)?\?(?:\s*Give both scores\.)?", re.I)
_SIMPLE_LOOKUP = re.compile(
    r"(?:In|According to) Table (?P<table>\w+), what is (?:the )?(?P<metric>[^?]+?) for (?P<row>[^?]+?)\?", re.I)
_MULTIPLE_LOOKUP = re.compile(
    r"(?:In|According to) Table (?P<table>\w+), what are (?:the )?(?P<metrics>[^?]+?) for (?P<row>[^?]+?)\?", re.I)
_SECTION_RANGES = re.compile(
    r"(?:According to|In) Section (?P<section>\d+(?:\.\d+)+), how many (?P<first>[\w -]+?) do most "
    r"(?P<population>[\w -]+?) require, and what range contains most (?P<second>[\w -]+?) per (?P<unit>[\w -]+?)\?", re.I)
_SECTION_HEADING = re.compile(
    r'^[ \t]*(\d+(?:\.\d+)+|\d+(?=\s+[A-Z][A-Z ]{3,}$))\s+[A-Z][^\n]*', re.M)
_ROW_COUNT = re.compile(
    r"(?:In|According to) Table (?P<table>\w+), how many (?P<metric>[\w -]+?) "
    r"(?:are (?:reported|listed)|does the table report) (?:in|for) (?:the )?(?P<row>[^?]+?)"
    r"(?: row)?\?", re.I)
_REMOVAL = re.compile(
    r"In Table (?P<table>\w+), how did removing (?:the )?(?P<component>[^?]+?) change "
    r"(?P<metrics>[^?]+?) on (?P<dataset>[^?]+?)\?", re.I)
_PERCENTILE_LATENCY = re.compile(
    r"What (?:p\d{1,2}|\d{1,2}(?:st|nd|rd|th) percentile) latency(?: in [\w-]+)? "
    r"does Table (?P<table>\w+) report for [^?]+\?", re.I)
_DECISIONS = re.compile(
    r"(?:At each step, )?what (?P<count>two|three|four|[2-4]) decisions does (?P<name>[\w.-]+) "
    r"make in (?:its |the )?(?P<scope>[^?]+)\?", re.I)
_CHECKS = re.compile(
    r"What does the (?P<name>[\w.-]+) verifier check before accepting (?:a |the )?proposed answer\?", re.I)


def _key(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _identifier(text):
    return re.sub(r'(?<=\w)[-‐‑–](?=\w)', '', _key(text))


def _contains(text, term):
    return bool(re.search(r'(?<![\w.-])' + re.escape(term) + r'(?![\w-]|\.[\w.-])', text))


def corroborating_page_priority(question, preview):
    """Keep scoped definitions and nearby supporting prose in the first Reader batch."""
    question = question.strip()
    if ranges := _SECTION_RANGES.fullmatch(question):
        return int(ranges['section'] in _SECTION_HEADING.findall(preview))
    if decisions := _DECISIONS.fullmatch(question):
        if re.search(r'\b(?:sub[- ]?)?decisions\s*:\s*1\.', _key(preview)):
            return 2
        return int(_contains(_key(preview), _key(decisions['scope'])))
    if _CHECKS.fullmatch(question):
        return int(bool(re.search(r'\bverification agent(?: \w)? checks that \(1\)', _key(preview))))
    if removal := _REMOVAL.fullmatch(question):
        return int(bool(re.search(rf"\bremoving (?:the )?{re.escape(_key(removal['component']))}\b", _key(preview))))
    return 0


def _column_label(column):
    return re.sub(r'\s*\(%\)$', '', column)


def _cell_value(cell):
    value = cell['raw_value']
    return value + '%' if cell['column'].endswith('(%)') and not value.endswith('%') else value


def _metric_heading(metric, cell, row, *, count):
    column = cell['column']
    heading = _column_label(column)
    if not count and _key(metric) in {_key(heading), _key(column)}:
        return heading
    if not row.get('complete_table'):
        return None
    caption = _key(row['caption'])
    if count:
        raw = re.fullmatch(r'#\s*([\w-]+\.?)', heading)
        if not raw or not re.fullmatch(r'\d{1,3}(?:,\d{3})+|\d+', cell['raw_value']):
            return None
        label = _key(raw[1])
        if label.endswith('.'):
            definitions = re.findall(rf'["“]{re.escape(label)}["”]\s+stands for\s+["“]([\w-]+)["”]', caption)
            if len(set(definitions)) != 1:
                return None
            label = definitions[0]
        if _key(metric) in {label, label + 's'}:
            return f'number of {metric}'
    elif (cell['raw_value'].endswith('%') and _key(metric) == f'{_key(heading)} accuracy'
          and re.search(rf'\b{re.escape(_key(heading))}\s+(?:and\s+[\w-]+\s+)?accuracy\b', caption)):
        return metric
    return None


def scoped_table_rows(table, chunks):
    rows = [c for c in chunks if c['metadata'].get('source_tool') == 'pdf_table_grid'
            and c['metadata'].get('table_number') == table.casefold()]
    locations = {(c['metadata']['page_no'], tuple(c['metadata']['caption_bbox'])) for c in rows}
    return rows if len(locations) == 1 else []


def _multiple_metrics(request, rows):
    matches = [row for row in rows if len(row['metadata']['row_fields']) == 1
               and _identifier(next(iter(row['metadata']['row_fields'].values()))) == _identifier(request['row'])]
    if len(matches) != 1 or not all(row['metadata'].get('complete_table') for row in rows):
        return []
    row, = matches
    meta = row['metadata']
    caption = _key(meta['caption'])
    refs = []
    used = set()
    for requested_metric in re.split(r',?\s+and\s+', request['metrics'], flags=re.I):
        metric = _key(requested_metric).removeprefix('the ')
        heading, unit = metric, ''
        if population := re.fullmatch(r'(?:average|avg\.?) retrieval (?:count|frequency) across all (.+?) items', metric):
            if not _contains(caption, population[1]):
                return []
            heading = 'average retrievals all'
        elif metric in {'average computation time per item', 'average time per item', 'time per item'}:
            time_unit = re.search(r'\btime\s*\(\s*(ms|sec(?:onds?)?|s)\s*/\s*item\s*\)', caption)
            if not time_unit:
                return []
            heading = 'time'
            unit = ' milliseconds per item' if time_unit[1] == 'ms' else ' seconds per item'
        cells = [cell for cell in meta['cells']
                 if _key(_column_label(cell['column'])).replace('avg. ', 'average ') == heading]
        if len(cells) != 1 or cells[0]['column'] in used:
            return []
        cell, = cells
        used.add(cell['column'])
        label = re.sub(r'^the ', '', requested_metric, flags=re.I)
        if unit:
            label = re.sub(r' per item$', '', label, flags=re.I)
        claim = f"In Table {request['table']}, {request['row']} has a reported {label} of {_cell_value(cell)}{unit}."
        refs.append({'claim': claim, 'source_id': row['source_id'], 'text': row['text']})
    return refs if len(refs) >= 2 else []


def numeric_table_references(question, chunks):
    question = question.strip()
    if multiple := _MULTIPLE_LOOKUP.fullmatch(question):
        return _multiple_metrics(multiple, scoped_table_rows(multiple['table'], chunks))
    lookup = _LOOKUP.fullmatch(question)
    compare = _COMPARISON.fullmatch(question)
    if removal := _REMOVAL.fullmatch(question):
        return removal_references(removal, chunks)
    count = _ROW_COUNT.fullmatch(question)
    request = lookup or compare or _SIMPLE_LOOKUP.fullmatch(question) or count
    if request is None:
        return []
    rows = scoped_table_rows(request['table'], chunks)
    metric = f"{request['dataset']} {request['metric']}" if lookup else request['metric']
    result = []
    for name in [request['row'], request['baseline']] if compare else [request['row']]:
        row_matches = []
        for chunk in rows:
            meta = chunk['metadata']
            group = meta['row_fields'].get('Group')
            label = next(reversed(meta['row_fields'].values()))
            if lookup:
                if group is None or _identifier(group) != _identifier(request['group']) or _identifier(label) != _identifier(name):
                    continue
            else:
                subject = re.escape(_identifier(name))
                citation = r'(?: [^()]+ et al\. \(\d{4}[a-z]?\))?' if compare else ''
                if not re.fullmatch(subject + citation, _identifier(label)):
                    continue
            row_matches.append(chunk)
        if len(row_matches) != 1:
            return []
        chunk, = row_matches
        meta = chunk['metadata']
        group = meta['row_fields'].get('Group')
        if group is not None and not lookup and (compare or not all(c['metadata'].get('complete_table') for c in rows)):
            return []
        matches = [(heading, _cell_value(cell)) for cell in meta['cells']
                   if (heading := _metric_heading(metric, cell, meta, count=count is not None)) is not None]
        if len(matches) != 1:
            return []
        (heading, value), = matches
        scope = f' with {group}' if lookup else f' in the {group} group' if group else ''
        claim = f"In Table {request['table']}, {name} has a reported {heading} of {value}{scope}."
        result.append({'claim': claim, 'source_id': chunk['source_id'], 'text': chunk['text']})
    return result if len({ref['source_id'] for ref in result}) == len(result) else []


def removal_references(request, chunks):
    rows = [row for row in scoped_table_rows(request['table'], chunks)
            if _contains(_key(row['metadata']['caption']), _key(request['dataset']))
            and re.search(r'\bablations?\b', row['metadata']['caption'], re.I)]
    if not rows or any(len(row['metadata']['row_fields']) != 1 for row in rows):
        return []
    labels = [(next(iter(row['metadata']['row_fields'].values())), row) for row in rows]
    baselines = [(label[:-7].rstrip(), row) for label, row in labels if label.casefold().endswith(' (ours)')]
    if len(baselines) != 1:
        return []
    owner, baseline = baselines[0]
    factor = _key(request['component'])
    variants = []
    for label, row in labels:
        removed = re.fullmatch(rf'{re.escape(owner)} (?:w/o|without) (.+)', label, re.I)
        if not removed:
            continue
        original = _key(removed[1])
        if original != factor:
            # A related spelling needs a same-table prose statement explicitly describing
            # the requested removal and agreeing with both rows on a reported change.
            words = factor.replace('-', ' ').split()
            if not all(word in words for word in original.split()):
                continue
            page = row['metadata']['page_no']
            prose = [sentence for c in chunks if c['metadata'].get('page_no') in {page - 1, page, page + 1}
                     and c['metadata'].get('source_tool') != 'pdf_table_grid'
                     for sentence in SENTENCE_BREAK.split(_key(c['text']))
                     if re.search(rf'\bremoving (?:the )?{re.escape(factor)}\b', sentence)]
            before = {c['column']: c['raw_value'] for c in baseline['metadata']['cells']}
            if not any(re.search(rf'(?<![\d.]){re.escape(c["raw_value"])}\s+vs\.?\s+'
                                 rf'{re.escape(before.get(c["column"], ""))}(?![\d.])', sentence)
                       for sentence in prose for c in row['metadata']['cells'] if c['column'] in before
                       and c['raw_value'] != before[c['column']]):
                continue
        variants.append(row)
    if len(variants) != 1:
        return []

    def heading(text):
        return _key(_column_label(text)).replace('avg. ', 'average ')

    metrics = {heading(metric) for metric in re.split(r'\s+and\s+', request['metrics'], flags=re.I)}
    result = []
    for setting, row in [('with', baseline), ('without', variants[0])]:
        cells = [cell for cell in row['metadata']['cells'] if heading(cell['column']) in metrics]
        if len(cells) != len(metrics):
            return []
        for cell in cells:
            claim = (f"In Table {request['table']}, {owner} {setting} the {request['component']} has "
                     f"{heading(cell['column'])} of {_cell_value(cell)} on {request['dataset']}.")
            result.append({'claim': claim, 'source_id': row['source_id'], 'text': row['text']})
    return result


def table_latency_probe(question, chunks):
    request = _PERCENTILE_LATENCY.fullmatch(question.strip())
    if request is None:
        return None
    rows = scoped_table_rows(request['table'], chunks)
    if not rows or not all(c['metadata'].get('complete_table') for c in rows):
        return None
    labels = list(dict.fromkeys(cell['column'] for row in rows for cell in row['metadata']['cells']))
    related = re.compile(r'\b(?:latency|time|runtime|duration|ms|msec|s|sec|milliseconds?|seconds?|percentile|p\d+)\b', re.I)
    if related.search(rows[0]['metadata']['caption']) or any(related.search(label) for label in labels):
        return None
    page = rows[0]['metadata']['page_no'] + 1
    return ('pdf_table_metric_unreported',
            f"Bảng {request['table']} ở trang PDF {page} không có cột độ trễ. Các cột số liệu là {', '.join(labels)}.")


def enumerated_text_references(question, chunks):
    if ranges := _SECTION_RANGES.fullmatch(question.strip()):
        return _section_range_references(ranges, chunks)
    decisions, checks = _DECISIONS.fullmatch(question.strip()), _CHECKS.fullmatch(question.strip())
    request = decisions or checks
    if request is None:
        return []
    pages = {}
    for chunk in chunks:
        page = chunk['metadata'].get('page_no')
        if isinstance(page, int):
            pages.setdefault(page, []).append(_key(chunk['text']))
    matches = []
    for chunk in chunks:
        page = chunk['metadata'].get('page_no')
        if not isinstance(page, int):
            continue
        scope = ' '.join(pages.get(page - 1, []) + pages.get(page, []))
        if not _contains(scope + ' ' + ' '.join(pages.get(0, [])), _key(request['name'])):
            continue
        text = chunk['text']
        claims = []
        if decisions:
            if not _contains(scope, _key(request['scope'])):
                continue
            count = {'two': 2, 'three': 3, 'four': 4}.get(request['count'].lower())
            count = count if count is not None else int(request['count'])
            if not re.search(r'\b(?:sub[- ]?)?decisions\s*:\s*\n\s*1\.', text, re.I):
                continue
            items = re.split(r'(?m)^\s*(\d+)\.\s+', text)[1:]
            if items[::2] != [str(i) for i in range(1, count + 1)]:
                continue
            for item in items[1::2]:
                label, separator, detail = ' '.join(item.split()).partition(': ')
                sentence = SENTENCE_BREAK.split(detail, maxsplit=1)[0]
                options = re.search(r'\bwhether to .+\bor\b.+', sentence, re.I)
                if not separator or not label.lower().endswith('decision') or options is None:
                    break
                claims.append(f"The {label.lower()} is {options[0].rstrip('.')}.")
            if len(claims) != count:
                continue
        else:
            text = ' '.join(text.split())
            listing = re.search(r'\bverification agent(?: \w)? checks that \(1\) (.+)', text, re.I)
            if not listing:
                continue
            sentence = SENTENCE_BREAK.split(listing[1], maxsplit=1)[0]
            items = re.split(r',\s*(?:and\s+)?\((\d+)\)\s+', sentence)
            if items[1::2] != [str(i) for i in range(2, len(items[::2]) + 1)] or len(items) < 3:
                continue
            claims = [f"The verification agent requires that {item.rstrip('.')}." for item in items[::2]]
        matches.append([{'claim': claim, 'source_id': chunk['source_id'], 'text': chunk['text']} for claim in claims])
    return matches[0] if len(matches) == 1 else []


def _section_range_references(request, chunks):
    if _key(request['population']).removesuffix('s') != _key(request['unit']):
        return []
    located = [c for c in chunks if type(c['metadata'].get('page_no')) is int
               and len(c['metadata'].get('bbox', [])) == 4]
    headings = sorted((c['metadata']['page_no'], c['metadata']['bbox'][1], c['metadata']['bbox'][0], match[1])
                      for c in located if (match := _SECTION_HEADING.match(c['text'])))
    number_range = r'\d+\s*[-–—]\s*\d+'
    relation = re.compile(
        rf"\bmost {re.escape(_key(request['population']))} require {number_range} "
        rf"{re.escape(_key(request['first']))},?\s+(?:while|and) {re.escape(_key(request['second']))} "
        rf"are (?:primarily |mostly )?concentrated (?:within|in) {number_range} [\w-]+", re.I)
    refs = {}
    for chunk in located:
        meta = chunk['metadata']
        if meta.get('label') != 'text' and meta.get('source_tool') != 'alt_segmentation':
            continue
        page, top = meta['page_no'], meta['bbox'][1]
        scope = [heading for heading in headings if heading[0] == page and heading[1] <= top
                 and abs(heading[2] - meta['bbox'][0]) <= 18]
        if not scope or scope[-1][3] != request['section']:
            continue
        for sentence in SENTENCE_BREAK.split(' '.join(chunk['text'].split())):
            if relation.fullmatch(_key(sentence).removesuffix('.')):
                refs.setdefault((page, _key(sentence)), {
                    'claim': sentence, 'source_id': chunk['source_id'], 'text': chunk['text']})
    return list(refs.values()) if len(refs) == 1 else []
