"""Conservative geometry-backed rows for explicitly named PDF tables.

This extracts evidence, never verdicts. Unsupported/ambiguous layouts retain the
ordinary Reader blocks; they are not filled from a model or benchmark values.
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from .pdf_ruled_table import ruled_numeric_rows


_CAPTION = re.compile(r"\s*(?:Table|Bảng)\s+(\d+[a-z]?)\s*[:.]", re.I)
_VALUE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
_AXIS = {"condition", "setting", "group", "dataset", "model", "method"}


def named_tables(question):
    return set(re.findall(r"\b(?:table|bảng)\s+(\d+[a-z]?)\b", question.casefold()))


def row_matches_question(chunk, question):
    meta = chunk.get("metadata", {})
    if meta.get("source_tool") != "pdf_table_grid" or meta["table_number"].casefold() not in named_tables(question):
        return False
    def key(text):
        text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-").replace("–", "-")
        return re.sub(r"([+\-])\s+", r"\1", " ".join(text.split()))
    query = key(question)
    def contains(text):
        return re.search(r"(?<![\w+\-])" + re.escape(key(text)) + r"(?![\w+\-])", query) is not None
    return (bool(meta["row_fields"]) and all(contains(value) for value in meta["row_fields"].values())
            and any(contains(cell["column"]) for cell in meta["cells"]))


def table_rows(page, document_hash, question):
    names = named_tables(question)
    if not names:
        return []
    captions = []
    for block in page.get_text("blocks"):
        match = _CAPTION.match(block[4])
        if match and match[1].casefold() in names:
            captions.append((match[1], block))
    if not captions:
        return []
    try:
        grids = page.find_tables().tables
    except (AttributeError, ValueError, RuntimeError):
        return []
    words = page.get_text("words")

    def inside(word, box):
        x, y = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
        return box[0] <= x <= box[2] and box[1] <= y <= box[3]

    def text(items):
        return " ".join(w[4] for w in sorted(items, key=lambda w: (round(w[1] / 3), w[0])))

    output = []
    for number, caption in captions:
        if sum(n.casefold() == number.casefold() for n, _ in captions) != 1:
            continue
        candidates = [t for t in grids if caption[0] - 2 <= t.bbox[0] and t.bbox[2] <= caption[2] + 2
                      and 0 <= caption[1] - t.bbox[3] <= 40]
        if len(candidates) != 1:
            continue
        grid = candidates[0]
        if not grid.rows or not any(grid.rows[0].cells):
            continue
        header_bottom = max(cell[3] for cell in grid.rows[0].cells if cell)
        headings = sorted([w for w in words if inside(w, (grid.bbox[0], grid.bbox[1], grid.bbox[2], header_bottom))], key=lambda w: w[0])
        header_cells = grid.rows[0].cells
        grouped_labels = (len(header_cells) >= 3 and all(header_cells)
                          and not any(inside(w, header_cells[0]) for w in headings)
                          and all(sum(inside(w, box) for w in headings) == 1 for box in header_cells[1:]))
        labels = (["Statistic"] if grouped_labels else []) + [w[4] for w in headings]
        if (len(labels) < 3 or len({s.casefold() for s in labels}) != len(labels)
                or max(w[1] for w in headings) - min(w[1] for w in headings) > 3):
            continue
        centers = [(w[0] + w[2]) / 2 for w in headings]
        edges = ([b[0] for b in header_cells] + [header_cells[-1][2]] if grouped_labels else
                 [grid.bbox[0], *[(a + b) / 2 for a, b in zip(centers, centers[1:])], grid.bbox[2]])
        def column(word):
            x = (word[0] + word[2]) / 2
            matches = [i for i in range(len(labels)) if edges[i] <= x < edges[i + 1]]
            return matches[0] if len(matches) == 1 else -1

        for group_index, group in enumerate(grid.rows[1:]):
            boxes = [b for b in group.cells if b]
            if not boxes:
                continue
            box = (grid.bbox[0], min(b[1] for b in boxes), grid.bbox[2], max(b[3] for b in boxes))
            local = [w for w in words if inside(w, box)]
            numeric = [w for w in local if column(w) > 0 and _VALUE.fullmatch(w[4].replace("−", "-"))]
            if not numeric:
                continue
            first_value = min(column(w) for w in numeric)
            if first_value not in {1, 2}:
                continue
            anchors = sorted((w for w in numeric if column(w) == first_value), key=lambda w: w[1])
            row_words = [[w for w in local if abs((w[1]+w[3])/2 - (a[1]+a[3])/2) <= 2] for a in anchors]
            group_label = ""
            if grouped_labels:
                if first_value != 1:
                    continue
                prefix = [w for w in local if w[3] < anchors[0][1]]
                if (not prefix or any(column(w) != 0 for w in prefix)
                        or max(w[1] for w in prefix) - min(w[1] for w in prefix) > 2):
                    continue
                group_label = text(prefix)
            per_row_group = all(any(column(w) == 0 for w in row) for row in row_words)
            group_words = [w for w in local if column(w) == 0]
            if not per_row_group and (len(anchors) < 3 or not group_words
                    or max(w[3] for w in group_words) - min(w[1] for w in group_words) > (box[3]-box[1]) / 2):
                continue
            for row_index, row in enumerate(row_words):
                cells = [[w for w in row if column(w) == i] for i in range(first_value, len(labels))]
                if not all(len(c) == 1 and c[0] in numeric for c in cells):
                    continue
                axes = [text([w for w in (row if i or per_row_group else group_words) if column(w) == i])
                        for i in range(first_value)]
                if not all(axes):
                    continue
                values = [cell[0][4] for cell in cells]
                fields = dict(zip(labels, [*axes, *values], strict=True))
                source_id = f"pdf:{document_hash}:p{page.number}:grid{number}-{group_index}:r{row_index}"
                row_fields = dict(zip(labels[:first_value], axes))
                if group_label:
                    row_fields = {"Group": group_label, **row_fields}
                    fields = {"Group": group_label, **fields}
                output.append({"doc_id": source_id, "source_id": source_id,
                               "text": caption[4].strip() + "\n" + " | ".join(f"{k}: {v}" for k, v in fields.items()),
                               "metadata": {"page_no": page.number, "bbox": list(box), "label": "table_row",
                                            "source_tool": "pdf_table_grid", "table_number": number,
                                            "row_fields": row_fields,
                                            "cells": [{"column": label, "raw_value": cell[0][4], "bbox": list(cell[0][:4])}
                                                      for label, cell in zip(labels[first_value:], cells)],
                                            "caption": caption[4].strip(), "header": labels,
                                            "caption_bbox": list(caption[:4]),
                                            "header_bboxes": {w[4]: list(w[:4]) for w in headings},
                                            "unit": "%" if re.search(r"percentages|percent|%", caption[4], re.I) else None},
                               "score": 0.0, "method": "reader"})
    for number, caption in captions:
        if sum(n.casefold() == number.casefold() for n, _ in captions) != 1 or any(
                row['metadata']['table_number'].casefold() == number.casefold() for row in output):
            continue
        for index, (axes, cells, bbox, complete) in enumerate(ruled_numeric_rows(page, caption, _VALUE)):
            caption_text = ' '.join(caption[4].split())
            if any(_cell_unit(c['raw_value'], c['column'], caption_text) == '' for c in cells):
                continue
            source_id = f'pdf:{document_hash}:p{page.number}:ruled{number}:r{index}'
            fields = [*axes.items(), *((c['column'], c['raw_value']) for c in cells)]
            output.append({
                'doc_id': source_id, 'source_id': source_id, 'score': 0.0, 'method': 'reader',
                'text': caption_text + '\n' + ' | '.join(f'{key}: {value}' for key, value in fields),
                'metadata': {'page_no': page.number, 'bbox': bbox, 'label': 'table_row',
                             'source_tool': 'pdf_table_grid', 'table_number': number.casefold(),
                             'row_fields': axes, 'cells': cells, 'caption': caption_text,
                             'header': [key for key, _ in fields], 'caption_bbox': list(caption[:4]),
                             'complete_table': complete},
            })
    return output


def _region_text(page, bbox):
    return " ".join(page.get_textbox(bbox).split())


def _cell_unit(value, column, caption):
    explicit = re.search(r"\((%|[A-Za-z][\w/.-]*)\)$", column)
    percent = bool(value.endswith("%") or (explicit and explicit[1] == "%") or re.search(
        r"\ball values (?:are|are reported|are presented) (?:as |in )?percentages\b", caption, re.I))
    if percent:
        if (explicit and explicit[1] != "%") or not 0 <= Decimal(value.rstrip("%").replace(",", "")) <= 100:
            return ""  # A unit conflict or invalid percentage blocks geometric verification.
        return "%"
    return explicit[1] if explicit else None


def extract_registered_tables(page):
    """Admit only rectangular, captioned tables with explicit column geometry."""
    captions = [(match[1].casefold(), block) for block in page.get_text("blocks")
                if (match := _CAPTION.match(block[4]))]
    caption_numbers = [number for number, _ in captions]
    if not captions and not page.get_drawings():
        return [], False, caption_numbers
    try:
        grids = page.find_tables().tables
    except (AttributeError, RuntimeError, ValueError):
        return [], bool(captions), caption_numbers
    candidates = {}
    for number, block in captions:
        candidates.setdefault(number, []).append((block, [
            grid for grid in grids
            if abs(block[0] - grid.bbox[0]) <= 18
            and (0 <= block[1] - grid.bbox[3] <= 40 or 0 <= grid.bbox[1] - block[3] <= 40)]))
    tables = []
    for number, matches in candidates.items():
        if len(matches) != 1 or len(matches[0][1]) != 1:
            continue
        block, (grid,) = matches[0]
        if sum(grid is candidate for matches in candidates.values()
               for _, grids_for_caption in matches for candidate in grids_for_caption) != 1:
            continue
        rows = [row.cells for row in grid.rows]
        if len(rows) < 2 or grid.col_count < 2 or any(len(row) != grid.col_count or not all(row) for row in rows):
            continue
        header, *body = rows
        labels = [_region_text(page, box) for box in header]
        if not all(labels) or len({label.casefold() for label in labels}) != len(labels):
            continue
        axes = [0] + [i for i, label in enumerate(labels[1:], 1) if label.casefold() in _AXIS]
        values = [i for i in range(len(labels)) if i not in axes]
        if not values:
            continue
        caption = _region_text(page, block[:4])
        cell_rows = []
        for row in body:
            if any(abs(box[0] - header[i][0]) > 1 or abs(box[2] - header[i][2]) > 1
                   for i, box in enumerate(row)):
                break
            rendered = [_region_text(page, box) for box in row]
            if not all(rendered[i] for i in axes) or not all(_VALUE.fullmatch(rendered[i]) for i in values):
                break
            units = {i: _cell_unit(rendered[i], labels[i], caption) for i in values}
            if "" in units.values():
                break
            cell_rows.append({
                "axes": [{"label": labels[i], "text": rendered[i], "bbox": list(row[i])} for i in axes],
                "cells": [{"column": labels[i], "raw_value": rendered[i], "bbox": list(row[i]),
                           "unit": units[i]} for i in values],
            })
        else:
            keys = [tuple(axis["text"].casefold() for axis in row["axes"]) for row in cell_rows]
            if len(keys) == len(set(keys)):
                tables.append({"number": number, "page": page.number + 1, "caption": caption,
                               "caption_bbox": list(block[:4]), "headers": {
                                   label: list(box) for label, box in zip(labels, header, strict=True)},
                               "rows": cell_rows})
    return tables, bool(captions or grids), caption_numbers


def registered_table_chunks(page, document_hash, tables):
    """Re-read the recorded text and geometry from the same PDF at Reader time."""
    chunks = []
    for table in tables:
        caption = _region_text(page, table["caption_bbox"])
        match = _CAPTION.match(caption)
        if caption != table["caption"] or not match or match[1].casefold() != table["number"]:
            continue
        headers = table["headers"]
        if len(headers) < 2 or any(_region_text(page, box) != label for label, box in headers.items()):
            continue
        axes = [label for i, label in enumerate(headers) if i == 0 or label.casefold() in _AXIS]
        columns = [label for label in headers if label not in axes]
        for row_index, row in enumerate(table["rows"]):
            if ([a["label"] for a in row["axes"]] != axes or not columns
                    or [c["column"] for c in row["cells"]] != columns
                    or any(c["unit"] == "" or not _VALUE.fullmatch(c["raw_value"])
                           or _cell_unit(c["raw_value"], c["column"], caption) != c["unit"] for c in row["cells"])):
                continue
            items = [(a["label"], a["text"], a["bbox"]) for a in row["axes"]] + [
                (c["column"], c["raw_value"], c["bbox"]) for c in row["cells"]]
            if any(_region_text(page, box) != text or box[1] < headers[label][3] - 1
                   or abs(box[0] - headers[label][0]) > 1 or abs(box[2] - headers[label][2]) > 1
                   for label, text, box in items):
                continue
            if max(box[1] for _, _, box in items) - min(box[1] for _, _, box in items) > 1:
                continue
            row_fields = {axis["label"]: axis["text"] for axis in row["axes"]}
            for i, cell in enumerate(row["cells"]):
                source_id = f"pdf:{document_hash}:p{page.number}:auto-table{table['number']}:r{row_index}:c{i}"
                evidence = caption + "\n" + " | ".join(f"{label}: {text}" for label, text in row_fields.items())
                evidence += f" | {cell['column']}: {cell['raw_value']}"
                chunks.append({
                    "doc_id": source_id, "source_id": source_id, "text": evidence, "score": 0.0, "method": "reader",
                    "metadata": {"source_tool": "pdf_auto_table_cell", "label": "table_cell",
                                 "page_no": page.number, "table_number": table["number"], "row_fields": row_fields,
                                 "caption": caption, **cell},
                })
    return chunks


def automatic_table_reference(question, chunks):
    match = re.fullmatch(r"(?:In|According to) Table (\d+[a-z]?), what is (?:the )?(.+?) for (.+?)\?",
                         question.strip(), re.I)
    if match is None:
        return []
    table, column, subject = (" ".join(value.split()).casefold() for value in match.groups())
    matches = []
    for chunk in chunks:
        meta = chunk["metadata"]
        if (meta.get("source_tool") != "pdf_auto_table_cell" or meta["table_number"] != table
                or meta["column"].casefold() != column):
            continue
        row, *conditions = meta["row_fields"].values()
        scope = row + (" under " + " and ".join(conditions) if conditions else "")
        if scope.casefold() != subject:
            continue
        value = meta["raw_value"]
        if meta["unit"] == "%" and not value.endswith("%"):
            value += "%"
        claim = f"In Table {table}, the reported {meta['column']} for {scope} is {value}."
        matches.append({"claim": claim, "source_id": chunk["source_id"], "text": chunk["text"]})
    return matches if len(matches) == 1 else []
