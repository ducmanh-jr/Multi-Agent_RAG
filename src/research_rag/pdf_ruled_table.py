"""Recover numeric rows from tables with horizontal rules and no vertical grid."""

from bisect import bisect_right
from collections import Counter
import re
from statistics import median


_MISSING_CELL = {"-", "–", "—"}


def _center(word, axis):
    return (word[axis] + word[axis + 2]) / 2


def _lines(words):
    lines = []
    for word in sorted(words, key=lambda item: _center(item, 1)):
        if not lines or _center(word, 1) - _center(lines[-1][0], 1) > 1.5:
            lines.append([])
        lines[-1].append(word)
    return [sorted(line, key=lambda word: word[0]) for line in lines]


def _rule_region(page, caption):
    rules = []
    try:
        drawings = page.get_drawings()
    except (AttributeError, RuntimeError, ValueError):
        return None
    for drawing in drawings:
        for item in drawing['items']:
            if item[0] == 'l' and abs(item[1].y - item[2].y) <= .3 and drawing.get('width'):
                left, right = sorted((item[1].x, item[2].x))
                rules.append((left, right, item[1].y, drawing['width']))
    captions = [block for block in page.get_text("blocks")
                if block[:4] == caption[:4] or re.match(r"\s*(?:Table|Bảng)\s+\d+[a-z]?\s*[:.]", block[4], re.I)]

    def distance(block, left, right, top, bottom):
        if min(right, block[2]) <= max(left, block[0]):
            return float('inf')
        return next((gap for gap in (top - block[3], block[1] - bottom) if gap >= 0), float('inf'))

    candidates = []
    for left, right, top, weight in rules:
        if right - left < 70 or min(right, caption[2]) - max(left, caption[0]) <= 0:
            continue
        same_width = sorted((y, w) for x0, x1, y, w in rules
                            if y > top and abs(x0 - left) <= 1 and abs(x1 - right) <= 1)
        last = next((i for i, (_, w) in enumerate(same_width) if w >= weight - .03), None)
        if last is None or abs(same_width[last][1] - weight) > .03:
            continue
        bottom = same_width[last][0]
        gap = distance(caption, left, right, top, bottom)
        if gap > 24 or any(distance(other, left, right, top, bottom) <= gap + 2
                           for other in captions if other[:4] != caption[:4]):
            continue
        if last:
            divider = (left, right, same_width[0][0])
        else:
            # Some tables leave the row-label column outside the header rule.
            inner = [(a, b, y) for a, b, y, w in rules if top < y < bottom and w < weight - .03
                     and left <= a < b <= right and b - a >= .7 * (right - left)]
            if len(inner) != 1:
                continue
            divider, = inner
        group_rules = [(a, b, y) for a, b, y, _ in rules
                       if left <= a < b <= right and top < y < divider[2] and 12 <= b - a < right - left - 2]
        section_rules = [y for y, _ in same_width[:last]]
        candidates.append((left, right, top, divider, bottom, group_rules, section_rules))
    if len(candidates) != 1:
        return None
    region, = candidates
    left, right, top, (_, _, divider), _, _, _ = region
    same_width = sorted((y, w) for x0, x1, y, w in rules
                        if abs(x0 - left) <= 1 and abs(x1 - right) <= 1)
    weight = next(w for y, w in same_width if y == top)
    previous = [y for y, w in same_width if y < top and abs(w - weight) <= .03]
    if caption[1] > top and len(previous) >= 2 and top - previous[-1] <= 16:
        prev_top, prev_bottom = previous[-2:]
        prev_divider = next((y for y, w in same_width if prev_top < y < prev_bottom and w < weight - .03), None)
        if prev_divider and not any(
                other[:4] != caption[:4] and prev_top <= other[1] <= top
                and min(right, other[2]) > max(left, other[0]) for other in captions):
            words = page.get_text('words')

            def header(start, end):
                return tuple(word[4] for line in _lines(word for word in words
                             if left <= _center(word, 0) <= right and start < _center(word, 1) < end) for word in line)

            # Adjacent panels with a repeated header and one caption cannot certify unique rows on their own.
            labels = header(top, divider)
            if labels and labels == header(prev_top, prev_divider):
                return None
    return region


def ruled_numeric_rows(page, caption, value_pattern):
    """Require a unique caption-region binding and consistent numeric column positions."""
    region = _rule_region(page, caption)
    if region is None:
        return []
    left, right, top, (divider_left, divider_right, divider), bottom, group_rules, section_rules = region
    header_top = max((y for _, _, y in group_rules), default=top)
    words = [word for word in page.get_text('words') if left <= _center(word, 0) <= right]
    headers = _lines(word for word in words if header_top < _center(word, 1) < divider)
    body = _lines(word for word in words if divider < _center(word, 1) < bottom)
    if not headers or len(headers) > 3:
        return []
    numeric = [[word for word in line if value_pattern.fullmatch(word[4])] for line in body]
    suffixes = []
    for line in body:
        suffix = []
        for word in reversed(line):
            if not (value_pattern.fullmatch(word[4]) or word[4] in _MISSING_CELL):
                break
            suffix.append(word)
        suffixes.append(list(reversed(suffix)))
    sparse_widths = Counter(len(row) for row, values in zip(suffixes, numeric, strict=True)
                            if values and len(row) >= 2 and any(word[4] in _MISSING_CELL for word in row))
    sparse = False
    if len(sparse_widths) == 1:
        width, frequency = sparse_widths.most_common(1)[0]
        full = [row for row, values in zip(suffixes, numeric, strict=True) if len(row) == len(values) == width]
        sparse = frequency >= 2 and len(full) >= 2
    if sparse:
        numeric = suffixes
    else:
        counts = Counter(len(line) for line in numeric if len(line) >= 2)
        if not counts:
            return []
        width, frequency = counts.most_common(1)[0]
        if frequency < 2 or counts.get(width + 1, 0) > frequency / 4:
            return []
        full = [line for line in numeric if len(line) == width]
    centers = [median(_center(word, 0) for word in column) for column in zip(*full, strict=True)]
    if (not all(divider_left <= x <= divider_right for x in centers)
            or any(b - a < 8 for a, b in zip(centers, centers[1:]))):
        return []
    first_gap = centers[1] - centers[0]
    edges = [centers[0] - first_gap / 2, *((a + b) / 2 for a, b in zip(centers, centers[1:]))]

    def column(word):
        return bisect_right(edges, _center(word, 0)) - 1

    def text(tokens):
        return ' '.join(word[4] for word in tokens)

    # Use separator spans to bind upper group labels to their leaf columns. This
    # preserves standalone columns whose headers sit above the lower separators.
    upper = [word for line in _lines(w for w in words if top < _center(w, 1) < header_top) for word in line]
    bands = [(a, b) for a, b, y in group_rules if abs(y - header_top) <= .3]
    use_bands = bool(upper and bands and len(headers) == 1)
    labels = [text(word for word in headers[-1] if column(word) == i) for i in range(width)]
    if use_bands:
        if any(b > c for (_, b), (c, _) in zip(sorted(bands), sorted(bands)[1:])):
            return []
        for i, x in enumerate(centers):
            band = next(((a, b) for a, b in bands if a <= x <= b), None)
            if band:
                parent = text(w for w in upper if band[0] <= _center(w, 0) <= band[1])
                if not parent or not labels[i]:
                    return []
                labels[i] = f'{parent} {labels[i]}'
            else:
                standalone = text(w for w in upper if column(w) == i
                                  and not any(a <= _center(w, 0) <= b for a, b in bands))
                if bool(labels[i]) == bool(standalone):
                    return []
                labels[i] = standalone or labels[i]
    elif len(headers) == 3:
        standalone = [text(w for w in headers[1] if column(w) == i) for i in range(width)]
        leaves = [i for i, label in enumerate(labels) if label]
        parent = headers[0]
        # A single centered parent can cover a contiguous run of leaf headers without a partial rule.
        if (len(leaves) >= 2 and leaves == list(range(leaves[0], leaves[-1] + 1))
                and all(bool(a) != bool(b) for a, b in zip(standalone, labels, strict=True))
                and all(b[0] - a[2] <= 4 for a, b in zip(parent, parent[1:]))
                and leaves[0] <= column(parent[0]) <= column(parent[-1]) <= leaves[-1]
                and abs((parent[0][0] + parent[-1][2]) / 2 - (centers[leaves[0]] + centers[leaves[-1]]) / 2) <= 5):
            title = text(parent)
            labels = [f'{title} {label}' if label else separate
                      for label, separate in zip(labels, standalone, strict=True)]
        else:
            labels = [text(w for line in headers for w in line if column(w) == i) for i in range(width)]
    elif len(headers) == 2 and len(set(labels) - {''}) < sum(bool(label) for label in labels):
        phrases = []
        for word in (word for word in headers[0] if column(word) >= 0):
            if not phrases or word[0] - phrases[-1][-1][2] > 4:
                phrases.append([])
            phrases[-1].append(word)
        parents = [(text(phrase), (phrase[0][0] + phrase[-1][2]) / 2) for phrase in phrases]
        if not parents:
            return []
        labels = [' '.join(filter(None, (min(parents, key=lambda p: abs(x - p[1]))[0], label)))
                  for x, label in zip(centers, labels, strict=True)]
    else:
        labels = [text(word for line in headers for word in line if column(word) == i) for i in range(width)]
    if not all(labels) or len({label.casefold() for label in labels}) != len(labels):
        return []

    axis_words = next(([word for word in line if column(word) == -1]
                       for line in reversed([upper, *headers]) if any(column(word) == -1 for word in line)), [])
    axis = text(axis_words) or 'Row'
    model_boundary = None
    if axis.casefold() == 'provider model':
        axis = axis_words[1][4]
        model_boundary = (axis_words[0][2] + axis_words[1][0]) / 2
    group = ''
    headings_seen = 0
    output = []
    for line, numbers in zip(body, numeric, strict=True):
        midpoint = (line[0][0] + line[-1][2]) / 2
        follows_rule = sparse and any(0 < _center(line[0], 1) - y <= 14 for y in section_rules)
        if not numbers and abs(midpoint - (left + right) / 2) <= 12 and (len(line) == 1 or follows_rule):
            group = text(line)
            headings_seen += 1
        if len(numbers) != width or any(abs(_center(word, 0) - x) > min(5, first_gap / 3)
                                       for word, x in zip(numbers, centers, strict=True)):
            continue
        names = [word for word in line if column(word) == -1]
        if model_boundary is not None:
            names = [word for word in names if _center(word, 0) >= model_boundary]
        name = text(names)
        if not name or (sparse and sum(column(w) == -1 for w in line) != len(line) - width):
            continue
        fields = {'Group': group, axis: name} if group else {axis: name}
        cells = [{'column': label, 'raw_value': word[4], 'bbox': list(word[:4])}
                 for label, word in zip(labels, numbers, strict=True) if word[4] not in _MISSING_CELL]
        box = [min(w[0] for w in line), min(w[1] for w in line), max(w[2] for w in line), max(w[3] for w in line)]
        output.append((fields, cells, box))
    complete = (len(output) + headings_seen == len(body)
                and {cell['column'] for _, cells, _ in output for cell in cells} == set(labels))
    return [(axes, cells, box, complete) for axes, cells, box in output]
