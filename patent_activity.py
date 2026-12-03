"""User-supplied assay categories. Input cells remain untouched."""
from bisect import bisect_left, bisect_right
from decimal import Decimal
import re


NUMBER = r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?"
VALUE = re.compile(rf"\s*(<=|>=|[<>≤≥=])?\s*({NUMBER})\s*")
RANGE = re.compile(rf"\s*({NUMBER})\s*(?:-|–|—|\.\.)\s*({NUMBER})\s*")


def _number(value):
    return Decimal(value.replace(",", "."))


def _rule(text: str):
    parts = [part.strip() for part in text.split(";")]
    labels = []
    cuts = []
    for index, part in enumerate(parts):
        label, equals, end = part.partition("=")
        label = label.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,20}", label) or label in labels:
            raise ValueError("Введите уникальные названия категорий латиницей.")
        if index < len(parts) - 1:
            if not equals or not re.fullmatch(NUMBER, end.strip()):
                raise ValueError("Укажите верхнюю границу для каждой категории, кроме последней.")
            boundary = _number(end.strip())
            if cuts and boundary <= cuts[-1]:
                raise ValueError("Границы категорий должны строго возрастать.")
            cuts.append(boundary)
        elif equals or not cuts:
            raise ValueError("Формат порогов: A=50; B=1000; C.")
        labels.append(label)
    return labels, cuts


def _classify(value, labels, cuts):
    if match := VALUE.fullmatch(value):
        sign, number = match.groups()
        number = _number(number)
        index = bisect_left(cuts, number)
        if sign in ("<", "<=", "≤"):
            return labels[0] if index == 0 else ""
        if sign == ">":
            return labels[-1] if bisect_right(cuts, number) == len(cuts) else ""
        if sign in (">=", "≥"):
            return labels[-1] if index == len(cuts) else ""
        return labels[index]
    if match := RANGE.fullmatch(value):
        low, high = map(_number, match.groups())
        left, right = bisect_left(cuts, low), bisect_left(cuts, high)
        if low <= high and left == right:
            return labels[left]
    return ""


def with_activity_categories(activity_table, settings):
    from patent_data import CATEGORY_SUFFIX, parse_assay_label

    columns, rows = activity_table
    rules = {key: _rule(value) for key, value in settings.items() if value.strip()}
    if not rules:
        return activity_table, ()
    output_columns = []
    handlers = []
    legends = []
    for index, column in enumerate(columns):
        output_columns.append(column)
        handlers.append((index, None))
        if column not in rules:
            continue
        labels, cuts = rules[column]
        unit = parse_assay_label(column).unit
        output_columns.append(column + " (user category)")
        handlers.append((index, (labels, cuts)))
        bounds = [f"{labels[0]} when x ≤ {cuts[0]}",
                  *(f"{label} when {low} < x ≤ {high}"
                    for label, low, high in zip(labels[1:-1], cuts, cuts[1:])),
                  f"{labels[-1]} when x > {cuts[-1]}"]
        legends.append(f"{column}: " + "; ".join(bounds) + (f". x is in {unit}." if unit else "."))
    classified_rows = [
        [row[index] if rule is None else _classify(row[index], *rule) for index, rule in handlers]
        for row in rows
    ]
    return (output_columns, classified_rows), tuple(legends)
