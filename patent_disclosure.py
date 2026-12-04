"""Local presentation rules for experimental results."""
from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
import re
import unicodedata

from patent_activity import NUMBER, RANGE, VALUE


MODES = ("exact", "category", "range", "both")
MISSING_LABELS = {"dash": "—", "text": "Not available", "blank": ""}
UNIT_GROUPS = (
    {"M": "1", "mM": "1e-3", "µM": "1e-6", "nM": "1e-9", "pM": "1e-12"},
    {"g": "1", "mg": "1e-3", "µg": "1e-6", "kg": "1e3"},
    {"s": "1", "min": "60", "h": "3600"},
    {"L": "1", "mL": "1e-3", "µL": "1e-6"},
    {"ng/mL": "1", "µg/mL": "1000", "mg/L": "1000"},
)
UNIT_ALIASES = {
    "нм": "nM", "мкм": "µM", "мм": "mM", "пм": "pM",
    "um": "µM", "nm": "nM", "pm": "pM", "ч": "h", "с": "s",
    "мин": "min", "мг": "mg", "мкг": "µg", "г": "g", "кг": "kg",
    "мл": "mL", "мкл": "µL", "л": "L", "мг/кг": "mg/kg",
    "нг/мл": "ng/mL", "мкг/мл": "µg/mL", "мл/г": "mL/g",
    "нг·ч/мл": "ng·h/mL", "гц": "Hz", "мгц": "MHz", "м. д.": "ppm",
}


def canonical_unit(unit):
    unit = unicodedata.normalize("NFC", unit.strip()).replace("μ", "µ")
    return UNIT_ALIASES.get(unit, UNIT_ALIASES.get(unit.lower(), unit))


def measurement_key(measurement):
    return measurement.target, measurement.parameter, canonical_unit(measurement.unit)


def is_mass_to_charge(parameter):
    return re.fullmatch(r"m\s*[/⁄]\s*z", parameter.strip(), re.IGNORECASE) is not None


def decimal(value):
    return Decimal(value.replace(",", ".").replace("−", "-"))


@dataclass(frozen=True)
class Interval:
    lower: Decimal | None = None
    upper: Decimal | None = None
    include_lower: bool = False
    include_upper: bool = False
    name: str = ""

    def label(self):
        if self.lower is None:
            return f"{'≤' if self.include_upper else '<'} {self.upper}"
        if self.upper is None:
            return f"{'≥' if self.include_lower else '>'} {self.lower}"
        return f"{'[' if self.include_lower else '('}{self.lower}, {self.upper}{']' if self.include_upper else ')'}"

    def contains(self, other):
        lower = self.lower is None or (
            other.lower is not None and (other.lower > self.lower or
                (other.lower == self.lower and (self.include_lower or not other.include_lower)))
        )
        upper = self.upper is None or (
            other.upper is not None and (other.upper < self.upper or
                (other.upper == self.upper and (self.include_upper or not other.include_upper)))
        )
        return lower and upper


@dataclass(frozen=True)
class ResultRule:
    mode: str = "exact"
    intervals: tuple[Interval, ...] = ()
    unit: str = ""
    outside: str = "review"
    missing: str = "dash"


@dataclass(frozen=True)
class Disclosure:
    rules: tuple = ()
    controls: tuple = ()
    show_source_ids: bool = False
    keep_controls: bool = True
    missing: str = "dash"
    claims: str = ""
    instructions: str = ""
    claim_subfamilies: bool = True

    def rule(self, key, *, control=False):
        return dict(self.controls if control else self.rules).get(key, ResultRule(missing=self.missing))


def unit_factor(source, target):
    source, target = canonical_unit(source), canonical_unit(target)
    if source == target:
        return Decimal(1)
    for group in UNIT_GROUPS:
        if source in group and target in group:
            return Decimal(group[source]) / Decimal(group[target])
    raise ValueError(f"Несовместимые единицы «{source or '—'}» и «{target or '—'}».")


def validate_rule(rule, source_unit):
    unit_factor(source_unit, rule.unit or source_unit)
    if rule.mode == "exact":
        return ()
    if not rule.intervals:
        raise ValueError("Добавьте хотя бы один интервал.")
    names = [interval.name for interval in rule.intervals]
    if rule.mode in {"category", "both"}:
        if any(not label.strip() for label in names) or len({label.casefold() for label in names}) != len(names):
            raise ValueError("Названия категорий должны быть заполнены и различаться.")
    ordered = sorted(rule.intervals, key=lambda x: (x.lower is not None, x.lower))
    for interval in ordered:
        if interval.lower is not None and interval.upper is not None:
            if interval.lower > interval.upper or (
                interval.lower == interval.upper and not (interval.include_lower and interval.include_upper)
            ):
                raise ValueError("Пустой интервал или перевёрнутые границы.")
    gaps = ordered[0].lower is not None or ordered[-1].upper is not None
    for left, right in zip(ordered, ordered[1:]):
        if (left.upper is None or right.lower is None or left.upper > right.lower or
                (left.upper == right.lower and left.include_upper and right.include_lower)):
            raise ValueError("Интервалы пересекаются.")
        gaps |= (left.upper < right.lower or (left.upper == right.lower and
                                             not (left.include_upper or right.include_lower)))
    return ("Есть значения, которые диапазоны не покрывают.",) if gaps else ()


def measurement_interval(measurement):
    value = measurement.value.replace("−", "-")
    if match := VALUE.fullmatch(value):
        sign = measurement.qualifier or match[1] or "="
        point = decimal(match[2])
        if sign in ("<", "<=", "≤"):
            return Interval(upper=point, include_upper=sign != "<")
        if sign in (">", ">=", "≥"):
            return Interval(lower=point, include_lower=sign != ">")
        if sign == "=":
            return Interval(point, point, True, True)
    if match := RANGE.fullmatch(value):
        low, high = map(decimal, match.groups())
        if low <= high:
            return Interval(low, high, True, True)
    return None


def _rounded_display(number):
    return format(number.normalize(), "f")


def _project_value(measurement, rule):
    unit = rule.unit or canonical_unit(measurement.unit)
    if not measurement.value or measurement.status == "missing":
        return MISSING_LABELS[rule.missing], "", unit, False
    interval = measurement_interval(measurement)
    value = measurement.value
    factor = unit_factor(measurement.unit, unit)
    if interval is not None and factor != 1:
        interval = replace(
            interval, lower=None if interval.lower is None else interval.lower * factor,
            upper=None if interval.upper is None else interval.upper * factor,
        )
        if interval.lower is not None and interval.lower == interval.upper:
            value = _rounded_display(interval.lower)
        else:
            value = interval.label()
    elif measurement.qualifier and VALUE.fullmatch(value) and not VALUE.fullmatch(value)[1]:
        value = measurement.qualifier + value
    if rule.mode == "exact":
        return value, "", unit, False
    matched = next((candidate for candidate in rule.intervals if interval and candidate.contains(interval)), None)
    if matched is None:
        return MISSING_LABELS[rule.missing], "", unit, rule.outside == "review"
    if rule.mode == "category":
        return "", matched.name, unit, False
    if rule.mode == "range":
        return matched.label(), "", unit, False
    return value, matched.name, unit, False


@dataclass
class Presentation:
    activity: tuple[list[str], list[list[str]]]
    controls: tuple[list[str], list[list[str]]]
    measurements: dict
    counts: dict
    issues: list[str]
    legend: tuple[str, ...]


def result_measurements(compound):
    return (m for m in compound.measurements
            if m.target not in {"LC–MS", "NMR"} or not (m.source and (m.source.paragraph or m.source.table)))


def project_results(data, config):
    counts, projected = defaultdict(set), defaultdict(list)
    issues, legend = [], {}

    def table(records, control):
        headers = ["Control sample" if control else "Compound", "Source ID"]
        rows, columns = [], {}
        for label, source_id, measurements in records:
            cells = {}
            for m in measurements:
                if m.status not in {"matched", "missing", "control"}:
                    continue
                key = measurement_key(m)
                rule = config.rule(key, control=control)
                value, category, unit, review = _project_value(m, rule)
                study, parameter, _ = key
                title = " ".join(dict.fromkeys(filter(None, (study, parameter))))
                numeric_title = f"{title} [{unit}]" if unit else title
                if m.context:
                    detail = ", ".join(
                        f"{name} {value}" if rule.mode in {"exact", "both"} else name for name, value in m.context
                    )
                    numeric_title += f" ({detail})"
                    title += f" ({detail})"
                if rule.mode != "exact":
                    names = [
                        f"{i.name}: {i.label()}" if rule.mode != "range" else i.label()
                        for i in rule.intervals
                    ]
                    legend[control, key] = (
                        f"{'Controls · ' if control else ''}{study} {parameter} [{unit}]: " + "; ".join(names)
                    )
                if review:
                    issues.append(f"{label} · {study} {parameter}: измерение не попадает целиком в один интервал.")
                bucket = category or (value if rule.mode == "range" and value not in MISSING_LABELS.values() else "")
                if bucket:
                    counts[control, key, bucket].add(label)
                entries = [(numeric_title, value)] if rule.mode in {"exact", "both", "range"} else []
                if rule.mode in {"category", "both"}:
                    entries.append((title + " (category)", category or MISSING_LABELS[rule.missing]))
                for column, cell in entries:
                    columns.setdefault(column, MISSING_LABELS[rule.missing])
                    values = cells.setdefault(column, [])
                    if cell not in values:
                        values.append(cell)
                if not control and not review and (category or (value and value not in MISSING_LABELS.values())):
                    projected[label].append(replace(
                        m, assay_label=" ".join(filter(None, (study, parameter))), value=value, category=category or None,
                        unit=unit, compound_id=label, quantitative=rule.mode in {"exact", "both"},
                        source=None, context=(), number_format="",
                    ))
            rows.append((label, source_id if config.show_source_ids else "", cells))
        headers.extend(columns)
        return headers, [[label, source_id, *(" | ".join(cells.get(column, [default]))
                                             for column, default in columns.items())]
                         for label, source_id, cells in rows] if columns else []

    activity = table(((c.patent_id, c.source_id, result_measurements(c)) for c in data.compounds), False)
    controls = table(((f"Control {i}", c.source_id, c.measurements)
                      for i, c in enumerate(data.control_samples, 1)), True) if config.keep_controls else ([], [])
    if config.keep_controls and data.control_samples and not controls[1]:
        controls = (["Control sample", "Source ID"], [
            [f"Control {i}", c.source_id if config.show_source_ids else ""]
            for i, c in enumerate(data.control_samples, 1)
        ])
    return Presentation(activity, controls, projected, counts, issues, tuple(legend.values()))


def make_interval(lower, upper, include_lower, include_upper, name=""):
    bounds = []
    for value in (lower, upper):
        text = str(value or "").strip().replace("−", "-")
        if text and not re.fullmatch(NUMBER, text):
            raise ValueError(f"Неверная граница «{text}».")
        bounds.append(decimal(text) if text else None)
    return Interval(*bounds, include_lower, include_upper, name.strip())
