"""Conservative cross-checks for source identity and explicitly tabulated assays."""
from decimal import Decimal
import re

from parser import EXPLICIT_ID_HEADERS, normalize_label, normalize_source_id
from patent_activity import RANGE, VALUE
from patent_data import CATEGORY_SUFFIX, normalized_activity_table, parse_assay_label


EMPTY_RESULT = {"", "-", "—", "–", "н/д", "n/a"}


def _assay_key(label):
    spec = parse_assay_label(label)
    return normalize_label(spec.target), spec.parameter, spec.unit


def _note_result_rows(lines):
    id_headers = set(EXPLICIT_ID_HEADERS) | {"compound", "id", "соединение"}
    assays = []
    separator = None
    for index, line in enumerate(lines):
        if not line.strip():
            if separator == "\t":
                assays = []
            continue
        if line.lstrip().startswith("|"):
            row_separator = "|"
            row = line.strip().removeprefix("|").removesuffix("|")
        elif "\t" in line:
            row_separator = "\t"
            row = line
        else:
            assays = []
            continue
        if row_separator != separator:
            assays = []
            separator = row_separator
        source_id, *cells = (cell.strip() for cell in row.split(separator))
        if normalize_label(source_id) in id_headers:
            header = [_assay_key(cell) for cell in cells]
            assays = header if any(parameter and unit for _, parameter, unit in header) else []
            if assays:
                yield index, "", ()
        elif assays:
            if separator == "|" and re.fullmatch(r"[:\-]+", source_id):
                yield index, "", ()
                continue
            mapped = list(zip(assays, cells))
            read_results = [cell for (_, parameter, unit), cell in mapped if parameter and unit]
            if (source_id and read_results
                    and all(cell.casefold() in EMPTY_RESULT or VALUE.fullmatch(cell) or RANGE.fullmatch(cell)
                            for cell in read_results)):
                yield index, normalize_source_id(source_id), mapped
            else:
                # This can be the heading of a protocol table following a result table.
                assays = []


def _note_results(biology):
    values = {}
    for _, source_id, measurements in _note_result_rows(biology.splitlines()):
        for key, cell in measurements:
            if source_id and key[1] and key[2] and VALUE.fullmatch(cell):
                values.setdefault((source_id, key), set()).add(cell)
    return values


def without_result_tables(biology):
    lines = biology.splitlines()
    result_rows = {index for index, _, _ in _note_result_rows(lines)}
    return "\n".join(line for index, line in enumerate(lines) if index not in result_rows).strip()


def _value_key(value):
    match = VALUE.fullmatch(value)
    if not match:
        return None
    operator, numeral = match.groups()
    operator = {"≥": ">=", "≤": "<="}.get(operator, operator)
    return operator or "=", Decimal(numeral.replace(",", "."))


def check_activity_sources(activity, compounds, biology):
    """Exclude unresolved discrepancies from the draft while keeping source values in preview."""
    columns, rows = normalized_activity_table(activity)
    compounds_by_id = {compound["patent_id"]: compound for compound in compounds}
    note_results = _note_results(biology)
    warnings = []
    affected = set()
    for row in rows:
        compound = compounds_by_id[row[0]]
        sources = [result for result in compound["bio_activity"] if str(result["source_id"]) == row[1]]
        formulas = {
            str(value).strip()
            for source in sources for key, value in source.items()
            if normalize_label(key) in {"formula", "molecular formula"}
            and re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", str(value).strip())
        }
        if formulas and formulas != {compound["formula"]}:
            affected.add(compound["patent_id"])
            warnings.append(
                f"{compound['original_id']}: SDF {compound['formula']}, "
                f"таблица {', '.join(sorted(formulas))}. "
                "До сверки химической формы измерения исключены из черновика."
            )
            row[2:] = [""] * (len(row) - 2)
            continue
        for index, column in enumerate(columns[2:], start=2):
            spec = _assay_key(column)
            if column.endswith(CATEGORY_SUFFIX) or not spec[1] or not spec[2]:
                continue
            value = row[index]
            source_ids = {normalize_source_id(row[1]), normalize_source_id(compound["original_id"])}
            expected = set().union(*(note_results.get((identity, spec), set()) for identity in source_ids))
            if not expected or _value_key(value) is None:
                continue
            if {_value_key(item) for item in expected} != {_value_key(value)}:
                warnings.append(
                    f"{row[1]} · {column}: таблица {value}; "
                    f"записка {', '.join(sorted(expected))}. Ячейка исключена из черновика до сверки."
                )
                row[index] = ""
                if index + 1 < len(columns) and columns[index + 1] == column + CATEGORY_SUFFIX:
                    row[index + 1] = ""
    return (columns, rows), tuple(dict.fromkeys(warnings)), affected


def remove_redundant_units(activity):
    """Keep one unit when another column is only a consistent conversion."""
    columns, rows = activity
    factors = {"nM": Decimal("1"), "µM": Decimal("1000"),
               "mM": Decimal("1e6"), "M": Decimal("1e9")}
    seen = []
    keep = []
    removed = []
    for index, column in enumerate(columns):
        target, parameter, unit = _assay_key(column)
        if not (target and parameter and unit in factors) or column.endswith(CATEGORY_SUFFIX):
            keep.append(index)
            continue
        compatible = [item for item in seen if item[:2] == (target, parameter) and item[2] != unit]
        if column + CATEGORY_SUFFIX in columns:
            compatible = []
        for _, _, primary_unit, primary_index in compatible:
            if any(row[index] for row in rows) and all(
                not row[index] or _converted_equivalent(row[primary_index], primary_unit, row[index], unit, factors)
                for row in rows
            ):
                removed.append(column)
                break
        else:
            keep.append(index)
            seen.append((target, parameter, unit, index))
    return ([columns[index] for index in keep], [[row[index] for index in keep] for row in rows]), removed


def _converted_equivalent(first, first_unit, second, second_unit, factors):
    left, right = _value_key(first), _value_key(second)
    return bool(left and right and left[0] == right[0]
                and left[1] * factors[first_unit] == right[1] * factors[second_unit])
