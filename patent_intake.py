"""Local, provenance-preserving review of files before drafting."""

from collections import Counter, defaultdict
import csv
from contextlib import closing
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from time import perf_counter
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException
import pandas as pd
from rdkit import Chem, rdBase

from parser import COMPOUND_ID_HEADERS, DataParser, SdfReadIssue, normalize_label, normalize_source_id
from patent_data import (
    ANALYTICAL_MARKER, CompoundData, ControlSample, Measurement, PatentData, SourceNote,
    SourceRef, ValidationIssue, ValidationReport, _build_assays, parse_assay_label,
)
from patent_schemes import SCHEME_MARKER
from source_review import _note_result_rows


ID_HEADERS = tuple(map(normalize_label, COMPOUND_ID_HEADERS))
META_HEADERS = {"smiles", "canonical smiles", "formula", "molecular formula", "mw", "mw calc",
                "молекулярная формула", "брутто формула",
                "molecular weight", "clog p", "name", "название", "номер", "пример", "example",
                "chemical structure", "структура", "химическая структура"}
METHOD_SHEETS = {"записи", "методика", "методики", "notes", "protocol", "protocols", "methods", "method"}
STUDY_HEADERS = {"study", "assay", "исследование", "метод"}
PARAMETER_HEADERS = {"parameter", "metric", "показатель", "параметр"}
VALUE_HEADERS = {"value", "result", "значение", "результат"}
UNIT_HEADERS = {"unit", "units", "единицы", "единица", "единица измерения"}
SIGN_HEADERS = {"qualifier", "comparison", "знак", "знак сравнения", "оператор"}
ROLE_HEADERS = {"role", "sample type", "роль", "тип образца"}
CONTEXT_HEADERS = {"condition", "условие", "replicate", "повтор", "time point", "точка времени",
                   "route", "administration route", "введение", "путь введения", "dose", "доза",
                   "species", "вид", "matrix", "матрица"}
CONTROL = re.compile(r"^(?:ref(?:erence)?|control|референс|контроль)(?:$|[- _]\w|\d)", re.I)
CONTROL_ROLE = re.compile(r"^(?:reference|ref|control|positive control|negative control|контроль|референс)\b", re.I)
CONTROL_ID = r"[A-Za-z][A-Za-z0-9]*[-_][A-Za-z0-9]+"
REFERENCE_NOTE = re.compile(rf"(?P<ids>{CONTROL_ID}(?:\s*(?:,|\bи\b|\band\b)\s*{CONTROL_ID})*)\s*[—–:-]\s*(?:референс\w*|контроль\w*|references?\b|controls?\b)", re.I)
NUMBER = r"[+−-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+−-]?\d+)?"
QUANTITY = re.compile(rf"^\s*(?P<sign><=|>=|≤|≥|≈|~|[<>=])?\s*(?P<num>{NUMBER})\s*$")
MISSING = {"", "-", "—", "–", "н/д", "n/a", "нет данных"}
SYNTHESIS_ID = re.compile(r"(?:(?:compound|соединение|example|пример)\s*[:№]?\s*)?([A-Za-zА-Яа-я]+\s*[-_]?\d[\w.-]*|\d+)[.!]?", re.I)
NOTE_GAP = re.compile(r"(?:не\s+наш[её]л|не\s+найден\w*|нет\s+(?:данных|записей)|отсутству\w*|not\s+(?:found|available)|no\s+(?:synthesis|records))", re.I)
ANALOGY = re.compile(r"\b(?:по аналогии|by analogy|analogous to)\b", re.I)
STUDY_PATTERNS = (
    ("MDA-MB-436", r"\bmda[\s_-]*mb[\s_-]*436\b"),
    ("USP1/UAF1", r"\busp\s*1[\s_/–-]*uaf\s*1\b"),
    ("USP1", r"\busp\s*1\b"),
    ("hERG", r"\bherg(?=\W|_|$)"),
    ("PK", r"\b(?:pk|pharmacokinetics?|фармакокинетик\w*)(?=\W|_|$)"),
    ("LC–MS", r"\blc[\s–-]*ms\b"),
    ("NMR", r"\b(?:nmr|ямр)\b"),
)
RETENTION_TIME = re.compile(
    rf"\b(?:t\s*R|R\s*t|retention time|время удерживания)\s*[:=]\s*({NUMBER})\s*"
    r"(мин(?:\.|ут[аы]?)?|min\.?|с\b|s\b)", re.I,
)
ION_FORMULA = r"\s*\d*M(?:\s*[+−-]\s*[A-Za-z0-9]+)+\s*"
ION_CHARGE = r"(?:[ \t]*[0-9⁰¹²³⁴⁵⁶⁷⁸⁹]{0,2}[+−⁺⁻-])?"
MASS_ION = rf"(?:\([ \t]*\[{ION_FORMULA}\]{ION_CHARGE}[ \t]*\)|\[{ION_FORMULA}\]|\({ION_FORMULA}\)){ION_CHARGE}"
MASS_TO_CHARGE = re.compile(
    rf"\bm[ \t]*[/⁄][ \t]*z\b[ \t]*[:=]?[ \t]*(?P<labelled>{NUMBER})(?:[ \t]*(?P<labelled_ion>{MASS_ION}))?"
    rf"|(?<![\w.,])(?P<value_first>{NUMBER})[ \t]*(?P<ion_last>{MASS_ION})"
    rf"|(?P<ion_first>{MASS_ION})[ \t]*[:=]?[ \t]*(?P<value_last>{NUMBER})", re.I,
)
NMR_SEGMENT = re.compile(r"\b(?:nmr|ямр)\b[^\r\nδ]*\bδ\s*[:=]?\s*([^\r\n]+)", re.I)
NMR_PEAK = re.compile(rf"(?P<shift>{NUMBER}(?:\s*[-–−]\s*{NUMBER})?)\s*(?P<assignment>\([^()]+\))")
NMR_COUPLING = re.compile(rf"\bJ\s*=\s*({NUMBER})\s*(Гц|Hz)\b", re.I)


def _issue(code, message, source=None):
    return ValidationIssue("warning", code, message, source_ref=source.label() if source else None)


def _study(text):
    return next((name for name, pattern in STUDY_PATTERNS if re.search(pattern, text, re.I)), "")


def _make_measurement(study, parameter, unit, value, source, *, number_format="", context=()):
    quantity = QUANTITY.fullmatch(value)
    return Measurement(
        assay_label=study, target=study, parameter=parameter, unit=unit, value=value,
        category=None, source_column=source.cell or parameter, compound_id="", source=source,
        qualifier=(quantity["sign"] or "") if quantity else "", quantitative=bool(quantity),
        status="missing" if value.casefold() in MISSING else "unlinked",
        number_format=number_format, context=context,
    )


def _parameter(label):
    """Split only explicit units, keeping the spelling supplied by the source."""
    for pattern in (r"^(.+?)\s*\[([^\[\]]+)\]\s*$", r"^(.+?)\s*\(([^()]+)\)\s*$",
                    r"^(.+?),\s*([^,]+)$"):
        match = re.fullmatch(pattern, label)
        if match:
            return _parameter_name(match[1].strip()), match[2].strip()
    parsed = parse_assay_label(label)
    if parsed.parameter and parsed.unit and " " in label.strip():
        name, unit = label.strip().rsplit(None, 1)
        return _parameter_name(name), unit
    return label, ""


def _parameter_name(label):
    normalized = normalize_label(label)
    if match := re.search(r"\b((?:ic|ec|gi|cc)\s*\d+)$", normalized):
        return match[1].replace(" ", "").upper()
    return label


@dataclass(frozen=True)
class TableCell:
    value: str = ""
    number_format: str = ""
    formula: str = ""
    error: str = ""


def _xlsx_rows(sheet, formulas):
    # Some workbooks omit or misstate their visible bounds.
    sheet.reset_dimensions()
    formulas.reset_dimensions()
    for index, (values, original) in enumerate(zip(sheet.iter_rows(), formulas.iter_rows(), strict=True), start=1):
        row = []
        for cell, formula_cell in zip(values, original, strict=True):
            formula = ""
            if formula_cell.data_type == "f":
                formula = getattr(formula_cell.value, "text", None) or str(formula_cell.value)
            error = "uncached_formula" if formula and cell.value is None else ""
            if cell.data_type == "e":
                error = "excel_error"
            row.append(TableCell(str(cell.value) if cell.value is not None else "",
                                 getattr(cell, "number_format", "") or "", formula, error))
        yield index, row


def _sheets(content, filename):
    suffix = Path(filename).suffix.casefold()
    if suffix == ".xlsx":
        with (closing(load_workbook(BytesIO(content), read_only=True, data_only=True)) as book,
              closing(load_workbook(BytesIO(content), read_only=True, data_only=False)) as source):
            for sheet in book:
                yield sheet.title, list(_xlsx_rows(sheet, source[sheet.title]))
    elif suffix == ".csv":
        text = DataParser.parse_text(content)
        try:
            dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t")
        except csv.Error:
            first = next((line for line in text.splitlines() if line.strip()), "")
            delimiter = max((",", ";", "\t"), key=first.count)
            reader = csv.reader(StringIO(text), delimiter=delimiter)
        else:
            reader = csv.reader(StringIO(text), dialect)
        rows, last_line = [], 0
        for values in reader:
            rows.append((last_line + 1, [TableCell(cell) for cell in values]))
            last_line = reader.line_num
        yield None, rows
    else:
        with pd.ExcelFile(BytesIO(content)) as book:
            for name in book.sheet_names:
                sheet = pd.read_excel(book, sheet_name=name, header=None, dtype=str, keep_default_na=False)
                yield name, [(i, [TableCell(cell) for cell in row])
                             for i, row in enumerate(sheet.itertuples(index=False, name=None), start=1)]


def _id_column(labels):
    for name in ID_HEADERS:
        if name in labels:
            return labels.index(name)
    return None


def _table_study(filename, sheet, headers, preamble, workbook_study):
    for hint in (preamble, sheet or ""):
        if study := _study(hint):
            return study
    if any(re.match(r"^(?:auc|cmax|t1\s*/\s*2)\b|^auc\d", title, re.I) for title in headers):
        return "PK"
    if (sheet and not re.fullmatch(r"(?:sheet|лист)\s*\d+", normalize_label(sheet))
            and normalize_label(sheet) not in {"results", "результаты", "данные", "data", "структуры и активности"}):
        return sheet
    return workbook_study or _study(Path(filename).stem) or Path(filename).stem


def _study_from_column(label, default):
    known = _study(label)
    if known:
        return default if known == "USP1" and default == "USP1/UAF1" else known
    return parse_assay_label(label).target or default


def _table_rows(sheets, file):
    observations, notes, issues = [], [], []
    method_text = "\n".join(
        " ".join(cell.value for _, row in rows for cell in row)
        for name, rows in sheets
        if name and normalize_label(name) in METHOD_SHEETS
    )
    workbook_study = _study(method_text) or _study(Path(file.file).stem)
    for sheet, rows in sheets:
        method_sheet = bool(sheet and normalize_label(sheet) in METHOD_SHEETS)
        headers = ()
        data_rows = 0
        prior_labels = []
        default = workbook_study if method_sheet else ""
        for row_number, cells in rows:
            values = [cell.value for cell in cells]
            for col, cell in enumerate(cells, start=1):
                if not cell.formula and not cell.error:
                    continue
                location = replace(file, sheet=sheet, row=row_number, cell=f"{get_column_letter(col)}{row_number}")
                if cell.formula:
                    notes.append(SourceNote("excel_formula", location, cell.formula, default))
                if cell.error:
                    message = ("У формулы нет сохранённого результата. Формула сохранена для сверки."
                               if cell.error == "uncached_formula" else f"Ошибка Excel в ячейке: {cell.value}.")
                    issues.append(_issue(cell.error, message, location))
            if not any(value.strip() for value in values):
                continue
            labels = list(map(normalize_label, values))
            id_col = _id_column(labels)
            if not method_sheet and id_col is not None and sum(bool(label) for label in labels) > 1:
                if labels.count(labels[id_col]) > 1:
                    source = replace(file, sheet=sheet, row=row_number)
                    issues.append(_issue("ambiguous_identifier_columns",
                                         "Повторяется заголовок идентификатора. Строки сохранены для сверки.", source))
                    notes.append(SourceNote("table_metadata", source, "\t".join(values)))
                    headers = ()
                    continue
                headers = tuple(values)
                default = _table_study(file.file, sheet, headers, " ".join(prior_labels[-2:]), workbook_study)
                id_index = id_col
                normalized = labels
                prior_labels.clear()
                continue
            if headers and len([value for value in values if value.strip()]) == 1 and _study(" ".join(values)):
                next_study = _study(" ".join(values))
                notes.append(SourceNote("study_heading", replace(file, sheet=sheet, row=row_number),
                                        "\t".join(values), next_study))
                if next_study != default:
                    prior_labels[:] = [" ".join(values)]
                    default = next_study
                continue
            if not headers:
                prior_labels.append(" ".join(values))
                notes.append(SourceNote("method", replace(file, sheet=sheet, row=row_number),
                                        "\t".join(values), default))
                continue
            row = {name: values[i].strip() for i, name in enumerate(normalized) if name and i < len(values)}
            original_id = values[id_index] if id_index < len(values) else ""
            row_study = next((row[name] for name in normalized if name in STUDY_HEADERS and row.get(name)), "")
            role = next((row[name] for name in normalized if name in ROLE_HEADERS and row.get(name)), "")
            context = tuple((headers[i], values[i]) for i, name in enumerate(normalized)
                            if i < len(values) and values[i].strip()
                            and (name in CONTEXT_HEADERS or normalize_label(_parameter(headers[i])[0]) in CONTEXT_HEADERS))
            raw_smiles = row.get("smiles") or row.get("canonical smiles") or ""
            parameter_col = next((i for i, name in enumerate(normalized) if name in PARAMETER_HEADERS), None)
            value_col = next((i for i, name in enumerate(normalized) if name in VALUE_HEADERS), None)
            long_format = parameter_col is not None and value_col is not None
            for col in range(max(len(headers), len(cells))):
                if col == id_index:
                    continue
                header = headers[col] if col < len(headers) else ""
                name = normalized[col] if col < len(normalized) else ""
                cell = cells[col] if col < len(cells) else TableCell()
                value = cell.value
                source = replace(file, original_id=original_id, sheet=sheet, row=row_number,
                                 cell=f"{get_column_letter(col + 1)}{row_number}", section=header)
                if not name:
                    if value.strip():
                        notes.append(SourceNote("unclassified_cell", source, value, default))
                        issues.append(_issue("unclassified_table_cell",
                                             "В ячейке есть значение, но у столбца нет заголовка. Значение сохранено.",
                                             source))
                    continue
                if (name in STUDY_HEADERS | ROLE_HEADERS | META_HEADERS or "category" in name or "категория" in name
                        or (long_format and col != value_col)):
                    if value.strip():
                        notes.append(SourceNote("table_metadata", source, value, default))
                    continue
                if not original_id and not value.strip():
                    continue
                label = values[parameter_col].strip() if long_format and parameter_col < len(values) else header
                study = _study_from_column(label, _study(row_study) or row_study or default)
                parameter, unit = _parameter(label)
                if long_format:
                    unit = next((row[name] for name in normalized if name in UNIT_HEADERS and row.get(name)), unit)
                result = _make_measurement(study, parameter, unit, value, source,
                                           number_format=cell.number_format, context=context)
                if cell.error:
                    result = replace(result, status=cell.error)
                if long_format and not result.qualifier:
                    sign = next((row[name] for name in normalized if name in SIGN_HEADERS and row.get(name)), "")
                    result = replace(result, qualifier=sign)
                observations.append((result, raw_smiles, role))
            data_rows += 1
        if not data_rows and not method_sheet:
            issues.append(_issue("no_result_rows", "На листе нет распознанных строк результатов. Текст сохранён.",
                                 replace(file, sheet=sheet)))
    return observations, notes, issues


def _synthesis_heading(text, known_ids):
    match = SYNTHESIS_ID.fullmatch(text.strip())
    if match:
        identity = match[1]
        if normalize_source_id(identity) in known_ids or re.fullmatch(r"[A-Za-zА-Яа-я]+[-_]?\d[\w.-]*", identity):
            return identity
    return ""


def _document_notes(blocks, file, kind, known_ids):
    text = "\n".join(block.text for block in blocks)
    study = (_study(text) or _study(file.file)) if kind in {"biology", "method", "analytical_method"} else ""
    original_id = _synthesis_heading(Path(file.file).stem, known_ids) if kind == "synthesis" else ""
    first_heading = _synthesis_heading(blocks[0].text, known_ids) if blocks and kind == "synthesis" else ""
    issues = []
    if (first_heading and original_id and normalize_source_id(first_heading) != normalize_source_id(original_id)
            and (normalize_source_id(original_id) in known_ids or normalize_source_id(first_heading) not in known_ids)):
        issues.append(_issue("ambiguous_synthesis_id",
                             f"Код файла {original_id} отличается от заголовка {first_heading}. Запись оставлена без связи.",
                             file))
        original_id = ""
        allow_link = False
    else:
        allow_link = True
        original_id = first_heading or original_id
    section = ""
    notes = []
    for index, block in enumerate(blocks):
        if block.heading:
            section = block.text
        explicit = _synthesis_heading(block.text, known_ids) if kind == "synthesis" and (block.heading or index == 0) else ""
        if explicit and allow_link:
            original_id = explicit
        source = replace(file, original_id=original_id, paragraph=block.paragraph, table=block.table,
                         section=section)
        block_kind = kind
        block_study = study
        if kind == "synthesis":
            if SCHEME_MARKER.fullmatch(block.text):
                block_kind = "synthesis_scheme"
            elif explicit or block.heading:
                block_kind = "heading"
            elif NOTE_GAP.search(block.text) and not ANALYTICAL_MARKER.search(block.text):
                block_kind = "missing_synthesis"
            elif ANALYTICAL_MARKER.search(block.text) or MASS_TO_CHARGE.search(block.text):
                block_kind = "analytical"
                if re.search(r"\b(?:LC[\s–-]*MS|HRMS|m/z)\b|\[M\s*[+−-]", block.text, re.I) or MASS_TO_CHARGE.search(block.text):
                    notes.append(SourceNote(block_kind, source, block.text, "LC–MS"))
                if re.search(r"\b(?:NMR|ЯМР)\b", block.text, re.I):
                    notes.append(SourceNote(block_kind, source, block.text, "NMR"))
                if notes and notes[-1].source == source:
                    continue
                block_study = "LC–MS"
            elif ANALOGY.search(block.text):
                block_kind = "analogy"
        notes.append(SourceNote(block_kind, source, block.text, block_study))
    return notes, issues


def _document_results(notes):
    """Keep explicitly labelled assay tables in protocols with their coordinates."""
    records = [(line, note, number) for note in notes for number, line in enumerate(note.text.splitlines(), 1)]
    headers = ()
    for line_index, identity, mapped in _note_result_rows([line for line, _, _ in records]):
        line, note, row = records[line_index]
        line = line.strip()
        split = line.strip("|").split("|") if line.startswith("|") else line.split("\t")
        source_id, *cells = (cell.strip() for cell in split)
        if not identity:
            if cells and any(cell.strip("-: ") for cell in cells):
                headers = tuple(parse_assay_label(cell) for cell in cells)
            continue
        for index, ((target, parameter, unit), cell) in enumerate(mapped, start=1):
            if not parameter or not unit:
                continue
            label = headers[index - 1].target if index <= len(headers) else ""
            study = _study(label) or label or target or note.study
            source = replace(note.source, original_id=source_id, row=row,
                             cell=get_column_letter(index + 1), section=f"{study} {parameter}")
            yield _make_measurement(study, parameter, unit, cell, source), "", ""


def _analytical_measurements(note, compound_id):
    values = []
    section = (("section", note.source.section),)
    if note.study == "LC–MS":
        for match in RETENTION_TIME.finditer(note.text):
            values.append(_make_measurement(note.study, "tR", match[2], match[1], note.source, context=section))
        for match in MASS_TO_CHARGE.finditer(note.text):
            value = match["labelled"] or match["value_first"] or match["value_last"]
            ion = match["labelled_ion"] or match["ion_last"] or match["ion_first"]
            context = section + (("ion", ion),) if ion else section
            values.append(_make_measurement(note.study, "m/z", "", value, note.source, context=context))
    elif note.study == "NMR":
        for segment in NMR_SEGMENT.finditer(note.text):
            units = re.search(r"\b(?:ppm|м\.?\s*д\.?)\b", segment[0], re.I)
            for peak in NMR_PEAK.finditer(segment[1]):
                context = section + (("assignment", peak["assignment"]),)
                shift = _make_measurement(note.study, "δ", units[0] if units else "",
                                          peak["shift"], note.source, context=context)
                values.append(replace(shift, quantitative=True))
                for coupling in NMR_COUPLING.finditer(peak["assignment"]):
                    values.append(_make_measurement(note.study, "J", coupling[2], coupling[1],
                                                    note.source, context=context + (("δ", peak["shift"]),)))
    return [replace(value, compound_id=compound_id, status="matched") for value in values]


def _decimal_key(measurement):
    match = QUANTITY.fullmatch(measurement.value)
    if not match:
        return measurement.value.strip()
    sign = {"≤": "<=", "≥": ">=", "=": ""}.get(measurement.qualifier, measurement.qualifier)
    return sign, Decimal(match["num"].replace(",", ".").replace("−", "-"))


def _conflicts(measurements, issues):
    groups = defaultdict(list)
    for index, result in enumerate(measurements):
        if result.status in {"missing", "uncached_formula", "excel_error"} or result.target in {"LC–MS", "NMR"}:
            continue
        parsed = parse_assay_label(result.parameter)
        parameter = parsed.parameter if parsed.parameter and not parsed.target else result.parameter
        unit = parse_assay_label(f"IC50 {result.unit}").unit or result.unit
        key = (normalize_label(result.target), normalize_label(parameter), unit.casefold(),
               tuple((normalize_label(k), v.casefold()) for k, v in result.context))
        groups[key].append(index)
    updated = list(measurements)
    for indices in groups.values():
        results = [measurements[i] for i in indices]
        if len({_decimal_key(result) for result in results}) <= 1:
            continue
        first = results[0]
        locations = "; ".join(f"{r.value} {r.unit} — {r.source.label()}" for r in results)
        issues.append(_issue("measurement_conflict",
                             f"{first.source.original_id} · {first.target} · {first.parameter}: {locations}"))
        for index in indices:
            updated[index] = replace(updated[index], status="conflict")
    return tuple(updated)


def _file_inputs(files):
    for kind, group in files:
        # Order the structure files deterministically without changing their record order.
        payloads = [(file.name, file.getvalue()) for file in group]
        for name, data in sorted(payloads, key=lambda x: (x[0].casefold(), sha256(x[1]).hexdigest(), x[0])):
            yield kind, SourceRef(name, file_id=sha256(data).hexdigest()), data


def review_materials(*, structures, results=(), syntheses=(), biology=(), methods=(), requirements=(),
                     analytical_methods=(), compound_limit=None, timing=None):
    """Build the same PatentData model with source observations for internal review."""
    started = perf_counter()
    files = list(_file_inputs((
        ("structure", structures), ("results", results), ("synthesis", syntheses),
        ("biology", biology), ("method", methods), ("analytical_method", analytical_methods),
        ("requirements", requirements),
    )))
    if timing:
        timing("Чтение файлов", perf_counter() - started)
    started = perf_counter()
    parsed, issues = [], []
    control_structures = defaultdict(list)
    for kind, file, data in files:
        if kind != "structure":
            continue
        try:
            record_issues: list[SdfReadIssue] = []
            records = DataParser.parse_sdf(data, issues=record_issues)
        except ValueError as error:
            issues.append(_issue("unreadable_structure_file", str(error), file))
            continue
        issues.extend(_issue("incomplete_sdf_record", issue.message, replace(file, records=(issue.record_number,)))
                      for issue in dict.fromkeys(record_issues))
        if not records:
            issues.append(_issue("unreadable_structure_file", "В файле нет читаемых структур.", file))
        for record in records:
            identity = "" if record["generated_source_id"] else record["source_id"]
            source = replace(file, original_id=identity, records=record["record_numbers"])
            if not identity:
                issues.append(_issue("missing_structure_id", "В записи SDF нет исходного идентификатора.", source))
            role = next((str(value) for key, value in record["properties"].items()
                         if normalize_label(key) in ROLE_HEADERS), "")
            if identity and (CONTROL.match(normalize_source_id(identity)) or CONTROL_ROLE.match(role)):
                control_structures[normalize_source_id(identity)].append((record["smiles"], source))
            else:
                parsed.append((record, source))
    if timing:
        timing("Извлечение структур", perf_counter() - started)
    started = perf_counter()

    if compound_limit is not None and len(parsed) > compound_limit:
        raise ValueError(f"В файлах {len(parsed)} соединений. Текущий предел — {compound_limit}. "
                         "Уменьшите набор или измените предел загрузки.")

    by_id, by_structure = defaultdict(list), defaultdict(list)
    for index, (record, source) in enumerate(parsed):
        if source.original_id:
            by_id[normalize_source_id(source.original_id)].append(index)
        by_structure[record["smiles"]].append(index)
    for indices in by_id.values():
        if len(indices) > 1:
            sources = [parsed[i][1] for i in indices]
            issues.append(_issue("duplicate_structure_id", f"Дубликат {sources[0].original_id}: "
                                 + "; ".join(s.label() for s in sources)))

    observations, source_notes, synthesis_schemes = [], [], []
    for kind, file, content in files:
        if kind == "structure":
            continue
        try:
            if kind == "results":
                items, notes, findings = _table_rows(list(_sheets(content, file.file)), file)
                observations.extend(items)
            else:
                diagram_findings = []
                if kind == "synthesis":
                    schemes = synthesis_schemes.copy()
                    try:
                        blocks = DataParser.note_blocks(content, file.file, schemes=schemes)
                    except ValueError as error:
                        blocks = DataParser.note_blocks(content, file.file)
                        diagram_findings.append(_issue("unreadable_synthesis_scheme", str(error), file))
                    else:
                        synthesis_schemes = schemes
                else:
                    blocks = DataParser.note_blocks(content, file.file)
                    if kind == "requirements" and not blocks:
                        raise ValueError("В записке руководителя нет читаемого текста.")
                notes, findings = _document_notes(blocks, file, kind, by_id)
                if kind in {"biology", "method", "analytical_method"}:
                    observations.extend(_document_results(notes))
                findings.extend(diagram_findings)
        except (ValueError, BadZipFile, csv.Error, ImportError, InvalidFileException, KeyError) as error:
            code = "unreadable_requirements" if kind == "requirements" else "unreadable_source"
            issues.append(_issue(code, f"Не удалось прочитать файл: {error}", file))
            continue
        source_notes.extend(notes)
        issues.extend(findings)
    if timing:
        timing("Извлечение документов и результатов", perf_counter() - started)
    started = perf_counter()

    if not results:
        for record, source in parsed:
            for key, value in record["properties"].items():
                spec = parse_assay_label(key.replace("_", " "))
                if spec.parameter and "category" not in normalize_label(key):
                    _, unit = _parameter(key.replace("_", " "))
                    evidence = replace(source, section=key)
                    result = _make_measurement(_study(key) or spec.target or key, spec.parameter,
                                               unit, str(value), evidence)
                    observations.append((result, "", ""))

    control_sources = defaultdict(list)
    declared_formulas = defaultdict(set)
    for note in source_notes:
        if (note.kind == "table_metadata" and normalize_label(note.source.section) in
                {"formula", "molecular formula", "молекулярная формула", "брутто формула"} and
                re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", note.text.strip())):
            declared_formulas[
                (note.source.file_id, note.source.sheet, note.source.row, normalize_source_id(note.source.original_id))
            ].add(note.text.strip())
        if note.kind not in {"method", "biology"}:
            continue
        for match in REFERENCE_NOTE.finditer(note.text):
            for identity in re.findall(CONTROL_ID, match["ids"]):
                reference = replace(note.source, original_id=identity)
                control_sources[(note.study, normalize_source_id(identity))].append(reference)

    matched, controls, unresolved = defaultdict(list), defaultdict(list), []
    for result, smiles, role in observations:
        identity = normalize_source_id(result.source.original_id)
        control_key = (result.target, identity)
        if (CONTROL_ROLE.match(role) or CONTROL.match(identity) or control_key in control_sources
                or identity in control_structures):
            controls[control_key].append(replace(result, status="control" if result.status == "unlinked" else result.status))
            control_sources[control_key].append(result.source)
            continue
        candidates = by_id.get(identity, [])
        status = "ambiguous" if len(candidates) > 1 else "unmatched"
        if smiles and len(candidates) <= 1:
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
            aliases = by_structure.get(Chem.MolToSmiles(molecule), []) if molecule else []
            if candidates and candidates[0] not in aliases:
                status = "identity_conflict"
                candidates = []
            elif not candidates:
                candidates = aliases
                if len(candidates) > 1:
                    status = "ambiguous"
        if len(candidates) == 1:
            formula_key = (result.source.file_id, result.source.sheet, result.source.row, identity)
            formulas = declared_formulas.get(formula_key)
            if formulas and formulas != {parsed[candidates[0]][0]["formula"]}:
                candidates = []
                status = "identity_conflict"
        if len(candidates) != 1:
            unresolved.append(replace(result, status=status))
        else:
            index = candidates[0]
            matched[index].append(replace(result, compound_id=f"Compound {index + 1}",
                                          status="matched" if result.status == "unlinked" else result.status))

    def row_key(source):
        return (source.file, source.file_id, source.sheet, source.row,
                source.records, source.paragraph, source.table, source.original_id)

    rejected_rows = defaultdict(list)
    for result in unresolved:
        source = result.source
        key = (result.status, *row_key(source))
        rejected_rows[key].append(source)
    for key, sources in rejected_rows.items():
        status, *_, identity = key
        issues.append(_issue(status, f"{identity or 'Без идентификатора'}: запись не сопоставлена.",
                             replace(sources[0], cell=None)))

    links = defaultdict(list)
    unlinked = {}
    for note in source_notes:
        if note.kind not in {"synthesis", "synthesis_scheme", "analogy", "analytical", "heading", "missing_synthesis"}:
            continue
        original_id = note.source.original_id
        candidates = by_id.get(normalize_source_id(original_id), [])
        if len(candidates) == 1:
            links[candidates[0]].append(note)
        else:
            unlinked[(note.source.file_id, original_id)] = note.source
    for source in unlinked.values():
        issues.append(_issue("unlinked_document", f"{source.original_id or 'Без однозначного кода'}: документ синтеза не сопоставлен.",
                             replace(source, paragraph=None, table=None)))

    compounds = []
    for index, (record, source) in enumerate(parsed):
        identity = normalize_source_id(source.original_id)
        duplicate = len(by_id[identity]) > 1
        fingerprint = (identity, record["smiles"])
        if duplicate or not identity:
            fingerprint += (source.file, source.file_id, source.records)
        internal_id = sha256(repr(fingerprint).encode()).hexdigest()
        patent_id = f"Compound {index + 1}"
        values = _conflicts(matched[index], issues)
        analytical = tuple(value for note in links[index] if note.kind == "analytical"
                           for value in _analytical_measurements(note, patent_id))
        compounds.append(CompoundData(patent_id, source.original_id, record["smiles"], record["formula"],
                                      record["mw"], values + analytical, True, duplicate, internal_id,
                                      source, tuple(links[index])))

    for key, structures_for_control in control_structures.items():
        if not any(control_id == key for _, control_id in control_sources):
            control_sources[("", key)].extend(source for _, source in structures_for_control)
    control_samples = tuple(
        ControlSample(refs[0].original_id, study, _conflicts(controls[(study, key)], issues),
                      tuple(dict.fromkeys(refs)), tuple(control_structures[key]))
        for (study, key), refs in control_sources.items()
    )
    file_stats = {kind: count for kind, count in Counter(kind for kind, *_ in files).items()}
    synthesis_count = sum(any(n.kind in {"synthesis", "analogy"} for n in c.source_notes) for c in compounds)
    stats = {**file_stats, "structures": len(compounds), "with_synthesis": synthesis_count,
             "observations": len(observations), "unresolved_rows": len(rejected_rows),
             "matched_rows": len({row_key(m.source) for values in matched.values() for m in values})}
    comparable = tuple(replace(compound, measurements=tuple(
        m for m in compound.measurements if m.status == "matched" and m.target not in {"LC–MS", "NMR"}
    )) for compound in compounds)
    assays = _build_assays(comparable)
    if timing:
        timing("Сопоставление соединений", perf_counter() - started)
    return PatentData(
        title="SOURCE REVIEW", compounds=tuple(compounds), assays=assays,
        targets=tuple(dict.fromkeys(assay.target for assay in assays)), activity_table=([], []),
        synthesis="", biology="", synthesis_notes=(), biology_notes=(),
        markush=None, markush_evidence={}, scope_variant="", records_count=len(observations),
        validation=ValidationReport(tuple(issues), stats), source_notes=tuple(source_notes),
        control_samples=control_samples, unresolved_measurements=tuple(unresolved),
        input_files=tuple((kind, file) for kind, file, _ in files),
        synthesis_schemes=tuple(synthesis_schemes),
    )
