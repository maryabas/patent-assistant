from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
import unicodedata
from typing import Literal
from patent_schemes import SynthesisScheme


ActivityTable = tuple[list[str], list[list[str]]]
NOTE_LIMIT = 6000
SYNTHESIS_HEADING = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}\s+|\*{1,2})?"
    r"(?:(?:соединение|compound)[ \t]+([^\s:.*]+)[.:]?[ \t]*\**[ \t]*$"
    r"|(?:пример|example)[ \t]+(\d+)(?:[.:][ \t]*.*|[ \t]*\**[ \t]*$)"
    r"|(?:детальный синтез|detailed synthesis):[ \t]*([^\s*]+))"
)
STAGE_HEADING = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+|\*{1,2})?"
    r"(?:step|stage|шаг|стадия|этап|example|пример)[ \t]+[\w.-]+(?:[.:][ \t]*.*)?$"
)
BIOLOGY_HEADING = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+[^\n]+|\*\*[^\n*]+\*\*|"
    r"определение биологической активности[^\n]*|"
    r"(?:biological|cell|enzyme|enzymatic|in vitro|in vivo)[^\n]{0,90}(?:assay|protocol|culture)[^\n]*)[ \t]*$"
)
MEASUREMENT_PATTERN = re.compile(r"(?i)\b(?:IC|EC|GI|CC)\s*\d+\b|\b(?:Ki|Kd|TGI)\b")
UNIT_MAP = {
    "nm": "nM",
    "нм": "nM",
    "um": "µM",
    "µm": "µM",
    "μm": "µM",
    "мкм": "µM",
    "mm": "mM",
    "мм": "mM",
    "m": "M",
    "м": "M",
    "%": "%",
}
CATEGORY_SUFFIX = " (category)"

TARGET_DISCLAIMER_PATTERNS = (
    re.compile(r"\btarget\b.{0,80}\b(?:unknown|not\s+(?:known|specified|identified|determined))\b", re.IGNORECASE),
)
ACTIVITY_DISCLAIMER_PATTERNS = (
    re.compile(r"\b(?:biological|activity|experimental)\b.{0,50}\b(?:data|results?)\b.{0,30}\b(?:missing|absent|not\s+(?:available|provided|reported|supplied))\b", re.IGNORECASE),
    re.compile(r"\bno\b.{0,40}\b(?:biological|activity|experimental)\b.{0,30}\b(?:data|results?)\b", re.IGNORECASE),
    re.compile(r"\b(?:no|without)\b.{0,60}\b(?:biological|pharmacological|activity|assay|experimental)\b.{0,40}\b(?:evaluation|characterization|characterisation|testing|study|studies|data|results?|measurements?)\b", re.IGNORECASE),
    re.compile(r"\b(?:biological|pharmacological|activity|assay|experimental)\b.{0,40}\b(?:evaluation|characterization|characterisation|testing|study|studies|data|results?|measurements?)\b.{0,40}\b(?:was|were|is|are|has|have)?\s*(?:not|never)\s+(?:performed|conducted|provided|reported|described|disclosed|available|included|obtained)\b", re.IGNORECASE),
    re.compile(r"\b(?:absence|lack)\s+of\b.{0,50}\b(?:biological|pharmacological|activity|assay|experimental)\b.{0,30}\b(?:data|results?|measurements?|evaluation|characterization)\b", re.IGNORECASE),
    re.compile(r"\b(?:data|results?|measurements?)\b.{0,30}\b(?:do|does|did)\s+not\s+(?:contain|include|comprise|provide|report)\b.{0,30}\b(?:biological|activity|experimental)\b", re.IGNORECASE),
)
DISCLAIMER_PATTERNS = TARGET_DISCLAIMER_PATTERNS + ACTIVITY_DISCLAIMER_PATTERNS
SYNTHESIS_GAP_PATTERNS = (
    re.compile(r"\b(?:final|last|subsequent|next|later|remaining)\s+(?:stage|step|reaction|transformation|procedure)\b.{0,120}\b(?:not|missing|absent|omitted|undescribed|unavailable)\b", re.IGNORECASE),
    re.compile(r"\b(?:not|never)\s+(?:described|reported|provided|disclosed|available|included|presented|specified)\b.{0,120}\b(?:stage|step|reaction|transformation|procedure)\b", re.IGNORECASE),
    re.compile(r"\bno\b.{0,40}\b(?:final|last|subsequent|remaining)\b.{0,20}\b(?:stage|step|reaction|procedure)\b.{0,60}\b(?:described|reported|provided|disclosed|present)\b", re.IGNORECASE),
)
INTERNAL_FIELD_PATTERN = re.compile(
    r"\b(?:observed\s+combinations?|source[_ ]coverage|scope[_ ]rule|covered[_ ]compounds|"
    r"excluded[_ ]compounds|observed[_ ]combination[_ ]count|scope[_ ]combination[_ ]count)\b",
    re.IGNORECASE,
)
ANALYTICAL_MARKER = re.compile(
    r"(?i)(?:LC\s*[\-–−]\s*MS|LCMS|\[M\s*\+\s*H\]|MS\s*\((?:ESI|APCI)|HRMS|(?<!\w)NMR(?!\w)|ЯМР)"
)


@dataclass(frozen=True)
class AssaySpec:
    target: str
    parameter: str
    unit: str
    label: str


@dataclass(frozen=True)
class SourceRef:
    file: str
    original_id: str = ""
    sheet: str | None = None
    row: int | None = None
    cell: str | None = None
    records: tuple[int, ...] = ()
    paragraph: int | None = None
    table: int | None = None
    section: str = ""
    file_id: str = ""

    def label(self) -> str:
        location = [self.file]
        if self.sheet:
            location.append(self.sheet)
        if self.cell or self.row:
            location.append(self.cell or f"строка {self.row}")
        if self.records:
            location.append("запись " + ", ".join(map(str, self.records)))
        if self.paragraph:
            location.append(f"абзац {self.paragraph}")
        if self.table:
            location.append(f"таблица {self.table}")
        return " · ".join(location)


@dataclass(frozen=True)
class SourceNote:
    kind: str
    source: SourceRef
    text: str
    study: str = ""


@dataclass(frozen=True)
class Measurement:
    assay_label: str
    target: str
    parameter: str
    unit: str
    value: str
    category: str | None
    source_column: str
    compound_id: str
    source: SourceRef | None = None
    qualifier: str = ""
    quantitative: bool = False
    status: str = "matched"
    number_format: str = ""
    context: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class CompoundData:
    patent_id: str
    source_id: str
    smiles: str
    formula: str
    mw: float
    measurements: tuple[Measurement, ...]
    in_markush_scope: bool
    ambiguous_source_id: bool
    internal_id: str = ""
    structure_source: SourceRef | None = None
    source_notes: tuple[SourceNote, ...] = ()


@dataclass(frozen=True)
class ControlSample:
    source_id: str
    study: str
    measurements: tuple[Measurement, ...] = ()
    sources: tuple[SourceRef, ...] = ()
    structures: tuple[tuple[str, SourceRef], ...] = ()


@dataclass(frozen=True)
class AssayData:
    target: str
    parameter: str
    unit: str
    label: str
    measurements: tuple[Measurement, ...]
    compound_ids: tuple[str, ...]
    numeric_values: tuple[float, ...]
    min_value: str | None
    max_value: str | None


@dataclass(frozen=True)
class NoteChunk:
    kind: Literal["synthesis", "biology"]
    source_id: str | None
    text: str
    linked: bool
    part_index: int = 1
    part_count: int = 1

    @property
    def has_next(self) -> bool:
        return self.part_index < self.part_count

    @property
    def is_continuation(self) -> bool:
        return self.part_index > 1


@dataclass(frozen=True)
class ValidationIssue:
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    section: str | None = None
    source_ref: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[ValidationIssue, ...] = ()
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def to_text(self) -> str:
        lines = ["Validation report", ""]
        for key, value in self.stats.items():
            lines.append(f"{key}: {value}")
        if self.stats:
            lines.append("")
        if not self.issues:
            lines.append("No issues detected.")
        for issue in self.issues:
            reference = f" ({issue.section})" if issue.section else ""
            lines.append(f"[{issue.severity.upper()}] {issue.code}{reference}: {issue.message}")
        return "\n".join(lines)


@dataclass(frozen=True)
class PatentData:
    title: str
    compounds: tuple[CompoundData, ...]
    assays: tuple[AssayData, ...]
    targets: tuple[str, ...]
    activity_table: ActivityTable
    synthesis: str
    biology: str
    synthesis_notes: tuple[NoteChunk, ...]
    biology_notes: tuple[NoteChunk, ...]
    markush: object | None
    markush_evidence: dict
    scope_variant: str
    records_count: int
    validation: ValidationReport = field(default_factory=ValidationReport)
    activity_legend: tuple[str, ...] = ()
    background_sources: str = ""
    source_notes: tuple[SourceNote, ...] = ()
    control_samples: tuple[ControlSample, ...] = ()
    unresolved_measurements: tuple[Measurement, ...] = ()
    input_files: tuple[tuple[str, SourceRef], ...] = ()
    synthesis_schemes: tuple[SynthesisScheme, ...] = ()
    include_source_ids: bool = True
    control_activity: ActivityTable = field(default_factory=lambda: ([], []))
    control_structures: tuple[tuple[str, str, str], ...] = ()
    disclosure_guard: object | None = None
    drafting_instructions: str = ""
    claim_instructions: str = ""
    include_claim_subfamilies: bool = True

    def compound(self, patent_id: str) -> CompoundData | None:
        return next((item for item in self.compounds if item.patent_id == patent_id), None)

    def in_scope(self) -> tuple[CompoundData, ...]:
        return tuple(item for item in self.compounds if item.in_markush_scope)

    def assay(self, target: str, parameter: str | None = None) -> AssayData | None:
        target_key = target.casefold()
        parameter_key = parameter.casefold() if parameter else None
        return next(
            (
                assay for assay in self.assays
                if assay.target.casefold() == target_key
                and (parameter_key is None or assay.parameter.casefold() == parameter_key)
            ),
            None,
        )


def parse_assay_label(label: str) -> AssaySpec:
    display = unicodedata.normalize("NFKC", str(label)).replace("_", " ")
    display = re.sub(r"\s+", " ", display.replace("\r", " ").replace("\n", " ")).strip(" ,;\t")
    if not display:
        return AssaySpec("", "", "", "")
    match = MEASUREMENT_PATTERN.search(display)
    if not match:
        return AssaySpec("", "", "", display)
    raw_parameter = match.group(0).replace(" ", "")
    if raw_parameter.casefold() in {"ki", "kd"}:
        parameter = raw_parameter[:1].upper() + raw_parameter[1:].lower()
    else:
        parameter = raw_parameter.upper()
    target = display[:match.start()].strip(" ,;:-_([])")
    unit_text = display[match.end():].strip(" ,;:-_()[]")
    unit_token = unit_text.split()[0] if unit_text else ""
    unit = UNIT_MAP.get(unit_token.casefold(), "")
    assay_label = f"{target} {parameter}".strip()
    return AssaySpec(target, parameter, unit, assay_label)


def _format_assay_header(label: str) -> str:
    spec = parse_assay_label(label)
    if spec.parameter:
        return f"{spec.target} {spec.parameter} {spec.unit}".strip()
    return re.sub(r"(?i)(?<!\w)нм(?!\w)", "nM", str(label)).strip()


def normalize_activity_columns(columns: list[str]) -> list[str]:
    normalized = []
    for column in columns:
        label = str(column)
        if label in {"Compound", "Source ID"}:
            normalized.append(label)
        else:
            suffix = next((suffix for suffix in (CATEGORY_SUFFIX, " (user category)")
                           if label.endswith(suffix)), "")
            base = label[:-len(suffix)] if suffix else label
            normalized.append(_format_assay_header(base) + suffix)
    return normalized


def normalized_activity_table(activity_table: ActivityTable) -> ActivityTable:
    columns, rows = activity_table
    return normalize_activity_columns(columns), [list(row) for row in rows]


def split_note_parts(text: str):
    text = text.strip()
    while text:
        point = min(len(text), NOTE_LIMIT)
        if point < len(text):
            boundary = text.rfind("\n\n", 0, point)
            if boundary < NOTE_LIMIT // 2:
                boundary = text.rfind(" ", 0, point)
            if boundary >= NOTE_LIMIT // 2:
                point = boundary
        yield text[:point].strip()
        text = text[point:].lstrip()


def split_analytical_content(text: str) -> tuple[str, tuple[str, ...]]:
    """Retain whole analytical paragraphs with their nearest explicit stage."""
    narrative = []
    analytical = []
    stage = ""
    for paragraph in re.split(r"\n[ \t]*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        heading = next((line.strip(" *#") for line in paragraph.splitlines()
                        if STAGE_HEADING.fullmatch(line)), "")
        if heading:
            stage = heading
        if ANALYTICAL_MARKER.search(paragraph):
            if stage and not heading and not paragraph.startswith("Source analytical table"):
                analytical.append(stage + "\n" + paragraph)
            else:
                analytical.append(paragraph)
        else:
            narrative.append(paragraph)
    return "\n\n".join(narrative), tuple(analytical)


def split_synthesis_note(synthesis: str):
    from parser import normalize_source_id

    headings = list(SYNTHESIS_HEADING.finditer(synthesis))
    section_boundaries = [match.start() for match in re.finditer(r"(?m)^[ \t]*#{1,2}[ \t]+", synthesis)]
    if not headings and not section_boundaries:
        return {}, [synthesis] if synthesis.strip() else []
    records = {}
    repeated = set()
    starts = sorted({0, len(synthesis), *section_boundaries, *(item.start() for item in headings)})
    by_start = {heading.start(): heading for heading in headings}
    unlinked = []
    for start, end in zip(starts, starts[1:]):
        note = synthesis[start:end].strip()
        heading = by_start.get(start)
        if heading is None:
            unlinked.append(note)
            continue
        key = normalize_source_id(next(value for value in heading.groups() if value is not None))
        if key in records:
            unlinked.append(records.pop(key))
            repeated.add(key)
        if key in repeated:
            unlinked.append(note)
        else:
            records[key] = note
    return records, unlinked


def _append_note_chunks(
    chunks: list[NoteChunk], kind: Literal["synthesis", "biology"], source_id: str | None,
    text: str, linked: bool,
) -> None:
    parts = list(split_note_parts(text))
    for index, part in enumerate(parts, start=1):
        chunks.append(NoteChunk(kind, source_id, part, linked, index, len(parts)))


def _build_note_chunks(synthesis: str, biology: str, known_ids: set[str], *,
                       has_activity_table: bool) -> tuple[tuple[NoteChunk, ...], tuple[NoteChunk, ...]]:
    from parser import normalize_source_id
    from source_review import without_result_tables

    synthesis_chunks = []
    biology_chunks = []
    if synthesis.strip():
        records, unlinked = split_synthesis_note(synthesis)
        retained_unlinked = []
        for text in unlinked:
            pending = []
            analytical_table = False
            for line in text.splitlines():
                if not line.strip():
                    pending.append(line)
                    continue
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                if line.lstrip().startswith("|") and ANALYTICAL_MARKER.search(line):
                    analytical_table = any(cell.casefold() in {"id", "internal id", "compound id"}
                                           for cell in cells)
                    if analytical_table:
                        continue
                if analytical_table and line.lstrip().startswith("|"):
                    if re.fullmatch(r"[-:]+", cells[0]):
                        continue
                    key = normalize_source_id(cells[0])
                    if key in known_ids:
                        evidence = "Source analytical table (NMR), " + " | ".join(cells)
                        records[key] = "\n\n".join(filter(None, (records.get(key), evidence)))
                        continue
                analytical_table = False
                pending.append(line)
            retained_unlinked.append("\n".join(pending))
        for text in retained_unlinked:
            if text.strip():
                _append_note_chunks(synthesis_chunks, "synthesis", None, text, False)
        for key, text in records.items():
            if text.strip():
                _append_note_chunks(synthesis_chunks, "synthesis", key, text, key in known_ids)
    if has_activity_table:
        biology = without_result_tables(biology)
    if biology:
        headings = list(BIOLOGY_HEADING.finditer(biology))
        cuts = sorted({0, len(biology), *(heading.start() for heading in headings)})
        for start, end in zip(cuts, cuts[1:]):
            _append_note_chunks(biology_chunks, "biology", None, biology[start:end], False)
    return tuple(synthesis_chunks), tuple(biology_chunks)


def _measurements_from_table(activity_table: ActivityTable) -> dict[str, list[Measurement]]:
    columns, rows = normalized_activity_table(activity_table)
    measurement_columns = []
    for index, column in enumerate(columns):
        if index < 2 or column.endswith((CATEGORY_SUFFIX, " (user category)")):
            continue
        spec = parse_assay_label(column)
        category_index = None
        if index + 1 < len(columns) and columns[index + 1] == f"{column}{CATEGORY_SUFFIX}":
            category_index = index + 1
        measurement_columns.append((index, spec, category_index))

    measurements = defaultdict(list)
    for row in rows:
        if not row:
            continue
        patent_id = str(row[0])
        for index, spec, category_index in measurement_columns:
            value = str(row[index]) if index < len(row) else ""
            if value.strip().casefold() in {"—", "–", "-", "nd", "n/d", "n/a", "na"}:
                value = ""
            category = None
            if category_index is not None and category_index < len(row) and row[category_index]:
                category = str(row[category_index])
            if not value and not category:
                continue
            measurements[patent_id].append(Measurement(
                assay_label=spec.label,
                target=spec.target,
                parameter=spec.parameter,
                unit=spec.unit,
                value=value,
                category=category,
                source_column=columns[index],
                compound_id=patent_id,
            ))
    return measurements


def _numeric_value(value: str) -> float | None:
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return None


def _build_assays(compounds: tuple[CompoundData, ...]) -> tuple[AssayData, ...]:
    grouped = defaultdict(list)
    order = {compound.patent_id: index for index, compound in enumerate(compounds)}
    for compound in compounds:
        for measurement in compound.measurements:
            if measurement.parameter:
                grouped[(measurement.target, measurement.parameter, measurement.unit)].append(measurement)

    assays = []
    for (target, parameter, unit), measurements in grouped.items():
        measurements.sort(key=lambda item: order.get(item.compound_id, 10**9))
        numeric = [
            (item.value, number)
            for item in measurements
            if (number := _numeric_value(item.value)) is not None
        ]
        min_value = min(numeric, key=lambda item: item[1])[0] if numeric else None
        max_value = max(numeric, key=lambda item: item[1])[0] if numeric else None
        compound_ids = tuple(dict.fromkeys(item.compound_id for item in measurements))
        label = f"{target} {parameter}".strip()
        assays.append(AssayData(
            target=target,
            parameter=parameter,
            unit=unit,
            label=label,
            measurements=tuple(measurements),
            compound_ids=compound_ids,
            numeric_values=tuple(item[1] for item in numeric),
            min_value=min_value,
            max_value=max_value,
        ))
    assays.sort(key=lambda assay: min((order.get(item, 10**9) for item in assay.compound_ids), default=10**9))
    return tuple(assays)


def build_patent_data(
    compounds: list[dict],
    activity_table: ActivityTable,
    synthesis: str,
    biology: str,
    *,
    markush_report=None,
    markush_evidence: dict | None = None,
    scope_variant: str = "narrow",
    records_count: int | None = None,
    title: str = "DRAFT INTERNATIONAL PATENT APPLICATION",
    activity_legend: tuple[str, ...] = (),
    background_sources: str = "",
    excluded_synthesis: set[str] | None = None,
    synthesis_schemes: tuple[SynthesisScheme, ...] = (),
) -> PatentData:
    from parser import normalize_source_id

    normalized_table = normalized_activity_table(activity_table)
    measurements = _measurements_from_table(normalized_table)

    if markush_report is not None:
        markush_evidence = markush_report.model_data(scope_variant)
    elif markush_evidence is not None:
        markush_evidence = dict(markush_evidence)
    else:
        markush_evidence = {}
    covered = set(markush_evidence.get("covered_compounds", ())) or {
        compound["patent_id"] for compound in compounds
    }

    compound_data = []
    for compound in compounds:
        patent_id = compound["patent_id"]
        compound_data.append(CompoundData(
            patent_id=patent_id,
            source_id=str(compound["original_id"]),
            smiles=compound["smiles"],
            formula=compound["formula"],
            mw=compound["mw"],
            measurements=tuple(measurements.get(patent_id, ())),
            in_markush_scope=patent_id in covered,
            ambiguous_source_id=bool(compound["ambiguous_source_id"]),
        ))

    in_scope = tuple(item for item in compound_data if item.in_markush_scope)
    assays = _build_assays(in_scope)
    targets = tuple(dict.fromkeys(assay.target for assay in assays if assay.target))
    columns, rows = normalized_table
    export_rows = [row for row in rows if row and str(row[0]) in covered]
    synthesis_notes, biology_notes = _build_note_chunks(
        synthesis, biology, {normalize_source_id(compound.source_id) for compound in compound_data},
        has_activity_table=bool(rows),
    )

    if excluded_synthesis:
        blocked_source_ids = {
            normalize_source_id(compound.source_id) for compound in compound_data
            if compound.patent_id in excluded_synthesis
        }
        synthesis_notes = tuple(item for item in synthesis_notes if item.source_id not in blocked_source_ids)

    return PatentData(
        title=title,
        compounds=tuple(compound_data),
        assays=assays,
        targets=targets,
        activity_table=(columns, export_rows),
        synthesis=synthesis,
        biology=biology,
        synthesis_notes=synthesis_notes,
        biology_notes=biology_notes,
        markush=markush_report,
        markush_evidence=markush_evidence,
        scope_variant=scope_variant,
        records_count=len(rows) if records_count is None else records_count,
        activity_legend=activity_legend, background_sources=background_sources,
        synthesis_schemes=synthesis_schemes,
    )


def format_measurement(measurement: Measurement) -> str:
    value = measurement.value
    if not value:
        return f"category {measurement.category}"
    if measurement.unit:
        value = f"{value} {measurement.unit}"
    if measurement.category:
        value = f"{value} (category {measurement.category})"
    return value


def render_compound_measurements(compound: CompoundData) -> list[str]:
    return [
        f"{item.assay_label}: {format_measurement(item)}"
        for item in compound.measurements
        if item.parameter
    ]


def render_summary_activity(data: PatentData) -> str:
    assays = [assay for assay in data.assays if assay.measurements]
    if not assays:
        return ""
    phrases = []
    for assay in assays:
        count = len(assay.measurements)
        noun = "measurement" if count == 1 else "measurements"
        unit = f", {assay.unit}" if assay.unit else ""
        phrase = f"Biological activity was evaluated in the {assay.label} assay ({count} {noun}{unit})"
        if assay.min_value is not None and assay.max_value is not None:
            low = f"{assay.min_value} {assay.unit}".strip()
            high = f"{assay.max_value} {assay.unit}".strip()
            if low == high:
                phrase += f", with a reported value of {low}"
            else:
                phrase += f", with reported values from {low} to {high}"
        phrases.append(phrase + ".")
    phrases.append("The individual measurements are reported in the Examples and in the Experimental Results table.")
    return " ".join(phrases)


def render_detailed_activity(data: PatentData, *, include_values: bool = True) -> str:
    assays = [assay for assay in data.assays if assay.measurements]
    if not assays:
        return ""
    paragraphs = ["Biological Activity"]
    for assay in assays:
        if not include_values:
            paragraphs.append(
                f"Results for the {assay.label} assay are shown in the Experimental Results table "
                f"for {len(assay.compound_ids)} compounds."
            )
            continue
        values = "; ".join(
            f"{measurement.compound_id}, {format_measurement(measurement)}"
            for measurement in assay.measurements
        )
        paragraphs.append(f"In the {assay.label} assay, the following values were obtained: {values}.")
    return "\n\n".join(paragraphs)


def render_example_activity(data: PatentData) -> str:
    lines = []
    for compound in data.in_scope():
        measurements = [item for item in compound.measurements if item.parameter]
        if not measurements:
            continue
        values = "; ".join(
            f"{item.assay_label} = {format_measurement(item)}".strip()
            for item in measurements
        )
        lines.append(f"{compound.patent_id}: {values}.")
    if not lines:
        return ""
    return "Biological Activity\n\n" + "\n\n".join(lines)


def render_technical_field_context(data: PatentData) -> str:
    labels = [assay.label for assay in data.assays if assay.measurements]
    if not labels:
        return ""
    return "Biological evaluation included the " + ", ".join(labels) + " assays."


def render_markush_patent_text(data: PatentData) -> str:
    """Render the Markush scope with explicit substituent definitions.

    Internal bookkeeping field names are not exposed. The actual substituent
    groups, including the source SMILES definitions, are listed so that the
    Detailed Description always defines every variable position explicitly.
    """
    records = tuple(getattr(data.markush, "records", ()))
    if records:
        from patent_formula_integration import description
        return description(records)
    evidence = data.markush_evidence or {}
    if evidence.get("single_structure"):
        return f"Formula (I) depicts the verified structure of {evidence['single_structure']}."
    if formulas := evidence.get("formulas"):
        from patent_claims import grouped_assignments, grouped_formula_text

        return "\n\n".join(
            "\n\n".join((formula["name"], grouped_formula_text(formula), *grouped_assignments(formula)))
            for formula in formulas
        )
    allowed = evidence.get("allowed_groups_per_position") or {}
    positions = list(allowed)
    if not positions:
        return ""
    lines = [
        "Formula (I) is the Markush structure shown above. "
        f"The variable substitution positions are {', '.join(positions)}."
    ]
    if evidence.get("scope") == "expanded":
        lines.append(
            "In the selected scope, each position independently uses the groups defined for that position."
        )
        for position in positions:
            values = [str(value) for value in allowed.get(position) or () if str(value).strip()]
            if values:
                lines.append(f"{position} is selected from the group consisting of: " + "; ".join(values) + ".")
    else:
        lines.append(
            "In the selected scope, the allowed substitution patterns are limited to those "
            "supported by the source compounds."
        )
        observed = evidence.get("observed_combinations") or ()
        if len(positions) == 1 and observed:
            position = positions[0]
            values = [str(item.get(position)) for item in observed if item.get(position)]
            values = list(dict.fromkeys(values))
            if values:
                lines.append(f"{position} is selected from the group consisting of: " + "; ".join(values) + ".")
        elif observed:
            for number, combination in enumerate(observed, start=1):
                definition = "; ".join(
                    f"{position} = {combination.get(position)}"
                    for position in positions
                    if combination.get(position)
                )
                if definition:
                    lines.append(f"Combination {number}: {definition}.")
        else:
            for position in positions:
                values = [str(value) for value in allowed.get(position) or () if str(value).strip()]
                if values:
                    lines.append(
                        f"{position} is selected from the group consisting of: " + "; ".join(values) + "."
                    )
    for family in evidence.get("structural_subfamilies", ()):
        lines.append(
            f"A disclosed structural subset has {family['position']} = {family['group']}. "
            f"Examples include {', '.join(family['compounds'])}."
        )

    return "\n\n".join(lines)


def _disclaimer_patterns(data: PatentData | None) -> tuple[re.Pattern, ...]:
    if data is None:
        return DISCLAIMER_PATTERNS
    patterns = []
    if data.targets:
        patterns.extend(TARGET_DISCLAIMER_PATTERNS)
    if any(assay.measurements for assay in data.assays):
        patterns.extend(ACTIVITY_DISCLAIMER_PATTERNS)
    return tuple(patterns)


def unsupported_disclaimers(text: str, data: PatentData | None = None) -> list[str]:
    patterns = _disclaimer_patterns(data)
    if not patterns or not text.strip():
        return []
    found = []
    for paragraph in text.split("\n\n"):
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if sentence.strip() and any(pattern.search(sentence) for pattern in patterns):
                found.append(sentence.strip())
    return found


def remove_unsupported_disclaimers(text: str, data: PatentData | None = None) -> str:
    if not text.strip():
        return text
    patterns = _disclaimer_patterns(data)
    if not patterns:
        return text
    paragraphs = []
    for paragraph in text.split("\n\n"):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        kept = [
            sentence for sentence in sentences
            if sentence.strip() and not any(pattern.search(sentence) for pattern in patterns)
        ]
        if kept:
            paragraphs.append(" ".join(kept).strip())
    return "\n\n".join(paragraphs).strip()


def remove_false_synthesis_gap(text: str) -> str:
    """Remove claims that a final synthesis stage is absent from a continued note."""
    if not text.strip():
        return text
    paragraphs = []
    for paragraph in text.split("\n\n"):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        kept = [
            sentence for sentence in sentences
            if sentence.strip() and not any(pattern.search(sentence) for pattern in SYNTHESIS_GAP_PATTERNS)
        ]
        if kept:
            paragraphs.append(" ".join(kept).strip())
    return "\n\n".join(paragraphs).strip()
