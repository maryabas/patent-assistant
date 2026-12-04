"""Use the checked uploads as the input to Markush analysis and drafting."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import re

from patent_data import _append_note_chunks, _build_assays, _build_note_chunks
from patent_disclosure import (
    canonical_unit, decimal, is_mass_to_charge, measurement_interval, measurement_key, result_measurements,
)
from parser import normalize_label, normalize_source_id
from patent_intake import METHOD_SHEETS, _conflicts
from source_review import without_result_tables


SYNTHESIS_KINDS = {"synthesis", "synthesis_scheme", "analogy", "analytical", "heading", "missing_synthesis"}
METHOD_KINDS = {"biology", "method", "analytical_method"}
SKIP = "Не включать в заявку"


def source_row(source):
    return (source.file, source.file_id, source.sheet, source.row,
            source.records, source.paragraph, source.table, source.original_id)


def note_group(note):
    return note.source.file, note.source.file_id, note.source.original_id


def unlinked_notes(data):
    linked = {note for compound in data.compounds for note in compound.source_notes}
    groups = defaultdict(list)
    for note in data.source_notes:
        if note.kind in SYNTHESIS_KINDS and note not in linked:
            groups[note_group(note)].append(note)
    return groups


def conflict_groups(measurements):
    groups = defaultdict(list)
    for m in measurements:
        if m.status == "conflict":
            groups[(*measurement_key(m), m.context)].append(m)
    return groups


def resolved_review(data, result_links, note_links, units, selections, controls, *, structure_ids=None):
    """Keep immutable source records and apply explicit selections to a working copy."""
    measurements, notes = defaultdict(list), defaultdict(list)
    pending = []
    for value in data.unresolved_measurements:
        destination = result_links.get(source_row(value.source))
        if destination is None:
            pending.append(value)
        elif destination != SKIP:
            status = (value.status if value.status in {"excel_error", "uncached_formula"} else
                      "matched" if value.value else "missing")
            measurements[destination].append(replace(value, status=status, compound_id=destination))
    for key, records in unlinked_notes(data).items():
        if (destination := note_links.get(key)) not in (None, SKIP):
            notes[destination].extend(records)

    def adjusted(values):
        edited = []
        for value in values:
            if value.status == "conflict":
                value = replace(value, status="matched")
            unit = None if is_mass_to_charge(value.parameter) else units.get(measurement_key(value))
            edited.append(replace(value, unit=unit) if unit is not None else value)
        return _conflicts(edited, [])

    def choose(values, chosen):
        result = []
        for value in values:
            if value.status == "conflict":
                choice = chosen.get((*measurement_key(value), value.context))
                if choice is not None:
                    if value.source != choice:
                        continue
                    value = replace(value, status="matched")
            result.append(value)
        return tuple(result)

    structure_ids = structure_ids or {}
    identifiers = {c.patent_id: structure_ids.get(c.patent_id, c.source_id) for c in data.compounds}
    duplicates = Counter(normalize_source_id(identity) for identity in identifiers.values() if identity)
    compounds = []
    for c in data.compounds:
        values = adjusted((*c.measurements, *measurements[c.patent_id]))
        identity = identifiers[c.patent_id]
        compounds.append(replace(c, source_id=identity, ambiguous_source_id=duplicates[normalize_source_id(identity)] > 1,
                                 measurements=choose(values, selections.get(c.patent_id, {})),
                                 source_notes=(*c.source_notes, *notes[c.patent_id])))
    samples = tuple(replace(c, measurements=choose(adjusted(c.measurements), controls.get(index, {})))
                    for index, c in enumerate(data.control_samples))
    return replace(data, compounds=tuple(compounds), control_samples=samples, unresolved_measurements=tuple(pending))


@dataclass(frozen=True)
class DisclosureGuard:
    aliases: tuple[tuple[str, str], ...] = ()
    forbidden: tuple[tuple[str, str, str, object], ...] = ()

    def identifier_pattern(self):
        ids = sorted((identity for identity, _ in self.aliases if identity and not identity.isdecimal()),
                     key=len, reverse=True)
        if ids:
            return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(identity) for identity in ids) + r")(?!\w)", re.I)
        return None

    def replace_ids(self, text):
        aliases = {key.casefold(): value for key, value in self.aliases}
        if pattern := self.identifier_pattern():
            return pattern.sub(lambda m: aliases[m[0].casefold()], text)
        return text

    def find_values(self, text, *, study=""):
        """Find withheld values next to their units or an explicitly named assay."""
        if not self.forbidden:
            return
        by_number = defaultdict(list)
        for assay, parameter, unit, numeral in self.forbidden:
            by_number[numeral].append((assay, parameter, unit))
        for match in _DISPLAY_NUMBER.finditer(text):
            entries = by_number.get(decimal(match[1]))
            if not entries:
                continue
            prefix = text[max(0, match.start() - 70):match.start()].rsplit("\n", 1)[-1]
            if _NUMBERED_LABEL.search(prefix):
                continue
            suffix = text[match.end():match.end() + 45].split("\n", 1)[0]
            found = _UNIT_TOKEN.match(suffix)
            unit = canonical_unit(found[1]) if found else ""
            clause = prefix + match[1] + suffix
            for assay, parameter, source_unit in entries:
                related = study.casefold() == assay.casefold() or bool(re.search(re.escape(assay), clause, re.I))
                if (unit and unit == source_unit) or (
                    related and not unit and (not source_unit or bool(re.search(re.escape(parameter), clause, re.I)))
                ):
                    yield match.span(1)
                    break

    def sanitize(self, text, *, study="", values=True):
        text = self.replace_ids(text)
        if values:
            spans = sorted(set(self.find_values(text, study=study)), reverse=True)
            for start, end in spans:
                text = text[:start] + "withheld" + text[end:]
        return text

    def validate(self, sections):
        pattern = self.identifier_pattern()
        for section, text in sections.items():
            if pattern and pattern.search(text):
                raise ValueError(f"{section}: обнаружен внутренний идентификатор.")
            if any(self.find_values(text)):
                raise ValueError(f"{section}: найдено точное значение, запрещённое настройками раскрытия.")


_DISPLAY_NUMBER = re.compile(r"(?<![\w.,])([+−-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)(?![\d]|[.,]\d)")
_UNIT_TOKEN = re.compile(r"\s*([^\W\d_]+(?:[/·][^\W\d_]+)*|%)")
_NUMBERED_LABEL = re.compile(r"\b(?:compound|control|example|stage|step|scheme|figure|table|claim|"
                             r"соединение|пример|стадия|этап|схема)\s*[(№]?\s*$", re.I)


def disclosure_guard(data, config):
    aliases = {}
    if not config.show_source_ids:
        for compound in data.compounds:
            if compound.source_id and compound.source_id.casefold() != compound.patent_id.casefold():
                alias = "compound" if compound.ambiguous_source_id else compound.patent_id
                aliases[compound.source_id] = alias
            if compound.structure_source and compound.structure_source.original_id.casefold() not in {
                "", compound.patent_id.casefold(), compound.source_id.casefold(),
            }:
                aliases.setdefault(compound.structure_source.original_id, compound.patent_id)
            for note in compound.source_notes:
                if note.source.original_id and note.source.original_id.casefold() not in {
                    compound.source_id.casefold(), compound.patent_id.casefold(),
                }:
                    aliases.setdefault(note.source.original_id, compound.patent_id)
            for value in compound.measurements:
                if value.source and value.source.original_id.casefold() not in {"", compound.patent_id.casefold()}:
                    aliases.setdefault(value.source.original_id, compound.patent_id)
        for index, sample in enumerate(data.control_samples, 1):
            aliases[sample.source_id] = f"Control {index}" if config.keep_controls else "control sample"
        for m in data.unresolved_measurements:
            if m.source.original_id:
                aliases.setdefault(m.source.original_id, "sample")
    forbidden, allowed = set(), set()

    def register(measurements, control):
        for value in measurements:
            key = measurement_key(value)
            interval = measurement_interval(value)
            if interval is None:
                continue
            masked = config.rule(key, control=control).mode in {"category", "range"} or (control and not config.keep_controls)
            target = forbidden if masked else allowed
            target.update((*key, point) for point in (interval.lower, interval.upper) if point is not None)

    for compound in data.compounds:
        register(result_measurements(compound), False)
    for sample in data.control_samples:
        register(sample.measurements, True)
    return DisclosureGuard(tuple(aliases.items()), tuple(sorted(forbidden - allowed)))


def markush_inputs(data, show_source_ids):
    return [
        {"patent_id": c.patent_id, "original_id": c.source_id if show_source_ids else c.patent_id,
         "smiles": c.smiles, "formula": c.formula, "mw": c.mw, "ambiguous_source_id": c.ambiguous_source_id}
        for c in data.compounds
    ]


def public_presentation(presentation, guard):
    def public_table(table):
        columns, rows = table
        return [guard.replace_ids(column) for column in columns], [
            [guard.replace_ids(cell) for cell in row] for row in rows
        ]

    return replace(
        presentation, activity=public_table(presentation.activity), controls=public_table(presentation.controls),
        legend=tuple(guard.replace_ids(line) for line in presentation.legend),
        measurements={
            key: [replace(m, target=guard.replace_ids(m.target), parameter=guard.replace_ids(m.parameter),
                          assay_label=guard.replace_ids(m.assay_label), value=guard.replace_ids(m.value),
                          category=guard.replace_ids(m.category) if m.category else m.category)
                  for m in measurements] for key, measurements in presentation.measurements.items()
        },
    )


def draft_data(data, config, presentation, guard, report, scope_variant, background=""):
    presentation = public_presentation(presentation, guard)
    if getattr(report, "records", ()):
        from patent_formula_integration import confirmed_records
        confirmed_records(report, data.compounds)
    evidence = report.model_data(scope_variant)
    covered = set(evidence.get("covered_compounds", ())) or {c.patent_id for c in data.compounds}
    synthesis, public_compounds = [], []
    used_markers = set()
    for compound in data.compounds:
        identifier = compound.source_id if config.show_source_ids and not compound.ambiguous_source_id else compound.patent_id
        document_notes = dict.fromkeys((note.source, note.text) for note in compound.source_notes)
        text = "\n\n".join(guard.sanitize(text) for _, text in document_notes)
        if text and compound.patent_id in covered:
            _append_note_chunks(synthesis, "synthesis", normalize_source_id(identifier), text, True)
            used_markers.update(note.text for note in compound.source_notes if note.kind == "synthesis_scheme")
        public_compounds.append(replace(
            compound, source_id=identifier, in_markush_scope=compound.patent_id in covered, source_notes=(),
            measurements=tuple(presentation.measurements.get(compound.patent_id, ())),
            structure_source=None, internal_id="", ambiguous_source_id=False,
        ))
    method_docs = defaultdict(list)
    for note in data.source_notes:
        document_paragraph = note.source.sheet is None and note.source.row is None
        method_sheet = normalize_label(note.source.sheet or "") in METHOD_SHEETS
        if note.kind in METHOD_KINDS and (document_paragraph or method_sheet):
            method_docs[note.source.file, note.source.file_id, note.source.sheet].append(note)
    method_chunks = []
    for notes in method_docs.values():
        text = without_result_tables("\n".join(note.text for note in notes))
        _, chunks = _build_note_chunks("", guard.sanitize(text, study=notes[0].study), set(), has_activity_table=False)
        method_chunks.extend(chunks)
    assays = _build_assays(tuple(c for c in public_compounds if c.in_markush_scope))
    columns, rows = presentation.activity
    controls = tuple(
        (f"Control {i}", sample.source_id if config.show_source_ids else "", smiles)
        for i, sample in enumerate(data.control_samples, 1)
        for smiles, _ in sample.structures
    ) if config.keep_controls else ()
    return replace(
        data, title="DRAFT INTERNATIONAL PATENT APPLICATION", compounds=tuple(public_compounds), assays=assays,
        targets=tuple(dict.fromkeys(assay.target for assay in assays if assay.target)),
        activity_table=(columns, [row for row in rows if row[0] in covered]),
        synthesis="", biology="", synthesis_notes=tuple(synthesis), biology_notes=tuple(method_chunks),
        markush=report, markush_evidence=evidence, scope_variant=scope_variant,
        source_notes=(), control_samples=(), unresolved_measurements=(), input_files=(),
        activity_legend=presentation.legend, background_sources=guard.sanitize(background),
        synthesis_schemes=tuple(scheme for scheme in data.synthesis_schemes if scheme.marker in used_markers),
        disclosure_guard=guard, include_source_ids=config.show_source_ids, control_activity=presentation.controls,
        control_structures=controls,
        drafting_instructions=guard.sanitize(config.instructions), claim_instructions=guard.sanitize(config.claims),
        include_claim_subfamilies=config.claim_subfamilies,
    )
