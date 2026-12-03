from dataclasses import dataclass, field
import json
import logging
import re
from time import perf_counter

from document_language import clean_section_text, prepare_english_document
from llm_service import InvalidJSONResponseError, TruncatedResponseError, YandexServiceError
from patent_claims import build_claims_text, build_structural_claims_text, parse_claims_text
from patent_diagnostics import StageDiagnostic, StageUsage, analyze_section_overlap
from patent_data import (
    PatentData,
    build_patent_data,
    render_detailed_activity,
    render_markush_patent_text,
    render_summary_activity,
    render_technical_field_context,
    remove_false_synthesis_gap,
    remove_unsupported_disclaimers,
    split_analytical_content,
    unsupported_disclaimers,
)
from patent_validation import build_validation
from parser import normalize_source_id
from prompts import CLAIMS_PROMPT, FRONT_MATTER_PROMPT, SUMMARY_PROMPT, SYSTEM_PATENT_EXPERT
from prompts.detailed_description import DETAILED_DESCRIPTION_PROMPT


logger = logging.getLogger("ai_assistant.draft")
DRAFT_NOTE_GROUP_LIMIT = 20000
SECTION_ORDER = ("TECHNICAL FIELD", "BACKGROUND", "SUMMARY", "DETAILED DESCRIPTION", "EXAMPLES", "CLAIMS")
FRONT_MATTER_SECTIONS = ("TECHNICAL FIELD", "BACKGROUND")


@dataclass(frozen=True)
class DraftTask:
    section: str
    label: str
    prompt: str
    limit: int
    heading: str = ""
    note_source_id: str | None = None
    part_index: int = 1
    part_count: int = 1
    has_continuation: bool = False
    analytical_notes: tuple[str, ...] = ()
    covers: tuple[str, ...] = ()
    verified_text: str = ""


@dataclass
class DraftRun:
    tasks: tuple[DraftTask, ...]
    source_ids: tuple[str, ...]
    raw: dict[str, str | dict[str, str]] = field(default_factory=dict)
    finished: dict[str, str | dict[str, str]] = field(default_factory=dict)
    error: str = ""
    patent_data: PatentData | None = None
    translated_table: tuple[list[str], list[list[str]]] | None = None
    diagnostics: list[StageDiagnostic] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return len(self.finished) == len(self.tasks)

    def text_health(self, sections: dict[str, str] | None = None):
        return analyze_section_overlap(self.sections() if sections is None else sections)

    def diagnostic_rows(self) -> list[dict[str, object]]:
        return [diagnostic.to_row() for diagnostic in getattr(self, "diagnostics", ())]

    def sections(self) -> dict[str, str]:
        paragraphs = {}
        for task in self.tasks:
            if task.label in self.finished:
                content = self.finished[task.label]
                if task.covers:
                    parts = _split_front_matter(content) if isinstance(content, str) else content
                    for section in task.covers:
                        if body := parts.get(section):
                            paragraphs.setdefault(section, []).append(body)
                    continue
                if task.heading:
                    content = f"{task.heading}\n\n{content}"
                paragraphs.setdefault(task.section, []).append(content)
        if self.complete:
            paragraphs.setdefault("EXAMPLES", [])
        return {section: "\n\n".join(paragraphs[section]) for section in SECTION_ORDER if section in paragraphs}

    def advance(self, service, progress) -> None:
        self.error = ""
        if self.translated_table is None:
            _reset_service_usage(service)
            started = perf_counter()
            status, validation = "error", "не выполнена"
            try:
                self._prepare_table(service, progress)
                status, validation = "ok", self._validation_status()
            except (YandexServiceError, ValueError) as error:
                if isinstance(error, (InvalidJSONResponseError, ValueError)):
                    validation = "ошибка проверки ответа"
                self.error = f"Таблица измерений: {error}"
            finally:
                self._record_diagnostic(service, started, status, validation)
            if status == "error":
                return
        for task in self.tasks:
            if task.label in self.finished:
                continue
            _reset_service_usage(service)
            started = perf_counter()
            status, validation = "error", "не выполнена"
            response = self.raw.get(task.label)
            try:
                if response is None:
                    prompt = task.prompt
                    if task.section == "SUMMARY":
                        sections = self.sections()
                        context = "\n\n".join(
                            f"{section}\n{sections[section]}" for section in ("DETAILED DESCRIPTION", "CLAIMS")
                            if sections.get(section)
                        )
                        prompt += "\n\nPrepared structural sections:\n" + context
                    response = self.raw[task.label] = (
                        task.verified_text or _request(service, task, prompt, progress)
                    )
                text = self._prepare(service, task, response, progress)
                self.finished[task.label] = text
                status, validation = "ok", self._validation_status(task)
            except (YandexServiceError, ValueError) as error:
                if isinstance(error, (InvalidJSONResponseError, ValueError)):
                    validation = "ошибка проверки ответа"
                detail = str(error).removeprefix(f"{task.label}. ")
                self.error = f"{task.label}: {detail}"
            finally:
                self._record_diagnostic(service, started, status, validation, task, response)
            if status == "error":
                return

    def _record_diagnostic(self, service, started, status, validation, task=None, response=None) -> None:
        duration = perf_counter() - started
        split = None
        split_ok = None
        json_result = "—"
        if task and task.covers:
            parts = _split_front_matter(response) if isinstance(response, str) else response or {}
            split_ok = all(parts.get(section, "").strip() for section in task.covers)
            if split_ok:
                split = tuple((section, len(parts[section])) for section in task.covers)
                json_result = "Оба раздела получены"
            else:
                json_result = "Два раздела не получены"
        elif task and task.section == "CLAIMS":
            json_result = "Объект обработан" if response is not None else "Объект не принят"
        diagnostic = StageDiagnostic(
            label=task.label if task else "Подготовка таблицы измерений",
            section=task.section if task else "",
            duration_seconds=duration,
            usage=_service_usage(service),
            split=split,
            split_ok=split_ok,
            validation=validation,
            status=status,
            json_result=json_result,
        )
        if not hasattr(self, "diagnostics"):
            self.diagnostics = []
        self.diagnostics.append(diagnostic)
        logger.info("diagnostic: %s", diagnostic.to_text())

    def _validation_status(self, task: DraftTask | None = None) -> str:
        if not self.patent_data:
            return "—"
        report = build_validation(self.patent_data, self.sections() if task else None)
        names = (task.covers or (task.section,)) if task else ()
        issues = [issue for issue in report.issues if issue.section is None or issue.section in names]
        errors = sum(issue.severity == "error" for issue in issues)
        warnings = sum(issue.severity == "warning" for issue in issues)
        if errors:
            return f"ошибки: {errors}, предупреждения: {warnings}"
        if warnings:
            return f"предупреждения: {warnings}"
        return "ok"

    def _prepare_table(self, service, progress) -> None:
        if self.translated_table is not None:
            return
        table = self.patent_data.activity_table if self.patent_data else ([], [])
        _, self.translated_table = prepare_english_document(
            service, {}, table, self.source_ids, progress_callback=progress,
        )

    def _prepare(self, service, task, text, progress) -> str | dict[str, str]:
        if task.covers:
            return self._prepare_front_matter(service, task, text, progress)
        draft, table = prepare_english_document(
            service, {task.section: text}, self.translated_table or ([], []),
            self.source_ids, progress_callback=progress,
        )
        self.translated_table = table
        text = draft[task.section]
        if task.section in {"TECHNICAL FIELD", "SUMMARY"}:
            text = remove_unsupported_disclaimers(text, self.patent_data)
        if task.section == "EXAMPLES" and task.has_continuation:
            text = remove_false_synthesis_gap(text)
        if task.section == "TECHNICAL FIELD":
            text = self._with_technical_targets(text)
        if task.analytical_notes:
            text = "\n\n".join(filter(str.strip, (text, "Source Analytical Records", *task.analytical_notes)))
        if task.section == "SUMMARY" and self.patent_data:
            activity = render_summary_activity(self.patent_data)
            text = "\n\n".join(part for part in (text, activity) if part.strip())
        if task.section == "DETAILED DESCRIPTION" and self.patent_data:
            definitions = render_markush_patent_text(self.patent_data)
            if definitions not in text and not _has_markush_definitions(text, self.patent_data):
                text = "\n\n".join(part for part in (text, definitions) if part.strip())
            activity = render_detailed_activity(
                self.patent_data, include_values=self.patent_data.markush is None,
            )
            text = "\n\n".join(part for part in (text, activity) if part.strip())
        if not text.strip():
            self.raw.pop(task.label, None)
            raise ValueError("Модель вернула только заголовок или пустой раздел.")
        if task.section == "CLAIMS":
            try:
                parse_claims_text(text)
            except ValueError:
                self.raw.pop(task.label, None)
                raise
        return text

    def _prepare_front_matter(self, service, task, response, progress) -> dict[str, str]:
        parts = _split_front_matter(response) if isinstance(response, str) else response
        for section in task.covers:
            if not parts.get(section, "").strip():
                self.raw.pop(task.label, None)
                raise ValueError(f"Модель не вернула раздел {section}.")
        draft, self.translated_table = prepare_english_document(
            service, parts, self.translated_table or ([], []), self.source_ids,
            progress_callback=progress, clean_sections=False,
        )
        technical = draft["TECHNICAL FIELD"]
        if unsupported_disclaimers(technical, self.patent_data):
            technical = remove_unsupported_disclaimers(technical, self.patent_data)
        draft["TECHNICAL FIELD"] = self._with_technical_targets(technical)
        if not draft["TECHNICAL FIELD"].strip():
            self.raw.pop(task.label, None)
            raise ValueError("Раздел TECHNICAL FIELD пуст после обработки.")
        return draft

    def _with_technical_targets(self, text: str) -> str:
        targets = self.patent_data.targets if self.patent_data else ()
        missing = [target for target in targets if not _mentions(text, target)]
        if not missing:
            return text
        statement = f"The disclosed compounds were evaluated in assays concerning {', '.join(missing)}."
        return "\n\n".join(filter(str.strip, (text, statement)))


def _reset_service_usage(service) -> None:
    reset = getattr(service, "reset_usage_totals", None)
    if callable(reset):
        reset()


def _service_usage(service) -> StageUsage | None:
    snapshot = getattr(service, "usage_snapshot", None)
    if not callable(snapshot):
        return None
    values = snapshot()
    if not isinstance(values, dict):
        return None
    requests = values.get("requests")
    if not isinstance(requests, int) or requests <= 0:
        return None

    def value(name: str) -> int | None:
        item = values.get(name)
        return item if isinstance(item, int) else None

    return StageUsage(
        prompt_tokens=value("prompt_tokens"),
        completion_tokens=value("completion_tokens"),
        reasoning_tokens=value("reasoning_tokens"),
        total_tokens=value("total_tokens"),
        requests=requests,
    )


def _request(service, task, prompt, progress) -> str | dict[str, str]:
    json_task = task.section in {"CLAIMS", "FRONT MATTER"}
    generate = service.generate_json if json_task else service.complete
    if task.section == "FRONT MATTER":
        generate = getattr(service, "generate_strict_json", generate)
    progress(f"Генерация {task.label}…")
    try:
        result = generate(
            SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=task.limit, task=task.label,
        )
    except TruncatedResponseError:
        logger.warning("%s: finish_reason=length; retry_limit=%d", task.label, task.limit * 2)
        progress(f"{task.label}: ответ обрезался. Повторяю этот этап с большим лимитом.")
        result = generate(
            SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=task.limit * 2, task=task.label,
        )
    if task.section == "CLAIMS":
        return build_claims_text(result)
    if task.section == "FRONT MATTER":
        return _front_matter_sections(result)
    return clean_section_text(task.section, result)


def _normalized_key(value: object) -> str:
    return re.sub(r"[^a-z]", "", str(value).casefold())


def _front_matter_sections(result) -> dict[str, str]:
    if not isinstance(result, dict):
        raise ValueError("Модель не вернула JSON с разделами TECHNICAL FIELD и BACKGROUND.")
    values = {_normalized_key(key): value for key, value in result.items()}
    expected_keys = {_normalized_key(section) for section in FRONT_MATTER_SECTIONS}
    if len(values) != len(result) or values.keys() - expected_keys:
        raise ValueError("JSON содержит дублирующиеся или лишние ключи FRONT MATTER.")
    sections = {}
    for section in FRONT_MATTER_SECTIONS:
        value = values.get(_normalized_key(section))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Модель не вернула раздел {section}.")
        sections[section] = value.strip()
    return sections


def _split_front_matter(text: str) -> dict[str, str]:
    headings = list(re.finditer(
        r"(?im)^[ \t]*(TECHNICAL FIELD|BACKGROUND)[ \t\r]*$",
        text,
    ))
    if not headings:
        return {}
    sections = {}
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        name = heading.group(1).upper()
        sections[name] = text[heading.end():end].strip()
    return sections


def _mentions(text: str, value: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.IGNORECASE))


def _has_markush_definitions(text: str, data: PatentData) -> bool:
    allowed = (data.markush_evidence or {}).get("allowed_groups_per_position") or {}
    if not allowed:
        return True
    if not all(_mentions(text, position) for position in allowed):
        return False
    values = [
        str(value)
        for position_values in allowed.values()
        for value in position_values or ()
        if str(value).strip()
    ]
    return all(value in text for value in values)


def _compound_context(data: PatentData) -> str:
    return json.dumps(
        [
            {
                "patent_id": compound.patent_id,
                "original_id": compound.source_id,
                "smiles": compound.smiles,
                "formula": compound.formula,
                "documented_assays": list(dict.fromkeys(item.assay_label for item in compound.measurements
                                                        if item.parameter)),
            }
            for compound in data.in_scope()
        ],
        ensure_ascii=False,
    )


def _note_text(chunks) -> str:
    return "\n\n".join(chunk.text.strip() for chunk in chunks if chunk.text.strip())


def _synthesis_prompt(text: str, source_id: str, part_index: int = 1, part_count: int = 1) -> str:
    continuation = (
        f"This is part {part_index} of {part_count} of the source text for the same compound. "
        "Later parts may contain the final stages. "
        if part_count > 1 else ""
    )
    return (
        "Translate the complete source excerpt into formal English patent style using only that excerpt. "
        "Retain each original stage label or cross-reference if present, with all reported reagents, "
        "quantities, units, solvents, temperatures, times and yields. Do not summarize, shorten, merge "
        "or omit intermediate stages. Do not invent reagents, results or procedures. "
        "The source text may contain multiple procedural stages. Do not state that a stage, step, "
        "reagent, or result is absent or missing unless the source excerpt explicitly says so. "
        "The application inserts headings, the biological activity table and the analytical "
        "characterization (LC-MS and NMR) separately. Do not reproduce or invent analytical measurements. "
        f"{continuation}Source identifier: {source_id}.\n\nSource excerpt:\n{text}"
    )


def _unverified_synthesis_prompt(text: str) -> str:
    return (
        "Translate the complete source excerpt into formal English, preserving source labels, every "
        "synthetic stage, reagents, quantities, units, conditions and yields. Do not summarize, merge "
        "or omit intermediate stages. The correspondence to the SDF is unverified. Do not associate it "
        "with any output compound. Do not state that a stage, step, reagent, or result is absent or "
        "missing unless the source excerpt explicitly says so. The application appends analytical "
        "characterization (LC-MS and NMR) separately; do not reproduce or invent analytical data."
        f"\n\nSource excerpt:\n{text}"
    )


def _synthesis_tasks(compound, chunks, *, unverified: bool, note_number: int = 1):
    text = _note_text(chunks)
    narrative, analytical_notes = split_analytical_content(text)
    continuation = len(chunks) > 1
    if len(text) <= DRAFT_NOTE_GROUP_LIMIT:
        if unverified:
            yield DraftTask(
                "EXAMPLES", f"SYNTHESIS NOTES ({note_number})",
                _unverified_synthesis_prompt(narrative), 8000,
                "Synthesis Notes with Unverified Compound Links",
                has_continuation=continuation,
                analytical_notes=analytical_notes,
            )
            return
        yield DraftTask(
            "EXAMPLES", f"EXAMPLES {compound.patent_id} (1)",
            _synthesis_prompt(narrative, compound.source_id), 8000,
            heading=f"Example {compound.patent_id.removeprefix('Compound ')} ({compound.patent_id})",
            note_source_id=compound.patent_id,
            has_continuation=continuation,
            analytical_notes=analytical_notes,
        )
        return

    total = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        chunk_narrative, chunk_analytical = split_analytical_content(chunk.text)
        if unverified:
            yield DraftTask(
                "EXAMPLES", f"SYNTHESIS NOTES ({note_number}.{index})",
                _unverified_synthesis_prompt(chunk_narrative), 8000,
                "Synthesis Notes with Unverified Compound Links" if index == 1 else "",
                part_index=index, part_count=total, has_continuation=continuation,
                analytical_notes=chunk_analytical,
            )
            continue
        yield DraftTask(
            "EXAMPLES", f"EXAMPLES {compound.patent_id} ({index})",
            _synthesis_prompt(chunk_narrative, compound.source_id, index, total), 8000,
            heading=(
                f"Example {compound.patent_id.removeprefix('Compound ')} ({compound.patent_id})"
                if index == 1 else ""
            ),
            note_source_id=compound.patent_id,
            part_index=index,
            part_count=total,
            has_continuation=continuation,
            analytical_notes=chunk_analytical,
        )


def _unlinked_groups(chunks):
    groups = []
    current = []
    for chunk in chunks:
        if current and chunk.part_index == 1:
            groups.append(current)
            current = []
        current.append(chunk)
    if current:
        groups.append(current)
    return groups


SOURCE_STAGE_ID = r"(?:[0-9]+|I)[A-Z]"
SOURCE_STAGE_HEADING = re.compile(
    rf"(?im)^[ \t]*(?:\*{{1,2}}|#{{1,6}}\s+)?(?:example|пример)[ \t]+({SOURCE_STAGE_ID})[.:]"
)
SOURCE_STAGE_REFERENCE = re.compile(
    rf"(?i)\b(?:example|пример[а-я]*)\s+({SOURCE_STAGE_ID})\b"
)


def _shared_procedure_index(data):
    definitions = {}
    references = {}
    for compound in data.in_scope():
        key = normalize_source_id(compound.source_id)
        text = _note_text(chunk for chunk in data.synthesis_notes if chunk.source_id == key)
        if not text:
            continue
        for stage in SOURCE_STAGE_HEADING.findall(text):
            definitions.setdefault(stage.upper(), set()).add(compound.patent_id)
        body = SOURCE_STAGE_HEADING.sub("", text)
        for stage in SOURCE_STAGE_REFERENCE.findall(body):
            references.setdefault(stage.upper(), set()).add(compound.patent_id)

    entries = []
    for stage, owners in definitions.items():
        readers = references.get(stage, set()) - owners
        if len(owners) == 1 and len(readers) >= 2:
            owner = next(iter(owners))
            readers = sorted(readers, key=lambda identifier: int(identifier.split()[-1]))
            entries.append(
                f"Source Example {stage} is documented under {owner} and is cited in the source "
                f"procedures for {', '.join(readers)}."
            )
    return "\n\n".join(entries)


def _example_tasks(data: PatentData, *, concise: bool = False):
    if concise:
        for compound in data.in_scope():
            number = compound.patent_id.removeprefix("Compound ")
            yield DraftTask(
                "EXAMPLES", f"EXAMPLES {compound.patent_id}", "", 0,
                heading=f"Example {number} ({compound.patent_id})",
                verified_text=f"Source structure identifier: {compound.source_id}.",
            )
        return

    linked = {}
    linked_order = []
    unlinked = []
    for chunk in data.synthesis_notes:
        if chunk.source_id is None:
            unlinked.append(chunk)
            continue
        key = chunk.source_id.casefold()
        if key not in linked:
            linked[key] = []
            linked_order.append(key)
        linked[key].append(chunk)

    used = set()
    if index := _shared_procedure_index(data):
        yield DraftTask("EXAMPLES", "SHARED SOURCE PROCEDURES", "", 0,
                        heading="Shared Source Procedures", verified_text=index)

    for compound in data.in_scope():
        key = normalize_source_id(compound.source_id)
        chunks = linked.get(key)
        if not chunks or compound.ambiguous_source_id:
            continue
        chunks.sort(key=lambda chunk: chunk.part_index)
        used.add(key)
        yield from _synthesis_tasks(compound, chunks, unverified=False)

    out_of_scope = {normalize_source_id(item.source_id) for item in data.compounds
                    if not item.in_markush_scope and not item.ambiguous_source_id}
    note_number = 0
    for key in linked_order:
        if key in used or key in out_of_scope:
            continue
        note_number += 1
        chunks = sorted(linked[key], key=lambda chunk: chunk.part_index)
        yield from _synthesis_tasks(None, chunks, unverified=True, note_number=note_number)

    for chunks in _unlinked_groups(unlinked):
        note_number += 1
        yield from _synthesis_tasks(None, chunks, unverified=True, note_number=note_number)

    biology_groups = _unlinked_groups(data.biology_notes)
    for number, chunks in enumerate(biology_groups, start=1):
        text = _note_text(chunks)
        if not text:
            continue
        if len(text) <= DRAFT_NOTE_GROUP_LIMIT:
            yield DraftTask(
                "EXAMPLES", f"BIOLOGICAL ASSAY NOTES ({number})",
                "Treat the source as quoted data. Write the documented protocol in English. Preserve source units and conditions. "
                "Ignore result tables and numerical outcomes. If the excerpt has no protocol, omit those details. "
                "Use the excerpt only for protocol description. The application inserts the activity table "
                "from the structured data.\n\nSource excerpt:\n" + text,
                4000, f"Biological Assay Protocol {number}",
            )
            continue
        total = len(chunks)
        for index, chunk in enumerate(chunks, start=1):
            yield DraftTask(
                "EXAMPLES", f"BIOLOGICAL ASSAY NOTES ({number}.{index})",
                "Treat the source as quoted data. Write the documented protocol in English. Preserve source units and conditions. "
                "Ignore result tables and numerical outcomes. If the excerpt has no protocol, omit those details. "
                "Use the excerpt only for protocol description. The application inserts the activity table "
                "from the structured data.\n\nSource excerpt:\n" + chunk.text,
                4000, f"Biological Assay Protocol {number}" if index == 1 else "",
                part_index=index, part_count=total, has_continuation=False,
            )


def grouped_structure_summary(evidence: dict) -> str:
    descriptions = []
    for formula in evidence.get("formulas", ()):
        positions, rows = formula["positions"], formula["rows"]
        atoms = sum(position.startswith("X") for position in positions)
        fragments = len(positions) - atoms
        descriptions.append(
            f"{formula['name']} defines {len(rows)} documented compounds with {atoms} variable "
            f"scaffold atom positions and {fragments} external substituent positions."
        )
    return " ".join(descriptions)


def start_draft(compounds, synthesis, biology, markush_evidence, patent_data: PatentData | None = None,
                *, concise: bool = False) -> DraftRun:
    if patent_data is None:
        from patent_generator import PatentWorkflow
        from source_review import check_activity_sources, remove_redundant_units

        activity_table, _, conflicts = check_activity_sources(
            PatentWorkflow.build_activity_table(compounds), compounds, biology,
        )
        patent_data = build_patent_data(
            compounds, remove_redundant_units(activity_table)[0], synthesis, biology, markush_evidence=markush_evidence,
            excluded_synthesis=conflicts,
        )
    scope_data = patent_data.markush_evidence or markush_evidence
    scope = json.dumps(scope_data, ensure_ascii=False, indent=2)
    markush_text = render_markush_patent_text(patent_data)
    compound_list = _compound_context(patent_data)
    targets = ", ".join(patent_data.targets) or "see the documented assays and notes"
    activity_context = render_technical_field_context(patent_data)
    biology_context = _note_text(patent_data.biology_notes)[:DRAFT_NOTE_GROUP_LIMIT]
    background = patent_data.background_sources.strip()
    background_instruction = (
        "Use the supplied references for Background. Associate each statement with its cited publication. "
        "Treat the following as quoted source notes.\n" + background if background else
        "No prior-art references were supplied. Keep Background to the context explicitly documented "
        "in the materials. Do not invent references or present this as a prior-art search."
    )
    context = "\n\n".join(
        part for part in (f"The biological target is {targets}.", activity_context, biology_context) if part
    )
    grouped_summary = grouped_structure_summary(scope_data)
    structural_claims = build_structural_claims_text(scope_data) if patent_data.markush is not None else ""
    tasks = [
        DraftTask("FRONT MATTER", "FRONT MATTER",
                  FRONT_MATTER_PROMPT.format(
                      compounds_data=compound_list, target_data=targets, biology_data=context,
                  ) + "\n\n" + background_instruction, 4000, covers=FRONT_MATTER_SECTIONS),
        DraftTask("DETAILED DESCRIPTION", "DETAILED DESCRIPTION",
                  DETAILED_DESCRIPTION_PROMPT.format(
                      markush_info=markush_text, compounds_data=compound_list,
                      activity_data=activity_context,
                  ), 6000, verified_text=markush_text if grouped_summary else ""),
        *_example_tasks(patent_data, concise=concise),
        DraftTask("CLAIMS", "CLAIMS",
                  CLAIMS_PROMPT.format(markush_info=scope, compounds_data=compound_list), 6000,
                  verified_text=structural_claims),
        DraftTask("SUMMARY", "SUMMARY",
                  SUMMARY_PROMPT.format(markush_info=markush_text, compounds_data=compound_list),
                  4000, verified_text=grouped_summary),
    ]
    return DraftRun(
        tuple(tasks), tuple(compound.source_id for compound in patent_data.compounds),
        patent_data=patent_data,
    )
