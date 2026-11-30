from dataclasses import dataclass, field
import json
import logging
import re

from document_language import clean_section_text, prepare_english_document
from llm_service import TruncatedResponseError, YandexServiceError
from patent_claims import build_claims_text, parse_claims_text
from patent_data import (
    PatentData,
    build_patent_data,
    render_compound_measurements,
    render_detailed_activity,
    render_example_activity,
    render_summary_activity,
    render_technical_field_context,
    remove_unsupported_disclaimers,
)
from prompts import BACKGROUND_PROMPT, CLAIMS_PROMPT, SUMMARY_PROMPT, SYSTEM_PATENT_EXPERT, TECHNICAL_FIELD_PROMPT


logger = logging.getLogger("ai_assistant.draft")
SUMMARY_WORD_LIMIT = 200
NOTE_LIMIT = 6000
SYNTHESIS_HEADING = re.compile(r"(?im)^[ \t]*(?:соединение|compound|пример|example)[ \t]+([^\s:.]+)[.:]?[ \t]*$")
SECTION_ORDER = ("TECHNICAL FIELD", "BACKGROUND", "SUMMARY", "DETAILED DESCRIPTION", "EXAMPLES", "CLAIMS")


@dataclass(frozen=True)
class DraftTask:
    section: str
    label: str
    prompt: str
    limit: int
    heading: str = ""


@dataclass
class DraftRun:
    tasks: tuple[DraftTask, ...]
    source_ids: tuple[str, ...]
    raw: dict[str, str] = field(default_factory=dict)
    finished: dict[str, str] = field(default_factory=dict)
    error: str = ""
    patent_data: PatentData | None = None
    translated_table: tuple[list[str], list[list[str]]] | None = None

    @property
    def complete(self) -> bool:
        return len(self.finished) == len(self.tasks)

    def sections(self) -> dict[str, str]:
        paragraphs = {}
        for task in self.tasks:
            if task.label in self.finished:
                content = self.finished[task.label]
                if task.heading:
                    content = f"{task.heading}\n\n{content}"
                paragraphs.setdefault(task.section, []).append(content)
        if self.patent_data:
            activity = render_example_activity(self.patent_data)
            if activity:
                paragraphs.setdefault("EXAMPLES", []).append(activity)
        if self.complete:
            paragraphs.setdefault("EXAMPLES", [])
        return {section: "\n\n".join(paragraphs[section]) for section in SECTION_ORDER if section in paragraphs}

    def advance(self, service, progress) -> None:
        self.error = ""
        try:
            self._prepare_table(service, progress)
        except (YandexServiceError, ValueError) as error:
            self.error = f"Таблица измерений: {error}"
            return
        for task in self.tasks:
            if task.label in self.finished:
                continue
            try:
                if task.label not in self.raw:
                    self.raw[task.label] = _request(service, task, task.prompt, progress)
                text = self._prepare(service, task, self.raw[task.label], progress)
                if task.section == "SUMMARY" and len(text.split()) > SUMMARY_WORD_LIMIT:
                    logger.warning("%s: finish_reason=stop; too_long=%d words", task.label, len(text.split()))
                    progress("Summary превышает 200 слов. Повторяю только этот раздел.")
                    self.raw.pop(task.label)
                    shorter = task.prompt + (
                        "\n\nRewrite the section in at most 110 words. "
                        "Retain only the source-supported facts and the reference to Formula (I). "
                        "Do not summarize numerical assay results; they are inserted separately."
                    )
                    self.raw[task.label] = _request(service, task, shorter, progress)
                    text = self._prepare(service, task, self.raw[task.label], progress)
                    if len(text.split()) > SUMMARY_WORD_LIMIT:
                        number_of_words = len(text.split())
                        logger.warning("%s: finish_reason=stop; too_long=%d words after retry",
                                       task.label, number_of_words)
                        self.raw.pop(task.label)
                        raise ValueError(f"Summary содержит {number_of_words} слов. Максимум — 200.")
                self.finished[task.label] = text
            except (YandexServiceError, ValueError) as error:
                self.error = f"{task.label}: {error}"
                return

    def _prepare_table(self, service, progress) -> None:
        if self.translated_table is not None:
            return
        table = self.patent_data.activity_table if self.patent_data else ([], [])
        _, self.translated_table = prepare_english_document(
            service, {}, table, self.source_ids, progress_callback=progress,
        )

    def _prepare(self, service, task, text, progress) -> str:
        draft, table = prepare_english_document(
            service, {task.section: text}, self.translated_table or ([], []),
            self.source_ids, progress_callback=progress,
        )
        self.translated_table = table
        text = draft[task.section]
        if task.section in {"TECHNICAL FIELD", "SUMMARY"}:
            text = remove_unsupported_disclaimers(text)
        if task.section == "TECHNICAL FIELD" and self.patent_data:
            missing = [target for target in self.patent_data.targets if not _mentions(text, target)]
            if missing:
                text = "\n\n".join(part for part in (
                    text,
                    f"The invention relates to compounds active against {', '.join(missing)}.",
                ) if part.strip())
        if task.section == "SUMMARY" and self.patent_data:
            activity = render_summary_activity(self.patent_data)
            text = "\n\n".join(part for part in (text, activity) if part.strip())
        if task.section == "DETAILED DESCRIPTION" and self.patent_data:
            activity = render_detailed_activity(self.patent_data)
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


def _request(service, task, prompt, progress) -> str:
    generate = service.generate_json if task.section == "CLAIMS" else service.complete
    progress(f"Генерация {task.label}…")
    try:
        result = generate(SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=task.limit, task=task.label)
    except TruncatedResponseError:
        logger.warning("%s: finish_reason=length; retry_limit=%d", task.label, task.limit * 2)
        progress(f"{task.label}: ответ обрезался. Повторяю этот этап с большим лимитом.")
        result = generate(SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=task.limit * 2, task=task.label)
    if task.section == "CLAIMS":
        return build_claims_text(result)
    return clean_section_text(task.section, result)


def _mentions(text: str, value: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.IGNORECASE))


def _note_parts(text: str):
    """Keep every source character and prefer whole paragraphs in each request."""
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


def _split_synthesis(synthesis: str):
    headings = list(SYNTHESIS_HEADING.finditer(synthesis))
    if not headings:
        return {}, [synthesis] if synthesis.strip() else []
    records = {}
    repeated = set()
    unlinked = [synthesis[:headings[0].start()].strip()]
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(synthesis)
        note = synthesis[heading.start():end].strip()
        key = heading[1].casefold()
        if key in records:
            unlinked.append(records.pop(key))
            repeated.add(key)
        if key in repeated:
            unlinked.append(note)
        else:
            records[key] = note
    return records, unlinked


def _compound_context(data: PatentData) -> str:
    return json.dumps(
        [
            {
                "patent_id": compound.patent_id,
                "original_id": compound.source_id,
                "smiles": compound.smiles,
                "formula": compound.formula,
                "measurements": render_compound_measurements(compound),
            }
            for compound in data.in_scope()
        ],
        ensure_ascii=False,
    )


def _example_tasks(data: PatentData):
    notes, unlinked = _split_synthesis(data.synthesis)
    for compound in data.in_scope():
        compound_id = compound.patent_id
        original_id = compound.source_id
        if compound.ambiguous_source_id:
            continue
        note = notes.pop(original_id.casefold(), "")
        for index, part in enumerate(_note_parts(note), start=1):
            prompt = (
                "Write one concise English example fragment using only the source excerpt. "
                "Retain reported quantities and units. Do not invent reagents, results or procedures. "
                "The application inserts headings and experimental measurements separately. "
                f"Source identifier: {original_id}.\n\nSource excerpt:\n{part}"
            )
            yield DraftTask(
                "EXAMPLES", f"EXAMPLES {compound_id} ({index})", prompt, 4000,
                heading=f"Example {compound_id.removeprefix('Compound ')} ({compound_id})" if index == 1 else "",
            )
    for number, note in enumerate([*unlinked, *notes.values()], start=1):
        for index, part in enumerate(_note_parts(note), start=1):
            yield DraftTask(
                "EXAMPLES", f"SYNTHESIS NOTES ({number}.{index})",
                "Summarize the excerpt in English. Preserve source labels, values and units. "
                "The correspondence to the SDF is unverified. Do not associate it with any output compound."
                f"\n\nSource excerpt:\n{part}", 4000,
                "Synthesis Notes with Unverified Compound Links" if index == 1 else "",
            )
    for index, part in enumerate(_note_parts(data.biology), start=1):
        yield DraftTask(
            "EXAMPLES", f"BIOLOGICAL ASSAY NOTES ({index})",
            "Summarize the documented assay in English. Preserve source units and conditions. "
            "Use the excerpt only for protocol description. The application inserts the activity table "
            "from the structured data.\n\nSource excerpt:\n" + part,
            4000, "Biological Assay Protocols" if index == 1 else "",
        )


def start_draft(compounds, synthesis, biology, markush_evidence, patent_data: PatentData | None = None) -> DraftRun:
    if patent_data is None:
        from patent_generator import PatentWorkflow

        activity_table = PatentWorkflow.build_activity_table(compounds)
        patent_data = build_patent_data(
            compounds, activity_table, synthesis, biology, markush_evidence=markush_evidence,
        )
    scope_data = patent_data.markush_evidence or markush_evidence
    scope = json.dumps(scope_data, ensure_ascii=False, indent=2)
    compound_list = _compound_context(patent_data)
    targets = ", ".join(patent_data.targets) or "the target named in the supplied assay data"
    activity_context = render_technical_field_context(patent_data)
    biology_context = next(_note_parts(biology), "")
    context = "\n\n".join(
        part for part in (f"The biological target is {targets}.", activity_context, biology_context) if part
    )
    tasks = [
        DraftTask("TECHNICAL FIELD", "TECHNICAL FIELD",
                  TECHNICAL_FIELD_PROMPT.format(
                      compounds_data=compound_list, target_data=targets, biology_data=context,
                  ), 1000),
        DraftTask("BACKGROUND", "BACKGROUND",
                  BACKGROUND_PROMPT.format(biology_data=context) +
                  "\nOnly use facts explicitly present. Omit unsupported prior-art or clinical claims.", 2000),
        DraftTask("SUMMARY", "SUMMARY",
                  SUMMARY_PROMPT.format(markush_info=scope, compounds_data=compound_list) +
                  "\nThe application inserts a separate activity paragraph with exact counts and ranges. "
                  "Do not state that activity data are missing and do not add a new measurement.", 4000),
        DraftTask("DETAILED DESCRIPTION", "DETAILED DESCRIPTION",
                  "Describe the verified Formula (I) using only the supplied report. Respect the selected scope. "
                  "Do not add chemical groups, pharmaceutical forms, therapeutic uses or independent "
                  "combinations beyond the selected rule. The application inserts the diagram, exact "
                  "combinations and the Biological Activity subsection."
                  f"\n\nVerified report:\n{scope}", 6000),
        *_example_tasks(patent_data),
        DraftTask("CLAIMS", "CLAIMS",
                  CLAIMS_PROMPT.format(markush_info=scope, compounds_data=compound_list), 6000),
    ]
    return DraftRun(
        tuple(tasks), tuple(compound.source_id for compound in patent_data.compounds),
        patent_data=patent_data,
    )
