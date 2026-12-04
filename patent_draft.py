from dataclasses import dataclass, field, replace
import json
import logging
import re
from time import perf_counter

from document_language import (
    FragmentTranslationError, RequestBudget, clean_section_text,
    _contains_russian, _join_translation_parts, _literal_identifier_pattern,
    _split_translation_parts, prepare_english_document, verify_edited_source_translation,
)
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
    remove_unsupported_disclaimers,
    unsupported_disclaimers,
)
from patent_validation import build_validation
from parser import normalize_source_id
from translation_store import TranslationStore, stable_hash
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
    covers: tuple[str, ...] = ()
    verified_text: str = ""
    source_synthesis: bool = False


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
    translated_controls: tuple[list[str], list[list[str]]] | None = None
    paragraph_translations: dict[str, dict[str, str]] = field(default_factory=dict)
    translation_memory: dict[str, str] = field(default_factory=dict)
    translation_issue: tuple[str, FragmentTranslationError] | None = None
    store: TranslationStore | None = field(default=None, repr=False, compare=False)
    checkpoint_signature: str = ""
    checkpoint_base: str = ""
    max_workers: int = 1
    translation_batch_chars: int = 2400
    max_translation_requests: int = 80
    max_split_depth: int = 4
    max_batch_attempts: int = 20
    transient_retries: int = 2
    _active_budget: RequestBudget | None = field(default=None, repr=False)
    _last_cache_hits: int = field(default=0, repr=False)

    @property
    def complete(self) -> bool:
        return len(self.finished) == len(self.tasks)

    @property
    def needs_table_preparation(self) -> bool:
        return self.translated_table is None or (
            bool(getattr(self.patent_data, "control_activity", ([], []))[1])
            and getattr(self, "translated_controls", None) is None
        )

    def text_health(self, sections: dict[str, str] | None = None):
        return analyze_section_overlap(self.sections() if sections is None else sections)

    def diagnostic_rows(self) -> list[dict[str, object]]:
        return [diagnostic.to_row() for diagnostic in getattr(self, "diagnostics", ())]

    def request_rows(self) -> list[dict[str, object]]:
        return [
            {"Этап": diagnostic.label, "Назначение": event.get("task", "—"),
             "Модель": event.get("model", "—"), "Время, с": event.get("elapsed_seconds", "—"),
             "Ожидание, с": event.get("wait_seconds", "—"),
             "Завершение": event.get("finish_reason", event.get("reason", "—")),
             "Вход": event.get("prompt_tokens") if event.get("prompt_tokens") is not None else "н/д",
             "Выход": event.get("completion_tokens") if event.get("completion_tokens") is not None else "н/д",
             "Рассуждение": event.get("reasoning_tokens") if event.get("reasoning_tokens") is not None else "н/д"}
            for diagnostic in self.diagnostics for event in diagnostic.events
        ]

    def attach_storage(self, store: TranslationStore, signature: str, *,
                       base_signature: str = "", restore: bool = False) -> bool:
        self.store = store
        self.checkpoint_signature = signature
        self.checkpoint_base = base_signature
        if not restore:
            return False
        saved = store.load_checkpoint(signature)
        exact = saved is not None
        if not exact and base_signature:
            saved = store.load_checkpoint("__latest__")
            if not isinstance(saved, dict) or saved.get("base_signature") != base_signature:
                return False
        if not isinstance(saved, dict):
            return False
        labels = {task.label for task in self.tasks}
        finished, raw = saved.get("finished"), saved.get("raw")
        if not isinstance(finished, dict) or not isinstance(raw, dict):
            return False
        if set(finished) - labels or set(raw) - labels:
            return False
        task_hashes = {task.label: stable_hash(task) for task in self.tasks}
        saved_hashes = saved.get("task_hashes", {})
        compatible = labels if exact else {
            label for label in labels if saved_hashes.get(label) == task_hashes[label]
        }
        if "DETAILED DESCRIPTION" not in compatible or "CLAIMS" not in compatible:
            compatible.discard("SUMMARY")
        self.finished = {label: value for label, value in finished.items() if label in compatible}
        self.raw = {label: value for label, value in raw.items() if label in compatible}
        self.translated_table = saved.get("translated_table")
        self.translated_controls = saved.get("translated_controls")
        self.paragraph_translations = {
            label: values for label, values in (saved.get("paragraph_translations") or {}).items()
            if label in compatible
        }
        self.translation_memory = saved.get("translation_memory") or {} if exact else {}
        self.error = ""
        return True

    def _checkpoint(self) -> None:
        if self.store is None or not self.checkpoint_signature:
            return
        payload = {
            "finished": self.finished, "raw": self.raw,
            "translated_table": self.translated_table,
            "translated_controls": self.translated_controls,
            "paragraph_translations": self.paragraph_translations,
            "translation_memory": self.translation_memory,
            "task_hashes": {task.label: stable_hash(task) for task in self.tasks},
            "base_signature": self.checkpoint_base,
        }
        self.store.save_checkpoint(self.checkpoint_signature, payload)
        if self.checkpoint_base:
            self.store.save_checkpoint("__latest__", payload)

    def accept_edited_paragraph(self, candidate: str) -> None:
        issue = getattr(self, "translation_issue", None)
        if not issue or issue[0] not in self.paragraph_translations:
            raise ValueError("Нет незавершённого абзаца синтеза для исправления.")
        label, fragment = issue
        candidate = verify_edited_source_translation(fragment.source, candidate, self.source_ids)
        guard = getattr(self.patent_data, "disclosure_guard", None)
        if guard:
            guard.validate({"EXAMPLES": candidate})
        self.paragraph_translations[label][fragment.source] = candidate
        self.translation_memory[fragment.source] = candidate
        self.translation_issue = None
        self.error = ""
        self._checkpoint()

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
        self._active_budget = RequestBudget(self.max_translation_requests)

        def stage_progress(label):
            stage = f"Сохранено {len(self.finished)} из {len(self.tasks)} этапов · {label}"
            progress(stage)

            def report(operation):
                progress(f"{stage} · {operation}")

            return report

        if self.needs_table_preparation:
            _reset_service_usage(service)
            started = perf_counter()
            status, validation = "error", "не выполнена"
            try:
                self._prepare_table(service, stage_progress("Подготовка таблицы измерений"))
                self._checkpoint()
                status, validation = "ok", self._validation_status()
            except (YandexServiceError, ValueError) as error:
                if isinstance(error, (InvalidJSONResponseError, ValueError)):
                    validation = "ошибка проверки ответа"
                self.error = f"Таблица измерений: {error}"
            finally:
                self._record_diagnostic(service, started, status, validation)
            if status == "error":
                return
        source_group_done = False
        for task in self.tasks:
            if task.label in self.finished:
                continue
            if (self.max_workers > 1 and callable(getattr(service, "fork", None))
                    and task.section == "EXAMPLES" and task.verified_text):
                if not source_group_done:
                    self._advance_source_group(
                        service, lambda operation: progress(
                            f"Сохранено {len(self.finished)} из {len(self.tasks)} этапов · EXAMPLES · {operation}"
                        ),
                    )
                    source_group_done = True
                    if self.error:
                        return
                continue
            _reset_service_usage(service)
            started = perf_counter()
            status, validation = "error", "не выполнена"
            response = self.raw.get(task.label)
            try:
                report = stage_progress(task.label)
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
                        task.verified_text or _request(service, task, prompt, report)
                    )
                text = self._prepare(service, task, response, report)
                guard = getattr(self.patent_data, "disclosure_guard", None)
                if guard:
                    try:
                        guard.validate(text if isinstance(text, dict) else {task.section: text})
                    except ValueError:
                        if not task.verified_text:
                            self.raw.pop(task.label, None)
                        raise
                self.finished[task.label] = text
                self._checkpoint()
                if getattr(self, "translation_issue", None) and self.translation_issue[0] == task.label:
                    self.translation_issue = None
                status, validation = "ok", self._validation_status(task)
            except (YandexServiceError, ValueError) as error:
                if isinstance(error, FragmentTranslationError):
                    self.translation_issue = task.label, error
                if isinstance(error, (FragmentTranslationError, InvalidJSONResponseError, ValueError)):
                    validation = "ошибка проверки ответа"
                detail = str(error).removeprefix(f"{task.label}. ")
                self.error = f"{task.label}: {detail}"
            finally:
                self._record_diagnostic(service, started, status, validation, task, response)
            if status == "error":
                return

    def _advance_source_group(self, service, progress) -> None:
        """Translate unique verified source fragments concurrently, then commit in source order."""
        tasks = [task for task in self.tasks if task.section == "EXAMPLES" and task.verified_text
                 and task.label not in self.finished]
        if not tasks:
            return
        _reset_service_usage(service)
        started = perf_counter()
        status = "error"
        draft = {task.label: (task.verified_text if task.source_synthesis else
                              clean_section_text(task.section, task.verified_text)) for task in tasks}
        for task in tasks:
            self.raw.setdefault(task.label, task.verified_text)
        issue = getattr(self, "translation_issue", None)
        retry_source = issue[1].source if issue and issue[0] in draft else None
        problem = None
        try:
            translated, table = _translate_document(
                service, draft, self.translated_table or ([], []), self.source_ids,
                progress_callback=progress, clean_sections=False, protected=True,
                accepted=self.translation_memory, reuse=self.translation_memory,
                retry_source=retry_source, store=self.store, max_workers=self.max_workers,
                batch_chars=self.translation_batch_chars,
                on_verified=self._checkpoint, request_budget=self._active_budget,
                max_split_depth=self.max_split_depth, max_attempts=self.max_batch_attempts,
                transient_retries=self.transient_retries,
                verified_validator=(lambda value: self.patent_data.disclosure_guard.validate({"EXAMPLES": value}))
                if self.patent_data and self.patent_data.disclosure_guard else None,
            )
            self.translated_table = table
        except (YandexServiceError, ValueError) as error:
            problem = error
            translated = {}
        identifiers = set(self.source_ids)
        id_pattern = _literal_identifier_pattern(identifiers)
        for task in tasks:
            parts, separators = _split_translation_parts(
                draft[task.label], True, min(self.translation_batch_chars, 1600),
            )
            self.paragraph_translations[task.label] = {
                part: self.translation_memory[part] for part in parts if part in self.translation_memory
            }
            if any(_contains_russian(part, id_pattern) and part not in self.translation_memory
                   for part in parts):
                continue
            text = translated.get(task.label) or _join_translation_parts(parts, separators, self.translation_memory)
            guard = getattr(self.patent_data, "disclosure_guard", None)
            try:
                if not text.strip():
                    raise ValueError("Пустой перевод исходного примера.")
                if guard:
                    guard.validate({"EXAMPLES": text})
            except ValueError as error:
                problem = problem or error
                continue
            self.finished[task.label] = text
            self._checkpoint()
            progress(f"проверен {task.label}")
        if problem:
            if isinstance(problem, FragmentTranslationError):
                source_label = next((task.label for task in tasks if problem.source in draft[task.label]),
                                    tasks[0].label)
                self.translation_issue = source_label, problem
                self.error = f"{source_label}: {problem}"
            else:
                self.error = f"EXAMPLES: {problem}"
        elif all(task.label in self.finished for task in tasks):
            status = "ok"
            self.translation_issue = None
        else:
            self.error = "EXAMPLES: Некоторые исходные фрагменты не получили проверенный перевод."
        self._record_diagnostic(service, started, status, "ok" if status == "ok" else "ошибка проверки ответа",
                                label_override="Перевод исходных примеров", section_override="EXAMPLES")

    def _record_diagnostic(self, service, started, status, validation, task=None, response=None,
                           label_override=None, section_override=None) -> None:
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
            label=label_override or (task.label if task else "Подготовка таблицы измерений"),
            section=section_override or (task.section if task else ""),
            duration_seconds=duration,
            usage=_service_usage(service),
            split=split,
            split_ok=split_ok,
            validation=validation,
            status=status,
            json_result=json_result,
            cache_hits=max(0, (self.store.hits if self.store else 0) - self._last_cache_hits),
            events=tuple(getattr(service, "request_events", lambda: ())()),
        )
        self._last_cache_hits = self.store.hits if self.store else 0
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
        if self.translated_table is None:
            table = self.patent_data.activity_table if self.patent_data else ([], [])
            _, self.translated_table = _translate_document(
                service, {}, table, self.source_ids, progress_callback=progress,
                request_budget=self._active_budget,
            )
        if getattr(self, "translated_controls", None) is None:
            table = getattr(self.patent_data, "control_activity", ([], []))
            _, self.translated_controls = _translate_document(
                service, {}, table, self.source_ids, progress_callback=progress,
                request_budget=self._active_budget,
            )

    def _prepare(self, service, task, text, progress) -> str | dict[str, str]:
        if task.covers:
            return self._prepare_front_matter(service, task, text, progress)
        if not task.source_synthesis:
            text = clean_section_text(task.section, text)
        if task.section == "TECHNICAL FIELD":
            text = self._with_technical_targets(text)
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
        source_translation = task.section == "EXAMPLES" and bool(task.verified_text)
        if source_translation and not hasattr(self, "paragraph_translations"):
            self.paragraph_translations = {}
        accepted = self.paragraph_translations.setdefault(task.label, {}) if source_translation else None
        if source_translation and not hasattr(self, "translation_memory"):
            self.translation_memory = {}
        issue = getattr(self, "translation_issue", None)
        retry_source = issue[1].source if issue and issue[0] == task.label else None
        draft, self.translated_table = _translate_document(
            service, {task.section: text}, self.translated_table or ([], []),
            self.source_ids, progress_callback=progress, clean_sections=False, protected=source_translation,
            accepted=accepted, retry_source=retry_source,
            reuse=self.translation_memory if source_translation else None,
            store=self.store if source_translation else None,
            max_workers=self.max_workers if source_translation else 1,
            batch_chars=self.translation_batch_chars if source_translation else None,
            on_verified=self._checkpoint if source_translation else None,
            verified_validator=(lambda value: self.patent_data.disclosure_guard.validate({"EXAMPLES": value}))
            if source_translation and self.patent_data and self.patent_data.disclosure_guard else None,
            request_budget=self._active_budget,
            max_split_depth=self.max_split_depth,
            max_attempts=self.max_batch_attempts,
            transient_retries=self.transient_retries,
        )
        text = draft[task.section]
        if task.section in {"TECHNICAL FIELD", "SUMMARY"}:
            text = remove_unsupported_disclaimers(text, self.patent_data)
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
        technical = parts["TECHNICAL FIELD"]
        if unsupported_disclaimers(technical, self.patent_data):
            technical = remove_unsupported_disclaimers(technical, self.patent_data)
        parts = {**parts, "TECHNICAL FIELD": self._with_technical_targets(technical)}
        draft, self.translated_table = _translate_document(
            service, parts, self.translated_table or ([], []), self.source_ids,
            progress_callback=progress, clean_sections=False,
            request_budget=self._active_budget,
        )
        technical = draft["TECHNICAL FIELD"]
        if unsupported_disclaimers(technical, self.patent_data):
            technical = remove_unsupported_disclaimers(technical, self.patent_data)
        draft["TECHNICAL FIELD"] = technical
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


def _translate_document(service, *args, **kwargs):
    select = getattr(service, "for_translation", None)
    translator = select() if callable(select) else service
    try:
        return prepare_english_document(translator, *args, **kwargs)
    finally:
        if translator is not service:
            merge = getattr(service, "merge_usage", None)
            if callable(merge):
                merge(translator)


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
        retries=value("retries") or 0,
    )


def _request(service, task, prompt, progress) -> str | dict[str, str]:
    json_task = task.section in {"CLAIMS", "FRONT MATTER"}
    generate = service.generate_json if json_task else service.complete
    if task.section == "FRONT MATTER":
        generate = getattr(service, "generate_strict_json", generate)
    progress("Формирование раздела")
    try:
        result = generate(
            SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=task.limit, task=task.label,
        )
    except TruncatedResponseError:
        logger.warning("%s: finish_reason=length; retry_limit=%d", task.label, task.limit * 2)
        note = getattr(service, "record_retry", None)
        if callable(note):
            note("token_limit_section")
        progress("Повтор запроса после усечённого ответа")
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
                **({"original_id": compound.source_id} if data.include_source_ids else {}),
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


def _synthesis_tasks(compound, chunks, *, unverified: bool, note_number: int = 1):
    """Translate source paragraphs in their original order, including mixed analytical records."""
    text = _note_text(chunks)
    parts = [text] if len(text) <= DRAFT_NOTE_GROUP_LIMIT else [chunk.text for chunk in chunks]
    if unverified:
        label = f"SYNTHESIS NOTES ({note_number}"
        heading = "Synthesis Notes with Unverified Compound Links"
        patent_id = None
    else:
        patent_id = compound.patent_id
        label = f"EXAMPLES {patent_id} ("
        heading = f"Example {patent_id.removeprefix('Compound ')} ({patent_id})"
    for index, part in enumerate(parts, start=1):
        suffix = (f".{index}" if len(parts) > 1 else "") if unverified else str(index)
        yield DraftTask(
            "EXAMPLES", f"{label}{suffix})", "", 0,
            heading=heading if index == 1 else "", note_source_id=patent_id,
            part_index=index, part_count=len(parts), has_continuation=len(chunks) > 1,
            verified_text=part, source_synthesis=True,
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
        parts = [text] if len(text) <= DRAFT_NOTE_GROUP_LIMIT else [chunk.text for chunk in chunks]
        for index, part in enumerate(parts, start=1):
            yield DraftTask(
                "EXAMPLES", f"BIOLOGICAL ASSAY NOTES ({number}.{index})",
                "", 0, f"Biological Assay Protocol {number}" if index == 1 else "",
                part_index=index, part_count=len(parts), verified_text=part,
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
    records = tuple(getattr(patent_data.markush, "records", ()))
    if records:
        from patent_formula_integration import confirmed_records, description, claims, summary
        records = confirmed_records(patent_data.markush, patent_data.compounds)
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
    grouped_summary = summary(records) if records else grouped_structure_summary(scope_data)
    claim_evidence = scope_data if patent_data.include_claim_subfamilies else {
        **scope_data, "structural_subfamilies": (),
    }
    structural_claims = (claims(records) if records else
                         build_structural_claims_text(claim_evidence) if patent_data.markush is not None else "")
    if records:
        markush_text = description(records)
    directions = patent_data.drafting_instructions.strip()
    claim_directions = patent_data.claim_instructions.strip()
    examples = tuple(_example_tasks(patent_data, concise=concise))
    if not examples and patent_data.disclosure_guard is not None:
        examples = (DraftTask("EXAMPLES", "EXAMPLES", "", 0,
                              verified_text="The structures of the disclosed compounds are provided below."),)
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
        *examples,
        DraftTask("CLAIMS", "CLAIMS",
                  CLAIMS_PROMPT.format(markush_info=scope, compounds_data=compound_list), 6000,
                  verified_text=structural_claims),
        DraftTask("SUMMARY", "SUMMARY",
                  SUMMARY_PROMPT.format(markush_info=markush_text, compounds_data=compound_list),
                  4000, verified_text=grouped_summary),
    ]
    if directions or claim_directions:
        tasks = [
            replace(task, prompt=task.prompt + "\n\nConfirmed drafting preferences, subject to the supplied evidence:\n"
                    + "\n".join(filter(None, (directions, claim_directions if task.section == "CLAIMS" else ""))))
            if task.prompt and not task.verified_text and (directions or task.section == "CLAIMS") else task
            for task in tasks
        ]
    return DraftRun(
        tuple(tasks), tuple(compound.source_id for compound in patent_data.compounds),
        patent_data=patent_data,
    )
