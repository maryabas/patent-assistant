import json
import re
from pathlib import Path
from threading import Lock, get_ident
from threading import RLock
from time import sleep
from types import SimpleNamespace

import pytest
from docx import Document

from document_language import (_join_translation_parts, _split_translation_parts,
                               RequestBudget, prepare_english_document)
from llm_service import (TransientYandexServiceError, TruncatedResponseError,
                         YandexQwenService, _empty_usage)
from patent_diagnostics import StageDiagnostic, StageUsage
from patent_draft import DraftRun, DraftTask
from translation_store import TranslationStore


def _english_payload(prompt):
    return {key: re.sub(r"[\u0400-\u052f]+", "word", value)
            for key, value in json.loads(prompt).items()}


def test_translation_cache_survives_reopen_and_is_project_scoped(tmp_path):
    class Fake:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            return _english_payload(prompt)

    path = tmp_path / "private.sqlite3"
    source = "Промыли 15 мл."
    first = TranslationStore(path, "project-a")
    service = Fake()
    initial, _ = prepare_english_document(service, {"EXAMPLES": source}, ([], []), (),
                                          protected=True, store=first)
    assert service.calls == 1
    first.close()

    reopened = TranslationStore(path, "project-a")
    service = Fake()
    cached, _ = prepare_english_document(service, {"EXAMPLES": source}, ([], []), (),
                                         protected=True, store=reopened)
    assert cached == initial and service.calls == 0 and reopened.hits == 1
    reopened.close()

    other = TranslationStore(path, "project-b")
    service = Fake()
    prepare_english_document(service, {"EXAMPLES": source}, ([], []), (),
                             protected=True, store=other)
    assert service.calls == 1 and other.hits == 0
    other.close()


def test_checkpoint_restores_only_unfinished_task(tmp_path):
    class FailsSecond:
        def __init__(self):
            self.calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            if self.calls >= 2:
                raise TransientYandexServiceError("temporary", retry_after=0)
            return _english_payload(prompt)

    tasks = (
        DraftTask("EXAMPLES", "first", "", 0, verified_text="Промыли 15 мл."),
        DraftTask("EXAMPLES", "second", "", 0, verified_text="Добавили 2 г."),
    )
    store = TranslationStore(tmp_path / "draft.sqlite3", "project")
    run = DraftRun(tasks, ())
    run.attach_storage(store, "same-input")
    failing = FailsSecond()
    run.advance(failing, lambda _: None)
    assert len(run.finished) == 1 and run.error
    assert store.load_checkpoint("same-input")["finished"] == run.finished

    restored = DraftRun(tasks, ())
    assert restored.attach_storage(store, "same-input", restore=True)
    class Working:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            return _english_payload(prompt)

    service = Working()
    restored.advance(service, lambda _: None)
    assert restored.complete and not restored.error
    assert service.calls == 1
    store.close()


def test_changed_source_restores_unaffected_tasks(tmp_path):
    class Fake:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            return _english_payload(prompt)

    store = TranslationStore(tmp_path / "project.sqlite3", "project")
    old_tasks = (
        DraftTask("EXAMPLES", "first", "", 0, verified_text="Промыли 15 мл."),
        DraftTask("EXAMPLES", "second", "", 0, verified_text="Добавили 2 г."),
    )
    first = DraftRun(old_tasks, ())
    first.attach_storage(store, "old", base_signature="same-project")
    first.advance(Fake(), lambda _: None)
    assert first.complete

    revised_tasks = (old_tasks[0], DraftTask("EXAMPLES", "second", "", 0,
                                              verified_text="Добавили 3 г."))
    revised = DraftRun(revised_tasks, ())
    assert revised.attach_storage(store, "new", base_signature="same-project", restore=True)
    assert list(revised.finished) == ["first"]
    service = Fake()
    revised.advance(service, lambda _: None)
    assert revised.complete and service.calls == 1
    store.close()


@pytest.mark.parametrize("workers", (1, 2, 4))
def test_parallel_translation_preserves_order_and_main_thread_progress(workers):
    shared = {"active": 0, "peak": 0, "lock": Lock()}

    class Fake:
        def fork(self):
            return self

        def generate_json(self, system, prompt, **kwargs):
            with shared["lock"]:
                shared["active"] += 1
                shared["peak"] = max(shared["peak"], shared["active"])
            try:
                sleep(0.01 if "Добавили" in prompt else 0.02)
                return _english_payload(prompt)
            finally:
                with shared["lock"]:
                    shared["active"] -= 1

    source = "Промыли 1 мл.\n\nДобавили 2 г.\n\nВыделили 3 мг.\n\nНагрели 4 ч."
    owner = get_ident()
    progress_threads = []
    translated, _ = prepare_english_document(
        Fake(), {"EXAMPLES": source}, ([], []), (), protected=True,
        batch_chars=18, max_workers=workers,
        progress_callback=lambda _: progress_threads.append(get_ident()),
    )
    assert translated["EXAMPLES"].count("word") == 4
    assert translated["EXAMPLES"].find("1 mL") < translated["EXAMPLES"].find("2 g")
    assert translated["EXAMPLES"].find("2 g") < translated["EXAMPLES"].find("3 mg")
    assert set(progress_threads) == {owner}
    assert 1 <= shared["peak"] <= workers


def test_independent_examples_translate_in_one_deduplicated_parallel_pass():
    shared = {"active": 0, "peak": 0, "calls": 0, "lock": Lock()}

    class Fake:
        def fork(self):
            return Fake()

        def generate_json(self, system, prompt, **kwargs):
            with shared["lock"]:
                shared["active"] += 1
                shared["calls"] += 1
                shared["peak"] = max(shared["peak"], shared["active"])
            try:
                sleep(0.02)
                return _english_payload(prompt)
            finally:
                with shared["lock"]:
                    shared["active"] -= 1

    first = "Промыли 1 мл. " * 65
    tasks = (
        DraftTask("EXAMPLES", "first", "", 0, verified_text=first, source_synthesis=True),
        DraftTask("EXAMPLES", "second", "", 0,
                  verified_text="Добавили 2 г. " * 65, source_synthesis=True),
        DraftTask("EXAMPLES", "third", "", 0, verified_text=first, source_synthesis=True),
    )
    run = DraftRun(tasks, (), max_workers=2, translation_batch_chars=1600)
    main = get_ident()
    callbacks = []
    run.advance(Fake(), lambda _: callbacks.append(get_ident()))
    assert run.complete and not run.error
    assert shared["calls"] == 2 and shared["peak"] == 2
    assert run.finished["first"] == run.finished["third"]
    assert list(run.finished) == ["first", "second", "third"]
    assert set(callbacks) == {main}


def test_biological_source_lines_split_without_changing_text():
    path = Path(__file__).resolve().parents[1] / "case_materials/ism/biology.docx"
    source = "\n".join(paragraph.text for paragraph in Document(path).paragraphs)
    parts, separators = _split_translation_parts(source, True)
    assert len(parts) == 6
    assert _join_translation_parts(parts, separators, {}) == source

    class Fake:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            return _english_payload(prompt)

    service = Fake()
    translated, _ = prepare_english_document(
        service, {"BIOLOGICAL ASSAY NOTES (1.1)": source}, ([], []), (),
        protected=True, batch_chars=2400,
    )
    assert service.calls == 2
    assert translated["BIOLOGICAL ASSAY NOTES (1.1)"].count("\n") == source.count("\n")


def test_transient_api_error_is_retried_with_a_bound():
    class Fake:
        calls = 0
        retries = []

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise TransientYandexServiceError("rate limit", retry_after=0)
            return _english_payload(prompt)

        def record_retry(self, reason, wait=0):
            self.retries.append((reason, wait))

    service = Fake()
    prepare_english_document(service, {"EXAMPLES": "Промыли 1 мл."}, ([], []), (),
                             protected=True)
    assert service.calls == 2
    assert service.retries == [("temporary_api_error", 0)]


def test_single_fragment_truncation_stops_after_bounded_attempts():
    class Fake:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            raise TruncatedResponseError("length")

    service = Fake()
    with pytest.raises(Exception, match="не помещается"):
        prepare_english_document(service, {"EXAMPLES": "Промыли 1 мл."}, ([], []), (),
                                 protected=True)
    assert service.calls == 2


def test_global_request_budget_stops_before_an_extra_api_call():
    class Fake:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            raise TruncatedResponseError("length")

    service = Fake()
    with pytest.raises(Exception, match="общий предел запросов"):
        prepare_english_document(service, {"EXAMPLES": "Промыли 1 мл."}, ([], []), (),
                                 protected=True, request_budget=RequestBudget(1))
    assert service.calls == 1


def test_oversized_protected_prompt_is_split_before_any_request():
    class Fake:
        sizes = []

        def generate_json(self, system, prompt, **kwargs):
            self.sizes.append(len(prompt))
            return _english_payload(prompt)

    source = ("Промыли 1 мл. " * 90) + "\n\n" + ("Добавили 2 г. " * 90)
    service = Fake()
    draft, _ = prepare_english_document(service, {"EXAMPLES": source}, ([], []), (),
                                        protected=True, batch_chars=5000)
    assert len(service.sizes) == 2
    assert max(service.sizes) <= 3200
    assert draft["EXAMPLES"].count("word") == 180


def test_valid_fragment_is_saved_when_another_fragment_fails(tmp_path):
    class Partial:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            batch = _english_payload(prompt)
            batch["2"] = ""
            return batch

    task = DraftTask("EXAMPLES", "one", "", 0,
                     verified_text="Промыли 1 мл.\n\nДобавили 2 г.")
    store = TranslationStore(tmp_path / "partial.sqlite3", "project")
    run = DraftRun((task,), ())
    run.attach_storage(store, "same")
    run.advance(Partial(), lambda _: None)
    assert run.error and not run.finished
    assert len(run.paragraph_translations["one"]) == 1
    assert len(store.load_checkpoint("same")["paragraph_translations"]["one"]) == 1

    resumed = DraftRun((task,), ())
    assert resumed.attach_storage(store, "same", restore=True)
    class Good:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            assert list(json.loads(prompt)) == ["1"]
            return _english_payload(prompt)

    service = Good()
    resumed.advance(service, lambda _: None)
    assert resumed.complete and service.calls == 1
    store.close()


def test_missing_usage_is_displayed_as_unavailable():
    diagnostic = StageDiagnostic("first", "EXAMPLES", 1.0, StageUsage(requests=1),
                                 None, None, "ok", "ok")
    row = diagnostic.to_row()
    assert row["Запросов"] == 1
    assert row["Входные токены"] == "—"
    assert row["Токены рассуждения"] == "—"


def test_request_telemetry_excludes_prompt_and_separates_translation_model():
    response = SimpleNamespace(usage=None, choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content="Ready"))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: response)))
    service = object.__new__(YandexQwenService)
    service.folder_id = "test-folder"
    service.model_name = "deepseek-v4.1-flash"
    service.translation_model_name = "other-model"
    service.model_uri = "gpt://test-folder/deepseek-v4.1-flash"
    service.reasoning_effort = "low"
    service.client = client
    service._use_native_json = True
    service.last_usage = None
    service.last_elapsed_seconds = None
    service._usage_totals = {**_empty_usage(), "requests": 0, "retries": 0}
    service._events = []
    service._usage_lock = RLock()
    service._last_request_ended = None

    translator = service.for_translation()
    assert translator.model_name == "other-model"
    assert service.model_name == "deepseek-v4.1-flash"
    assert translator.complete("secret system", "secret prompt", task="translation") == "Ready"
    translator._use_native_json = False
    service.merge_usage(translator)
    event, = service.request_events()
    assert event["model"] == "other-model" and event["finish_reason"] == "stop"
    assert event["prompt_tokens"] is None and event["reasoning_tokens"] is None
    assert "secret" not in repr(event)
    assert service._use_native_json is False


def test_complete_json_entries_from_length_limited_translation_can_be_reused():
    response = SimpleNamespace(usage=None, choices=[SimpleNamespace(
        finish_reason="length", message=SimpleNamespace(content='{"1":"translated"}'))])
    service = object.__new__(YandexQwenService)
    service.model_uri = "gpt://test-folder/deepseek-v4.1-flash"
    service.reasoning_effort = None
    service.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: response)))
    service.reset_usage_totals()
    assert service.generate_json("rules", '{"1":"source","2":"source"}',
                                 task="Перевод документа на английский") == {"1": "translated"}
    assert service.request_events()[0]["finish_reason"] == "length"
