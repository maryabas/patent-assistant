from dataclasses import replace
import logging
import sqlite3
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from chem_review import group_markush, group_report_html, propose_groups, review_group
from llm_service import YandexQwenService, YandexServiceError
from patent_docx import draw_scaffold
from patent_draft import SECTION_ORDER, start_draft
from patent_generator import PatentWorkflow
from patent_intake import review_materials
from patent_pdf import docx_to_pdf
from patent_schemes import SCHEME_MARKER, require_scheme_positions
from patent_markush import FixedStructureReport, analyse_markush
from patent_validation import build_validation
from patent_project import disclosure_guard, draft_data, markush_inputs
from patent_review_ui import correct_sources, disclosure_settings, show_review
from translation_store import TranslationStore, default_store_path, stable_hash
from document_language import TRANSLATION_PROMPT_VERSION, TRANSLATION_VALIDATION_VERSION


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ai_assistant.app")


def record_time(stage: str, duration: float) -> None:
    st.session_state.setdefault("performance_events", []).append(
        {"Этап": stage, "Время, с": round(duration, 2)}
    )


def build_downloads(draft, activity_table, compounds, *, title="DRAFT INTERNATIONAL PATENT APPLICATION",
                    markush=None, patent_data=None, english_only=True, timing=None):
    buffer = BytesIO()
    started = perf_counter()
    PatentWorkflow.export_to_docx(
        draft, buffer, activity_table=activity_table, compounds=compounds,
        title=title, markush=markush, patent_data=patent_data, english_only=english_only,
    )
    if timing:
        timing("Формирование DOCX", perf_counter() - started)
    word = buffer.getvalue()
    try:
        pdf = docx_to_pdf(word)
    except Exception:
        logger.error("Ошибка при экспорте в PDF.")
        pdf = None
    return word, pdf


def show_validation(report, *, partial=False):
    if report.ok and not report.issues:
        if partial:
            st.caption("В сохранённых разделах проверка данных не выявила противоречий.")
        else:
            st.success("Проверка данных: противоречий не найдено.")
        return
    if not report.ok:
        st.error("Проверка данных нашла ошибки. Экспорт заблокирован до их устранения.")
    else:
        st.warning("Проверка данных нашла предупреждения.")
    with st.expander("Проверка согласованности данных", expanded=not report.ok):
        st.text(report.to_text())


def show_downloads(files, filename, label):
    word, pdf = files
    st.download_button(
        f"Скачать {label} (DOCX)", word, file_name=f"{filename}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    if pdf is None:
        st.warning("Файл DOCX доступен. При создании PDF произошла ошибка.")
        return
    st.download_button(
        f"Скачать {label} (PDF)", pdf, file_name=f"{filename}.pdf", mime="application/pdf",
    )


st.set_page_config(page_title="ChemRar Patent AI Assistant", layout="wide")
project_dir = Path(__file__).resolve().parent
stylesheet = project_dir / "patent_ui.css"
st.markdown(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown(
    """
    <header class="patent-header">
      <p class="patent-brand">CHEMRAR PATENT ASSISTANT</p>
      <h1>Подготовка патентной заявки</h1>
      <p>Проверьте исходные данные, выберите формулу Маркуша и соберите черновик.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

st.subheader("Исходные файлы")
with st.container(border=True):
    left, right = st.columns(2, gap="large")
    with left:
        sdf_files = st.file_uploader(
            "Химические структуры", type=["sdf"], accept_multiple_files=True,
            help="Обязательно. Загрузите один или несколько SDF со структурами и устойчивыми исходными ID.",
        )
        result_files = st.file_uploader(
            "Экспериментальные результаты", type=["csv", "xlsx", "xls"], accept_multiple_files=True,
            help="Необязательно. Один или несколько XLSX, XLS или CSV с ID образца, показателем, значением и единицей. "
                 "Для нескольких исследований укажите название исследования или используйте подписанные листы.",
        )
    with right:
        synthesis_files = st.file_uploader(
            "Записки синтетиков", type=["docx", "txt"], accept_multiple_files=True,
            help="Необязательно. Один или несколько DOCX или TXT с исходным ID в имени файла или заголовке, "
                 "описанием шагов синтеза, аналитикой и, для DOCX, иллюстрациями.",
        )
        biology_files = st.file_uploader(
            "Биологические методики", type=["docx", "txt"], accept_multiple_files=True,
            help="Необязательно. Один или несколько DOCX или TXT с названием теста, протоколом, "
                 "условиями и контрольными образцами. Численные результаты загрузите в таблицах.",
        )
    with st.expander("Аналитические и дополнительные методики, требования к заявке"):
        analytical_files = st.file_uploader(
            "Аналитические методики", type=["docx", "txt"], accept_multiple_files=True,
            help="Необязательно. Один или несколько DOCX или TXT с протоколами измерения, "
                 "например LC–MS и ЯМР, и настройками оборудования.",
        )
        method_files = st.file_uploader(
            "Дополнительные методики исследований", type=["docx", "txt"], accept_multiple_files=True,
            help="Необязательно. Один или несколько DOCX или TXT с названием исследования, "
                 "протоколом и единицами, включая hERG, фармакокинетику и другие исследования.",
        )
        requirement = st.file_uploader(
            "Записка руководителя проекта", type=["docx", "txt"],
            help="Необязательно. Один DOCX или TXT с правилами раскрытия, интервалами, единицами "
                 "и требованиями к заявке. Проверьте предложенные настройки перед генерацией.",
        )
    with st.expander("Параметры проверки"):
        project_name = st.text_input("Название проекта для локального кэша").strip()
        compound_limit = st.number_input("Предел числа соединений", min_value=1, max_value=50, value=50,
                                         help="Предел относится к соединениям. Число документов от него не зависит.")
        review_only = st.checkbox("Только локальная сверка")
        use_cache = st.checkbox("Сохранять проверенные переводы локально", value=True)
        parallel_requests = st.selectbox("Одновременных запросов перевода", (1, 2, 4), index=1)
        translation_batch_chars = st.selectbox("Размер пакета перевода, символов", (1200, 1600, 2400, 5000), index=2)
        max_translation_requests = st.number_input("Предел запросов перевода за один запуск", 1, 300, 80)
        max_batch_attempts = st.number_input("Предел попыток на пакет", 1, 50, 20)
        max_split_depth = st.number_input("Предел глубины дробления", 0, 8, 4)
        transient_retries = st.number_input("Повторов при временной ошибке API", 0, 4, 2)
        request_timeout = st.number_input("Тайм-аут одного запроса, с", 30, 600, 180)
        translation_model_choice = st.text_input("Отдельная модель перевода (необязательно)").strip()
        confirm_translation_model = st.checkbox("Подтверждаю выбор отдельной модели перевода")
    check_files = st.button("Проверить файлы", type="primary", disabled=not sdf_files)

requirement_files = [requirement] if requirement else []
upload_groups = (sdf_files, result_files, synthesis_files, biology_files, analytical_files, method_files, requirement_files)
input_signature = tuple(tuple(sorted((f.name, sha256(f.getvalue()).digest()) for f in files))
                        for files in upload_groups) + (compound_limit, review_only, project_name)
if st.session_state.get("input_signature") != input_signature:
    st.session_state["input_signature"] = input_signature
    dependent = {"inputs", "synthesis_schemes", "source_review", "extended_intake", "source_downloads",
                 "markush_report", "draft_run", "run_scope", "patent_data", "validation",
                 "structure_groups", "group_reviews", "preparation_error", "working_signature",
                 "group_scope", "markush_core", "scope_variant"}
    for key in list(st.session_state):
        if key in dependent or key.startswith(("approve_", "draft_edit_", "project_")):
            st.session_state.pop(key, None)

if check_files:
    st.session_state["performance_events"] = []
    for key in ("inputs", "source_review", "preparation_error"):
        st.session_state.pop(key, None)
    try:
        reviewed = review_materials(
            structures=sdf_files, results=result_files, syntheses=synthesis_files, biology=biology_files,
            analytical_methods=analytical_files, methods=method_files, requirements=requirement_files,
            compound_limit=compound_limit, timing=record_time,
        )
    except ValueError as error:
        st.session_state["preparation_error"] = str(error)
    else:
        st.session_state["source_review"] = reviewed
        st.session_state["extended_intake"] = review_only
        if reviewed.compounds:
            st.session_state["inputs"] = reviewed

if error := st.session_state.get("preparation_error"):
    st.error(error)
if "source_review" not in st.session_state:
    st.stop()

source_data = st.session_state["source_review"]
show_review(source_data)
working, attention = correct_sources(source_data)
if review_only:
    st.info("Включён режим «Только локальная сверка». Для сборки заявки снимите флажок и проверьте файлы.")
if attention or review_only:
    for key in ("draft_run", "run_scope", "patent_data", "validation"):
        st.session_state.pop(key, None)
    st.stop()

config, presentation, prior_art, disclosure_confirmed = disclosure_settings(working)
guard = disclosure_guard(working, config)
compounds = markush_inputs(working, config.show_source_ids)
working_signature = (working.compounds, working.control_samples, config, prior_art, disclosure_confirmed)
if st.session_state.get("working_signature") != working_signature:
    st.session_state["working_signature"] = working_signature
    for key in ("draft_run", "run_scope", "patent_data", "validation", *(
        f"draft_edit_{section}" for section in SECTION_ORDER
    )):
        st.session_state.pop(key, None)

st.divider()
st.subheader("Структурные группы")
if st.button("Сгруппировать соединения"):
    started = perf_counter()
    with st.spinner("Сравниваю загруженные структуры…"):
        st.session_state["structure_groups"] = propose_groups(compounds, use_reference=False)
    record_time("Химическая группировка", perf_counter() - started)
    st.session_state.pop("group_reviews", None)

default_scope = "Весь набор"
group_scope = default_scope
group_members = None
if "structure_groups" in st.session_state:
    group_method, group_records = st.session_state["structure_groups"]
    st.caption(group_method)
    st.dataframe(pd.DataFrame([
        {"Группа": group.name, "Соединений": len(group.members), "Номера": ", ".join(group.members)}
        for group in group_records
    ]), hide_index=True)
    by_name = {group.name: group for group in group_records}
    if st.button("Проверить каркасы всех групп"):
        results, errors = [], []
        with st.spinner("Сопоставляю молекулы с каркасами и проверяю обратную сборку…"):
            for group in group_records:
                try:
                    results.append(review_group(compounds, group))
                except (ValueError, RuntimeError) as error:
                    errors.append(f"{group.name}: {error}")
        st.session_state["group_reviews"] = (results, errors)
    if "group_reviews" in st.session_state:
        reviews, group_errors = st.session_state["group_reviews"]
        for error in group_errors:
            st.warning(error)
        if reviews:
            st.caption("X — переменный атом внутри каркаса. R — внешний фрагмент. "
                       "Отчёт показывает только сочетания из исходных структур.")
            for review in reviews:
                with st.expander(f"{review.group.name} · обратная сборка "
                                 f"{len(review.reconstructed)}/{len(review.rows)}"):
                    st.image(review.image, caption="Первая молекула группы. Подсветка показывает общий каркас.")
                    notes = ", ".join(f"{label} → {index}" for label, index in review.positions)
                    st.caption(f"Позиции каркаса: {notes or 'переменные позиции не выделены'}")
                    st.dataframe(pd.DataFrame(review.rows, columns=review.columns), hide_index=True)
                    if review.ambiguity:
                        st.caption(f"Несколько соответствий каркасу найдено для {review.ambiguity} соединений.")
            st.download_button("Скачать отчёт по структурным группам",
                               group_report_html(group_method, reviews, group_errors).encode("utf-8"),
                               file_name="structural-groups.html", mime="text/html")
    group_scope = st.selectbox("Соединения для патентного черновика", (default_scope, *by_name), key="group_scope")
    if group_scope in by_name:
        group_members = set(by_name[group_scope].members)

st.subheader("Формула Маркуша для заявки")
core = st.text_input("SMARTS каркаса (необязательно)", key="markush_core",
                     help="Если оставить пустым, RDKit предложит общую подструктуру.")
markush_signature = (core, group_scope, tuple(sorted(group_members or ())), config.show_source_ids)
existing_markush = st.session_state.get("markush_report")
if existing_markush and existing_markush[0] != markush_signature:
    for old_state in ("markush_report", "draft_run", "run_scope", "patent_data", "validation"):
        st.session_state.pop(old_state, None)
    for section in SECTION_ORDER:
        st.session_state.pop(f"draft_edit_{section}", None)

if st.button("Рассчитать варианты Маркуша"):
    st.session_state.pop('markush_report', None)
    try:
        started = perf_counter()
        with st.spinner("Проверка каркаса по исходным структурам…"):
            reviewed = [row for row in compounds if group_members is None or row["patent_id"] in group_members]
            if len(reviewed) == 1:
                calculated, fallback = FixedStructureReport(reviewed[0]["patent_id"], reviewed[0]["smiles"]), False
            elif group_members is None:
                calculated, fallback = analyse_markush(reviewed, core), False
            else:
                calculated, fallback = group_markush(reviewed, core)
            st.session_state["markush_report"] = (markush_signature, calculated, fallback)
        record_time("Построение формулы Маркуша", perf_counter() - started)
    except (ValueError, RuntimeError) as error:
        st.error(f"Каркас для черновика не рассчитан. {error}")

if 'markush_report' in st.session_state and st.session_state['markush_report'][0] == markush_signature:
    _, report, used_fixed_scaffold = st.session_state["markush_report"]
    if used_fixed_scaffold:
        st.info("Для черновика взят меньший неизменный каркас. Все молекулы группы прошли обратную сборку. "
                "Переменные атомы показаны в отдельном отчёте группы.")
    if isinstance(report, FixedStructureReport):
        st.image(draw_scaffold(report.core_smiles), width=460)
        st.caption("Formula (I) показывает структуру выбранного соединения.")
        scope_variant = "narrow"
    elif hasattr(report, "formulas"):
        for formula, image in zip(report.formulas, report.formula_images, strict=True):
            with st.expander(f"{formula['name']} · {len(formula['rows'])} соединений", expanded=True):
                st.image(image)
                st.dataframe(pd.DataFrame(formula["rows"], columns=["Соединение", *formula["positions"]]),
                             hide_index=True)
        st.caption("Обратная сборка совпала с SDF для всех строк. В Claims используются целые строки сочетаний.")
        scope_variant = "narrow"
    else:
        st.image(draw_scaffold(report.core_smiles), width=460)
        with st.expander("Каркас и таблица заместителей"):
            st.code(report.core_smiles)
            st.caption("Номера на диаграмме соответствуют позициям R в таблице.")
            st.dataframe(pd.DataFrame(report.rows, columns=["Соединение", "ID из файла", *report.positions]), hide_index=True)
        observed = len(report.combinations)
        variants = [{"Вариант": "Узкий", "Охват исходных структур": f"{len(report.rows)} из {report.total}",
                     "Сочетаний": observed, "Без исходного примера": 0}]
        options = ["Узкий"]
        if report.formal_count is not None:
            options.append("Расширенный")
            variants.append({"Вариант": "Расширенный", "Охват исходных структур": f"{len(report.rows)} из {report.total}",
                             "Сочетаний": report.formal_count, "Без исходного примера": report.formal_count - observed})
            if report.formal_count == observed:
                st.caption("Оба варианта описывают один и тот же набор сочетаний.")
            else:
                st.caption("Расширенный вариант считает формальные сочетания. Для них нужна отдельная проверка.")
        else:
            st.caption("Расширенный подсчёт недоступен для связанных позиций присоединения.")
        st.dataframe(pd.DataFrame(variants), hide_index=True)
        if report.excluded:
            st.dataframe(pd.DataFrame(report.excluded, columns=['Исключённая структура', 'Причина']), hide_index=True)
        variant = st.radio("Вариант для черновика", options, horizontal=True, key="scope_variant")
        scope_variant = 'narrow' if variant == 'Узкий' else 'expanded'
    approval_key = 'approve_' + sha256(repr((input_signature, markush_signature, scope_variant)).encode()).hexdigest()
    approved = st.checkbox("Подтверждаю каркас, позиции и охват для черновика", key=approval_key)
    scope = report.model_data(scope_variant)
    run_signature = (markush_signature, scope_variant, config, prior_art,
                     translation_model_choice if confirm_translation_model else "", request_timeout)
    started = perf_counter()
    patent_data = (draft_data(working, config, presentation, guard, report, scope_variant, prior_art)
                   if presentation is not None else None)
    if patent_data:
        record_time("Подготовка данных заявки", perf_counter() - started)
    started = perf_counter()
    validation = build_validation(patent_data) if patent_data else None
    if patent_data:
        record_time("Валидация", perf_counter() - started)
    st.session_state["patent_data"] = patent_data
    st.session_state["validation"] = validation
    if validation and "draft_run" not in st.session_state:
        show_validation(validation)
    previous_scope = st.session_state.get("run_scope")
    if previous_scope is not None and previous_scope != run_signature:
        st.session_state.pop("draft_run", None)
        for section in SECTION_ORDER:
            st.session_state.pop(f"draft_edit_{section}", None)
    run = st.session_state.get("draft_run") if previous_scope == run_signature else None
    project_identity = stable_hash((input_signature[:2], project_name))
    if st.button("Очистить локальный кэш этого проекта", key="clear_translation_cache"):
        try:
            temporary_store = TranslationStore(default_store_path(), project_identity)
            temporary_store.clear_project()
            temporary_store.close()
            if run:
                run.translation_memory.clear()
            st.success("Локальный кэш проекта очищен. Уже сохранённые разделы текущей вкладки оставлены.")
        except (OSError, sqlite3.Error):
            st.error("Не удалось очистить локальный кэш проекта.")
    label = "Продолжить генерацию" if run and not run.complete else "Сформировать патентную заявку"
    if st.button(label, key="run_patent_generation", type="primary",
                 disabled=not (approved and disclosure_confirmed and validation and validation.ok)):
        new_run = run is None or run.complete
        if new_run:
            run = start_draft(compounds, "", "", scope, patent_data=patent_data)
            st.session_state["draft_run"] = run
            st.session_state["run_scope"] = run_signature
            for section in SECTION_ORDER:
                st.session_state.pop(f"draft_edit_{section}", None)
        with st.status("Генерация черновика…", expanded=False) as status:
            try:
                model_option = ({"translation_model_name": translation_model_choice}
                                if translation_model_choice and confirm_translation_model else {})
                if request_timeout != 180:
                    model_option["request_timeout_seconds"] = request_timeout
                service = YandexQwenService(**model_option)
                run.max_workers = parallel_requests
                run.translation_batch_chars = translation_batch_chars
                run.max_translation_requests = max_translation_requests
                run.max_batch_attempts = max_batch_attempts
                run.max_split_depth = max_split_depth
                run.transient_retries = transient_retries
                if use_cache:
                    if run.store is None:
                        try:
                            store = TranslationStore(default_store_path(), project_identity)
                        except (OSError, sqlite3.Error):
                            store = None
                            status.update(label="Локальный кэш недоступен; генерация продолжается")
                        if store is not None:
                            checkpoint_base = stable_hash((
                                scope, config, patent_data.activity_table,
                                patent_data.control_activity,
                                getattr(service, "model_uri", type(service).__qualname__),
                                getattr(service, "translation_model_name", None),
                                getattr(service, "request_timeout_seconds", 180.0),
                                TRANSLATION_PROMPT_VERSION, TRANSLATION_VALIDATION_VERSION,
                            ))
                            checkpoint_signature = stable_hash((checkpoint_base, run.tasks))
                            if run.attach_storage(store, checkpoint_signature,
                                                  base_signature=checkpoint_base, restore=new_run):
                                status.update(label=f"Восстановлено {len(run.finished)} проверенных этапов")
                else:
                    run.store = None
                started = perf_counter()
                elapsed_note = st.empty()
                def report_progress(message):
                    status.update(label=message)
                    elapsed_note.caption(f"Прошло {perf_counter() - started:.0f} с")
                run.advance(service, report_progress)
            except YandexServiceError as error:
                run.error = f"Подключение к Yandex AI Studio: {error}"
            except (OSError, sqlite3.Error):
                run.error = "Локальное хранилище недоступно. Проверьте права на каталог приложения."
            except Exception:
                logger.error("Неожиданная ошибка генерации.")
                run.error = "Генерация приостановлена из-за неожиданной ошибки."
            if run.error:
                status.update(label="Генерация приостановлена", state="error")
            elif run.complete:
                status.update(label="Разделы сформированы", state="complete", expanded=False)
            else:
                status.update(label="Генерация не завершена", state="complete", expanded=False)
        st.rerun()

if 'draft_run' in st.session_state:
    run = st.session_state['draft_run']
    if run.error:
        st.error(run.error)
        if issue := getattr(run, "translation_issue", None):
            task_label, fragment = issue
            with st.expander("Абзац для сверки"):
                st.caption(f"{task_label} · {fragment.location}")
                st.markdown("**Исходный текст**")
                st.text(fragment.source)
                if fragment.candidate:
                    st.markdown("**Отклонённый перевод**")
                    st.text(fragment.candidate)
                if task_label in getattr(run, "paragraph_translations", {}):
                    key = "draft_edit_fragment_" + sha256(repr((task_label, fragment.source)).encode()).hexdigest()
                    edited = st.text_area("Исправленный перевод абзаца", key=key)
                    if st.button("Подтвердить перевод после сверки", key=key + "_confirm", disabled=not edited.strip()):
                        try:
                            run.accept_edited_paragraph(edited)
                        except ValueError as error:
                            st.error(str(error))
                        else:
                            st.success("Абзац сохранён. Нажмите «Продолжить генерацию».")
    if not run.complete:
        remaining = [task for task in run.tasks if task.label not in run.finished]
        pending_sections = {section for task in remaining for section in (task.covers or (task.section,))}
        pending_text = ", ".join(section for section in SECTION_ORDER if section in pending_sections)
        needs_table = getattr(run, "needs_table_preparation", run.translated_table is None)
        next_stage = "Подготовка таблицы измерений" if needs_table else remaining[0].label
        st.info(f"Черновик не завершён. Следующий этап — {next_stage}.\n\n"
                f"Осталось завершить разделы {pending_text}.")
    st.caption(f"Сохранено этапов: {len(run.finished)} из {len(run.tasks)}. Прогресс хранится в текущей вкладке.")
    generated_draft = run.sections()
    draft = generated_draft.copy()
    if draft:
        st.divider()
        st.subheader("Черновик" if run.complete else "Сохранённые разделы")
        if SCHEME_MARKER.search(generated_draft.get("EXAMPLES", "")):
            st.caption("Строки [[Synthesis scheme …]] отмечают места для исходных схем. Сохраняйте их при редактировании.")
        for tab, (section, content) in zip(st.tabs(list(draft)), draft.items()):
            with tab:
                if run.complete:
                    if section == "CLAIMS" and run.patent_data.claim_instructions:
                        st.caption("Сверьте притязания с подтверждёнными указаниями.")
                        st.text(run.patent_data.claim_instructions)
                    draft[section] = st.text_area(section, value=content, height=360, key=f'draft_edit_{section}')
                else:
                    st.text(content)
    with st.expander("Диагностика генерации"):
        diagnostics = run.diagnostic_rows()
        if diagnostics:
            st.dataframe(pd.DataFrame(diagnostics), hide_index=True)
            st.caption(f"Завершено {len(run.finished)} из {len(run.tasks)} задач. "
                       f"Запросов: {sum(row['Запросов'] for row in diagnostics)}; "
                       f"повторов: {sum(row['Повторов'] for row in diagnostics)}; "
                       f"попаданий в локальный кэш: {sum(row['Из кэша'] for row in diagnostics)}.")
        if events := run.request_rows():
            st.dataframe(pd.DataFrame(events), hide_index=True)
        if timings := st.session_state.get("performance_events"):
            st.dataframe(pd.DataFrame(timings), hide_index=True)
        st.text(run.text_health(draft).to_text())
    if draft:
        patent_data = run.patent_data or st.session_state.get('patent_data')
        validation = build_validation(patent_data, draft, complete=run.complete) if patent_data else st.session_state.get('validation')
        if validation:
            show_validation(validation, partial=not run.complete)
        try:
            if validation and not validation.ok:
                raise ValueError("Исправьте ошибки проверки данных перед скачиванием.")
            require_scheme_positions(generated_draft.get("EXAMPLES", ""), draft.get("EXAMPLES", ""))
            title = "DRAFT INTERNATIONAL PATENT APPLICATION" if run.complete else "INCOMPLETE PATENT DRAFT"
            draft.setdefault('EXAMPLES', '')
            export_table = run.translated_table or patent_data.activity_table
            if run.translated_controls is not None:
                patent_data = replace(patent_data, control_activity=run.translated_controls)
            elif patent_data.control_activity[1]:
                patent_data = replace(patent_data, control_activity=([], []))
            export_compounds = list(patent_data.in_scope()) if patent_data else compounds
            files = build_downloads(
                draft, export_table, export_compounds, title=title,
                markush=patent_data.markush_evidence if patent_data else None, patent_data=patent_data,
                timing=record_time,
            )
        except ValueError as error:
            st.error(f"Экспорт проекта приостановлен. {error}")
        else:
            st.subheader("Экспорт")
            if run.complete:
                show_downloads(files, 'patent_application_draft', 'проект заявки')
            else:
                show_downloads(files, 'patent_application_incomplete', 'частичный черновик')
