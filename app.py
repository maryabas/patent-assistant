import logging
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from chem_review import (group_markush, group_report_html, grouped_markush, propose_groups,
                         reference_groups, review_group)
from patent_cases import available_cases, load_case
from llm_service import YandexQwenService, YandexServiceError, check_connection
from parser import DataParser
from patent_data import build_patent_data, normalized_activity_table, parse_assay_label
from patent_activity import with_activity_categories
from patent_docx import display_activity_rows, draw_scaffold
from patent_draft import SECTION_ORDER, start_draft
from patent_generator import PatentWorkflow
from patent_intake import review_materials
from patent_pdf import docx_to_pdf
from patent_schemes import SCHEME_MARKER, require_scheme_positions
from patent_markush import analyse_markush
from patent_validation import build_validation
from source_review import check_activity_sources, remove_redundant_units


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ai_assistant.app")


def build_downloads(draft, activity_table, compounds, *, title="DRAFT INTERNATIONAL PATENT APPLICATION",
                    markush=None, patent_data=None, english_only=True):
    buffer = BytesIO()
    PatentWorkflow.export_to_docx(
        draft, buffer, activity_table=activity_table, compounds=compounds,
        title=title, markush=markush, patent_data=patent_data, english_only=english_only,
    )
    word = buffer.getvalue()
    try:
        pdf = docx_to_pdf(word)
    except Exception:
        logger.error("Ошибка при экспорте в PDF.")
        pdf = None
    return word, pdf


def show_validation(report):
    if report.ok and not report.issues:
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


def show_activity_table(table):
    columns, rows = table
    if not rows:
        st.caption("Строки для отображения отсутствуют.")
        return
    frame = pd.DataFrame(display_activity_rows(rows), columns=columns)
    labels = {
        "Compound": "Соединение",
        "Source ID": "ID из файла",
    }
    for column in columns[2:]:
        spec = parse_assay_label(column)
        if spec.parameter and spec.unit and not column.endswith((" (category)", " (user category)")):
            parameter = spec.parameter.replace("50", "₅₀")
            labels[column] = f"{spec.target} {parameter}, {spec.unit}".strip()
        elif column == "TNF-alpha secretion inhibition at 10 µM (%)":
            labels[column] = "TNF‑α · при 10 мкМ, %"
    st.dataframe(frame, hide_index=True, column_config=labels)


def show_source_review(data):
    stats = data.validation.stats
    labels = {"structure": "SDF", "results": "Таблицы", "synthesis": "Синтез",
              "biology": "Биология", "method": "Методики", "requirements": "Записка руководителя"}
    st.subheader("Сопоставление источников")
    st.caption("Файлы · " + " · ".join(f"{label} {stats.get(key, 0)}" for key, label in labels.items()))
    st.caption(f"Структуры · {stats['structures']}   |   Соединения с синтезом · {stats['with_synthesis']}")
    if data.synthesis_schemes:
        st.caption(f"Вставок схем в исходных записках · {len(data.synthesis_schemes)}")
    st.caption(f"Строки результатов с установленной связью · {stats['matched_rows']}   |   "
               f"Строки без подтверждённой связи · {stats['unresolved_rows']}")

    observations = []
    summary = {}
    research = set()

    def add_result(result, compound="", structure=None):
        source = result.source
        summary.setdefault(result.target, []).append(result)
        research.add(result.target)
        observations.append({
            "Compound": compound, "Source ID": source.original_id, "Исследование": result.target,
            "Показатель": result.parameter, "Значение": result.value, "Единицы": result.unit,
            "Знак": result.qualifier, "Состояние": status_labels[result.status],
            "Источник": source.label(), "Раздел / заголовок": source.section,
            "Структура из": structure.label() if structure else "",
            "Формат ячейки": result.number_format,
        })

    status_labels = {"matched": "Сопоставлено", "missing": "Нет значения", "control": "Контроль",
                     "conflict": "Конфликт", "unmatched": "Без структуры", "ambiguous": "Неоднозначно",
                     "identity_conflict": "Расхождение ID и структуры", "unlinked": "Без связи",
                     "uncached_formula": "Формула без результата", "excel_error": "Ошибка Excel"}
    for compound in data.compounds:
        for result in compound.measurements:
            add_result(result, compound.patent_id, compound.structure_source)
        research.update(note.study for note in compound.source_notes if note.kind == "analytical" and note.study)
    for result in data.unresolved_measurements:
        add_result(result)
    for sample in data.control_samples:
        research.add(sample.study)
        for result in sample.measurements:
            add_result(result)
    research.update(note.study for note in data.source_notes if note.kind == "method" and note.study)

    if research:
        st.dataframe(pd.DataFrame([
            {"Исследование": study,
             "Числовых": sum(m.quantitative for m in summary.get(study, ())),
             "Текстовых": sum(bool(m.value) and not m.quantitative
                              and m.status not in {"missing", "excel_error", "uncached_formula"}
                              for m in summary.get(study, ())),
             "Сопоставлено": sum(m.status == "matched" for m in summary.get(study, ())),
             "Пропуски в источнике": sum(m.status in {"missing", "uncached_formula", "excel_error"}
                                        for m in summary.get(study, ())),
             "Неоднозначно": sum(m.status in {"ambiguous", "identity_conflict"} for m in summary.get(study, ())),
             "Без структуры": sum(m.status == "unmatched" for m in summary.get(study, ())),
             "Конфликты": sum(m.status == "conflict" for m in summary.get(study, ()))}
            for study in sorted(research, key=str.casefold)
        ]), hide_index=True)

    matrix = []
    for compound in data.compounds:
        kinds = {note.kind for note in compound.source_notes}
        synthesis = ("Есть, в т.ч. по аналогии" if "analogy" in kinds else
                     "Есть" if "synthesis" in kinds else
                     "Есть схемы" if "synthesis_scheme" in kinds else
                     "Записи не найдены" if "missing_synthesis" in kinds else "—")
        flags = {"Compound": compound.patent_id, "Source ID": compound.source_id,
                 "Structure": compound.structure_source.label(), "Synthesis": synthesis}
        for study in sorted(research, key=str.casefold):
            items = [m for m in compound.measurements if m.target == study]
            count = sum(m.status == "matched" for m in items)
            has_note = any(n.kind == "analytical" and n.study == study for n in compound.source_notes)
            flags[study] = ("Конфликт" if any(m.status == "conflict" for m in items) else
                            str(count) if count else "Запись" if has_note else "—")
        matrix.append(flags)
    if matrix:
        st.dataframe(pd.DataFrame(matrix), hide_index=True)
    if data.validation.issues:
        with st.expander(f"Замечания к источникам · {len(data.validation.issues)}", expanded=True):
            for issue in data.validation.issues:
                context = f" ({issue.source_ref})" if issue.source_ref else ""
                st.text(issue.message + context)
    if observations:
        with st.expander("Результаты и их источники"):
            st.dataframe(pd.DataFrame(observations), hide_index=True)
    if data.control_samples:
        with st.expander(f"Контрольные и референсные образцы · {len(data.control_samples)}"):
            st.dataframe(pd.DataFrame([
                {"Source ID": s.source_id, "Исследование": s.study, "Измерения": len(s.measurements),
                 "SDF": "; ".join(source.label() for _, source in s.structures),
                 "Источники": "; ".join(ref.label() for ref in s.sources)} for s in data.control_samples
            ]), hide_index=True)
    if data.source_notes:
        with st.expander("Методики, записи синтеза и записка руководителя"):
            st.dataframe(pd.DataFrame([
                {"Тип": n.kind, "Source ID": n.source.original_id, "Исследование": n.study,
                 "Источник": n.source.label(), "Раздел": n.source.section, "Запись": n.text}
                for n in data.source_notes
            ]), hide_index=True)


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
manual_mode = "Загрузить свои файлы"
demo_cases = available_cases()
case_uploads = None
if demo_cases:
    example = st.selectbox("Набор материалов", (manual_mode, *demo_cases))
    if example != manual_mode:
        case_uploads = load_case(example)
        original_files = load_case(example, original_table=True)
        original_table = original_files[1]
        if original_table != case_uploads[1] and original_table.path.is_file() and st.checkbox(
            "Взять исходную таблицу химиков", help="Сверенная таблица выбрана по умолчанию.",
        ):
            case_uploads = original_files

method_files, requirement_files = [], []
review_only = False
with st.container(border=True):
    if case_uploads is not None:
        sdf_file, tabular_file, synth_file, bio_file = case_uploads
        sdf_files, result_files, synthesis_files, biology_files = ([file] for file in case_uploads)
        labels = ("Структуры", "Результаты", "Синтез", "Биология")
        for column, label, file in zip(st.columns(4), labels, case_uploads):
            column.markdown(f"**{label}**")
            column.caption(file.name)
    else:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            sdf_files = st.file_uploader("Химические структуры", type=["sdf"], accept_multiple_files=True,
                                         help="Обязательное поле. Можно добавить несколько SDF.")
            result_files = st.file_uploader(
                "Экспериментальные результаты", type=["csv", "xlsx", "xls"],
                accept_multiple_files=True, help="Excel или CSV. Если таблиц нет, проверяются свойства SDF.",
            )

        with col2:
            synthesis_files = st.file_uploader("Записки синтетиков", type=["docx", "txt"], accept_multiple_files=True)
            biology_files = st.file_uploader("Записка биолога", type=["docx", "txt"], accept_multiple_files=True)
        with st.expander("Отдельные методики и записка руководителя"):
            method_files = st.file_uploader("Методики исследований", type=["docx", "txt"],
                                            accept_multiple_files=True)
            requirement = st.file_uploader("Записка руководителя проекта", type=["docx", "txt"])
            requirement_files = [requirement] if requirement else []
        review_only = st.checkbox("Только локальная сверка")
        sdf_file, tabular_file, synth_file, bio_file = (
            files[0] if files else None for files in (sdf_files, result_files, synthesis_files, biology_files)
        )

    check_files = st.button("Проверить файлы", type="primary", disabled=not sdf_files)

upload_groups = (sdf_files, result_files, synthesis_files, biology_files, method_files, requirement_files)
use_intake = (review_only or any(len(group) > 1 for group in upload_groups)
              or bool(method_files or requirement_files))
input_signature = tuple(tuple(sorted((f.name, sha256(f.getvalue()).digest()) for f in files))
                        for files in upload_groups) + (use_intake,)
if st.session_state.get('input_signature') != input_signature:
    st.session_state['input_signature'] = input_signature
    for key in ('inputs', 'synthesis_schemes', 'source_review', 'extended_intake', 'source_downloads', 'markush_report', 'draft_run',
                'run_scope', 'patent_data', 'validation', 'structure_groups', 'group_reviews'):
        st.session_state.pop(key, None)

if check_files:
    st.session_state.pop("inputs", None)
    st.session_state.pop("synthesis_schemes", None)
    data = review_materials(structures=sdf_files, results=result_files, syntheses=synthesis_files,
                            biology=biology_files, methods=method_files, requirements=requirement_files)
    st.session_state["source_review"] = data
    sheets = {ref.sheet for note in data.source_notes if (ref := note.source).sheet}
    sheets.update(m.source.sheet for c in data.compounds for m in c.measurements if m.source.sheet)
    sheets.update(m.source.sheet for m in data.unresolved_measurements if m.source.sheet)
    studies = {m.target for c in data.compounds for m in c.measurements if m.source.sheet}
    unresolved_input = any(issue.code in {
        "uncached_formula", "excel_error", "unclassified_table_cell", "no_result_rows", "unreadable_source",
        "incomplete_sdf_record", "unreadable_structure_file", "measurement_conflict", "identity_conflict",
        "unmatched", "ambiguous", "duplicate_structure_id", "unreadable_synthesis_scheme", "ambiguous_identifier_columns",
    } for issue in data.validation.issues)
    st.session_state["extended_intake"] = use_intake or (case_uploads is None and
                                                        (len(sheets) > 1 or bool(studies & {"PK", "hERG"})
                                                         or bool(data.control_samples) or unresolved_input))

if data := st.session_state.get("source_review"):
    show_source_review(data)
if use_intake or st.session_state.get("extended_intake"):
    st.stop()

verified_activity_file = project_dir / "reference" / "WO2001057018A1_verified_activity.csv"
if verified_activity_file.is_file():
    with st.expander("Где взять проверенную таблицу для WO2001057018A1?"):
        st.caption("Загрузите этот CSV в поле «Экспериментальные результаты» вместо исходного Excel.")
        st.markdown(
            "| Compound 8 · TNF‑α | Старый Excel | Сверенный CSV |\n"
            "|---|---:|---:|\n"
            "| IC₅₀ | 3710 нМ | — |\n"
            "| Ингибирование при 10 мкМ | — | 37% |\n\n"
            "Тире обозначает, что значение отсутствует. "
            "[Публикация, таблица 2](https://patentimages.storage.googleapis.com/bd/a6/03/ce6cb765ae6391/WO2001057018A1.pdf#page=17)"
        )
        st.download_button(
            "Скачать сверенный CSV", data=verified_activity_file.read_bytes(),
            file_name=verified_activity_file.name, mime="text/csv", key="download_verified_wo",
        )

with st.expander("Подключение к Yandex AI Studio"):
    st.caption("Проверка отправит только два коротких тестовых запроса без загруженных документов.")
    if st.button("Проверить подключение к Yandex"):
        try:
            with st.spinner("Проверяю текстовый и JSON-запросы…"):
                service = YandexQwenService()
                check_connection(service)
        except YandexServiceError as error:
            st.error(str(error))
        else:
            st.success(f"Текстовый и JSON-запросы прошли. Модель: {service.model_name}")


if check_files:
    try:
        if not sdf_file:
            raise ValueError("Загрузите SDF со структурами.")
        structures = DataParser.parse_sdf(sdf_file.getvalue())
        if not structures:
            raise ValueError("В SDF не найдено пригодных для чтения структур.")
        records = (
            DataParser.parse_tabular(tabular_file.getvalue(), tabular_file.name)
            if tabular_file else DataParser.activity_records(structures)
        )
        synthesis, schemes = (DataParser.parse_synthesis(synth_file.getvalue(), synth_file.name)
                              if synth_file else ("", ()))
        biology = DataParser.parse_note(bio_file.getvalue(), bio_file.name) if bio_file else ""
        compounds = PatentWorkflow.unify_compounds(structures, records)
        activity = normalized_activity_table(PatentWorkflow.build_activity_table(compounds))
        st.session_state['inputs'] = (compounds, len(records), synthesis, biology, activity)
        st.session_state['synthesis_schemes'] = schemes
    except ValueError as error:
        st.error(f"Чтение и сопоставление: {error}")
    except Exception:
        logger.error("Ошибка чтения исходных файлов.")
        st.error("Не удалось прочитать исходные файлы. Подробности в терминале.")

if 'inputs' not in st.session_state:
    st.stop()

compounds, table_rows, synthesis, biology, activity = st.session_state['inputs']
synthesis_schemes = st.session_state.get('synthesis_schemes', ())
columns, rows = activity
matched = sum(bool(compound["bio_activity"]) for compound in compounds)
st.subheader("Результат проверки")
if synthesis_schemes:
    st.caption(f"Вставок схем в записке синтетика: {len(synthesis_schemes)}. Они включаются в полный экспорт.")
report_cells = (
    (len(compounds), "Структур загружено"),
    (table_rows, "Строк с результатами"),
    (f"{matched} / {len(compounds)}", "Структур сопоставлено"),
)
metrics = "".join(f"<div><strong>{value}</strong><span>{label}</span></div>" for value, label in report_cells)
st.markdown(f'<div class="patent-metrics">{metrics}</div>', unsafe_allow_html=True)

if tabular_file and not matched:
    st.warning("Совпадений по идентификаторам и структурам нет. Проверьте SDF и таблицу.")
elif not tabular_file:
    st.caption("Результаты взяты из SDF." if table_rows else "Таблица результатов не загружена.")
    if table_rows and not matched:
        st.warning("Результаты из SDF не удалось сопоставить со структурами.")
if any(compound.get("recovered_from_smiles") for compound in compounds):
    st.warning("Часть записи SDF не прочиталась. Структуры загружены из полей ID и SMILES. "
               "Сверьте их с источником.")
if any(compound["ambiguous_source_id"] for compound in compounds):
    st.warning("В SDF есть повторяющиеся идентификаторы. Связи для этих записей требуют проверки.")

checked_activity, source_warnings, conflicted_forms = check_activity_sources(activity, compounds, biology)
checked_activity, redundant_units = remove_redundant_units(checked_activity)
if source_warnings:
    with st.expander(f"Расхождения в исходниках · {len(source_warnings)}", expanded=True):
        for warning in source_warnings:
            st.warning(warning)

if rows:
    st.subheader("Экспериментальные результаты")
    ready_tab, raw_tab = st.tabs(["Для черновика", "Из загруженного файла"])
    with ready_tab:
        st.caption("— означает, что значение не указано или отложено до сверки.")
        if redundant_units:
            st.caption("Одинаковые результаты в разных единицах показаны один раз.")
        show_activity_table(checked_activity)
    with raw_tab:
        st.caption("Исходные значения для сопоставленных структур. — означает пустую ячейку.")
        show_activity_table(activity)

export_activity = checked_activity
activity_legend = ()
activity_error = ""
settings = {}
with st.expander("Пороги категорий и источники для Background"):
    st.caption("Пороги задаются отдельно для каждого анализа. Пример формата: A=50; B=1000; C. "
               "Границы включаются в категорию слева. Исходные столбцы сохраняются.")
    for column in checked_activity[0][2:]:
        spec = parse_assay_label(column)
        if spec.parameter and spec.unit and not column.endswith(" (category)"):
            settings[column] = st.text_input(f"Пороги · {column}", key=f"threshold_{column}_{input_signature}")
    prior_art = st.text_area("Проверенные источники уровня техники (необязательно)",
                             help="Укажите номер публикации, ссылку и конкретный факт из источника.")
    try:
        export_activity, activity_legend = with_activity_categories(checked_activity, settings)
    except ValueError as error:
        activity_error = str(error)
        st.error(activity_error)
    if activity_legend:
        show_activity_table(export_activity)
if st.button("Подготовить выгрузку исходных данных"):
    st.session_state['source_downloads'] = build_downloads(
        {"EXAMPLES": ""}, activity, compounds, title="SOURCE DATA AND STRUCTURES",
        english_only=False,
    )
if 'source_downloads' in st.session_state:
    show_downloads(st.session_state['source_downloads'], 'source_data_and_structures', 'исходные данные')

st.divider()
st.subheader("Структурные группы")
chemist_groups = reference_groups(compounds)
if chemist_groups:
    st.session_state.setdefault("structure_groups", ("Материалы химиков · ISM / USP1", chemist_groups))
if st.button("Сгруппировать соединения"):
    st.session_state["structure_groups"] = propose_groups(compounds)
    st.session_state.pop("group_reviews", None)

default_scope = "Весь набор"
group_scope = default_scope
with st.expander("Исходные отчёты химиков"):
    st.caption("Три отчёта относятся к ISM / USP1. Старый черновик WO можно открыть для сравнения.")
    attachments = (
        *(project_dir / "reference" / "chemist_notes" / f"group_{index:02d}.pdf" for index in range(1, 4)),
        project_dir / "reference" / "previous_wo_draft.pdf",
    )
    for attachment in attachments:
        if attachment.is_file():
            st.download_button(attachment.name, attachment.read_bytes(), file_name=attachment.name,
                               mime="application/pdf", key=f"original_{attachment.name}")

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
    group_scope = st.selectbox("Соединения для патентного черновика", (default_scope, *by_name))
    if group_scope in by_name:
        group_members = set(by_name[group_scope].members)

st.subheader("Формула Маркуша для заявки")
core = st.text_input("SMARTS каркаса (необязательно)", help="Если оставить пустым, RDKit предложит общую подструктуру.")
markush_signature = (core, group_scope, tuple(sorted(group_members or ())))
existing_markush = st.session_state.get("markush_report")
if existing_markush and existing_markush[0] != markush_signature:
    for old_state in ("markush_report", "draft_run", "run_scope", "patent_data", "validation"):
        st.session_state.pop(old_state, None)
    for section in SECTION_ORDER:
        st.session_state.pop(f"draft_edit_{section}", None)

if st.button("Рассчитать варианты Маркуша"):
    st.session_state.pop('markush_report', None)
    try:
        with st.spinner("Проверка каркаса по исходным структурам…"):
            reviewed = [row for row in compounds if row["patent_id"] not in conflicted_forms
                        and (group_members is None or row["patent_id"] in group_members)]
            if chemist_groups and not core.strip():
                calculated = grouped_markush(reviewed, chemist_groups, group_scope if group_members else None)
                fallback = False
            elif group_members is None:
                calculated, fallback = analyse_markush(reviewed, core), False
            else:
                if len(reviewed) != len(group_members):
                    raise ValueError("Сверьте химические формы исключённых соединений группы.")
                calculated, fallback = group_markush(reviewed, core)
            st.session_state["markush_report"] = (markush_signature, calculated, fallback)
    except (ValueError, RuntimeError) as error:
        st.error(f"Каркас для черновика не рассчитан. {error}")

if 'markush_report' in st.session_state and st.session_state['markush_report'][0] == markush_signature:
    _, report, used_fixed_scaffold = st.session_state["markush_report"]
    if used_fixed_scaffold:
        st.info("Для черновика взят меньший неизменный каркас. Все молекулы группы прошли обратную сборку. "
                "Переменные атомы показаны в отдельном отчёте группы.")
    if conflicted_forms:
        st.caption("Из расчёта каркаса исключены неподтверждённые химические формы: "
                   + ", ".join(sorted(conflicted_forms)))
    if hasattr(report, "formulas"):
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
        variant = st.radio("Вариант для черновика", options, horizontal=True)
        scope_variant = 'narrow' if variant == 'Узкий' else 'expanded'
    approval_key = 'approve_' + sha256(repr((input_signature, markush_signature, scope_variant)).encode()).hexdigest()
    approved = st.checkbox("Подтверждаю каркас, позиции и охват для черновика", key=approval_key)
    concise = st.radio("Объём заявки", ("Полная", "Краткая"), horizontal=True,
                       help="Краткая версия сохраняет формулы, Claims, рисунки и таблицу. "
                            "В Examples остаются идентификаторы соединений.") == "Краткая"
    scope = report.model_data(scope_variant)
    run_signature = (scope, tuple(settings.items()), prior_art, concise, synthesis)
    patent_data = build_patent_data(
        compounds, export_activity, synthesis, biology,
        markush_report=report, scope_variant=scope_variant, records_count=table_rows,
        activity_legend=activity_legend, background_sources=prior_art,
        excluded_synthesis=conflicted_forms,
        synthesis_schemes=synthesis_schemes,
    )
    validation = build_validation(patent_data)
    st.session_state['patent_data'] = patent_data
    st.session_state['validation'] = validation
    if 'draft_run' not in st.session_state:
        show_validation(validation)
    previous_scope = st.session_state.get('run_scope')
    if previous_scope is not None and previous_scope != run_signature:
        st.session_state.pop('draft_run', None)
        for section in SECTION_ORDER:
            st.session_state.pop(f'draft_edit_{section}', None)
    run = st.session_state.get('draft_run') if previous_scope == run_signature else None
    label = "Продолжить с места сбоя" if run and not run.complete else "Сформировать патентную заявку"
    if st.button(label, type="primary", disabled=not approved or not validation.ok or bool(activity_error)):
        if tabular_file and not matched:
            st.error("Исправьте сопоставление таблицы с SDF перед генерацией.")
        elif not (synthesis or biology or rows):
            st.error("Для черновика нужна записка с текстом или таблица измерений.")
        else:
            if run is None or run.complete:
                run = start_draft(compounds, synthesis, biology, scope, patent_data=patent_data, concise=concise)
                st.session_state['draft_run'] = run
                st.session_state['run_scope'] = run_signature
                for section in SECTION_ORDER:
                    st.session_state.pop(f'draft_edit_{section}', None)
            with st.status("Генерация черновика…", expanded=True) as status:
                try:
                    run.advance(YandexQwenService(), status.write)
                except YandexServiceError as error:
                    run.error = f"Подключение к Yandex AI Studio: {error}"
                except Exception:
                    logger.error("Неожиданная ошибка генерации.")
                    run.error = "Генерация приостановлена из-за неожиданной ошибки."
                if run.error:
                    status.update(label="Генерация приостановлена", state="error")
                else:
                    status.update(label="Разделы сформированы", state="complete", expanded=False)
            st.rerun()

if 'draft_run' in st.session_state:
    run = st.session_state['draft_run']
    if run.error:
        st.error(run.error)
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
                    draft[section] = st.text_area(section, value=content, height=360, key=f'draft_edit_{section}')
                else:
                    st.text(content)
    with st.expander("Диагностика генерации"):
        diagnostics = run.diagnostic_rows()
        if diagnostics:
            st.dataframe(pd.DataFrame(diagnostics), hide_index=True)
        st.text(run.text_health(draft).to_text())
    if draft:
        patent_data = run.patent_data or st.session_state.get('patent_data')
        validation = build_validation(patent_data, draft, complete=run.complete) if patent_data else st.session_state.get('validation')
        if validation:
            show_validation(validation)
        try:
            if validation and not validation.ok:
                raise ValueError("Исправьте ошибки проверки данных перед скачиванием.")
            require_scheme_positions(generated_draft.get("EXAMPLES", ""), draft.get("EXAMPLES", ""))
            title = "DRAFT INTERNATIONAL PATENT APPLICATION" if run.complete else "INCOMPLETE PATENT DRAFT"
            draft.setdefault('EXAMPLES', '')
            export_table = (
                (run.translated_table or patent_data.activity_table) if patent_data else activity
            )
            export_compounds = list(patent_data.in_scope()) if patent_data else compounds
            files = build_downloads(
                draft, export_table, export_compounds, title=title,
                markush=patent_data.markush_evidence if patent_data else None, patent_data=patent_data,
            )
        except ValueError as error:
            st.error(f"Экспорт проекта приостановлен. {error}")
        else:
            st.subheader("Экспорт")
            if run.complete:
                show_downloads(files, 'patent_application_draft', 'проект заявки')
            else:
                show_downloads(files, 'patent_application_incomplete', 'частичный черновик')
