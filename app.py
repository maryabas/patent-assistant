import logging
import sys
from hashlib import sha256
from io import BytesIO

import pandas as pd
import streamlit as st

from document_language import english_activity_headers
from llm_service import YandexQwenService, YandexServiceError
from parser import DataParser
from patent_docx import display_activity_rows, draw_scaffold
from patent_draft import SECTION_ORDER, SUMMARY_WORD_LIMIT, start_draft
from patent_generator import PatentWorkflow
from patent_pdf import docx_to_pdf
from patent_markush import analyse_markush


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ai_assistant.app")


def build_downloads(draft, activity_table, compounds, *, title="DRAFT INTERNATIONAL PATENT APPLICATION", markush=None):
    buffer = BytesIO()
    PatentWorkflow.export_to_docx(draft, buffer, activity_table=activity_table,
                                    compounds=compounds, title=title, markush=markush)
    word = buffer.getvalue()
    try:
        pdf = docx_to_pdf(word)
    except Exception:
        logger.exception("Ошибка при экспорте в PDF.")
        pdf = None
    return word, pdf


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
st.title("🧪 AI-генератор патентных заявок на биологически активные соединения")

st.subheader("1. Загрузка исходных данных")
col1, col2 = st.columns(2)

with col1:
    sdf_file = st.file_uploader("Химические структуры (SDF)", type=["sdf"])
    tabular_file = st.file_uploader(
        "Экспериментальные результаты (Excel / CSV, необязательно)", type=["csv", "xlsx", "xls"]
    )

with col2:
    synth_file = st.file_uploader("Записка синтетика (DOCX / TXT)", type=["docx", "txt"])
    bio_file = st.file_uploader("Записка биолога (DOCX / TXT)", type=["docx", "txt"])


uploads = (sdf_file, tabular_file, synth_file, bio_file)
input_signature = tuple((file.name, sha256(file.getvalue()).digest()) if file else None for file in uploads)
if st.session_state.get('input_signature') != input_signature:
    st.session_state['input_signature'] = input_signature
    for key in ('inputs', 'source_downloads', 'markush_report', 'draft_run', 'run_scope'):
        st.session_state.pop(key, None)

if st.button("Проверить файлы"):
    try:
        if not sdf_file:
            raise ValueError("Загрузите SDF со структурами.")
        structures = DataParser.parse_sdf(sdf_file.getvalue())
        if not structures:
            raise ValueError("В SDF не найдено пригодных для чтения структур.")
        records = DataParser.parse_tabular(tabular_file.getvalue(), tabular_file.name) if tabular_file else []
        synthesis = DataParser.parse_note(synth_file.getvalue(), synth_file.name) if synth_file else ""
        biology = DataParser.parse_note(bio_file.getvalue(), bio_file.name) if bio_file else ""
        compounds = PatentWorkflow.unify_compounds(structures, records)
        columns, rows = PatentWorkflow.build_activity_table(compounds)
        st.session_state['inputs'] = (compounds, len(records), synthesis, biology, (english_activity_headers(columns), rows))
    except ValueError as error:
        st.error(f"Чтение и сопоставление: {error}")
    except Exception:
        logger.exception("Ошибка чтения исходных файлов.")
        st.error("Не удалось прочитать исходные файлы. Подробности в терминале.")

if 'inputs' not in st.session_state:
    st.stop()

compounds, table_rows, synthesis, biology, activity = st.session_state['inputs']
columns, rows = activity
matched = sum(bool(compound['bio_activity']) for compound in compounds)
if tabular_file:
    st.info(f"Найдено структур: {len(compounds)}. Строк в таблице: {table_rows}. Сопоставлено: {matched}.")
    if not matched:
        st.warning("Совпадений по номеру соединения нет. Проверьте идентификаторы SDF и таблицы.")
else:
    st.info(f"Найдено структур: {len(compounds)}. Отдельная таблица результатов не загружена.")
if any(compound['ambiguous_source_id'] for compound in compounds):
    st.warning("В SDF есть повторяющиеся идентификаторы. Связи для этих записей требуют проверки.")
if rows:
    with st.expander("Исходные измерения и категории", expanded=True):
        st.caption("— = значение отсутствует в исходных данных.")
        st.dataframe(pd.DataFrame(display_activity_rows(rows), columns=columns), hide_index=True)
if st.button("Подготовить выгрузку исходных данных"):
    st.session_state['source_downloads'] = build_downloads(
        {"EXAMPLES": ""}, activity, compounds, title="SOURCE DATA AND STRUCTURES",
    )
if 'source_downloads' in st.session_state:
    show_downloads(st.session_state['source_downloads'], 'source_data_and_structures', 'исходные данные')

st.subheader("2. Проверка формулы Маркуша")
core = st.text_input("SMARTS каркаса (необязательно)", help="Если оставить пустым, RDKit предложит общую подструктуру.")
if st.button("Рассчитать варианты Маркуша"):
    st.session_state.pop('markush_report', None)
    try:
        with st.spinner("Проверка каркаса по исходным структурам…"):
            st.session_state['markush_report'] = (core, analyse_markush(compounds, core))
    except ValueError as error:
        st.error(str(error))

if 'markush_report' in st.session_state and st.session_state['markush_report'][0] == core:
    report = st.session_state['markush_report'][1]
    st.code(report.core_smiles)
    st.image(draw_scaffold(report.core_smiles), width=460)
    st.caption("Номера на диаграмме соответствуют позициям R в таблице.")
    st.dataframe(pd.DataFrame(report.rows, columns=['Compound', 'Source ID', *report.positions]), hide_index=True)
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
    approval_key = 'approve_' + sha256((str(input_signature) + report.core_smarts + variant).encode()).hexdigest()
    approved = st.checkbox("Каркас, R-группы и охват проверены химиком", key=approval_key)
    scope = report.model_data('narrow' if variant == 'Узкий' else 'expanded')
    previous_scope = st.session_state.get('run_scope')
    run = st.session_state.get('draft_run') if previous_scope == scope else None
    label = "Продолжить с места сбоя" if run and not run.complete else "Сформировать патентную заявку"
    if st.button(label, type="primary", disabled=not approved):
        if tabular_file and not matched:
            st.error("Исправьте сопоставление таблицы с SDF перед генерацией.")
        elif not (synthesis or biology or rows):
            st.error("Для черновика нужна записка с текстом или таблица измерений.")
        else:
            if run is None or run.complete:
                run = start_draft(compounds, synthesis, biology, scope)
                st.session_state['draft_run'] = run
                st.session_state['run_scope'] = scope
                for section in SECTION_ORDER:
                    st.session_state.pop(f'draft_edit_{section}', None)
            with st.status("Генерация черновика…", expanded=True) as status:
                try:
                    run.advance(YandexQwenService(), status.write)
                except YandexServiceError as error:
                    run.error = f"Подключение к Yandex AI Studio: {error}"
                except Exception:
                    logger.exception("Неожиданная ошибка генерации.")
                    run.error = "Генерация приостановлена. Подробности ошибки в терминале."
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
    draft = run.sections()
    if draft:
        st.subheader("3. Черновик" if run.complete else "3. Сохранённые разделы")
        for tab, (section, content) in zip(st.tabs(list(draft)), draft.items()):
            with tab:
                if run.complete:
                    draft[section] = st.text_area(section, value=content, height=360, key=f'draft_edit_{section}')
                else:
                    st.text(content)
        try:
            if 'SUMMARY' in draft and len(draft['SUMMARY'].split()) > SUMMARY_WORD_LIMIT:
                raise ValueError("Summary превышает 200 слов. Сократите этот раздел перед скачиванием.")
            title = "DRAFT INTERNATIONAL PATENT APPLICATION" if run.complete else "INCOMPLETE PATENT DRAFT"
            # The source table is available even if Examples has not yet been generated.
            draft.setdefault('EXAMPLES', '')
            files = build_downloads(draft, activity, compounds, title=title, markush=st.session_state['run_scope'])
        except ValueError as error:
            st.error(f"Экспорт проекта приостановлен. {error}")
        else:
            if run.complete:
                show_downloads(files, 'patent_application_draft', 'проект заявки')
            else:
                show_downloads(files, 'patent_application_incomplete', 'частичный черновик')
