import logging
import sys
from io import BytesIO

import pandas as pd
import streamlit as st

from document_language import prepare_english_document
from llm_service import YandexQwenService, YandexServiceError
from parser import DataParser
from patent_generator import PatentWorkflow
from patent_pdf import docx_to_pdf


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ai_assistant.app")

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

if st.button("Сформировать патентную заявку", type="primary"):
    if not sdf_file or not (synth_file or bio_file or tabular_file):
        st.error("Загрузите SDF со структурами и хотя бы одну записку или таблицу результатов.")
        st.stop()

    previous_draft, _ = st.session_state.pop("patent_document", ({}, ([], [])))
    st.session_state.pop("patent_compounds", None)
    st.session_state.pop("patent_activity_uploaded", None)
    for section in previous_draft:
        st.session_state.pop(f"patent_section_{section}", None)

    with st.status("Парсинг файлов и сопоставление соединений...", expanded=True) as status_box:
        try:
            service = YandexQwenService()
            workflow = PatentWorkflow(service)
            sdf_data = DataParser.parse_sdf(sdf_file.getvalue())
            if not sdf_data:
                raise ValueError("Не удалось прочитать ни одной структуры из SDF-файла.")

            bio_data = (
                DataParser.parse_tabular(tabular_file.getvalue(), tabular_file.name)
                if tabular_file else []
            )
            unified_compounds = workflow.unify_compounds(sdf_data, bio_data)
            st.session_state["patent_compounds"] = unified_compounds
            st.session_state["patent_activity_uploaded"] = tabular_file is not None

            synth_text = (
                DataParser.parse_note(synth_file.getvalue(), synth_file.name) if synth_file else ""
            )
            bio_text = (
                DataParser.parse_note(bio_file.getvalue(), bio_file.name) if bio_file else ""
            )
            if not (synth_text.strip() or bio_text.strip() or bio_data):
                raise ValueError("В загруженных записках и таблице не найдено текста или строк результатов.")

            status_box.update(label="Генерация разделов патентной заявки...")
            draft = workflow.draft_application(
                unified_compounds,
                synth_text,
                bio_text,
                progress_callback=status_box.write,
            )
            st.session_state["patent_document"] = prepare_english_document(
                service,
                draft,
                PatentWorkflow.build_activity_table(unified_compounds),
                (compound["original_id"] for compound in unified_compounds),
                progress_callback=status_box.write,
            )
            status_box.update(label="Проект патентной заявки сформирован", state="complete", expanded=False)
        except (YandexServiceError, ValueError) as error:
            status_box.update(label="Произошла ошибка при выполнении", state="error")
            st.error(str(error))
        except Exception:
            logger.exception("Ошибка при формировании проекта заявки.")
            status_box.update(label="Произошла ошибка при выполнении", state="error")
            st.error("Не удалось обработать данные. Подробности доступны в журнале приложения.")

if "patent_compounds" in st.session_state:
    compounds = st.session_state["patent_compounds"]
    matched_count = sum(bool(compound["bio_activity"]) for compound in compounds)
    if st.session_state.get("patent_activity_uploaded"):
        st.info(f"Найдено структур: {len(compounds)}. Сопоставлено с таблицей: {matched_count}.")
    else:
        st.info(f"Найдено структур: {len(compounds)}. Отдельная таблица результатов не загружена.")
    if any(compound.get("ambiguous_source_id") for compound in compounds):
        st.warning(
            "Некоторые записи SDF имеют одинаковые имена. Сопоставление этих структур "
            "с номерами из записки и таблицы требует уникальных исходных ID."
        )

    with st.expander("Предпросмотр сопоставленных данных (первые 5 соединений)"):
        st.json(compounds[:5])

if "patent_document" in st.session_state:
    draft, activity_table = st.session_state["patent_document"]
    st.subheader("2. Сформированный проект заявки")
    tabs = st.tabs(list(draft))
    edited_draft = {}
    for tab, (section, content) in zip(tabs, draft.items()):
        with tab:
            edited_draft[section] = st.text_area(
                section, value=content, height=450, key=f"patent_section_{section}"
            )

            if section == "EXAMPLES" and activity_table[1]:
                columns, rows = activity_table
                st.caption("Экспериментальные результаты из загруженной таблицы")
                st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True)

    document = BytesIO()
    PatentWorkflow.export_to_docx(edited_draft, document, activity_table=activity_table)
    docx_data = document.getvalue()
    st.download_button(
        label="📄 Скачать проект заявки (.DOCX)",
        data=docx_data,
        file_name="patent_application_draft.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


    try:
        pdf_data = docx_to_pdf(docx_data)
    except Exception:
        logger.exception("Ошибка при экспорте в PDF.")
        st.warning("Проект доступен в DOCX. При создании PDF произошла ошибка.")
    else:
        st.download_button(
            label="Скачать проект заявки (.PDF)",
            data=pdf_data,
            file_name="patent_application_draft.pdf",
            mime="application/pdf",
        )