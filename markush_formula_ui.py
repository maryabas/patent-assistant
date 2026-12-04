"""On-demand review and selection of chemically verified Markush formulas."""

from dataclasses import replace
from time import perf_counter
import streamlit as st

from chem_review import GroupedMarkush, StructureGroup, _roman_number
from markush_chem_cache import cached_report_bytes, prepare_formula_group
from markush_reports import individual_pdf, individual_txt, summary_pdf


def render_formula_selection(compounds, state, project_signature, record_time, cache_store=None):
    st.subheader("Формулы Маркуша")
    try:
        state.validate()
    except ValueError:
        st.info("Завершите распределение соединений перед расчётом формул.")
        return None

    whole = st.checkbox("Дополнительная общая формула для всего набора",
                        help="Будет рассчитана только если все структуры допускают проверяемый общий каркас.")
    subset = st.multiselect("Дополнительная формула для выбранных соединений", state.compound_ids,
                            help="Это дополнительное подсемейство; оно не изменяет основные группы.")
    with st.expander("Дополнительные настройки химического поиска"):
        mcs_timeout = int(st.number_input("Лимит поиска MCS, секунд", min_value=5, max_value=120,
                                          value=30, step=5,
                                          help="Если время истечёт, формула не считается проверенной. "
                                               "Можно изменить состав группы или повторить расчёт с другим лимитом."))
    request_signature = (project_signature, state.signature(), whole, tuple(subset), mcs_timeout)
    saved = st.session_state.get("group_formula_results")
    if saved and saved[0] != request_signature:
        st.session_state.pop("group_formula_results", None)
        st.session_state.pop("markush_report", None)
        st.session_state.pop("confirmed_markush_formulas", None)
        saved = None
    if st.button("Рассчитать и проверить формулы", type="primary"):
        started = perf_counter()
        choices = {"Основные структурные группы": state.groups}
        if whole:
            choices["Общая формула"] = (StructureGroup("Весь набор", state.compound_ids),)
        if subset:
            choices["Дополнительная формула"] = (StructureGroup("Выбранные соединения", tuple(subset)),)
        results, errors = {}, {}
        diagnostic_rows = []
        total_groups = sum(map(len, choices.values()))
        completed_groups = 0
        with st.status("Подготовка химического расчёта…", expanded=False) as status:
            for label, groups in choices.items():
                kind = ("general" if label == "Общая формула" else
                        "additional" if label == "Дополнительная формула" else "group")
                reports, reviews, definitions = [], [], []
                for group in groups:
                    status.update(label=f"{group.name}: поиск каркаса и проверка · "
                                        f"готово {completed_groups} из {total_groups} · "
                                        f"прошло {perf_counter() - started:.1f} с")
                    group_started = perf_counter()
                    stages = {}
                    cache_hit = False
                    try:
                        report, review, entries, stages = prepare_formula_group(
                            compounds, group, kind, store=cache_store, mcs_timeout=mcs_timeout)
                        cache_hit = stages["cache_hit"]
                        reports.append(report)
                        reviews.append(review)
                        definitions.append(entries)
                        record_time("Химический расчёт · " + group.name, perf_counter() - group_started)
                    except (ValueError, RuntimeError, TimeoutError) as error:
                        errors[f"{label} · {group.name}"] = str(error)
                    finally:
                        completed_groups += 1
                        diagnostic_rows.append({"Группа": group.name, "Результат": "кэш" if cache_hit else
                                                "ошибка" if f"{label} · {group.name}" in errors else "рассчитано",
                                                "Время, с": round(perf_counter() - group_started, 3),
                                                **{key: round(value, 3) for key, value in stages.items()}})
                if reports:
                    results[label] = (GroupedMarkush(
                        tuple(formula for report in reports for formula in report.formulas),
                        tuple(image for report in reports for image in report.formula_images),
                        tuple(record for report in reports for record in report.records)),
                        reviews, definitions)
            status.update(label=f"Химический расчёт: готово {completed_groups} из {total_groups} · "
                                f"прошло {perf_counter() - started:.1f} с",
                          state="error" if errors else "complete")
        # Document numbering is independent of calculation order.  Calculate
        # families first, then place an available general formula first.
        results = {label: results[label] for label in
                   ("Общая формула", "Основные структурные группы", "Дополнительная формула") if label in results}
        number = 0
        for label, (report, reviews, definitions) in list(results.items()):
            formulas, records = [], []
            for formula, record in zip(report.formulas, report.records, strict=True):
                number += 1
                name = f"Formula ({_roman_number(number)})"
                formulas.append({**formula, "name": name})
                group_name = (f"Structural group {number}" if record.kind == "group" else record.group_name)
                records.append(replace(record, name=name, group_name=group_name))
            results[label] = (replace(report, formulas=tuple(formulas), records=tuple(records)), reviews, definitions)
        st.session_state["group_formula_results"] = (request_signature, results, errors)
        st.session_state["chemical_diagnostics"] = diagnostic_rows
        st.session_state.pop("markush_report", None)
        st.session_state.pop("confirmed_markush_formulas", None)
        record_time("Построение формулы Маркуша", perf_counter() - started)
        saved = st.session_state["group_formula_results"]
    if not saved:
        return None
    _, results, errors = saved
    for label, error in errors.items():
        st.warning(f"{label}: {error}. Измените распределение и повторите расчёт.")
    if diagnostics := st.session_state.get("chemical_diagnostics"):
        with st.expander("Диагностика химического расчёта"):
            st.dataframe(diagnostics, hide_index=True)
    primary = results.get("Основные структурные группы")
    for label, (report, reviews, definitions) in results.items():
        with st.expander(label, expanded=label == "Основные структурные группы"):
            for formula, image, review, entries in zip(report.formulas, report.formula_images,
                                                       reviews, definitions, strict=True):
                st.markdown(f"**{review.group.name} · {formula['name']}**")
                st.image(image, width=760)
                st.write("Соединения: " + ", ".join(review.group.members))
                st.write(f"Обратная сборка: {len(review.reconstructed)} из {len(review.group.members)}")
                x_values = [(column, sorted({row[index] for row in review.rows}))
                            for index, column in enumerate(review.columns) if column.startswith("X")]
                for name, values in x_values:
                    st.write(f"{name}: {', '.join(values)}")
                for entry in entries:
                    st.write(entry)
                if review.ambiguity:
                    st.warning(f"Несколько соответствий каркасу: {review.ambiguity} соединений. Проверьте позиции.")
                with st.expander("Технические данные"):
                    st.code(review.smarts)
                    st.dataframe(review.rows)
    all_records = tuple(record for report, _, _ in results.values() for record in report.records)
    confirmed_ids = {record.identifier for record in st.session_state.get("confirmed_markush_formulas", ())
                     if record.user_confirmed}
    with st.expander("Скачать отчёты Маркуша"):
        selected_record = st.selectbox("Формула для отчёта", all_records,
                                       format_func=lambda record: f"{record.name} · {record.group_name}")
        display_record = replace(selected_record, user_confirmed=selected_record.identifier in confirmed_ids)
        st.download_button("PNG", selected_record.image,
                           file_name=f"markush_{selected_record.identifier}.png", mime="image/png")
        pdf, _ = cached_report_bytes(cache_store, "pdf", (display_record,),
                                     lambda: individual_pdf(display_record))
        txt, _ = cached_report_bytes(cache_store, "txt", (display_record,),
                                     lambda: individual_txt(display_record))
        summary, _ = cached_report_bytes(cache_store, "summary", all_records,
                                         lambda: summary_pdf(all_records))
        st.download_button("PDF", pdf,
                           file_name=f"markush_{selected_record.identifier}.pdf", mime="application/pdf")
        st.download_button("TXT", txt,
                           file_name=f"markush_{selected_record.identifier}.txt", mime="text/plain")
        st.download_button("Сводная таблица PDF", summary,
                           file_name="markush_summary.pdf", mime="application/pdf")
    if not primary:
        st.warning("Формулы основных групп должны пройти обратную сборку до подготовки черновика.")
        return None
    # The patent uses the same numbered set that the review screen displays.
    # Selecting a single family here silently discarded the other verified groups.
    reports = [item[0] for item in results.values()]
    combined = replace(reports[0],
                       formulas=tuple(formula for report in reports for formula in report.formulas),
                       formula_images=tuple(image for report in reports for image in report.formula_images),
                       records=tuple(record for report in reports for record in report.records))
    return "All verified formulas", combined, request_signature
