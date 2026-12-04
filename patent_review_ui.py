"""Streamlit views for reconciliation and disclosure settings."""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256

import pandas as pd
import streamlit as st

from patent_disclosure import (
    Disclosure, MISSING_LABELS, MODES, ResultRule, is_mass_to_charge, make_interval, measurement_interval,
    measurement_key, project_results, result_measurements, validate_rule,
)
from patent_project import (
    SKIP, conflict_groups, disclosure_guard, public_presentation, resolved_review, source_row, unlinked_notes,
)
from patent_requirements import extract_requirements


MODE_NAMES = dict(zip(MODES, ("Точные значения", "Категории", "Диапазоны", "Точные значения и категории")))
ERROR_STATUSES = {"conflict", "excel_error", "uncached_formula", "identity_conflict"}
AMBIGUOUS_STATUSES = {"ambiguous", "unmatched", "unlinked"}


def _key(*parts):
    return "project_" + sha256(repr(parts).encode()).hexdigest()[:20]


def studies(data):
    return sorted({m.target for c in (*data.compounds, *data.control_samples) for m in c.measurements if m.target}
                  | {n.study for n in data.source_notes if n.study}, key=str.casefold)


def source_label(source):
    return source.label() if source else ""


def _study_status(values, has_note):
    statuses = {value.status for value in values}
    if "conflict" in statuses:
        return "Конфликт"
    if statuses & (ERROR_STATUSES | AMBIGUOUS_STATUSES):
        return "Требует проверки"
    return "Есть" if has_note or any(value.value for value in values if value.status == "matched") else "Нет данных"


def show_review(data):
    study_names = studies(data)
    synthesis_count = sum(any(n.kind in {"synthesis", "analogy"} for n in c.source_notes) for c in data.compounds)
    st.subheader("Сопоставление источников")
    st.caption(f"Соединения с описанием синтеза · {synthesis_count} из {len(data.compounds)}"
               f"    |    Исследования · {len(study_names)}")
    unresolved = {m.source.original_id for m in data.unresolved_measurements}
    matrix, flags = [], []
    for compound in data.compounds:
        kinds = {note.kind for note in compound.source_notes}
        synthesis = ("Есть" if kinds & {"synthesis", "analogy", "synthesis_scheme"} else
                     "Требует проверки" if compound.ambiguous_source_id else "Нет данных")
        row = {"Соединение": compound.patent_id, "Исходный ID": compound.source_id,
               "Структура": source_label(compound.structure_source), "Синтез": synthesis}
        for study in study_names:
            row["ЯМР" if study == "NMR" else study] = _study_status(
                [m for m in compound.measurements if m.target == study],
                any(n.kind == "analytical" and n.study == study for n in compound.source_notes),
            )
        states = {m.status for m in compound.measurements}
        flags.append(("Нет данных" in row.values(), bool(states & ERROR_STATUSES),
                      compound.ambiguous_source_id or compound.source_id in unresolved))
        matrix.append(row)
    options = ("Все соединения", "С отсутствующими данными", "С ошибками", "С неоднозначным сопоставлением")
    filter_by = st.selectbox("Показать соединения", options, key=_key("review_filter"))
    visible = [row for row, flag in zip(matrix, flags) if filter_by == options[0] or flag[options.index(filter_by) - 1]]
    if visible:
        st.dataframe(pd.DataFrame(visible), hide_index=True)
    elif matrix:
        st.caption("Соединений с выбранным статусом нет.")
    st.caption("«Есть» — найдена запись, «Нет данных» — допустимый пропуск, "
               "«Требует проверки» — нужна сверка, «Конфликт» — источники расходятся. "
               "Для ЯМР статус отражает наличие записи, включая извлечённые сигналы.")
    if data.validation.issues or data.source_notes or study_names:
        with st.expander("Подробности проверки"):
            for issue in data.validation.issues:
                st.text(issue.message + (f" ({issue.source_ref})" if issue.source_ref else ""))
            details = [m for c in (*data.compounds, *data.control_samples) for m in c.measurements]
            details.extend(data.unresolved_measurements)
            if details:
                st.dataframe(pd.DataFrame([
                    {"ID": m.source.original_id, "Исследование": m.target, "Показатель": m.parameter,
                     "Значение": m.value, "Единица": m.unit or ("Безразмерная величина" if is_mass_to_charge(m.parameter) else ""),
                     "Ион": next((value for name, value in m.context if name == "ion"), ""),
                     "Знак": m.qualifier, "Источник": source_label(m.source)}
                    for m in details
                ]), hide_index=True)
            notes = [n for n in data.source_notes if n.kind != "requirements"]
            if notes:
                st.dataframe(pd.DataFrame([
                    {"Источник": source_label(n.source), "Исследование": n.study, "Текст": n.text} for n in notes
                ]), hide_index=True)
    requirements = [n for n in data.source_notes if n.kind == "requirements"]
    if requirements:
        with st.expander("Записка руководителя"):
            for note in requirements:
                st.text(note.text)


def _conflict_choices(records, prefix):
    choices = {}
    for key, values in conflict_groups(records).items():
        labels = {m.source: f"{m.value} {m.unit} · {source_label(m.source)}" for m in values}
        choice = st.selectbox(
            f"{prefix} · {key[0]} {key[1]}", [None, *labels], key=_key("source", prefix, key, tuple(labels)),
            format_func=lambda value: "Выберите подтверждённый источник" if value is None else labels[value],
        )
        if choice is not None:
            choices[key] = choice
    return choices


def correct_sources(data):
    st.subheader("Результат проверки")
    critical_codes = {"unreadable_structure_file", "incomplete_sdf_record", "unreadable_source",
                      "unreadable_synthesis_scheme", "ambiguous_identifier_columns"}
    critical = [issue for issue in data.validation.issues if issue.code in critical_codes]
    cell_errors = [issue for issue in data.validation.issues if issue.code in {"uncached_formula", "excel_error"}]
    for issue in (*critical, *cell_errors):
        st.error(issue.message + (f" ({issue.source_ref})" if issue.source_ref else ""))
    skip_bad_cells = not cell_errors or st.checkbox(
        "Оставить ячейки с ошибками и формулами без результата незаполненными",
        key=_key("confirmed_missing_cells"),
    )
    if not data.compounds:
        st.error("Загрузите SDF с читаемыми структурами.")
        return data, True
    duplicates = any(c.ambiguous_source_id for c in data.compounds)
    editable = [c for c in data.compounds if c.ambiguous_source_id or not c.source_id]
    unmatched_notes = unlinked_notes(data)
    missing_rows = {source_row(m.source): m for m in data.unresolved_measurements}
    destinations = [None, *(c.patent_id for c in data.compounds), SKIP]
    labels = {c.patent_id: f"{c.patent_id} · {c.source_id} · {source_label(c.structure_source)}"
              for c in data.compounds}
    display = lambda value: labels.get(value, value or "Выберите соединение")
    links, note_links, unit_edits, structure_ids = {}, {}, {}, {}
    all_samples = (*data.compounds, *data.control_samples)
    has_conflicts = any(conflict_groups(c.measurements) for c in all_samples)
    needs_review = bool(missing_rows or unmatched_notes or has_conflicts or duplicates)
    if needs_review:
        st.warning("Некоторые записи требуют сверки. Для каждой выберите связь, источник или исключение.")
    source_units = defaultdict(set)
    has_mass_to_charge = False
    for sample in all_samples:
        for measurement in sample.measurements:
            if not measurement.value:
                continue
            if is_mass_to_charge(measurement.parameter):
                has_mass_to_charge = True
            elif measurement.unit or measurement_interval(measurement) is not None:
                source_units[measurement_key(measurement)].add(measurement.unit or "не указана")
    measurement_keys = sorted(source_units)
    if needs_review or measurement_keys or editable or has_mass_to_charge:
        with st.expander("Исправление сопоставлений и единиц", expanded=needs_review):
            for compound in editable:
                corrected = st.text_input(
                    f"{compound.patent_id} · идентификатор для сопоставления",
                    value=compound.source_id, key=_key("structure_id", compound.internal_id),
                    help=f"Исходная запись сохранится. Источник: {source_label(compound.structure_source)}.",
                ).strip()
                if corrected:
                    structure_ids[compound.patent_id] = corrected
                    labels[compound.patent_id] = f"{compound.patent_id} · {corrected} · {source_label(compound.structure_source)}"
            for key, value in missing_rows.items():
                links[key] = st.selectbox(
                    f"{value.source.original_id or 'Без ID'} · {source_label(value.source)}", destinations,
                    key=_key("row", key), format_func=display,
                )
            for key, notes in unmatched_notes.items():
                note_links[key] = st.selectbox(
                    f"Записка синтеза · {source_label(notes[0].source)}", destinations,
                    key=_key("note", key), format_func=display,
                )
            if has_mass_to_charge:
                st.caption("m/z — безразмерная величина. Значение и обозначение иона доступны в подробностях проверки.")
            if measurement_keys:
                edit = st.selectbox("Исправить обозначение единицы", [None, *measurement_keys],
                                    format_func=lambda k: f"{k[0]} · {k[1]} · {k[2] or 'единица не указана'}" if k else "Выберите показатель",
                                    key=_key("edit_unit"))
                for key in measurement_keys:
                    widget = _key("unit_correction", key)
                    memory = widget + "_saved"
                    if edit == key:
                        correction = st.text_input("Подтверждённая единица для исходных чисел", value=key[2],
                                                   key=widget, help="Исправляет обозначение. Для пересчёта чисел используйте настройки представления.")
                        st.session_state[memory] = correction
                    if memory in st.session_state and st.session_state[memory] != key[2]:
                        unit_edits[key] = st.session_state[memory]
                if unit_edits:
                    st.dataframe(pd.DataFrame([
                        {"Исследование": key[0], "Показатель": key[1],
                         "В источнике": ", ".join(sorted(source_units[key])),
                         "После исправления": unit or "не указана"}
                        for key, unit in unit_edits.items()
                    ]), hide_index=True)
            working = resolved_review(data, links, note_links, unit_edits, {}, {}, structure_ids=structure_ids)
            selected = {c.patent_id: _conflict_choices(c.measurements, c.patent_id) for c in working.compounds}
            control_choices = {i: _conflict_choices(c.measurements, f"Контроль {i + 1}")
                               for i, c in enumerate(working.control_samples)}
            working = resolved_review(data, links, note_links, unit_edits, selected, control_choices,
                                      structure_ids=structure_ids)
    else:
        working = data
    open_items = bool(working.unresolved_measurements or any(value is None for value in note_links.values())
                      or any(conflict_groups(c.measurements) for c in (*working.compounds, *working.control_samples)))
    if any(c.ambiguous_source_id for c in working.compounds) and not open_items:
        open_items = not st.checkbox(
            "Подтверждаю, что структуры с одинаковыми исходными ID различены по записям SDF",
            key=_key("duplicate_confirm"),
        )
    attention = open_items or bool(critical) or not skip_bad_cells
    if not attention:
        st.success(f"Проверка завершена. Доступно {len(working.compounds)} соединений.")
    return working, attention


def _rule_label(rule):
    return MODE_NAMES[rule.mode] + (" · " + ", ".join(i.name or i.label() for i in rule.intervals) if rule.intervals else "")


def _edit_rule(key, initial, control, errors, warnings):
    stamp = ("rule", control, key, initial)
    mode = st.selectbox("Представление", MODES, index=MODES.index(initial.mode),
                        format_func=MODE_NAMES.get, key=_key(*stamp, "mode"))
    unit = key[2] if is_mass_to_charge(key[1]) else st.text_input(
        "Единица в заявке", initial.unit or key[2], key=_key(*stamp, "unit"),
    )
    missing = st.selectbox("Пропуск", tuple(MISSING_LABELS), index=tuple(MISSING_LABELS).index(initial.missing),
                           format_func={"dash": "Прочерк", "text": "Not available", "blank": "Пустая ячейка"}.get,
                           key=_key(*stamp, "missing"))
    intervals, outside = (), initial.outside
    try:
        if mode != "exact":
            st.caption("Оставьте границу пустой, если она не ограничена. Строки можно добавлять и удалять.")
            frame = pd.DataFrame({
                "Название": pd.Series([i.name for i in initial.intervals], dtype=str),
                "Нижняя": pd.Series([str(i.lower) if i.lower is not None else "" for i in initial.intervals], dtype=str),
                "Включить нижнюю": pd.Series([i.include_lower for i in initial.intervals], dtype=bool),
                "Верхняя": pd.Series([str(i.upper) if i.upper is not None else "" for i in initial.intervals], dtype=str),
                "Включить верхнюю": pd.Series([i.include_upper for i in initial.intervals], dtype=bool),
            })
            grid = st.data_editor(frame, num_rows="dynamic", hide_index=True, key=_key(*stamp, "intervals"))
            intervals = tuple(make_interval(lower, upper, bool(left), bool(right), name or "")
                              for name, lower, left, upper, right in grid.itertuples(index=False, name=None))
            outside = st.selectbox("Если значение не помещается в интервал", ("review", "omit"),
                                   index=int(initial.outside == "omit"), key=_key(*stamp, "outside"),
                                   format_func={"review": "Запросить решение", "omit": "Показать как пропуск"}.get)
        rule = ResultRule(mode, intervals, unit.strip(), outside, missing)
        warnings.extend(f"{key[0]} · {key[1]}: {warning}" for warning in validate_rule(rule, key[2]))
    except ValueError as error:
        errors.append(f"{key[0]} · {key[1]}: {error}")
        return initial
    return rule


def _settings_keys(groups):
    return sorted({measurement_key(m) for values in groups for m in values if measurement_interval(m) is not None})


def disclosure_settings(data):
    st.subheader("Представление результатов и требования к заявке")
    keys = _settings_keys(result_measurements(c) for c in data.compounds)
    control_keys = _settings_keys(c.measurements for c in data.control_samples)
    text = "\n".join(note.text for note in data.source_notes if note.kind == "requirements")
    proposal = extract_requirements(text, keys, control_keys)
    defaults = proposal.config
    for warning in proposal.review:
        st.info(warning)
    opts = {}, {}
    missing_choices = tuple(MISSING_LABELS)
    widths = st.columns(2)
    errors, warnings, changed = [], [], []
    with widths[0]:
        if proposal.source_id_conflict:
            choice = st.selectbox("Исходные идентификаторы: выберите правило", [None, False, True],
                                  format_func={None: "Выберите правило", False: "Скрыть", True: "Показать"}.get,
                                  key=_key("id_conflict"))
            if choice is None:
                errors.append("Разрешите противоречие о раскрытии исходных идентификаторов.")
            show_ids = bool(choice)
        else:
            show_ids = st.checkbox("Показывать исходные идентификаторы в заявке",
                                   value=defaults.show_source_ids, key=_key("show_ids"))
        keep_controls = st.checkbox("Включать контрольные образцы", value=defaults.keep_controls, key=_key("keep_controls"))
    with widths[1]:
        missing = st.selectbox("Пропуски по умолчанию", missing_choices, index=missing_choices.index(defaults.missing),
                               format_func={"dash": "Прочерк", "text": "Not available", "blank": "Пустая ячейка"}.get,
                               key=_key("missing"))
    for control, key, choices in proposal.alternatives:
        chosen = st.selectbox(
            f"Противоречие в записке · {key[0]} {key[1]}", [None, *choices], key=_key("requirements_conflict", control, key),
            format_func=lambda rule: _rule_label(rule) if rule else "Выберите правило",
        )
        if chosen is None:
            errors.append(f"{key[0]} · {key[1]}: выберите правило из противоречащих требований.")
        else:
            opts[control][key] = chosen
    for control, group in ((False, keys), (True, control_keys if keep_controls else ())):
        by_study = defaultdict(list)
        for key in group:
            by_study[key[0]].append(key)
        for study, group_keys in by_study.items():
            with st.expander(f"{'Контрольные образцы · ' if control else ''}{study}"):
                for key in group_keys:
                    unit_label = "безразмерная величина" if is_mass_to_charge(key[1]) else key[2] or "единица не указана"
                    st.markdown(f"**{key[1] or study} · {unit_label}**")
                    initial = opts[control].get(key) or defaults.rule(key, control=control)
                    needs_intervals = not control and key in proposal.missing_intervals
                    if needs_intervals:
                        st.info("Записка ограничивает раскрытие точных значений. Укажите интервалы.")
                        initial = ResultRule("category")
                    initial = replace(initial, missing=missing)
                    updated = _edit_rule(key, initial, control, errors, warnings)
                    opts[control][key] = updated
                    if (needs_intervals and updated.mode in {"exact", "both"}) or (
                            key in dict(defaults.controls if control else defaults.rules) and
                            (initial.mode, initial.intervals, initial.unit or key[2]) !=
                            (updated.mode, updated.intervals, updated.unit or key[2])):
                        changed.append(f"{study} · {key[1]}")
    with st.expander("Указания к заявке"):
        claims = st.text_area("Требования к содержанию Claims", value=defaults.claims,
                              help="Проверьте указания при согласовании формулы и редактуре Claims.",
                              key=_key("claims"))
        claim_subfamilies = st.checkbox("Включать зависимые пункты для подтверждённых подсемейств",
                                        value=defaults.claim_subfamilies, key=_key("claim_subfamilies"))
        instructions = st.text_area("Дополнительные указания для текста заявки", key=_key("instructions"))
        prior_art = st.text_area("Ссылки на подтверждённые источники уровня техники", key=_key("prior_art"))
    if text and (show_ids != defaults.show_source_ids or keep_controls != defaults.keep_controls or
                 (defaults.claims and claims != defaults.claims)):
        changed.append("общие требования к раскрытию и Claims")
    config = Disclosure(tuple(opts[False].items()), tuple(opts[True].items()), show_ids, keep_controls,
                        missing, claims, instructions, claim_subfamilies)
    presentation = None if errors else project_results(data, config)
    for warning in dict.fromkeys(warnings):
        st.warning(warning)
    if presentation:
        errors.extend(presentation.issues)
        preview = public_presentation(presentation, disclosure_guard(data, config))
        with st.expander("Предварительный просмотр для заявки", expanded=True):
            for columns, rows in (preview.activity, preview.controls):
                if rows:
                    indices = range(len(columns)) if show_ids else [0, *range(2, len(columns))]
                    st.dataframe(pd.DataFrame([[row[i] for i in indices] for row in rows],
                                              columns=[columns[i] for i in indices]), hide_index=True)
            if presentation.counts:
                st.dataframe(pd.DataFrame([
                    {"Образцы": "Контрольные" if ctrl else "Исследуемые", "Исследование": key[0],
                     "Показатель": key[1], "Категория или диапазон": label, "Соединений": len(ids)}
                    for (ctrl, key, label), ids in presentation.counts.items()
                ]), hide_index=True)
    for error in dict.fromkeys(errors):
        st.error(error)
    changed_ok = True
    if changed:
        st.warning("Изменены правила из записки руководителя: " + ", ".join(changed))
        changed_ok = st.checkbox("Подтверждаю изменения требований руководителя", key=_key("changes", config))
    confirmed = st.checkbox(
        "Подтверждаю правила раскрытия, включая точные значения, показанные в предпросмотре",
        key=_key("disclose", config, prior_art),
    )
    has_restrictions = not show_ids or any(rule.mode in {"category", "range"} for rule in (*opts[False].values(), *opts[True].values()))
    if data.synthesis_schemes and has_restrictions:
        st.caption("Проверьте видимые надписи на схемах. Автоматическая проверка текста не читает изображения.")
        with st.expander("Схемы для проверки раскрытия"):
            if st.checkbox("Показать исходные схемы", key=_key("show_schemes")):
                for scheme in data.synthesis_schemes:
                    st.image(scheme.visible_image(), caption=f"Схема {scheme.number}")
        confirmed &= st.checkbox("Проверены надписи на исходных схемах", key=_key("schemes", config))
    return config, presentation, prior_art, confirmed and changed_ok and not errors
