"""Streamlit controls for structural group editing; no chemical computation on rerun."""

import streamlit as st

from markush_group_state import GroupState, initial_groups
from chem_review import StructureGroup
from markush_chem_cache import grouping_key, similarity_data
from patent_docx import draw_scaffold


def render_group_editor(compounds, project_signature, record_time, cache_store=None):
    state_key = "structure_group_state"
    if st.session_state.get("group_project_signature") != project_signature:
        st.session_state["group_project_signature"] = project_signature
        for key in (state_key, "markush_report", "group_formula_results", "confirmed_markush_formulas", "draft_run", "run_scope",
                    "patent_data", "validation", "group_scope", "scope_variant"):
            st.session_state.pop(key, None)
        for key in list(st.session_state):
            if key.startswith("approve_"):
                st.session_state.pop(key, None)

    st.subheader("Структурные группы")
    mode = st.radio("Режим группировки", ("Автоматическая", "Ручная", "Заданное число"),
                    horizontal=True, key="group_mode")
    with st.expander("Дополнительные настройки группировки"):
        threshold = st.slider("Максимальное расстояние структур", 0.05, 0.95, 0.35, 0.05,
                              help="Для автоматического режима: меньшее значение даёт более близкие структуры в группе.")
        count = st.number_input("Число групп", min_value=1, max_value=len(compounds), value=min(3, len(compounds)),
                                help="Используется в режиме заданного числа групп.")
    if st.button("Предложить распределение", help="Пересчитывает группы только при нажатии и заменяет ручные правки."):
        from time import perf_counter
        started = perf_counter()
        try:
            key = grouping_key(compounds, mode, int(count), threshold) if mode != "Ручная" else None
            cached = cache_store.get_chemical(key) if cache_store is not None and key else None
            state = None
            if isinstance(cached, list) and all(isinstance(members, list) for members in cached):
                try:
                    ids = tuple(item["patent_id"] for item in compounds)
                    groups = tuple(StructureGroup(f"Группа {i}", tuple(members))
                                   for i, members in enumerate(cached, 1))
                    state = GroupState(groups, (), groups, ids)
                    state.validate()
                    st.session_state["chemical_group_cache_status"] = "Распределение восстановлено из локального кэша."
                except ValueError:
                    state = None
            if state is None:
                distance_triangle = None
                if mode != "Ручная" and cache_store is not None:
                    _, distance_triangle, metrics = similarity_data(compounds, cache_store)
                    record_time("Молекулярные отпечатки", metrics["fingerprint_s"])
                    record_time("Сходство Tanimoto", metrics["similarity_s"])
                    st.session_state["chemical_group_cache_status"] = (
                        f"Отпечатки из кэша: {metrics['fingerprint_hits']} из {len(compounds)}; "
                        f"матрица расстояний: {'из кэша' if metrics['distance_hit'] else 'рассчитана'}."
                    )
                state = initial_groups(compounds, mode, count=int(count), threshold=threshold,
                                       distance_triangle=distance_triangle)
                if cache_store is not None and key:
                    cache_store.put_chemical(key, [list(group.members) for group in state.groups])
            st.session_state[state_key] = state
            st.session_state.pop("group_formula_results", None)
            st.session_state.pop("markush_report", None)
            record_time("Химическая группировка", perf_counter() - started)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
    if note := st.session_state.get("chemical_group_cache_status"):
        st.caption(note)
    state = st.session_state.get(state_key)
    if state is None:
        st.info("Выберите режим и предложите распределение.")
        return None

    names = [group.name for group in state.groups]
    for group in state.groups:
        with st.expander(f"{group.name} · {len(group.members)} соединений"):
            st.write(", ".join(group.members) or "Пустая группа")
    if state.unassigned:
        st.warning("Нераспределённые соединения: " + ", ".join(state.unassigned))

    with st.expander("Редактировать группы"):
        new_name = st.text_input("Название новой группы", key="new_group_name")
        if st.button("Создать группу"):
            try:
                state = state.create(new_name)
            except ValueError as error:
                st.error(str(error))
        if names:
            selected = st.selectbox("Группа для изменения", names)
            rename = st.text_input("Новое название", value=selected, key=f"rename_{selected}")
            col1, col2 = st.columns(2)
            if col1.button("Переименовать"):
                try:
                    state = state.rename(selected, rename)
                except ValueError as error:
                    st.error(str(error))
            if col2.button("Удалить группу"):
                state = state.delete(selected)
        merge_names = st.multiselect("Группы для объединения", names)
        merge_name = st.text_input("Название объединённой группы", key="merge_group_name")
        if st.button("Объединить группы"):
            try:
                state = state.merge(merge_names, merge_name)
            except ValueError as error:
                st.error(str(error))
        moving = st.multiselect("Соединения для переноса", state.compound_ids,
                                help="Можно выбрать несколько Compound одновременно.")
        target = st.selectbox("Группа назначения", ("Нераспределённые", *names))
        if st.button("Перенести соединения"):
            try:
                state = state.move(moving, None if target == "Нераспределённые" else target)
            except ValueError as error:
                st.error(str(error))
        if st.button("Восстановить первоначальное распределение"):
            state = state.reset()

    if state != st.session_state[state_key]:
        st.session_state[state_key] = state
        for key in ("group_formula_results", "markush_report", "confirmed_markush_formulas", "draft_run", "run_scope", "patent_data", "validation"):
            st.session_state.pop(key, None)
        for key in list(st.session_state):
            if key.startswith("approve_"):
                st.session_state.pop(key, None)

    by_id = {compound["patent_id"]: compound for compound in compounds}
    with st.expander("Просмотр отдельной структуры"):
        chosen = st.selectbox("Соединение", state.compound_ids, key="group_preview")
        if st.checkbox("Показать структуру"):
            st.image(draw_scaffold(by_id[chosen]["smiles"]), width=460)
            if by_id[chosen].get("original_id"):
                st.caption("ID в исходном файле: " + str(by_id[chosen]["original_id"]))
    try:
        state.validate()
    except ValueError as error:
        st.warning(str(error))
    return state
