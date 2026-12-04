"""Editor invariants independent of Streamlit reruns and dataset size."""

import pytest

from markush_group_state import initial_groups


def _compounds(count=6):
    smiles = ("CCO", "CCCO", "CCN", "c1ccccc1", "Cc1ccccc1", "CCCl")
    return [{"patent_id": f"Compound {i+1}", "original_id": f"S-{i+1}",
             "smiles": smiles[i % len(smiles)]} for i in range(count)]


def test_three_modes_cover_stable_compound_ids():
    compounds = _compounds()
    for mode, kwargs, expected in (
        ("Автоматическая", {"threshold": 0.35}, None),
        ("Ручная", {}, 1),
        ("Заданное число", {"count": 3}, 3),
    ):
        state = initial_groups(compounds, mode, **kwargs)
        state.validate()
        if expected:
            assert len(state.groups) == expected
        assert sorted(member for group in state.groups for member in group.members) == sorted(
            compound["patent_id"] for compound in compounds)


def test_create_delete_move_multiple_merge_and_reset_without_losing_molecules():
    state = initial_groups(_compounds(4), "Ручная")
    original = state.signature()
    state = state.create("Вторая")
    with pytest.raises(ValueError, match="содержать"):
        state.validate()
    state = state.move(("Compound 1", "Compound 3"), "Вторая")
    state.validate()
    assert state.groups[1].members == ("Compound 1", "Compound 3")
    state = state.rename("Вторая", "Новая")
    state = state.delete("Новая")
    assert set(state.unassigned) == {"Compound 1", "Compound 3"}
    with pytest.raises(ValueError, match="Распределите"):
        state.validate()
    state = state.create("Третья").move(("Compound 1", "Compound 3"), "Третья")
    state.validate()
    state = state.merge(("Группа 1", "Третья"), "Общая")
    state.validate()
    assert set(state.groups[0].members) == set(state.compound_ids)
    assert state.reset().signature() == original


def test_invalid_edits_and_input_count_are_rejected():
    state = initial_groups(_compounds(3), "Ручная")
    for operation in (lambda: state.create("Группа 1"),
                      lambda: state.move(("missing",), "Группа 1"),
                      lambda: state.move(("Compound 1",), "missing"),
                      lambda: state.merge(("Группа 1",), "merged")):
        with pytest.raises(ValueError):
            operation()
    with pytest.raises(ValueError):
        initial_groups(_compounds(3), "Заданное число", count=4)


def test_signature_changes_for_membership_and_names_but_not_for_rerun():
    state = initial_groups(_compounds(3), "Ручная")
    signature = state.signature()
    assert initial_groups(_compounds(3), "Ручная").signature() == signature
    assert state.create("Вторая").signature() != signature
    assert state.rename("Группа 1", "Другая").signature() != signature
