import re

import pytest

import patent_cases
from chem_review import group_markush, propose_groups, review_group
from parser import DataParser
from patent_cases import CASE_FILES, available_cases, load_case
from patent_generator import PatentWorkflow


def _compounds(label):
    sdf, table, *_ = load_case(label)
    if not sdf.path.is_file() or not table.path.is_file():
        pytest.skip(f"optional case materials are unavailable: {label}")
    structures = DataParser.parse_sdf(sdf.getvalue())
    rows = DataParser.parse_tabular(table.getvalue(), table.name)
    return PatentWorkflow.unify_compounds(structures, rows)


def test_ism_group_reference_matches_exact_ids_and_structures():
    compounds = _compounds(next(iter(CASE_FILES)))
    method, groups = propose_groups(compounds)
    assert method == "Материалы химиков · ISM / USP1"
    assert [group.members for group in groups] == [
        tuple(f"Compound {i}" for i in [1, 2, 3, 4, 5, 6, 12, 13, 14]),
        ("Compound 7", "Compound 8", "Compound 9"),
        ("Compound 10", "Compound 11", "Compound 15"),
    ]
    method_reordered, groups_reordered = propose_groups(list(reversed(compounds)))
    assert (method_reordered, groups_reordered) == (method, groups)

    changed_ids = [dict(compound) for compound in compounds]
    changed_ids[0]["original_id"] = "Misidentified compound"
    assert "Автоматическая группировка" in propose_groups(changed_ids)[0]


def test_ism_all_groups_reconstruct_and_fragment_maps_point_to_their_core_positions():
    compounds = _compounds(next(iter(CASE_FILES)))
    _, groups = propose_groups(compounds)
    results = [review_group(compounds, group) for group in groups]
    assert [(result.atoms, result.bonds) for result in results] == [(37, 42), (37, 42), (39, 48)]
    for result in results:
        assert result.reconstructed == result.group.members
        assert result.image.startswith(b"\x89PNG")
        positions = dict(result.positions)
        for column, label in enumerate(result.columns):
            if not label.startswith("R"):
                continue
            expected = set(re.findall(r"\d+", positions[label]))
            for row in result.rows:
                if row[column] != "—":
                    assert set(re.findall(r"\[\*:(\d+)\]", row[column])) == expected


@pytest.mark.parametrize(("label", "expected"), tuple(zip(list(CASE_FILES)[1:], (12, 9), strict=True)))
def test_public_cases_take_the_checked_activity_table_by_default(label, expected):
    _, table, *_ = load_case(label)
    _, original, *_ = load_case(label, original_table=True)
    assert table.name.endswith(".csv") and original.name == "original_activity.xlsx"
    compounds = _compounds(label)
    assert len(compounds) == sum(bool(c["bio_activity"]) for c in compounds) == expected
    assert "Автоматическая группировка" in propose_groups(compounds)[0]


def test_demo_menu_lists_only_complete_cases(monkeypatch, tmp_path):
    monkeypatch.setattr(patent_cases, "ROOT", tmp_path)
    assert available_cases() == ()

    label = next(iter(CASE_FILES))
    *present, missing = load_case(label)
    for file in present:
        file.path.parent.mkdir(parents=True, exist_ok=True)
        file.path.touch()
    assert available_cases() == ()

    missing.path.touch()
    assert available_cases() == (label,)


def test_claim_compatible_core_reconstructs_all_members_of_each_ism_group():
    compounds = _compounds(next(iter(CASE_FILES)))
    _, groups = propose_groups(compounds)
    for group in groups:
        members = [compound for compound in compounds if compound["patent_id"] in group.members]
        verified, _ = group_markush(members)
        assert tuple(row[0] for row in verified.rows) == group.members
        assert verified.formal_count == len(verified.combinations)


def test_grouped_formulas_are_preserved_by_draft_and_export():
    from io import BytesIO

    from docx import Document

    from chem_review import grouped_markush
    from patent_claims import parse_claims_text
    from patent_data import build_patent_data
    from patent_docx import export_patent_docx
    from patent_draft import start_draft
    from patent_pdf import docx_to_pdf
    from patent_validation import build_validation

    compounds = _compounds(next(iter(CASE_FILES)))
    _, groups = propose_groups(compounds)
    report = grouped_markush(compounds, groups)
    assert [len(formula["rows"]) for formula in report.formulas] == [9, 3, 3]
    assert [formula["name"] for formula in grouped_markush(compounds, groups, groups[1].name).formulas] == [
        "Formula (II)"
    ]
    table = PatentWorkflow.build_activity_table(compounds)
    data = build_patent_data(compounds, table, "", "", markush_report=report)
    draft = start_draft(compounds, "", "", data.markush_evidence, patent_data=data, concise=True)

    class Offline:
        def complete(self, *_args, **_kwargs):
            raise AssertionError("Verified structural sections must not call the model")

    front = draft.tasks[0]
    draft.finished[front.label] = {section: "Small molecules assessed in the USP1 assay." for section in front.covers}
    draft.advance(Offline(), lambda _: None)
    assert draft.complete, draft.error
    sections = draft.sections()
    claims = parse_claims_text(sections["CLAIMS"])
    assert len(claims) == 3
    for claim, formula in zip(claims, report.formulas, strict=True):
        assert formula["name"] in claim
        assert all(position in claim for position in formula["positions"])
        assert all(row[0] + ":" in claim for row in formula["rows"])
    assert build_validation(data, sections, complete=True).ok

    target = BytesIO()
    export_patent_docx(sections, target, patent_data=data)
    raw = target.getvalue()
    word = Document(BytesIO(raw))
    assert len(word.inline_shapes) == 21
    assert abs(word.sections[0].page_width.mm - 210) < 0.02
    assert abs(word.sections[0].page_height.mm - 297) < 0.02
    assert sum(paragraph.style.name == "Patent Claim" for paragraph in word.paragraphs) == 3
    first_formula = report.formulas[0]
    assert [cell.text for cell in word.tables[0].rows[0].cells] == ["Compound", *first_formula["positions"][:5]]
    assert [cell.text for cell in word.tables[0].rows[1].cells] == list(first_formula["rows"][0][:6])
    assert [cell.text for cell in word.tables[1].rows[1].cells] == [first_formula["rows"][0][0], *first_formula["rows"][0][6:]]
    assert len(word.tables[-1].rows) == 16
    assert docx_to_pdf(raw).startswith(b"%PDF")


def test_length_failure_keeps_finished_sections_and_resumes_only_incomplete_stage():
    from llm_service import TruncatedResponseError
    from patent_draft import DraftRun, DraftTask

    run = DraftRun((DraftTask("SUMMARY", "SUMMARY", "summary", 100),), ())
    run.translated_table = ([], [])

    class Interrupted:
        limits = []

        def complete(self, _system, _prompt, *, max_completion_tokens, task):
            self.limits.append(max_completion_tokens)
            raise TruncatedResponseError(task)

    run.finished["previous stage"] = "Already saved."
    run.tasks = (DraftTask("DETAILED DESCRIPTION", "previous stage", "", 0), *run.tasks)
    service = Interrupted()
    run.advance(service, lambda _: None)
    assert service.limits == [100, 200]
    assert run.sections() == {"DETAILED DESCRIPTION": "Already saved."}
    assert run.error

    class Resumed:
        def complete(self, _system, _prompt, *, max_completion_tokens, task):
            assert task == "SUMMARY"
            return "The final section."

    run.advance(Resumed(), lambda _: None)
    assert run.complete
    assert run.sections()["DETAILED DESCRIPTION"] == "Already saved."
