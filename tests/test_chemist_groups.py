import re

import pytest

import patent_cases
from chem_review import StructureGroup, group_markush, propose_groups, review_group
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


def _reviewed_ism_groups():
    """Explicit chemistry regression groups, never an automatic preset."""
    return (
        StructureGroup("Series A", tuple(f"Compound {i}" for i in [1, 2, 3, 4, 5, 6, 12, 13, 14])),
        StructureGroup("Series B", ("Compound 7", "Compound 8", "Compound 9")),
        StructureGroup("Series C", ("Compound 10", "Compound 11", "Compound 15")),
    )


def test_ism_automatic_grouping_has_no_reference_preset():
    compounds = _compounds(next(iter(CASE_FILES)))
    method, groups = propose_groups(compounds)
    assert method.startswith("Автоматическая группировка")
    assert groups == propose_groups(compounds, use_reference=True)[1]
    assert groups != _reviewed_ism_groups()
    assert sorted(member for group in groups for member in group.members) == sorted(
        compound["patent_id"] for compound in compounds)

    requested_method, requested = propose_groups(compounds, group_count=3)
    assert requested_method.startswith("Группировка на 3")
    assert len(requested) == 3
    assert sorted(member for group in requested for member in group.members) == sorted(
        compound["patent_id"] for compound in compounds)

    changed_ids = [dict(compound) for compound in compounds]
    changed_ids[0]["original_id"] = "Misidentified compound"
    assert propose_groups(changed_ids) == (method, groups)


def test_ism_all_groups_reconstruct_and_fragment_maps_point_to_their_core_positions():
    compounds = _compounds(next(iter(CASE_FILES)))
    _, groups = propose_groups(compounds)
    results = [review_group(compounds, group) for group in groups]
    assert all(result.atoms >= 3 and result.bonds > 0 for result in results)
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
    groups = _reviewed_ism_groups()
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
    groups = _reviewed_ism_groups()
    report = grouped_markush(compounds, groups).confirmed(True)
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
    assert len(word.inline_shapes) >= len(compounds) + 2 * len(report.records) + 1
    assert abs(word.sections[0].page_width.mm - 210) < 0.02
    assert abs(word.sections[0].page_height.mm - 297) < 0.02
    assert sum(paragraph.style.name == "Patent Claim" for paragraph in word.paragraphs) == 3
    assert [cell.text for cell in word.tables[0].rows[0].cells] == [
        "Group", "Markush Structure", "Source Compounds"]
    assert len(word.tables[0].rows) == len(report.records) + 1
    assert any(len(table.rows) == 16 for table in word.tables)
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
