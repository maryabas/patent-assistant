"""Document integration uses confirmed chemical records without recalculation."""

from dataclasses import replace
from io import BytesIO

import pytest
from docx import Document

from chem_review import GroupedMarkush, StructureGroup, grouped_markush, _roman_number
from patent_data import build_patent_data
from patent_draft import start_draft
from patent_formula_integration import confirmed_records, description, claims, validate_references
from patent_generator import PatentWorkflow
from patent_pdf import docx_to_pdf
from patent_validation import build_validation
from translation_store import TranslationStore, stable_hash


SMILES = ("CCO", "CCCO", "CCN", "CCCN")


def _case(*, general=False, second=True, only_general=False):
    compounds = [dict(patent_id=f"Compound {i}", original_id=str(i), smiles=smiles,
                      formula="", mw=0.0, ambiguous_source_id=False)
                 for i, smiles in enumerate(SMILES, 1)]
    groups = (StructureGroup("First", ("Compound 1", "Compound 2")),
              StructureGroup("Second", ("Compound 3", "Compound 4")))
    reports = []
    if general:
        reports.append(grouped_markush(compounds, (
            StructureGroup("All", tuple(item["patent_id"] for item in compounds)),),
            formula_kind="general"))
    if not only_general:
        reports.append(grouped_markush(compounds, groups if second else groups[:1]))
    formulas, images, records = [], [], []
    for report in reports:
        for formula, image, record in zip(report.formulas, report.formula_images, report.records, strict=True):
            name = f"Formula ({_roman_number(len(records) + 1)})"
            formulas.append({**formula, "name": name})
            images.append(image)
            records.append(replace(record, name=name))
    report = GroupedMarkush(tuple(formulas), tuple(images), tuple(records)).confirmed(True)
    columns = ["Compound", "Source ID", "USP1 IC50 nM"]
    rows = [[item["patent_id"], item["original_id"], str(i * 10)]
            for i, item in enumerate(compounds, 1)]
    data = build_patent_data(compounds, (columns, rows), "", "", markush_report=report)
    return report, data


class FakeService:
    def complete(self, system, prompt, max_completion_tokens=1000, task=""):
        raise AssertionError(f"Unexpected text generation: {task}")

    def generate_json(self, system, prompt, max_completion_tokens=1000, task=""):
        if task == "FRONT MATTER":
            return {"TECHNICAL FIELD": "The disclosure concerns compounds assayed for USP1.",
                    "BACKGROUND": "The supplied materials report USP1 assays."}
        raise AssertionError(f"Unexpected model request: {task}")


@pytest.mark.parametrize("general,expected", [(False, ("Formula (I)", "Formula (II)")),
                                             (True, ("Formula (I)", "Formula (II)", "Formula (III)"))])
def test_confirmed_families_feed_all_sections_and_export(general, expected, monkeypatch):
    report, data = _case(general=general)
    monkeypatch.setattr("chem_markush_engine.analyse_group", lambda *a, **k: pytest.fail("recalculation"))
    assert tuple(record.name for record in confirmed_records(report, data.compounds)) == expected
    run = start_draft([], "", "", {}, patent_data=data)
    run.advance(FakeService(), lambda _: None)
    assert run.complete, run.error
    sections = run.sections()
    assert all(name in sections["SUMMARY"] and name in sections["DETAILED DESCRIPTION"]
               and name in sections["CLAIMS"] for name in expected)
    assert "independently selected" not in sections["CLAIMS"]
    for record in report.records:
        for line in description((record,)).split("\n\n"):
            assert line in sections["DETAILED DESCRIPTION"]
    assert build_validation(data, sections, complete=True).ok
    output = BytesIO()
    PatentWorkflow.export_to_docx(sections, output, patent_data=data, activity_table=run.translated_table)
    word = Document(BytesIO(output.getvalue()))
    assert len(word.inline_shapes) >= len(expected) * 2 + len(data.compounds) + 1
    assert any([cell.text for cell in table.rows[0].cells] ==
               ["Group", "Markush Structure", "Source Compounds"] for table in word.tables)
    assert all(any(name in paragraph.text for paragraph in word.paragraphs) for name in expected)
    assert docx_to_pdf(output.getvalue()).startswith(b"%PDF")


def test_rejected_missing_or_renumbered_formula_is_blocked():
    report, data = _case()
    with pytest.raises(ValueError, match="confirmation"):
        confirmed_records(report.confirmed(False), data.compounds)
    with pytest.raises(ValueError, match="cover"):
        confirmed_records(replace(report, records=report.records[:1], formulas=report.formulas[:1],
                                  formula_images=report.formula_images[:1]), data.compounds)
    bad = replace(report.records[1], name="Formula (IV)")
    with pytest.raises(ValueError, match="numbering"):
        confirmed_records(replace(report, records=(report.records[0], bad)), data.compounds)
    with pytest.raises(ValueError, match="absent"):
        validate_references(report.records, {"DETAILED DESCRIPTION": description(report.records),
                                             "CLAIMS": "1. A compound of Formula (IV)."})
    swapped = replace(report, formula_images=(report.formula_images[1], report.formula_images[0]))
    with pytest.raises(ValueError, match="unrelated image"):
        confirmed_records(swapped, data.compounds)


def test_single_confirmed_formula_starts_at_i_and_covers_all_compounds():
    report, data = _case(general=True, only_general=True)
    assert [record.name for record in confirmed_records(report, data.compounds)] == ["Formula (I)"]
    run = start_draft([], "", "", {}, patent_data=data)
    run.advance(FakeService(), lambda _: None)
    assert run.complete and "Formula (I)" in run.sections()["CLAIMS"]


def test_claims_retain_exact_observed_combinations_and_no_false_dependencies():
    report, _ = _case(general=True)
    text = claims(report.records)
    assert "independently" not in text
    assert "claim 1" not in text
    assert text.count("complete observed assignments") == len(report.records)
    for record in report.records:
        assert all(compound in text for compound in record.compound_ids)


def test_changed_formulas_restore_only_independent_checkpoint_tasks(tmp_path):
    _, first_data = _case(general=False)
    _, revised_data = _case(general=True)
    store = TranslationStore(tmp_path / "draft.sqlite3", "same-project")
    first = start_draft([], "", "", {}, patent_data=first_data)
    first.attach_storage(store, stable_hash(first.tasks), base_signature="same-input")
    first.advance(FakeService(), lambda _: None)
    assert first.complete
    revised = start_draft([], "", "", {}, patent_data=revised_data)
    assert revised.attach_storage(store, stable_hash(revised.tasks),
                                  base_signature="same-input", restore=True)
    assert set(revised.finished) == {"FRONT MATTER"}
    revised.advance(FakeService(), lambda _: None)
    assert revised.complete and not revised.error
    assert "Formula (III)" in revised.sections()["CLAIMS"]
    store.close()
