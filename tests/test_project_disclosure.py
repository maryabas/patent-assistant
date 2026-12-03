from dataclasses import replace
from decimal import Decimal
from io import BytesIO

from docx import Document
import pytest

from patent_data import CompoundData, ControlSample, Measurement, PatentData, SourceNote, SourceRef
from patent_disclosure import (
    Disclosure, Interval, ResultRule, make_interval, project_results, validate_rule,
)
from patent_docx import export_patent_docx
from patent_draft import SECTION_ORDER, start_draft
from patent_markush import analyse_markush
from patent_project import disclosure_guard, draft_data, markush_inputs, resolved_review, source_row
from patent_requirements import extract_requirements
from patent_validation import build_validation


KEY = ("Cell assay", "IC50", "nM")


def measurement(value, *, unit="nM", status="matched", source=None):
    return Measurement("Cell assay IC50", "Cell assay", "IC50", unit, value, None, "A2", "Compound 1",
                       source, status=status)


def source_project(values=("468.23", "25")):
    compounds = tuple(
        CompoundData(f"Compound {i}", f"PRIVATE-{i}", smiles, "C2H6O", 46.0,
                     (measurement(value, source=SourceRef("assay.csv", original_id=f"PRIVATE-{i}", row=i)),),
                     True, False)
        for i, (smiles, value) in enumerate(zip(("CCOc1ccccc1", "CCNc1ccccc1"), values, strict=True), 1)
    )
    return PatentData("SOURCE REVIEW", compounds, (), (), ([], []), "", "", (), (), None, {}, "", 0)


def test_arbitrary_category_count_and_open_closed_edges():
    intervals = tuple(Interval(Decimal(i), Decimal(i + 1), True, False, f"Band {i}") for i in range(9))
    rule = ResultRule("category", intervals, "nM")
    assert validate_rule(rule, "nM")
    data = source_project(("3", "4"))
    projected = project_results(data, Disclosure(rules=((KEY, rule),)))
    assert [row[-1] for row in projected.activity[1]] == ["Band 3", "Band 4"]
    assert [v.value for c in data.compounds for v in c.measurements] == ["3", "4"]
    overlap = replace(rule, intervals=(Interval(None, Decimal(3), False, True, "Low"), *intervals[3:]))
    with pytest.raises(ValueError, match="пересекаются"):
        validate_rule(overlap, "nM")
    with pytest.raises(ValueError, match="Несовместимые"):
        validate_rule(rule, "kg")
    assert not validate_rule(replace(rule, intervals=(make_interval("", "1", False, False, "Low"),
                                                     make_interval("1", "", True, False, "High"))), "nM")


def test_bounds_ranges_units_controls_and_missing_values():
    intervals = (make_interval("", "0.01", False, False),
                 make_interval("0.01", "0.02", True, True),
                 make_interval("0.02", "", False, False))
    rule = ResultRule("range", intervals, "µM", missing="text")
    data = source_project(("<10", "15–25"))
    sample = ControlSample("Control-raw", "Cell assay", (measurement("33", status="control"),))
    data = replace(data, control_samples=(sample,))
    controls = ((KEY, ResultRule("exact", unit="µM")),)
    projected = project_results(data, Disclosure(((KEY, rule),), controls))
    assert [row[-1] for row in projected.activity[1]] == ["< 0.01", "Not available"]
    assert len(projected.issues) == 1
    assert projected.controls[1] == [["Control 1", "", "0.033"]]
    alternative = replace(rule, outside="omit")
    assert not project_results(data, Disclosure(((KEY, alternative),), controls)).issues
    assert data.control_samples[0].measurements[0].value == "33"
    both = replace(rule, mode="both", intervals=tuple(replace(i, name=f"Level {j}") for j, i in enumerate(intervals)))
    assert project_results(data, Disclosure(((KEY, both),))).activity[1][0][-2:] == ["< 0.010", "Level 0"]


def test_requirements_defaults_partial_and_contradiction():
    keys = (KEY, ("Permeation", "Rate", "mg"))
    controls = (KEY,)
    assert extract_requirements("", keys, controls).config == Disclosure()
    proposal = extract_requirements(
        "Cell assay IC50 в нМ: Low — до 50 включительно; High — больше 50.\n"
        "Контрольным образцам можно оставить цифры.\n"
        "Не раскрываем точные цифры для одного из тестов.",
        keys, controls,
    )
    assert proposal.config.rule(KEY).mode == "category"
    assert proposal.config.rule(keys[1]).mode == "exact"
    assert proposal.config.rule(KEY, control=True).mode == "exact"
    contradictory = extract_requirements(
        "Cell assay IC50: Low — до 50 включительно; High — больше 50.\n"
        "Cell assay: keep exact values.", keys,
    )
    assert {rule.mode for _, _, options in contradictory.alternatives for rule in options} == {"exact", "category"}
    incomplete = extract_requirements("Cell assay: do not disclose exact values.", keys)
    assert incomplete.missing_intervals == (KEY,)
    conflicting_ids = extract_requirements("Hide internal IDs. Include internal IDs.", keys)
    assert conflicting_ids.source_id_conflict


def test_resolution_uses_confirmed_row_and_unit_without_overwriting_raw_data():
    data = source_project()
    ref = SourceRef("extra.csv", original_id="Alias", row=2)
    unresolved = measurement("33", status="unmatched", source=ref)
    data = replace(data, unresolved_measurements=(unresolved,))
    working = resolved_review(data, {source_row(ref): "Compound 1"}, {}, {KEY: "µM"}, {}, {})
    assert not working.unresolved_measurements
    assert all(m.unit == "µM" for m in working.compounds[0].measurements)
    existing, added = working.compounds[0].measurements
    assert {existing.status, added.status} == {"conflict"}
    chosen = {"Compound 1": {("Cell assay", "IC50", "µM", ()): ref}}
    confirmed = resolved_review(data, {source_row(ref): "Compound 1"}, {}, {KEY: "µM"}, chosen, {})
    assert [m.value for m in confirmed.compounds[0].measurements] == ["33"]
    assert data.compounds[0].measurements[0].unit == "nM" and data.unresolved_measurements == (unresolved,)


def test_complete_draft_and_docx_share_the_disclosure_projection():
    data = source_project()
    procedure = SourceNote("method", SourceRef("method.txt"), "Cell assay IC50 was 468.23 nM for PRIVATE-1.")
    synthesis = SourceNote("synthesis", SourceRef("record.docx", original_id="PRIVATE-1"),
                           "PRIVATE-1 was isolated. The purified material was retained.")
    first = replace(data.compounds[0], source_notes=(synthesis,))
    data = replace(data, compounds=(first, data.compounds[1]), source_notes=(procedure, synthesis))
    rule = ResultRule("category", (make_interval("", "50", False, True, "A"),
                                   make_interval("50", "", False, False, "B")))
    config = Disclosure(((KEY, rule),))
    structures = markush_inputs(data, config.show_source_ids)
    report = analyse_markush(structures)
    guard = disclosure_guard(data, config)
    projected = draft_data(data, config, project_results(data, config), guard, report, "narrow")
    assert projected.activity_table[1][0] == ["Compound 1", "", "B"]
    assert projected.compounds[0].measurements[0].value == ""
    run = start_draft(structures, "", "", projected.markush_evidence, patent_data=projected)

    def checked(*parts):
        assert all("PRIVATE-" not in item and "468.23" not in item for item in parts)

    class FakeService:
        def generate_json(self, system, prompt, **kwargs):
            checked(system, prompt)
            return {"TECHNICAL FIELD": "The disclosure relates to a Cell assay.",
                    "BACKGROUND": "The supplied material documents evaluation of the series."}

        def complete(self, system, prompt, **kwargs):
            checked(system, prompt)
            return "The compounds have verified structures and were evaluated in a Cell assay."

    run.advance(FakeService(), lambda _: None)
    assert run.complete, run.error
    assert tuple(run.sections()) == SECTION_ORDER
    assert build_validation(projected, run.sections(), complete=True).ok
    document = BytesIO()
    export_patent_docx(run.sections(), document, patent_data=projected)
    word = Document(document)
    checked(*(p.text for p in word.paragraphs),
            *(cell.text for table in word.tables for row in table.rows for cell in row.cells))
    result_table = next(table for table in word.tables if table.rows[0].cells[0].text == "Compound")
    assert len(result_table.columns) == 2
    with pytest.raises(ValueError, match="запрещённое"):
        export_patent_docx({"EXAMPLES": "Cell assay IC50 was 468.230 nM."}, BytesIO(), patent_data=projected)
