import json
import re
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document

from chem_review import grouped_markush, propose_groups
from document_language import CYRILLIC
from llm_service import YandexQwenService
from parser import DataParser
from patent_data import (
    INTERNAL_FIELD_PATTERN,
    NOTE_LIMIT,
    build_patent_data,
    normalize_activity_columns,
    remove_false_synthesis_gap,
    remove_unsupported_disclaimers,
    render_detailed_activity,
    render_example_activity,
    render_markush_patent_text,
    render_summary_activity,
    split_analytical_content,
)
from patent_draft import start_draft
from patent_generator import PatentWorkflow
from patent_markush import analyse_markush
from patent_pdf import docx_to_pdf
from patent_schemes import scheme_positions
from patent_validation import build_validation

ROOT = Path(__file__).resolve().parents[1]
SDF = ROOT / "case_materials/ism/structures.sdf"
XLSX = ROOT / "case_materials/ism/activity.xlsx"
SYNTH_NOTE = ROOT / "case_materials/ism/synthesis.docx"
HAS_SOURCE_DATA = SDF.exists() and XLSX.exists()
HAS_SYNTH_NOTE = HAS_SOURCE_DATA and SYNTH_NOTE.exists()


class FakeService:
    def complete(self, system, prompt, max_completion_tokens=1000, task=""):
        return "Supported structural description of Formula (I)."

    def generate_json(self, system, prompt, max_completion_tokens=1000, task=""):
        if task == "CLAIMS":
            return {"claims": [{"id": "independent", "depends_on": [], "text": "A compound of Formula (I)."}]}
        if task == "FRONT MATTER":
            return {
                "TECHNICAL FIELD": "The invention relates to USP1 inhibitors.",
                "BACKGROUND": "USP1 is the biological target described in the supplied materials.",
            }
        batch = json.loads(prompt)
        return {key: re.sub(CYRILLIC, "x", value) for key, value in batch.items()}


def _actual_data():
    structures = DataParser.parse_sdf(SDF.read_bytes())
    records = DataParser.parse_tabular(XLSX.read_bytes(), XLSX.name)
    compounds = PatentWorkflow.unify_compounds(structures, records)
    activity = PatentWorkflow.build_activity_table(compounds)
    report = analyse_markush(compounds, "")
    data = build_patent_data(
        compounds, activity, "", "", markush_report=report, records_count=len(records),
    )
    return data, report


def _synthetic_data():
    compounds = [
        {
            "patent_id": f"Compound {number}",
            "original_id": str(number),
            "smiles": "CCO",
            "formula": "C2H6O",
            "mw": 46.07,
            "ambiguous_source_id": False,
        }
        for number in (1, 2, 3)
    ]
    activity = (
        ["Compound", "Source ID", "USP1 IC50 nM", "MDA-MB-436 IC50 nM"],
        [
            ["Compound 1", "1", "18.7", "214"],
            ["Compound 2", "2", "176", ""],
            ["Compound 3", "3", "", ""],
        ],
    )
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    return build_patent_data(
        compounds, activity, "", "", markush_evidence=evidence, records_count=3,
    )


def _synthetic_data_without_activity():
    compounds = [
        {
            "patent_id": f"Compound {number}",
            "original_id": str(number),
            "smiles": "CCO",
            "formula": "C2H6O",
            "mw": 46.07,
            "ambiguous_source_id": False,
        }
        for number in (1, 2, 3)
    ]
    activity = (
        ["Compound", "Source ID"],
        [["Compound 1", "1"], ["Compound 2", "2"], ["Compound 3", "3"]],
    )
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    return build_patent_data(
        compounds, activity, "", "", markush_evidence=evidence, records_count=3,
    )


@pytest.mark.skipif(not HAS_SOURCE_DATA, reason="source data files are not present")
def test_actual_source_data_has_expected_counts_and_values():
    data, _ = _actual_data()

    assert len(data.compounds) == 15
    assert len(data.in_scope()) == 15
    assert data.records_count == 15
    assert data.targets == ("USP1", "MDA-MB-436")
    assert data.activity_table[0] == [
        "Compound", "Source ID", "USP1 IC50 nM", "USP1 IC50 nM (category)",
        "MDA-MB-436 IC50 nM", "MDA-MB-436 IC50 nM (category)",
    ]
    assert len(data.activity_table[1]) == 15

    usp1 = data.assay("USP1", "IC50")
    mda = data.assay("MDA-MB-436", "IC50")
    assert usp1 is not None and len(usp1.measurements) == 12
    assert mda is not None and len(mda.measurements) == 9
    assert usp1.min_value == "11.6"
    assert usp1.max_value == "18900"
    assert mda.min_value == "37.8"
    assert mda.max_value == "24600"
    assert data.compound("Compound 10").measurements[0].value == "11.6"
    assert not data.compound("Compound 13").measurements
    assert not data.compound("Compound 14").measurements
    assert not data.compound("Compound 15").measurements


@pytest.mark.skipif(not HAS_SOURCE_DATA, reason="source data files are not present")
def test_actual_validation_is_clean():
    data, _ = _actual_data()

    report = build_validation(data)

    assert report.ok
    assert report.issues == ()
    assert report.stats["structures"] == 15
    assert report.stats["measurements"] == 21


@pytest.mark.skipif(not HAS_SOURCE_DATA, reason="source data files are not present")
def test_sdf_activity_fallback_matches_excel_table():
    structures = DataParser.parse_sdf(SDF.read_bytes())
    records = DataParser.activity_records(structures)
    compounds = PatentWorkflow.unify_compounds(structures, records)
    columns, rows = PatentWorkflow.build_activity_table(compounds)

    assert len(records) == 12
    assert columns[2:] == [
        "USP1 IC50 nM", "USP1 IC50 nM (category)",
        "MDA-MB-436 IC50 nM", "MDA-MB-436 IC50 nM (category)",
    ]
    assert rows[9] == ["Compound 10", "10", "11.6", "A", "37.8", "A"]


def test_activity_headers_are_normalized():
    assert normalize_activity_columns([
        "Compound", "Source ID", "USP1 IC\u2085\u2080, \u043d\u041c\n",
        "USP1 IC\u2085\u2080, \u043d\u041c\n (category)",
    ]) == [
        "Compound", "Source ID", "USP1 IC50 nM", "USP1 IC50 nM (category)",
    ]


def test_programmatic_activity_text_uses_exact_values():
    data = _synthetic_data()

    summary = render_summary_activity(data)
    detailed = render_detailed_activity(data)
    examples = render_example_activity(data)

    assert "USP1 IC50" in summary
    assert "18.7 nM" in summary
    assert "MDA-MB-436" in summary
    assert "214 nM" in summary
    assert "Compound 1, 18.7 nM" in detailed
    assert "Compound 1: USP1 IC50 = 18.7 nM" in examples
    assert "Compound 3:" not in examples


def test_disclaimers_are_removed_without_touching_supported_facts():
    text = "The compounds target USP1. The target is unknown. Activity data are missing."

    cleaned = remove_unsupported_disclaimers(text)

    assert "USP1" in cleaned
    assert "target is unknown" not in cleaned
    assert "Activity data are missing" not in cleaned


def test_validation_only_blocks_disclaimers_in_summary_and_technical_field():
    data = _synthetic_data()

    summary = build_validation(data, {"SUMMARY": "Activity data are missing."})
    examples = build_validation(data, {"EXAMPLES": "Compound 3: activity data missing."})

    assert any(issue.code == "unsupported_disclaimer" and issue.section == "SUMMARY"
               for issue in summary.issues)
    assert not any(issue.code == "unsupported_disclaimer" for issue in examples.issues)


def test_disclaimers_are_data_aware():
    with_activity = _synthetic_data()
    without_activity = _synthetic_data_without_activity()

    assert remove_unsupported_disclaimers(
        "Activity data are missing. The compounds target USP1.", with_activity,
    ) == "The compounds target USP1."
    assert remove_unsupported_disclaimers(
        "Activity data are missing.", without_activity,
    ) == "Activity data are missing."

    report = build_validation(without_activity, {"SUMMARY": "Activity data are missing."})
    assert not any(issue.code == "unsupported_disclaimer" for issue in report.issues)
    assert any(issue.code == "no_activity" for issue in report.issues)


def test_continued_synthesis_note_is_grouped_with_its_final_stage():
    compounds = [{
        "patent_id": "Compound 7",
        "original_id": "7",
        "smiles": "CCO",
        "formula": "C2H6O",
        "mw": 46.07,
        "ambiguous_source_id": False,
    }]
    synthesis = (
        "Compound 7\n\n"
        + "The intermediate was prepared and purified. " * 140
        + "\n\nFinal step: the product was obtained and characterized.\n\n"
    )
    assert len(synthesis) > NOTE_LIMIT
    evidence = {"covered_compounds": ["Compound 7"]}
    data = build_patent_data(
        compounds, (["Compound", "Source ID"], [["Compound 7", "7"]]),
        synthesis, "", markush_evidence=evidence, records_count=1,
    )

    chunks = [chunk for chunk in data.synthesis_notes if chunk.source_id == "7"]
    assert [chunk.part_index for chunk in chunks] == [1, 2]
    assert [chunk.part_count for chunk in chunks] == [2, 2]
    assert "Final step" not in chunks[0].text
    assert "Final step" in chunks[1].text

    run = start_draft([], synthesis, "", evidence, patent_data=data)
    tasks = [task for task in run.tasks if task.note_source_id == "Compound 7"]
    assert len(tasks) == 1
    assert tasks[0].has_continuation
    assert "Final step" in tasks[0].verified_text
    assert remove_false_synthesis_gap(
        "The final step is not described. The product was obtained."
    ) == "The product was obtained."


@pytest.mark.skipif(not HAS_SYNTH_NOTE, reason="source synthesis note is not present")
def test_actual_compound_7_note_is_complete_in_one_task():
    structures = DataParser.parse_sdf(SDF.read_bytes())
    records = DataParser.parse_tabular(XLSX.read_bytes(), XLSX.name)
    compounds = PatentWorkflow.unify_compounds(structures, records)
    activity = PatentWorkflow.build_activity_table(compounds)
    report = analyse_markush(compounds, "")
    synthesis = DataParser.parse_note(SYNTH_NOTE.read_bytes(), SYNTH_NOTE.name)
    data = build_patent_data(
        compounds, activity, synthesis, "", markush_report=report, records_count=len(records),
    )

    chunks = [chunk for chunk in data.synthesis_notes if chunk.source_id == "7"]
    assert [chunk.part_index for chunk in chunks] == [1, 2]
    assert [chunk.part_count for chunk in chunks] == [2, 2]
    assert len(chunks[0].text) == 5961
    assert len(chunks[1].text) == 2012

    run = start_draft([], synthesis, "", {}, patent_data=data)
    tasks = [task for task in run.tasks if task.note_source_id == "Compound 7"]
    assert len(tasks) == 1
    assert tasks[0].has_continuation
    assert tasks[0].verified_text == "\n\n".join(chunk.text for chunk in chunks)
    assert tasks[0].source_synthesis


@pytest.mark.skipif(not HAS_SOURCE_DATA, reason="source data files are not present")
def test_markush_patent_text_and_docx_hide_internal_fields():
    data, report = _actual_data()

    description = render_markush_patent_text(data)
    assert "R1" in description
    assert "R1 is selected from the group consisting of:" in description
    assert any(value in description for value in data.markush_evidence["allowed_groups_per_position"]["R1"])
    assert not INTERNAL_FIELD_PATTERN.search(description)

    validation = build_validation(
        data, {"DETAILED DESCRIPTION": "Observed combination 1. Source coverage: 15 of 15."},
    )
    assert any(issue.code == "internal_field_leak" for issue in validation.issues)

    buffer = BytesIO()
    PatentWorkflow.export_to_docx(
        {"DETAILED DESCRIPTION": "Verified description."}, buffer,
        compounds=[], title="TEST", markush=data.markush_evidence, patent_data=data,
    )
    document = Document(BytesIO(buffer.getvalue()))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Formula (I)" in text
    assert not INTERNAL_FIELD_PATTERN.search(text)


@pytest.mark.skipif(not HAS_SYNTH_NOTE, reason="source synthesis note is not present")
def test_actual_multi_part_notes_keep_all_source_stages_in_tasks():
    structures = DataParser.parse_sdf(SDF.read_bytes())
    records = DataParser.parse_tabular(XLSX.read_bytes(), XLSX.name)
    compounds = PatentWorkflow.unify_compounds(structures, records)
    activity = PatentWorkflow.build_activity_table(compounds)
    report = analyse_markush(compounds, "")
    synthesis = DataParser.parse_note(SYNTH_NOTE.read_bytes(), SYNTH_NOTE.name)
    data = build_patent_data(
        compounds, activity, synthesis, "", markush_report=report, records_count=len(records),
    )

    run = start_draft([], synthesis, "", {}, patent_data=data)
    for source_id in ("2", "7", "8", "10", "11"):
        chunks = [chunk for chunk in data.synthesis_notes if chunk.source_id == source_id]
        tasks = [task for task in run.tasks if task.note_source_id == f"Compound {source_id}"]
        assert len(tasks) == 1
        assert tasks[0].verified_text == "\n\n".join(chunk.text for chunk in chunks)


def test_synthesis_stages_and_analytical_data_are_preserved():
    compounds = [{
        "patent_id": "Compound 7",
        "original_id": "7",
        "smiles": "CCO",
        "formula": "C2H6O",
        "mw": 46.07,
        "ambiguous_source_id": False,
    }]
    synthesis = (
        "Compound 7\n\n"
        "Stage one: the intermediate was obtained as a white solid. Yield 50%.\n\n"
        "Stage two: the final product was obtained as a yellow oil. Yield 40%.\n\n"
        "LC–MS: [M+H]⁺ 445,2. ¹H ЯМР (400 МГц, ДМСО-d₆): δ 9,24 (с, 1H)."
    )
    evidence = {"covered_compounds": ["Compound 7"]}
    data = build_patent_data(
        compounds, (["Compound", "Source ID"], [["Compound 7", "7"]]),
        synthesis, "", markush_evidence=evidence, records_count=1,
    )

    run = start_draft([], synthesis, "", evidence, patent_data=data)
    tasks = [task for task in run.tasks if task.note_source_id == "Compound 7"]
    assert len(tasks) == 1
    source = tasks[0].verified_text
    assert source.index("Stage one") < source.index("Stage two") < source.index("LC–MS")

    run.advance(FakeService(), lambda message: None)
    assert run.error == ""

    examples = run.sections()["EXAMPLES"]
    assert not CYRILLIC.search(examples)
    assert examples.index("Stage one") < examples.index("Stage two") < examples.index("LC–MS")
    assert "[M+H]" in examples
    assert "445,2" in examples
    assert "9,24" in examples


@pytest.mark.skipif(not HAS_SYNTH_NOTE, reason="source synthesis note is not present")
def test_actual_source_analytical_values_survive_in_examples():
    structures = DataParser.parse_sdf(SDF.read_bytes())
    records = DataParser.parse_tabular(XLSX.read_bytes(), XLSX.name)
    compounds = PatentWorkflow.unify_compounds(structures, records)
    activity = PatentWorkflow.build_activity_table(compounds)
    report = grouped_markush(compounds, propose_groups(compounds)[1]).confirmed(True)
    synthesis, schemes = DataParser.parse_synthesis(SYNTH_NOTE.read_bytes(), SYNTH_NOTE.name)
    data = build_patent_data(
        compounds, activity, synthesis, "", markush_report=report, records_count=len(records),
        synthesis_schemes=schemes,
    )

    run = start_draft([], synthesis, "", {}, patent_data=data)
    run.advance(FakeService(), lambda message: None)
    assert run.complete, run.error
    sections = run.sections()
    examples = sections["EXAMPLES"]
    assert not CYRILLIC.search(examples)
    assert len(schemes) == 59
    assert len({scheme.content for scheme in schemes}) == 24
    assert [marker for _, marker in scheme_positions(examples)] == [scheme.marker for scheme in schemes]
    assert len({heading for heading, _ in scheme_positions(examples)}) == 12

    analytical = [
        note
        for chunk in data.synthesis_notes
        for note in split_analytical_content(chunk.text)[1]
    ]
    lc_ms = [note for note in analytical if "[M+H]" in note]
    assert lc_ms
    for note in lc_ms:
        match = re.search(r"\[M\+H\][⁺+]?\s*([\d,]+)", note)
        assert match is not None
        assert match.group(1) in examples

    output = BytesIO()
    PatentWorkflow.export_to_docx(sections, output, patent_data=data, activity_table=run.translated_table)
    doc = Document(BytesIO(output.getvalue()))
    # Each formula appears in the description and its editable summary table;
    # the leading formula is also pictured in the Summary.
    assert len(doc.inline_shapes) == len(compounds) + len(schemes) + 2 * len(report.formula_images) + 1
    assert [p.text for p in doc.paragraphs if p.text.startswith("Scheme ")] == [s.caption for s in schemes]
    assert not any(CYRILLIC.search(text) for text in doc.element.body.xpath(".//w:t/text()"))
    assert any(len(table.rows) == 16 for table in doc.tables)
    assert docx_to_pdf(output.getvalue()).startswith(b"%PDF-")


@pytest.mark.skipif(not HAS_SOURCE_DATA, reason="source data files are not present")
def test_detailed_description_keeps_explicit_markush_definitions():
    data, _ = _actual_data()
    run = start_draft([], "", "", {}, patent_data=data)

    run.advance(FakeService(), lambda message: None)

    assert run.error == ""
    detailed = run.sections()["DETAILED DESCRIPTION"]
    assert "R1 is selected from the group consisting of:" in detailed
    assert any(
        value in detailed
        for value in data.markush_evidence["allowed_groups_per_position"]["R1"]
    )
    assert not INTERNAL_FIELD_PATTERN.search(detailed)


def test_front_matter_is_one_task_and_splits_into_technical_field_and_background():
    data = _synthetic_data()
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    run = start_draft([], "", "", evidence, patent_data=data)

    front = [task for task in run.tasks if task.section == "FRONT MATTER"]
    assert len(front) == 1
    assert front[0].covers == ("TECHNICAL FIELD", "BACKGROUND")
    assert "TECHNICAL FIELD" in front[0].prompt
    assert "BACKGROUND" in front[0].prompt
    assert "USP1" in front[0].prompt
    assert not any(task.section in {"TECHNICAL FIELD", "BACKGROUND"} for task in run.tasks)

    run.advance(FakeService(), lambda message: None)

    assert run.error == ""
    draft = run.sections()
    assert "FRONT MATTER" not in draft
    assert "USP1" in draft["TECHNICAL FIELD"]
    assert "USP1" in draft["BACKGROUND"]
    report = build_validation(data, draft)
    assert report.ok, report.to_text()
    assert run.text_health().ok
    assert [item.label for item in run.diagnostics[1:]] == [task.label for task in run.tasks]
    assert all(row["Входные токены"] == "—" for row in run.diagnostic_rows())


def test_front_matter_preserves_text_with_heading_like_lines_and_crlf():
    data = _synthetic_data()
    run = start_draft([], "", "", {}, patent_data=data)
    bodies = {
        "TECHNICAL FIELD": "The data concern USP1 and MDA-MB-436.\r\n\r\nBACKGROUND\r\nA complete field paragraph.",
        "BACKGROUND": "Prior work is described here.\n\nTECHNICAL FIELD\nA complete background paragraph.",
    }

    class HeadingsService(FakeService):
        def generate_json(self, system, prompt, max_completion_tokens=1000, task=""):
            if task == "FRONT MATTER":
                return bodies
            return super().generate_json(system, prompt, max_completion_tokens, task)

    run.advance(HeadingsService(), lambda _: None)

    assert run.complete
    assert all(run.sections()[name] == body for name, body in bodies.items())
    diagnostic = next(item for item in run.diagnostics if item.label == "FRONT MATTER")
    assert diagnostic.split_ok
    assert diagnostic.split == tuple((name, len(body)) for name, body in bodies.items())


def test_front_matter_flags_cross_section_repetitions_without_removing_text():
    data = _synthetic_data()
    run = start_draft([], "", "", {}, patent_data=data)
    sentence = "The documented compounds were evaluated in USP1 and MDA-MB-436 assays."

    class RepeatingService(FakeService):
        def complete(self, system, prompt, max_completion_tokens=1000, task=""):
            if task == "SUMMARY":
                return sentence
            return super().complete(system, prompt, max_completion_tokens, task)

        def generate_json(self, system, prompt, max_completion_tokens=1000, task=""):
            if task == "FRONT MATTER":
                return {"TECHNICAL FIELD": sentence, "BACKGROUND": sentence.upper()[:-1] + "!"}
            return super().generate_json(system, prompt, max_completion_tokens, task)

    run.advance(RepeatingService(), lambda _: None)

    assert run.complete
    assert run.sections()["TECHNICAL FIELD"] == sentence
    assert run.sections()["SUMMARY"].startswith(sentence)
    health = run.text_health()
    assert health.repeated_fragments == 1
    assert health.repeated_sections == ("TECHNICAL FIELD", "BACKGROUND", "SUMMARY")
    report = build_validation(data, run.sections())
    assert any(issue.code == "repeated_front_sections" and issue.severity == "warning"
               for issue in report.issues)
    assert run.text_health({**run.sections(), "SUMMARY": ""}).missing_sections == ("SUMMARY",)


def test_front_matter_splits_crlf_headings():
    data = _synthetic_data()
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    run = start_draft([], "", "", evidence, patent_data=data)
    run.finished["FRONT MATTER"] = (
        "TECHNICAL FIELD\r\n\r\nUSP1 field.\r\n\r\nBACKGROUND\r\n\r\nUSP1 background."
    )

    draft = run.sections()

    assert draft["TECHNICAL FIELD"] == "USP1 field."
    assert draft["BACKGROUND"] == "USP1 background."


@pytest.mark.parametrize(("extra", "expected_error"), [
    ({}, "BACKGROUND"),
    ({"BACKGROUND": "Background.", "background": "Collision."}, "ключи"),
    ({"BACKGROUND": "Background.", "SUMMARY": "An extra field."}, "ключи"),
])
def test_front_matter_rejects_missing_colliding_and_unexpected_keys(extra, expected_error):
    data = _synthetic_data()
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    run = start_draft([], "", "", evidence, patent_data=data)

    class MissingBackgroundService(FakeService):
        def generate_json(self, system, prompt, max_completion_tokens=1000, task=""):
            if task == "FRONT MATTER":
                return {"TECHNICAL FIELD": "The invention relates to USP1.", **extra}
            return super().generate_json(system, prompt, max_completion_tokens, task)

    run.advance(MissingBackgroundService(), lambda message: None)

    assert expected_error in run.error
    assert "FRONT MATTER" not in run.finished
    assert run.diagnostics[-1].status == "error"
    assert run.diagnostics[-1].validation == "ошибка проверки ответа"
    assert run.diagnostics[-1].split_ok is False


def _local_yandex(*responses):
    remaining = iter(responses)
    limits = []

    def create(**options):
        limits.append(options["max_completion_tokens"])
        text, finish_reason, usage = next(remaining)
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice], usage=usage)

    service = object.__new__(YandexQwenService)
    service.model_uri = "gpt://private-config/model"
    service.reasoning_effort = None
    service.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    service.reset_usage_totals()
    return service, limits


def test_front_matter_report_counts_both_attempts_and_keeps_text_out_of_logs(caplog):
    run = start_draft([], "", "", {}, patent_data=_synthetic_data())
    run.tasks = run.tasks[:1]
    private_text = "PRIVATE_RESPONSE_TEXT"
    content = json.dumps({"TECHNICAL FIELD": "The field concerns USP1 inhibitors.", "BACKGROUND": private_text})
    service, limits = _local_yandex(
        (private_text, "length", SimpleNamespace(prompt_tokens=20, completion_tokens=40)),
        (content, "stop", SimpleNamespace(prompt_tokens=20, completion_tokens=12)),
    )

    with caplog.at_level("INFO"):
        run.advance(service, lambda _: None)

    assert run.complete
    assert limits == [run.tasks[0].limit, run.tasks[0].limit * 2]
    table, front = run.diagnostics
    assert table.usage is None
    assert front.usage.requests == 2
    rows = run.diagnostic_rows()
    assert rows[-1]["Входные токены"] == "40"
    assert rows[-1]["Выходные токены"] == "52"
    assert front.duration_seconds >= 0
    assert front.validation == "ok"
    assert private_text not in caplog.text
    assert private_text not in repr(rows)
    assert "private-config" not in caplog.text


def test_front_matter_rejects_duplicate_keys_in_raw_json():
    run = start_draft([], "", "", {}, patent_data=_synthetic_data())
    duplicate = '{"TECHNICAL FIELD":"USP1 field","BACKGROUND":"First","BACKGROUND":"Second"}'
    service, _ = _local_yandex((duplicate, "stop", None))

    run.advance(service, lambda _: None)

    assert "некорректный JSON" in run.error
    assert "FRONT MATTER" not in run.finished
    assert run.diagnostics[-1].split_ok is False
    assert run.diagnostic_rows()[-1]["Входные токены"] == "—"


def test_validation_rejects_unsplit_front_matter():
    data = _synthetic_data()
    report = build_validation(
        data,
        {"FRONT MATTER": "TECHNICAL FIELD\n\nText.\n\nBACKGROUND\n\nText."},
    )

    assert any(issue.code == "unsplit_front_matter" for issue in report.issues)


def test_front_matter_removes_unknown_target_disclaimer_and_adds_target():
    data = _synthetic_data()
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    run = start_draft([], "", "", evidence, patent_data=data)

    class UnknownTargetService(FakeService):
        def generate_json(self, system, prompt, max_completion_tokens=1000, task=""):
            if task == "FRONT MATTER":
                return {
                    "TECHNICAL FIELD": "The target is unknown.",
                    "BACKGROUND": "USP1 is discussed in the supplied materials.",
                }
            return super().generate_json(system, prompt, max_completion_tokens, task)

    run.advance(UnknownTargetService(), lambda message: None)

    assert run.error == ""
    technical = run.sections()["TECHNICAL FIELD"]
    assert "target is unknown" not in technical.lower()
    assert "USP1" in technical


def test_draft_injects_activity_and_target_after_fake_generation():
    data = _synthetic_data()
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    run = start_draft([], "", "", evidence, patent_data=data)

    run.advance(FakeService(), lambda message: None)

    assert run.error == ""
    draft = run.sections()
    assert "USP1" in draft["TECHNICAL FIELD"]
    assert "18.7 nM" in draft["SUMMARY"]
    assert "Compound 1, 18.7 nM" in draft["DETAILED DESCRIPTION"]
    assert "Biological Activity" in draft["DETAILED DESCRIPTION"]
    assert "Biological Activity" not in draft["EXAMPLES"]
    assert "18.7 nM" not in draft["EXAMPLES"]
    report = build_validation(data, draft)
    assert report.ok, report.to_text()


def test_docx_export_contains_filtered_activity_table_without_warnings():
    data = _synthetic_data()
    evidence = {"covered_compounds": ["Compound 1", "Compound 2", "Compound 3"]}
    run = start_draft([], "", "", evidence, patent_data=data)
    run.advance(FakeService(), lambda message: None)
    draft = run.sections()
    draft.setdefault("EXAMPLES", "")

    buffer = BytesIO()
    PatentWorkflow.export_to_docx(
        draft, buffer, activity_table=data.activity_table,
        compounds=list(data.in_scope()), title="TEST", markush={}, patent_data=data,
    )

    document = Document(BytesIO(buffer.getvalue()))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "no value supplied" not in text.lower()
    assert "data are missing" not in text.lower()
    assert len(document.tables) == 1
    assert len(document.tables[0].rows) == 4
