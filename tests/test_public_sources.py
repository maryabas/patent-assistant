"""Reproduce the two public-patent checks with the original attachments."""
import io
import json
import os
from pathlib import Path
import re

from docx import Document
import pytest

from document_language import CYRILLIC
from parser import DataParser
from patent_activity import with_activity_categories
from patent_cases import CASE_FILES, CaseFile, load_case
from patent_claims import parse_claims_text
from patent_data import build_patent_data, render_markush_patent_text, split_analytical_content
from patent_draft import start_draft
from patent_generator import PatentWorkflow
from patent_markush import analyse_markush
from patent_pdf import docx_to_pdf
from patent_validation import build_validation
from source_review import check_activity_sources, remove_redundant_units, without_result_tables


ROOT = Path(__file__).resolve().parents[1]
ATTACHMENTS = os.getenv("PATENT_TEST_INPUTS")


def test_nmr_abbreviation_does_not_cut_signal():
    source = ROOT / "case_materials/ism/synthesis.docx"
    if not source.exists():
        pytest.skip("attach the original ISM synthesis note to exercise the exact source line")
    text = DataParser.parse_note(source.read_bytes(), source.name)
    note = next(paragraph for paragraph in text.split("\n\n") if "δ 8,95" in paragraph)
    _, analytics = split_analytical_content(note)
    assert note in analytics
    assert "3,91 (с, 3H)" in note


def test_categories_use_requested_thresholds_and_preserve_qualifiers():
    source = (["Compound", "Source ID", "IC50 nM"], [
        ["Compound 1", "1", "50"], ["Compound 2", "2", ">1000"],
        ["Compound 3", "3", "≥1000"], ["Compound 4", "4", "49–51"],
        ["Compound 5", "5", ""],
    ])
    table, legend = with_activity_categories(source, {"IC50 nM": "A=50; B=1000; C"})
    assert [row[-1] for row in table[1]] == ["A", "C", "", "", ""]
    assert [row[2] for row in table[1]] == [row[2] for row in source[1]]
    assert "50 < x ≤ 1000" in legend[0]


def test_word_results_are_checked_and_excluded_from_generation_context():
    doc = Document()
    doc.add_paragraph("Assay conditions are described here.")
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (("Compound ID", "Target IC50 nM"), ("A-1", "10"))):
        for cell, value in zip(row.cells, values):
            cell.text = value
    note = io.BytesIO()
    doc.save(note)
    biology = DataParser.parse_note(note.getvalue(), "biology.docx")
    structures = DataParser.parse_sdf(b"Broken record\n> <ID>\nA-1\n\n> <SMILES>\nCCO\n\n$$$$\n")
    records = DataParser.parse_tabular(b"Compound ID,Target IC50 nM\nA-1,20\n", "activity.csv")
    compounds = PatentWorkflow.unify_compounds(structures, records)
    source = PatentWorkflow.build_activity_table(compounds)
    checked, warnings, excluded = check_activity_sources(source, compounds, biology)

    assert source[1][0][2] == "20"
    assert checked[1][0][2] == ""
    assert len(warnings) == 1 and "таблица 20; записка 10" in warnings[0]
    assert not excluded
    data = build_patent_data(compounds, checked, "", biology)
    assert [chunk.text for chunk in data.biology_notes] == ["Assay conditions are described here."]


def test_filter_keeps_markdown_protocol_table_after_result_table():
    results = "| Compound | Target IC50 nM |\n| --- | --- |\n| A1 | 10 |"
    protocol = "| Stage | Incubation |\n| --- | --- |\n| Readout | 20 min |"
    assert without_result_tables(results + "\n\n" + protocol) == protocol


def test_biology_only_results_survive_as_source_text_when_no_separate_table_exists():
    note = "| Compound | Target IC50 nM |\n| --- | --- |\n| A1 | 10 |"
    data = build_patent_data([], ([], []), "", note)
    assert [chunk.text for chunk in data.biology_notes] == [note]
    draft = start_draft([], "", note, {}, patent_data=data)
    task, = [task for task in draft.tasks if task.heading.startswith("Biological Assay Protocol")]
    assert task.verified_text == note


class LocalTransport:
    """Supply only test prose. All structures and measurements come from attachments."""
    def complete(self, system, prompt, max_completion_tokens, task):
        return "Structural records are provided in the following sections."

    def generate_json(self, system, prompt, max_completion_tokens, task):
        if task == "Перевод документа на английский":
            return {key: re.sub(CYRILLIC, "x", value) for key, value in json.loads(prompt).items()}
        assert task == "FRONT MATTER"
        return {"TECHNICAL FIELD": "The disclosed subject matter concerns medicinal chemistry.",
                "BACKGROUND": "The assay context is documented in the source materials."}


@pytest.mark.parametrize("kind", ["WO", "EP"])
def test_public_files_reach_word_and_pdf(kind, tmp_path):
    if ATTACHMENTS:
        if kind == "WO":
            files = ("хим структура.sdf", "WO2001057018A1_compounds_IC50.xlsx", "синтез (1).docx", "биолог.docx")
        else:
            files = ("EP3307702B1_structures.sdf", "из патента таблица.xlsx", "Синтез.docx", "активность.docx")
        case = tuple(CaseFile(Path(ATTACHMENTS) / file) for file in files)
    else:
        label = next(label for label in CASE_FILES if label.startswith(kind))
        case = load_case(label, original_table=True)
        if not all(file.path.is_file() for file in (*case, load_case(label)[1])):
            pytest.skip(f"optional {kind} case materials are unavailable")
    sdf, excel, synthesis, biology = case
    structures = DataParser.parse_sdf(sdf.getvalue())
    records = DataParser.parse_tabular(excel.getvalue(), excel.name)
    synth_note = DataParser.parse_note(synthesis.getvalue(), synthesis.name)
    bio_note = DataParser.parse_note(biology.getvalue(), biology.name)
    compounds = PatentWorkflow.unify_compounds(structures, records)
    n = 12 if kind == "WO" else 9
    assert len(compounds) == len([row for row in compounds if row["bio_activity"]]) == n
    assert all(compound["recovered_from_smiles"] for compound in compounds)
    checked, warnings, excluded = check_activity_sources(
        PatentWorkflow.build_activity_table(compounds), compounds, bio_note,
    )
    if kind == "EP":
        assert len(warnings) == 4
        assert excluded == {"Compound 1"}
        assert all(not checked[1][r][c] for r, c in ((4, 4), (7, 3), (8, 3)))
        reference = ROOT / "reference/EP3307702B1_example1_checked.csv"
        public_records = DataParser.parse_tabular(reference.read_bytes(), reference.name)
        public_compounds = PatentWorkflow.unify_compounds(structures, public_records)
        _, remaining, excluded = check_activity_sources(
            PatentWorkflow.build_activity_table(public_compounds), public_compounds, bio_note,
        )
        assert len(remaining) == 1
        assert excluded == {"Compound 1"}
    else:
        assert not warnings
        assert len(remove_redundant_units(checked)[1]) == 2

    checked, _ = remove_redundant_units(checked)
    activity, legend = with_activity_categories(checked, {checked[0][2]: "A=10; B=100; C"})
    report = analyse_markush([compound for compound in compounds if compound["patent_id"] not in excluded])
    assert len(report.rows) == n - len(excluded)
    assert report.formal_count > len(report.combinations)
    data = build_patent_data(compounds, activity, synth_note, bio_note, markush_report=report,
                             activity_legend=legend, excluded_synthesis=excluded)
    run = start_draft(compounds, synth_note, bio_note, report.model_data("narrow"), patent_data=data)
    assert run.tasks[-1].section == "SUMMARY"
    if kind == "WO":
        assert any(task.label == "SHARED SOURCE PROCEDURES" for task in run.tasks)
    assert any(task.source_synthesis and re.search(r"LC.?MS|NMR|ЯМР", task.verified_text, re.I) for task in run.tasks)
    run.advance(LocalTransport(), lambda _: None)
    assert run.complete, run.error
    sections = run.sections()
    assert not any(CYRILLIC.search(text) for text in sections.values())
    assert len(parse_claims_text(sections["CLAIMS"])) > 1
    assert build_validation(data, sections, complete=True).ok
    out = io.BytesIO()
    PatentWorkflow.export_to_docx(sections, out, patent_data=data)
    doc = Document(io.BytesIO(out.getvalue()))
    pdf = docx_to_pdf(out.getvalue())
    text = "\n\n".join(p.text for p in doc.paragraphs)
    formula = render_markush_patent_text(data)
    assert text.count(formula) == 1
    assert len(doc.inline_shapes) == len(report.rows) + 2
    assert doc.sections[0].page_width.mm == pytest.approx(210, abs=0.1)
    assert doc.sections[0].page_height.mm == pytest.approx(297, abs=0.1)
    assert "(user category)" in doc.tables[0].cell(0, 3).text
    assert legend[0] in text
    assert pdf.startswith(b"%PDF-")
    (tmp_path / f"{kind}.pdf").write_bytes(pdf)
