from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from openpyxl import Workbook
import pytest
from rdkit import Chem

from patent_cases import CASE_FILES, load_case
from patent_intake import review_materials


@dataclass(frozen=True)
class Upload:
    name: str
    content: bytes

    def getvalue(self):
        return self.content


def sdf(name, entries):
    buffer = StringIO()
    with Chem.SDWriter(buffer) as writer:
        for identity, smiles in entries:
            molecule = Chem.MolFromSmiles(smiles)
            molecule.SetProp("Compound_No", identity)
            writer.write(molecule)
    return Upload(name, buffer.getvalue().encode())


def xlsx(name, sheets):
    workbook = Workbook()
    workbook.remove(workbook.active)
    for title, rows in sheets:
        sheet = workbook.create_sheet(title)
        for row in rows:
            sheet.append(row)
    buffer = BytesIO()
    workbook.save(buffer)
    return Upload(name, buffer.getvalue())


def note(name, title, *paragraphs):
    document = Document()
    document.add_heading(title, level=0)
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return Upload(name, buffer.getvalue())


def csv_upload(name, rows):
    return Upload(name, rows.encode())


@pytest.mark.parametrize("valid_note", [True, False])
def test_manager_note_does_not_block_manual_drafting(valid_note, monkeypatch):
    from streamlit.testing.v1 import AppTest

    def unexpected_api_call(*args, **kwargs):
        pytest.fail("Checking documents must work without the API")

    monkeypatch.setattr("patent_cases.available_cases", lambda: ())
    monkeypatch.setattr("llm_service.YandexQwenService", unexpected_api_call)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    if not hasattr(app, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads")
    uploaded_note = (note("requirements.docx", "Записка", "A-1: проверить обоснование.")
                     if valid_note else Upload("requirements.docx", b"Invalid DOCX"))
    inputs = {
        "Химические структуры": sdf("series.sdf", [("A-1", "CCO")]),
        "Экспериментальные результаты": csv_upload("results.csv", "Sample,Target IC50 [nM]\nA-1,15\n"),
        "Записка руководителя проекта": uploaded_note,
    }
    for widget in app.file_uploader:
        if upload := inputs.get(widget.label):
            widget.set_value((upload.name, upload.content, "application/octet-stream"))
    app.run()
    next(button for button in app.button if button.label == "Проверить файлы").click().run()

    assert not app.exception
    assert "inputs" in app.session_state
    assert not app.session_state["extended_intake"]
    reviewed = app.session_state["source_review"]
    assert reviewed.validation.stats["matched_rows"] == 1
    assert [issue.code for issue in reviewed.validation.issues] == (
        [] if valid_note else ["unreadable_requirements"]
    )
    assert any(expander.label == "Записка руководителя" for expander in app.expander) == valid_note


def test_incomplete_draft_without_error_can_resume_from_next_section(monkeypatch):
    from contextlib import contextmanager

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from patent_draft import DraftRun, SECTION_ORDER

    calls = []
    labels = []

    class FakeService:
        def generate_json(self, system, prompt, *, task, **kwargs):
            calls.append(task)
            assert task == "FRONT MATTER"
            return {"TECHNICAL FIELD": "The disclosure relates to chemistry.",
                    "BACKGROUND": "The supplied material documents a chemical structure."}

        def complete(self, system, prompt, *, task, **kwargs):
            calls.append(task)
            return "The disclosed compound is characterized by its structure."

    original_prepare = DraftRun._prepare
    original_status = st.status
    interrupted = False

    @contextmanager
    def record_status(label, **kwargs):
        with original_status(label, **kwargs) as status:
            class LabelOnly:
                def update(self, *, label, **options):
                    labels.append(label)
                    status.update(label=label, **options)

            yield LabelOnly()

    def interrupt_first_example(run, service, task, text, progress):
        nonlocal interrupted
        if task.section == "EXAMPLES" and not interrupted:
            interrupted = True
            st.stop()
        return original_prepare(run, service, task, text, progress)

    monkeypatch.setattr("llm_service.YandexQwenService", FakeService)
    monkeypatch.setattr(DraftRun, "_prepare", interrupt_first_example)
    monkeypatch.setattr(st, "status", record_status)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    if not hasattr(app, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads")
    upload = sdf("series.sdf", [("A-1", "CCO")])
    next(w for w in app.file_uploader if w.label == "Химические структуры").set_value(
        (upload.name, upload.content, "application/octet-stream"),
    )
    app.run()
    next(b for b in app.button if b.label == "Проверить файлы").click().run()
    next(c for c in app.checkbox if c.label.startswith("Подтверждаю правила раскрытия")).check().run()
    next(c for c in app.checkbox if c.label == "Сохранять проверенные переводы локально").uncheck().run()
    next(b for b in app.button if b.label == "Предложить распределение").click().run()
    next(b for b in app.button if b.label == "Рассчитать и проверить формулы").click().run()
    next(c for c in app.checkbox if c.label.startswith("Подтверждаю каркас")).check().run()
    app.button(key="run_patent_generation").click().run()
    app.run()

    assert not app.exception and not app.error
    run = app.session_state["draft_run"]
    assert not run.error
    assert tuple(run.sections()) == ("TECHNICAL FIELD", "BACKGROUND", "DETAILED DESCRIPTION")
    assert f"Сохранено 2 из {len(run.tasks)} этапов · EXAMPLES" in labels
    assert app.button(key="run_patent_generation").label == "Продолжить генерацию"
    assert any("Следующий этап — EXAMPLES" in message.value and
               "SUMMARY, EXAMPLES, CLAIMS" in message.value for message in app.info)

    app.button(key="run_patent_generation").click().run()
    assert not app.exception
    assert tuple(app.session_state["draft_run"].sections()) == SECTION_ORDER
    assert app.session_state["draft_run"].complete
    # The verified grouped formula supplies structural sections locally; the
    # interrupted example still resumes, and front matter is requested once.
    assert calls == ["FRONT MATTER"]


@pytest.mark.parametrize("size", [1, 15, 32, 50])
def test_project_sizes_and_independent_document_limit(size):
    entries = [(f"A-{i}", "CCO") for i in range(1, size + 1)]
    structure = sdf("series.sdf", entries)
    documents = [note(f"{identity}.docx", identity, f"Procedure for {identity}.")
                 for identity, _ in entries[:40]]
    if size == 1:
        documents += [note(f"protocol-{i}.docx", "A-1", f"Independent record {i}.") for i in range(39)]
    original = review_materials(structures=[structure], syntheses=documents, compound_limit=50)
    reordered = review_materials(structures=[structure], syntheses=documents[::-1], compound_limit=50)
    assert original == reordered
    assert len(original.compounds) == size
    assert original.validation.stats["synthesis"] == len(documents)
    assert sum(n.kind == "synthesis" for c in original.compounds for n in c.source_notes) == len(documents)


def test_compound_limit_rejects_excess_without_truncating():
    structure = sdf("over.sdf", [(f"A-{i}", "CCO") for i in range(51)])
    with pytest.raises(ValueError, match="51 соединений.*50"):
        review_materials(structures=[structure], compound_limit=50)


@pytest.mark.parametrize("analytical_text, ion", [
    ("LC–MS: m/z 445.20", None),
    ("LC–MS: [M+H]⁺ 445.20", "[M+H]⁺"),
    ("LC–MS: 445.20 [M+H]⁺", "[M+H]⁺"),
    ("LC–MS: m/z 445.20 [M+H]⁺", "[M+H]⁺"),
    ("445.20 [M+2H]2+", "[M+2H]2+"),
    ("LC–MS: 445.20 ([M+Na]⁺)", "([M+Na]⁺)"),
])
def test_lcms_keeps_mass_to_charge_value_and_ion(analytical_text, ion):
    from patent_project import resolved_review

    structure = sdf("series.sdf", [("A-01", "CCO")])
    synthesis = note("A-01.docx", "A-01", analytical_text)
    report = review_materials(structures=[structure], syntheses=[synthesis])
    measurement, = report.compounds[0].measurements
    assert (measurement.target, measurement.parameter, measurement.value, measurement.unit) == (
        "LC–MS", "m/z", "445.20", "",
    )
    assert dict(measurement.context).get("ion") == ion
    edited = resolved_review(report, {}, {}, {("LC–MS", "m/z", ""): "m/z"}, {}, {})
    assert edited.compounds[0].measurements == (measurement,)


def test_method_document_results_and_table_results_keep_separate_sources():
    structure = sdf("series.sdf", [("A-01", "CCO")])
    method = note("method.docx", "Study", "| Compound ID | Target IC50 nM |",
                  "| --- | --- |", "| A-01 | 42 |")
    report = review_materials(structures=[structure], biology=[method])
    assert [(m.value, m.source.file) for m in report.compounds[0].measurements] == [("42", "method.docx")]
    results = csv_upload("assay.csv", "Sample,Target IC50 [nM]\nA-01,31\n")
    report = review_materials(structures=[structure], results=[results], biology=[method])
    assert {m.status for m in report.compounds[0].measurements} == {"conflict"}
    assert {m.source.file for m in report.compounds[0].measurements} == {"method.docx", "assay.csv"}


def test_switch_projects_clears_review_disclosure_approval_and_draft(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def unexpected_api_call(*args, **kwargs):
        pytest.fail("Checking documents must work without the API")

    monkeypatch.setattr("llm_service.YandexQwenService", unexpected_api_call)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    if not hasattr(app, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads")

    def set_upload(label, item):
        widget = next(w for w in app.file_uploader if w.label == label)
        widget.set_value((item.name, item.content, "application/octet-stream") if item else None)

    def check_files():
        app.run()
        next(button for button in app.button if button.label == "Проверить файлы").click().run()
        assert not app.exception

    set_upload("Химические структуры", sdf("first.sdf", [("A-01", "CCO")]))
    set_upload("Экспериментальные результаты", csv_upload("first.csv", "Sample,Target IC50 [nM]\nA-01,11\n"))
    set_upload("Записка руководителя проекта", note("first.docx", "Instructions", "Include internal IDs."))
    check_files()
    assert next(c for c in app.checkbox if c.label == "Показывать исходные идентификаторы в заявке").value
    next(b for b in app.button if b.label == "Предложить распределение").click().run()
    next(b for b in app.button if b.label == "Рассчитать и проверить формулы").click().run()
    approval = next(c for c in app.checkbox if c.label.startswith("Подтверждаю каркас"))
    approval.check().run()
    app.session_state["source_downloads"] = (b"old docx", b"old pdf")
    app.session_state["draft_run"] = "previous project"
    app.session_state["structure_groups"] = "previous group"
    app.session_state["structure_group_state"] = "previous group state"

    set_upload("Химические структуры", sdf("second.sdf", [("B-01", "CCCl"), ("B-02", "CCBr")]))
    set_upload("Экспериментальные результаты", None)
    set_upload("Записка руководителя проекта", None)
    app.run()
    assert not app.exception and "source_review" not in app.session_state
    for key in ("draft_run", "source_downloads", "structure_groups", "structure_group_state",
                "markush_report", approval.key):
        assert key not in app.session_state
    check_files()
    assert [c.source_id for c in app.session_state["source_review"].compounds] == ["B-01", "B-02"]
    assert not any(n.kind == "requirements" for n in app.session_state["source_review"].source_notes)
    assert not next(c for c in app.checkbox if c.label == "Показывать исходные идентификаторы в заявке").value
    assert not any(w.label == "Набор материалов" for w in app.selectbox)


def test_multifile_review_keeps_provenance_and_does_not_infer_missing_values():
    structure_files = [sdf("a.sdf", [("ISM01", "CCO"), ("ISM02", "CCN")]),
                       sdf("b.sdf", [("ISM03", "CCCl")])]
    first = xlsx("panel.xlsx", [
        ("Записи", [["Что", "Запись"], ["Условия", "USP1/UAF1. ML-323 — референс."]]),
        ("Результаты", [["Пакет A"], [], ["Код образца", "IC50, нМ"], ["ism 01", ">10.00"], ["ISM02", None]]),
        ("MDA-MB-436", [["Образец", "IC50, нМ"], ["ISM01", 4], ["ISM99", 13]]),
    ])
    second = xlsx("evaluation.xlsx", [
        ("hERG", [["Образец", "IC50, мкМ"], ["ISM01", 2], ["Ref-A", 3.4]]),
        ("PK", [["Образец", "Введение", "Доза, мг/кг", "AUC0–24, нг·ч/мл", "Мозг/плазма, 4 ч (мл/г)"],
                ["ISM01", "PO", 10, 2416, 1.1]]),
        ("Другое исследование", [["Образец", "Параметр Q [xyz]"], ["ISM02", 0]]),
    ])
    syntheses = [
        note("record-a.docx", "ISM01", "Получен опытный образец.",
             "Аналитика LC–MS: tR: 1.25 мин, (M+H)+ = 100.1. ¹H ЯМР δ = 8.00 (d, J= 4 Гц, 1 H)."),
        note("record-b.docx", "ISM02", "Синтез по аналогии с ISM01."),
        note("record-c.docx", "ISM03", "Записи о синтезе и аналитике по этому соединению пока не нашёл."),
    ]
    report = review_materials(
        structures=structure_files, results=[first, second], syntheses=syntheses,
        methods=[note("method.docx", "LC–MS", "Настройки прибора.")],
        requirements=[note("instructions.docx", "Записка", "Текст ещё не применяется.")],
    )
    one, two, three = report.compounds
    assert [c.source_id for c in report.compounds] == ["ISM01", "ISM02", "ISM03"]
    assert report.validation.stats["with_synthesis"] == 2
    assert report.validation.stats["unresolved_rows"] == 1
    assert one.internal_id and one.structure_source.records == (1,)
    measurement = next(m for m in one.measurements if m.target == "USP1/UAF1")
    assert (measurement.value, measurement.unit, measurement.qualifier) == (">10.00", "нМ", ">")
    assert (measurement.source.file, measurement.source.sheet, measurement.source.cell,
            measurement.source.original_id) == ("panel.xlsx", "Результаты", "B4", "ism 01")
    assert {"method", "requirements"} <= {n.kind for n in report.source_notes}
    assert {m.parameter for m in one.measurements if m.target == "PK"} == {
        "Введение", "Доза", "AUC0–24", "Мозг/плазма, 4 ч",
    }
    assert report.assay("hERG", "IC50").measurements[0].value == "2"
    assert {m.parameter for m in one.measurements if m.target in {"LC–MS", "NMR"}} == {"tR", "m/z", "δ", "J"}
    assert all(m.source.paragraph == 3 for m in one.measurements if m.target in {"LC–MS", "NMR"})
    assert any(n.kind == "analogy" for n in two.source_notes)
    assert any(n.kind == "missing_synthesis" for n in three.source_notes)
    assert not three.measurements
    assert next(m for m in two.measurements if m.status == "missing").value == ""
    zero = next(m for m in two.measurements if m.target == "Другое исследование")
    assert zero.value == "0" and zero.unit == "xyz"
    assert report.unresolved_measurements[0].source.original_id == "ISM99"
    assert {(c.source_id, c.study, len(c.measurements)) for c in report.control_samples} == {
        ("Ref-A", "hERG", 1), ("ML-323", "USP1/UAF1", 0),
    }


def test_numbering_and_internal_ids_are_independent_of_upload_and_table_order():
    a = sdf("a.sdf", [("ISM02", "CCN"), ("ISM01", "CCO")])
    b = sdf("b.sdf", [("ISM03", "CCCl")])
    x = csv_upload("hERG.csv", "Sample,IC50 [uM]\nISM01,2\nISM02,5\n")
    y = csv_upload("hERG.csv", "Sample,IC50 [uM]\nISM02,5\nISM01,2\n")
    p = note("A.docx", "ISM01", "First record.")
    q = note("B.docx", "ISM02", "Second record.")
    initial = review_materials(structures=[a, b], results=[x], syntheses=[p, q])
    reversed_upload = review_materials(structures=[b, a], results=[y], syntheses=[q, p])
    expected = [(c.source_id, c.patent_id, c.internal_id, [m.value for m in c.measurements]) for c in initial.compounds]
    assert expected == [(c.source_id, c.patent_id, c.internal_id, [m.value for m in c.measurements])
                        for c in reversed_upload.compounds]
    assert [c.source_id for c in initial.compounds] == ["ISM02", "ISM01", "ISM03"]


def test_duplicates_conflicts_and_id_structure_disagreements_are_visible():
    s = sdf("series.sdf", [("A-1", "CCO"), ("a-1", "CCN"), ("A-2", "CCCl"), ("A-3", "CCBr")])
    first = csv_upload("one.csv", "Sample,Study,IC50 [nM],SMILES\nA-1,hERG,4,CCO\nA-2,hERG,2,CCCl\nA-3,hERG,10,CCO\n")
    second = csv_upload("two.csv", "Sample,Study,IC₅₀ [nM]\nA-2,hERG,3\nA-9,hERG,17\n")
    report = review_materials(structures=[s], results=[first, second])
    assert all(c.ambiguous_source_id and not c.measurements for c in report.compounds[:2])
    assert len({c.internal_id for c in report.compounds}) == 4
    assert {(m.status, m.source.original_id) for m in report.unresolved_measurements} == {
        ("ambiguous", "A-1"), ("identity_conflict", "A-3"), ("unmatched", "A-9"),
    }
    assert [(m.value, m.status) for m in report.compounds[2].measurements] == [
        ("2", "conflict"), ("3", "conflict"),
    ]
    assert report.assay("hERG", "IC50") is None
    assert {i.code for i in report.validation.issues} >= {
        "duplicate_structure_id", "measurement_conflict", "identity_conflict",
    }


def test_legacy_ism_sources_still_match_when_available():
    files = load_case(next(iter(CASE_FILES)))
    if not all(file.path.is_file() for file in files):
        pytest.skip("optional legacy ISM files unavailable")
    structures, results, syntheses, biology = files
    data = review_materials(structures=[structures], results=[results], syntheses=[syntheses], biology=[biology])
    assert len(data.compounds) == 15
    assert data.validation.stats["with_synthesis"] == 12
    assert data.validation.stats["observations"] == 30
    assert len(data.assay("USP1", "IC50").measurements) == 12
    assert len(data.assay("MDA-MB-436", "IC50").measurements) == 9
    assert not data.unresolved_measurements
    assert len(data.synthesis_schemes) == 59
    linked_schemes = [n for c in data.compounds for n in c.source_notes if n.kind == "synthesis_scheme"]
    assert len(linked_schemes) == 59
    assert len({n.source.original_id for n in linked_schemes}) == 12


def test_long_sheet_and_sdf_control_keep_results_separate():
    structure = sdf("series.sdf", [("A-1", "CCO"), ("Ref-B", "CCN")])
    results = xlsx("panel.xlsx", [("Results", [
        ["Образец", "Исследование", "Показатель", "Значение", "Единица", "Знак сравнения"],
        ["A-1", "PK", "Cmax", "3,20", "нг/мл", "≤"],
        ["Ref-B", "hERG", "IC50", 10, "мкМ", None],
    ])])
    data = review_materials(structures=[structure], results=[results])
    assert [c.source_id for c in data.compounds] == ["A-1"]
    measurement, = data.compounds[0].measurements
    assert (measurement.target, measurement.parameter, measurement.value,
            measurement.unit, measurement.qualifier) == ("PK", "Cmax", "3,20", "нг/мл", "≤")
    assert measurement.source.cell == "D2"
    control, = data.control_samples
    assert control.structures[0][1].records == (2,)
    assert control.measurements[0].value == "10"


def test_formulas_errors_and_unlabeled_cells_are_kept_with_coordinates():
    structures = sdf("series.sdf", [("A-1", "CCO")])
    upload = xlsx("panel.xlsx", [("hERG", [
        ["Образец", "IC50 nM", "EC50 nM", "CC50 nM", None],
        ["A-1", "=2-2", "=1+2", "#DIV/0!", "note without header"],
    ])])
    # Set a cached zero for only the first formula, as a recalculating workbook would.
    patched = BytesIO()
    with ZipFile(BytesIO(upload.content)) as source, ZipFile(patched, "w") as target:
        for name in source.namelist():
            contents = source.read(name)
            if name == "xl/worksheets/sheet1.xml":
                contents = contents.replace(b"<f>2-2</f><v></v>", b"<f>2-2</f><v>0</v>")
            target.writestr(name, contents)
    data = review_materials(structures=[structures], results=[Upload(upload.name, patched.getvalue())])
    cells = {item.source.cell: (item.value, item.status) for item in data.compounds[0].measurements}
    assert cells == {"B2": ("0", "matched"), "C2": ("", "uncached_formula"), "D2": ("#DIV/0!", "excel_error")}
    notes = {note.source.cell: note.text for note in data.source_notes}
    assert notes == {"B2": "=2-2", "C2": "=1+2", "E2": "note without header"}
    assert {issue.code for issue in data.validation.issues} == {
        "uncached_formula", "excel_error", "unclassified_table_cell",
    }


def test_group_edit_invalidates_formula_approval_in_streamlit():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    if not hasattr(app, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads")
    upload = sdf("group-edit.sdf", [("A-1", "CCO"), ("A-2", "CCO")])
    next(w for w in app.file_uploader if w.label == "Химические структуры").set_value(
        (upload.name, upload.content, "application/octet-stream"))
    app.run()
    next(b for b in app.button if b.label == "Проверить файлы").click().run()
    next(b for b in app.button if b.label == "Предложить распределение").click().run()
    next(b for b in app.button if b.label == "Рассчитать и проверить формулы").click().run()
    assert "markush_report" in app.session_state
    approval = next(c for c in app.checkbox if c.label.startswith("Подтверждаю каркас"))
    approval.check().run()
    assert next(c for c in app.checkbox if c.label.startswith("Подтверждаю каркас")).value

    next(w for w in app.text_input if w.label == "Название новой группы").set_value("Вторая").run()
    next(b for b in app.button if b.label == "Создать группу").click().run()
    assert "markush_report" not in app.session_state
    assert "group_formula_results" not in app.session_state
    assert not any(c.label.startswith("Подтверждаю каркас") for c in app.checkbox)
    next(w for w in app.multiselect if w.label == "Соединения для переноса").set_value(["Compound 1"]).run()
    next(w for w in app.selectbox if w.label == "Группа назначения").set_value("Вторая").run()
    next(b for b in app.button if b.label == "Перенести соединения").click().run()
    app.session_state["structure_group_state"].validate()
    next(b for b in app.button if b.label == "Рассчитать и проверить формулы").click().run()
    assert not next(c for c in app.checkbox if c.label.startswith("Подтверждаю каркас")).value
