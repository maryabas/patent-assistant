from dataclasses import dataclass
from io import BytesIO, StringIO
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
