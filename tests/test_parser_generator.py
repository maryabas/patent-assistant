from io import BytesIO

import pandas as pd
import pytest
from docx import Document
from docx.oxml import OxmlElement
from rdkit import Chem

from parser import DataParser, normalize_label
from patent_generator import PatentWorkflow


def _make_sdf(entries):
    blocks = []
    for name, smiles, properties in entries:
        molecule = Chem.MolFromSmiles(smiles)
        assert molecule is not None
        molecule.SetProp("_Name", name)
        for key, value in properties.items():
            molecule.SetProp(key, str(value))
        block = Chem.MolToMolBlock(molecule)
        for key, value in properties.items():
            block += f"\n>  <{key}>\n{value}\n\n"
        blocks.append(block + "$$$$\n")
    return "".join(blocks).encode("utf-8")


def _make_excel(rows):
    buffer = BytesIO()
    pd.DataFrame(rows).to_excel(buffer, engine="openpyxl", index=False, header=False)
    return buffer.getvalue()


CSV_DATA = (
    "Compound ID;IC50 nM;Note\n"
    " c-1 ;0.052;ok\n"
    "C-2;0.900;\n"
    ";1e-9;no id\n"
    "X-9;>100;unmatched\n"
).encode("utf-8")

CSV_RECORDS = [
    {"IC50 nM": "0.052", "Note": "ok", "source_id": "c-1"},
    {"IC50 nM": "0.900", "source_id": "C-2"},
    {"IC50 nM": ">100", "Note": "unmatched", "source_id": "X-9"},
]


def test_normalize_label_supports_russian_and_underscores():
    assert normalize_label("Compound_No") == "compound no"
    assert normalize_label("№ соединения") == "номер соединения"


def test_parse_sdf_prefers_explicit_id_and_falls_back_to_name():
    data = _make_sdf([
        ("Mol_A", "CCO", {"Compound_No": "C-1", "IC50 nM": "0.052"}),
        ("Mol_B", "CCN", {"Source ID": "S-2"}),
        ("Fallback_3", "CCC", {}),
    ])

    compounds = DataParser.parse_sdf(data)

    assert [compound["source_id"] for compound in compounds] == ["C-1", "S-2", "Fallback_3"]
    assert compounds[0]["smiles"] == "CCO"
    assert compounds[0]["formula"] == "C2H6O"
    assert compounds[0]["mw"] == 46.07
    assert compounds[0]["properties"]["Compound_No"] == "C-1"


def test_parse_sdf_skips_unreadable_records():
    data = _make_sdf([("Good", "CCO", {"Compound_No": "C-1"})]) + b"\nnot a molecule\n$$$$\n"

    compounds = DataParser.parse_sdf(data)

    assert len(compounds) == 1
    assert compounds[0]["source_id"] == "C-1"


def test_sdf_text_recovery_does_not_pair_fields_across_records():
    data = (
        b"Broken record\r\n> <ID>\r\nUnpaired\r\n\r\n$$$$\r\n"
        b"Broken record\r\n> <SMILES>\r\nCC\r\n\r\n"
        b"$$$$> <ID>\r\nPaired\r\n\r\n> <SMILES>\r\nCCO\r\n\r\n$$$$\r\n"
    )
    compounds = DataParser.parse_sdf(data)
    assert [(compound["source_id"], compound["smiles"]) for compound in compounds] == [("Paired", "CCO")]
    assert compounds[0]["recovered_from_smiles"]


def test_sdf_recovers_parts_of_mixed_file_and_reports_unrecoverable_record():
    valid = _make_sdf([("First", "CCO", {"ID": "A1", "IC50 nM": "0.0520"})])
    damaged = (b"Broken\n> <Compound_No>\nA2\n\n> <SMILES>\nCCN\n\n"
               b"> <IC50 nM>\n0.0300\n\n$$$$\nInvalid record\n$$$$\n")
    issues = []
    records = DataParser.parse_sdf(valid + damaged, issues=issues)
    assert [(item["source_id"], item["smiles"], item["record_numbers"]) for item in records] == [
        ("A1", "CCO", (1,)), ("A2", "CCN", (2,)),
    ]
    assert [item["properties"]["IC50 nM"] for item in records] == ["0.0520", "0.0300"]
    assert records[1]["recovered_from_smiles"]
    assert [issue.record_number for issue in issues] == [3]


def test_docx_preserves_content_controls_nested_tables_and_cell_boundaries():
    document = Document()
    paragraph = document.add_paragraph("Text inside a content control.")
    control = OxmlElement("w:sdt")
    content = OxmlElement("w:sdtContent")
    paragraph._p.addprevious(control)
    control.append(content)
    content.append(paragraph._p)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Compound ID"
    table.cell(0, 1).text = "Target IC50\nnM"
    table.cell(1, 0).text = "A1"
    table.cell(1, 1).add_table(rows=1, cols=1).cell(0, 0).text = "0.05"
    output = BytesIO()
    document.save(output)
    expected = "Text inside a content control.\n\nCompound ID\tTarget IC50 nM\nA1\t0.05"
    assert DataParser.parse_note(output.getvalue(), "note.docx") == expected
    assert DataParser.parse_synthesis(output.getvalue(), "note.docx") == (expected, ())


def test_parse_csv_sniffs_delimiter_strips_id_and_drops_empty_cells():
    assert DataParser.parse_tabular(CSV_DATA, "activity.csv") == CSV_RECORDS


def test_parse_csv_sniffs_comma_delimiter():
    data = b"source_id,IC50 nM\nC-1,0.052\n"

    assert DataParser.parse_tabular(data, "activity.csv") == [{"IC50 nM": "0.052", "source_id": "C-1"}]


def test_parse_excel_finds_header_below_preamble_and_keeps_numeric_strings():
    rows = [
        ["preamble", "", ""],
        ["№ соединения", "IC50 nM", "Note"],
        ["C-1", "0.052", "ok"],
        ["C-2", "0.900", None],
        ["", "1e-9", "no id"],
        ["X-9", ">100", "unmatched"],
    ]

    records = DataParser.parse_tabular(_make_excel(rows), "activity.xlsx")
    expected = [{"IC50 nM": "0.052", "Note": "ok", "source_id": "C-1"}, *CSV_RECORDS[1:]]

    assert records == expected


def test_excel_finds_sample_header_after_twenty_rows_and_after_measurement_column():
    rows = [["notes", ""] for _ in range(23)] + [["IC50 nM", "Образец"], ["0.0300", "A-1"]]
    assert DataParser.parse_tabular(_make_excel(rows), "activity.xlsx") == [
        {"source_id": "A-1", "IC50 nM": "0.0300"},
    ]


def test_unify_compounds_matches_case_insensitively_and_keeps_all_rows():
    compounds = DataParser.parse_sdf(_make_sdf([
        ("A", "CCO", {"Compound_No": "C-1"}),
        ("B", "CCN", {"Source ID": "S-2"}),
        ("C", "CCC", {}),
    ]))
    records = [
        {"source_id": "c-1", "IC50 nM": "0.052"},
        {"source_id": "C-1", "IC50 nM": "0.0520"},
        {"source_id": " s-2 ", "IC50 nM": "0.900"},
    ]

    unified = PatentWorkflow.unify_compounds(compounds, records)

    assert [item["patent_id"] for item in unified] == ["Compound 1", "Compound 2", "Compound 3"]
    assert [item["original_id"] for item in unified] == ["C-1", "S-2", "C"]
    assert unified[0]["bio_activity"] == records[:2]
    assert unified[1]["bio_activity"] == [records[2]]
    assert unified[2]["bio_activity"] == []
    assert [item["ambiguous_source_id"] for item in unified] == [False, False, False]


def test_unify_compounds_flags_duplicate_sdf_ids_and_does_not_match_them():
    compounds = DataParser.parse_sdf(_make_sdf([
        ("D1", "CCO", {"Compound_No": "DUP"}),
        ("D2", "CCN", {"Compound_No": "dup"}),
        ("OK", "CCC", {"Compound_No": "OK-1"}),
    ]))
    records = [
        {"source_id": "DUP", "IC50 nM": "5"},
        {"source_id": "OK-1", "IC50 nM": "7"},
    ]

    unified = PatentWorkflow.unify_compounds(compounds, records)

    assert [item["ambiguous_source_id"] for item in unified] == [True, True, False]
    assert unified[0]["bio_activity"] == []
    assert unified[1]["bio_activity"] == []
    assert unified[2]["bio_activity"] == [records[1]]
    assert PatentWorkflow.build_activity_table(unified) == (
        ["Compound", "Source ID", "IC50 nM"],
        [["Compound 3", "OK-1", "7"]],
    )


def test_unmatched_tabular_rows_are_ignored():
    compounds = DataParser.parse_sdf(_make_sdf([("A", "CCO", {"Compound_No": "C-1"})]))
    records = [
        {"source_id": "C-1", "IC50 nM": "0.052"},
        {"source_id": "X-9", "IC50 nM": "999"},
    ]

    unified = PatentWorkflow.unify_compounds(compounds, records)
    columns, rows = PatentWorkflow.build_activity_table(unified)

    assert unified[0]["bio_activity"] == [records[0]]
    assert columns == ["Compound", "Source ID", "IC50 nM"]
    assert rows == [["Compound 1", "C-1", "0.052"]]


def test_build_activity_table_preserves_numeric_strings_missing_cells_and_categories():
    sdf = _make_sdf([
        ("A", "CCO", {"Compound_No": "C-1", "IC50 nM": "0.052", "IC50 category": "A"}),
        ("B", "CCN", {"Compound_No": "C-2", "IC50 nM": "0.900", "IC50 category": "B"}),
        ("C", "CCC", {}),
    ])
    csv = (
        "Compound ID;IC50 nM;EC50 nM;Note\n"
        "c-1;0.052;12.5;ok\n"
        "c-1;0.0520;1e-9;\n"
        "C-2;0.900;>100;unmatched\n"
        "X-9;999;2;orphan\n"
    ).encode("utf-8")

    compounds = PatentWorkflow.unify_compounds(DataParser.parse_sdf(sdf), DataParser.parse_tabular(csv, "a.csv"))
    columns, rows = PatentWorkflow.build_activity_table(compounds)

    assert columns == [
        "Compound", "Source ID", "IC50 nM", "IC50 nM (category)", "EC50 nM", "Note",
    ]
    assert rows == [
        ["Compound 1", "c-1", "0.052", "A", "12.5", "ok"],
        ["Compound 1", "c-1", "0.0520", "A", "1e-9", ""],
        ["Compound 2", "C-2", "0.900", "B", ">100", "unmatched"],
    ]


def test_category_is_not_copied_when_value_differs_or_unit_is_not_nanomolar():
    sdf = _make_sdf([("A", "CCO", {
        "Compound_No": "C-1",
        "IC50 nM": "0.052",
        "IC50 category": "A",
        "Ki uM": "3",
        "Ki category": "X",
    })])
    records = [{"source_id": "C-1", "IC50 nM": "0.053", "Ki uM": "3"}]

    table = PatentWorkflow.build_activity_table(PatentWorkflow.unify_compounds(DataParser.parse_sdf(sdf), records))

    assert table == (
        ["Compound", "Source ID", "IC50 nM", "Ki uM"],
        [["Compound 1", "C-1", "0.053", "3"]],
    )


def test_build_activity_table_is_empty_without_matches():
    compounds = DataParser.parse_sdf(_make_sdf([("A", "CCO", {"Compound_No": "C-1"})]))

    assert PatentWorkflow.build_activity_table(PatentWorkflow.unify_compounds(compounds, [])) == ([], [])
