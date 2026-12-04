"""Reports preserve the verified chemistry and never expose source IDs."""

from dataclasses import replace

import pytest

from chem_review import StructureGroup, grouped_markush
from markush_reports import individual_pdf, individual_txt, summary_pdf


def _report():
    compounds = [
        {"patent_id": "Compound 1", "original_id": "PRIVATE-A", "smiles": "Cc1ccncc1"},
        {"patent_id": "Compound 2", "original_id": "PRIVATE-B", "smiles": "CCc1ccccc1"},
    ]
    return grouped_markush(compounds, (StructureGroup("PRIVATE-A", ("Compound 1", "Compound 2")),))


def test_unified_record_keeps_image_positions_variants_and_reconstruction():
    report = _report()
    record = report.records[0]
    assert record.image == report.formula_images[0]
    assert record.name == report.formulas[0]["name"]
    assert record.kind == "group" and record.verified and not record.user_confirmed
    assert record.reconstructed == record.compound_ids
    assert record.variable_atoms[0][:2] == ("X1", 4)
    assert set(record.variable_atoms[0][2]) == {"C", "N"}
    label, positions, variants = record.substituents[0]
    assert label == "R1" and positions == report.formulas[0]["attachments"]["R1"]
    assert len(variants) == 2 and variants[0][0] != variants[1][0]
    assert variants[0][2] == ("Compound 1",) and variants[1][2] == ("Compound 2",)
    assert {tuple(assignment) for _, assignment in record.observations}
    assert report.confirmed(True).records[0].user_confirmed


def test_reports_use_only_verified_record_and_hide_private_identifiers(monkeypatch):
    report = _report()
    record = report.records[0]
    monkeypatch.setattr("chem_markush_engine.analyse_group", lambda *a, **k: pytest.fail("recalculation"))
    txt = individual_txt(record)
    pdf = individual_pdf(record)
    summary = summary_pdf(report.records)
    assert b"R1.1" in txt and b"R1.2" in txt
    assert b"Compound 1" in txt and b"Compound 2" in txt
    for data in (txt, pdf, summary):
        assert b"PRIVATE" not in data
    assert pdf.startswith(b"%PDF") and summary.startswith(b"%PDF")
    assert record.image.startswith(b"\x89PNG")


def test_unverified_record_cannot_be_exported_as_verified():
    record = _report().records[0]
    with pytest.raises(ValueError, match="reconstruction"):
        individual_pdf(replace(record, reconstructed=("Compound 1",)))
    with pytest.raises(ValueError, match="reconstruction"):
        summary_pdf((replace(record, verified=False),))


def test_summary_handles_many_formulas_and_full_compound_lists():
    record = _report().records[0]
    formulas = tuple(replace(record, identifier=str(i), name=f"Formula ({i})",
                             group_name=f"Structural group {i}") for i in range(1, 12))
    assert summary_pdf(formulas).startswith(b"%PDF")
