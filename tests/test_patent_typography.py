from io import BytesIO

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

from patent_docx import export_patent_docx
from patent_pdf import docx_to_pdf


def test_export_typesets_latex_and_scientific_notation():
    sections = {
        "DETAILED DESCRIPTION": (
            r"The USP1 report contains C6H12O6, IC50, 1H NMR and [M+H]+ at 10^{-3} M. "
            r"The measured ratio was \(x^{2}\)."
            "\n"
            r"\[\frac{a}{b}\times 10^{-3}\]"
            "\n"
            r"Unsupported input is preserved: \(\unknown{a}\)."
        ),
        "EXAMPLES": "",
        "CLAIMS": "1. A compound of Formula (I).\n\n2. The compound of claim 1.",
    }
    activity = (["Compound", "Source ID", "IC50 nM"], [["Compound 1", "NC2", ">10"]])
    target = BytesIO()
    export_patent_docx(sections, target, activity_table=activity)
    raw = target.getvalue()
    doc = Document(BytesIO(raw))
    for name in ("Normal", "Patent Claim"):
        assert doc.styles[name].paragraph_format.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY
    assert doc.styles["Normal"].font.name == "Times New Roman"
    assert doc.styles["Normal"].paragraph_format.line_spacing == 1.5

    prose = next(p for p in doc.paragraphs if p.text.startswith("The USP1"))
    assert [(run.text, run.font.subscript, run.font.superscript) for run in prose.runs
            if run.font.subscript or run.font.superscript] == [
        ("6", True, False), ("12", True, False), ("6", True, False), ("50", True, False),
        ("1", False, True), ("+", False, True), ("-3", False, True),
    ]
    assert [shape._inline.docPr.get("descr") for shape in doc.inline_shapes] == [
        r"LaTeX: x^{2}", r"LaTeX: \frac{a}{b}\times 10^{-3}",
    ]
    assert any(p.style.name == "Patent Equation" for p in doc.paragraphs)
    assert any(r"\(\unknown{a}\)" in p.text for p in doc.paragraphs)
    assert doc.tables[0].cell(0, 2).paragraphs[0].runs[1].font.subscript
    assert doc.tables[0].cell(1, 1).text == "NC2"
    assert sum(p.style.name == "Patent Claim" for p in doc.paragraphs) == 2
    assert docx_to_pdf(raw).startswith(b"%PDF-")
