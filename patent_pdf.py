import io
import os
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph as WordParagraph
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, TableStyle


FONT_NAME = "PatentDocument"


def docx_to_pdf(docx_data: bytes) -> bytes:
    """Render the same paragraphs and tables that appear in the Word draft."""
    output = io.BytesIO()
    pdf = SimpleDocTemplate(output, pagesize=A4, title="Draft International Patent Application")
    _register_font()

    styles = getSampleStyleSheet()
    for name in ("Title", "Heading1", "Heading2", "BodyText"):
        styles[name].fontName = FONT_NAME

    def paragraph(text, style="BodyText"):
        html = escape(text).replace("\n", "<br/>")
        return Paragraph(html, styles[style])

    word = Document(io.BytesIO(docx_data))
    flow = []
    for element in word.element.body:
        if element.tag == qn("w:p"):
            block = WordParagraph(element, word)
            if block.text.strip():
                style = {"Title": "Title", "Heading 1": "Heading1", "Heading 2": "Heading2"}
                flow.append(paragraph(block.text, style.get(block.style.name, "BodyText")))
        elif element.tag == qn("w:tbl"):
            table = Table(element, word)
            data = [[paragraph(cell.text) for cell in row.cells] for row in table.rows]
            if data and data[0]:
                width = pdf.width / len(data[0])
                rows = LongTable(data, colWidths=[width] * len(data[0]), repeatRows=1, splitInRow=1)
                rows.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF3")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA4AF")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                flow.append(rows)
    pdf.build(flow)
    return output.getvalue()


def _register_font() -> None:
    if FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return
    windows = os.getenv("WINDIR")
    system_fonts = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    if windows:
        system_fonts.insert(0, Path(windows) / "Fonts" / "arial.ttf")
    system_fonts.append(Path(reportlab.__file__).with_name("fonts") / "Vera.ttf")
    font = next(path for path in system_fonts if path.is_file())
    pdfmetrics.registerFont(TTFont(FONT_NAME, str(font)))