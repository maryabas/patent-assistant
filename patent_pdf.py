import io
import os
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Emu
from docx.table import Table
from docx.text.paragraph import Paragraph as WordParagraph
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, LongTable, PageBreak, Paragraph, SimpleDocTemplate, TableStyle


FONT_NAME = "PatentDocument"


def docx_to_pdf(docx_data: bytes) -> bytes:
    """Render the text, numbered claims, tables and inline figures of the Word draft."""
    word = Document(io.BytesIO(docx_data))
    section = word.sections[0]
    output = io.BytesIO()
    pdf = SimpleDocTemplate(
        output,
        pagesize=(section.page_width.pt, section.page_height.pt),
        leftMargin=section.left_margin.pt,
        rightMargin=section.right_margin.pt,
        topMargin=section.top_margin.pt,
        bottomMargin=section.bottom_margin.pt,
        title=word.core_properties.title,
    )
    _register_font()

    body = ParagraphStyle("Patent Body", fontName=FONT_NAME, fontSize=12, leading=18, spaceAfter=6)
    styles = {
        "Title": ParagraphStyle("Patent Title", parent=body, fontSize=16, leading=21, keepWithNext=True),
        "Heading 1": ParagraphStyle("Patent Header", parent=body, fontSize=14, leading=19,
                                    spaceBefore=9, keepWithNext=True),
        "Heading 2": ParagraphStyle("Patent Subheader", parent=body, spaceBefore=8, keepWithNext=True),
        "Patent Caption": ParagraphStyle("Patent Caption", parent=body, fontSize=10, leading=12,
                                         alignment=TA_CENTER),
        "Patent Note": ParagraphStyle("Patent Note", parent=body, fontSize=10, leading=12, keepWithNext=True),
        "Patent Table": ParagraphStyle("Patent Table", parent=body, fontSize=10, leading=12, spaceAfter=0),
        "Patent Claim": ParagraphStyle("Patent Claim", parent=body, leftIndent=21, bulletIndent=0,
                                       bulletFontName=FONT_NAME, bulletFontSize=12),
    }

    def paragraph(text, style=None, bullet=None, *, bold=False):
        html = escape(text).replace("\n", "<br/>")
        if bold or style in {"Title", "Heading 1", "Heading 2"}:
            html = f"<b>{html}</b>"
        return Paragraph(html, styles.get(style, body), bulletText=bullet)

    flow = []
    claim_number = 0
    for element in word.element.body:
        if element.tag == qn("w:p"):
            block = WordParagraph(element, word)
            if block.paragraph_format.page_break_before and flow:
                flow.append(PageBreak())
            for inline in element.xpath(".//wp:inline"):
                picture = _inline_image(inline, word, pdf.width - 12)
                if picture is not None:
                    flow.append(picture)
            if block.text.strip():
                bullet = None
                if block.style.name == "Patent Claim":
                    claim_number += 1
                    bullet = f"{claim_number}."
                flow.append(paragraph(block.text, block.style.name, bullet))
        elif element.tag == qn("w:tbl"):
            table = Table(element, word)
            header = table.rows[0]._tr.xpath("./w:trPr/w:tblHeader") if table.rows else []
            data = [
                [paragraph(cell.text, "Patent Table", bold=bool(header) and index == 0) for cell in row.cells]
                for index, row in enumerate(table.rows)
            ]
            if data and data[0]:
                widths = [column.width.pt for column in table.columns]
                scale = (pdf.width - 12) / sum(widths)
                rows = LongTable(data, colWidths=[width * scale for width in widths], repeatRows=bool(header))
                rows.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                flow.append(rows)

    def page_number(canvas, document):
        canvas.setFont(FONT_NAME, 11)
        canvas.drawCentredString(pdf.pagesize[0] / 2, pdf.pagesize[1] - section.header_distance.pt - 8,
                                 str(document.page))

    pdf.build(flow, onFirstPage=page_number, onLaterPages=page_number)
    return output.getvalue()


def _inline_image(inline, word, available_width):
    blips = inline.xpath(".//a:blip")
    extent = inline.find(qn("wp:extent"))
    if not blips or extent is None:
        return None
    part = word.part.related_parts[blips[0].get(qn("r:embed"))]
    width = Emu(int(extent.get("cx"))).pt
    height = Emu(int(extent.get("cy"))).pt
    scale = min(1, available_width / width)
    image = Image(io.BytesIO(part.blob), width=width * scale, height=height * scale)
    image.hAlign = "CENTER"
    image.keepWithNext = True
    return image


def _register_font() -> None:
    if FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return
    windows = os.getenv("WINDIR")
    font_pairs = [
        (Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
         Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")),
        (Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf"),
         Path("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf")),
    ]
    if windows:
        folder = Path(windows) / "Fonts"
        font_pairs.insert(0, (folder / "times.ttf", folder / "timesbd.ttf"))
    fallback = Path(reportlab.__file__).with_name("fonts")
    font_pairs.append((fallback / "Vera.ttf", fallback / "VeraBd.ttf"))
    regular, bold = next(paths for paths in font_pairs if all(path.is_file() for path in paths))
    pdfmetrics.registerFont(TTFont(FONT_NAME, str(regular)))
    pdfmetrics.registerFont(TTFont(FONT_NAME + "Bold", str(bold)))
    pdfmetrics.registerFontFamily(FONT_NAME, normal=FONT_NAME, bold=FONT_NAME + "Bold",
                                  italic=FONT_NAME, boldItalic=FONT_NAME + "Bold")
