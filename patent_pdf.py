from base64 import b64encode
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
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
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

    body = ParagraphStyle("Patent Body", fontName=FONT_NAME, fontSize=12, leading=18,
                          spaceAfter=6, alignment=TA_JUSTIFY, autoLeading="max")
    styles = {
        "Title": ParagraphStyle("Patent Title", parent=body, fontSize=16, leading=20,
                                alignment=TA_CENTER, keepWithNext=True),
        "Heading 1": ParagraphStyle("Patent Header", parent=body, fontSize=14, leading=17.5,
                                    alignment=TA_LEFT, spaceBefore=9, keepWithNext=True),
        "Heading 2": ParagraphStyle("Patent Subheader", parent=body, leading=15,
                                    alignment=TA_LEFT, spaceBefore=9, keepWithNext=True),
        "Patent Caption": ParagraphStyle("Patent Caption", parent=body, fontSize=10, leading=12,
                                         alignment=TA_CENTER, spaceAfter=3),
        "Patent Equation": ParagraphStyle("Patent Equation", parent=body, alignment=TA_CENTER),
        "Patent Note": ParagraphStyle("Patent Note", parent=body, fontSize=10, leading=12,
                                      alignment=TA_LEFT, keepWithNext=True),
        "Patent Table": ParagraphStyle("Patent Table", parent=body, fontSize=10, leading=12,
                                       alignment=TA_LEFT, spaceAfter=0),
        "Patent Claim": ParagraphStyle("Patent Claim", parent=body, leftIndent=21, bulletIndent=0,
                                       bulletFontName=FONT_NAME, bulletFontSize=12),
    }

    def paragraph(block, bullet=None):
        style = block.style.name
        inline_width = pdf.width - 12 - (21 if bullet else 0)
        html = "".join(_run_markup(run, word, inline_width) for run in block.runs)
        if style in {"Title", "Heading 1", "Heading 2"}:
            html = f"<b>{html}</b>"
        return Paragraph(html, styles.get(style, body), bulletText=bullet)

    flow = []
    claim_number = 0
    for element in word.element.body:
        if element.tag == qn("w:p"):
            block = WordParagraph(element, word)
            if block.paragraph_format.page_break_before and flow:
                flow.append(PageBreak())
            images = element.xpath(".//wp:inline")
            if block.style.name in {"Patent Figure", "Patent Equation"} and images:
                for inline in images:
                    picture = _inline_image(inline, word, pdf.width - 12)
                    if picture is not None:
                        picture.keepWithNext = block.style.name == "Patent Figure"
                        picture.spaceBefore = 3 if block.style.name == "Patent Equation" else 0
                        picture.spaceAfter = 6 if block.style.name == "Patent Equation" else 3
                        flow.append(picture)
            elif block.text.strip() or images:
                bullet = None
                if block.style.name == "Patent Claim":
                    claim_number += 1
                    bullet = f"{claim_number}."
                flow.append(paragraph(block, bullet))
        elif element.tag == qn("w:tbl"):
            table = Table(element, word)
            header = table.rows[0]._tr.xpath("./w:trPr/w:tblHeader") if table.rows else []
            widths = [column.width.pt for column in table.columns]
            def cell_content(cell, column_width):
                blocks = []
                for block in cell.paragraphs:
                    images = block._p.xpath(".//wp:inline")
                    if images and not block.text.strip():
                        for inline in images:
                            picture = _inline_image(inline, word, column_width - 12)
                            if picture is not None:
                                blocks.append(picture)
                    else:
                        blocks.append(paragraph(block))
                return blocks
            data = [[cell_content(cell, widths[index]) for index, cell in enumerate(row.cells)]
                    for row in table.rows]
            if data and data[0]:
                scale = (pdf.width - 12) / sum(widths)
                rows = LongTable(data, colWidths=[width * scale for width in widths], repeatRows=bool(header))
                rows.spaceAfter = 6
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


def _run_markup(run, word, available_width):
    text = escape(run.text).replace("\n", "<br/>")
    if run.font.subscript:
        text = f'<sub rise="20%" size="70%">{text}</sub>'
    elif run.font.superscript:
        text = f'<super rise="32%" size="70%">{text}</super>'
    if run.bold:
        text = f"<b>{text}</b>"
    if run.italic:
        text = f"<i>{text}</i>"
    for inline in run._r.xpath(".//wp:inline"):
        picture = _image_data(inline, word, available_width)
        if picture:
            data, width, height = picture
            lowered = run._r.xpath("./w:rPr/w:position/@w:val")
            baseline = float(lowered[0]) / 2 if lowered else 0
            encoded = b64encode(data).decode("ascii")
            text += (f'<img src="data:image/png;base64,{encoded}" width="{width:.2f}" '
                     f'height="{height:.2f}" valign="{baseline:.2f}"/>')
    return text


def _image_data(inline, word, available_width):
    blips = inline.xpath(".//a:blip")
    extent = inline.find(qn("wp:extent"))
    if not blips or extent is None:
        return None
    part = word.part.related_parts[blips[0].get(qn("r:embed"))]
    width = Emu(int(extent.get("cx"))).pt
    height = Emu(int(extent.get("cy"))).pt
    scale = min(1, available_width / width)
    return part.blob, width * scale, height * scale


def _inline_image(inline, word, available_width):
    picture = _image_data(inline, word, available_width)
    if picture is None:
        return None
    data, width, height = picture
    image = Image(io.BytesIO(data), width=width, height=height)
    image.hAlign = "CENTER"
    return image


def _register_font() -> None:
    if FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return
    windows = os.getenv("WINDIR")
    fonts = [
        (Path("/System/Library/Fonts/Supplemental"),
         ("Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf")),
        (Path("/usr/share/fonts/truetype/msttcorefonts"), ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
        (Path("/usr/share/fonts/truetype/liberation2"),
         tuple(f"LiberationSerif-{style}.ttf" for style in ("Regular", "Bold", "Italic", "BoldItalic"))),
        (Path("/usr/share/fonts/truetype/liberation"),
         tuple(f"LiberationSerif-{style}.ttf" for style in ("Regular", "Bold", "Italic", "BoldItalic"))),
        (Path("/usr/share/fonts/truetype/dejavu"),
         ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf", "DejaVuSerif-BoldItalic.ttf")),
        (Path(reportlab.__file__).with_name("fonts"), ("Vera.ttf", "VeraBd.ttf", "VeraIt.ttf", "VeraBI.ttf")),
    ]
    if windows:
        fonts.insert(0, (Path(windows) / "Fonts", ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")))
    families = [tuple(folder / name for name in names) for folder, names in fonts]
    paths = next(paths for paths in families if all(path.is_file() for path in paths))
    for suffix, path in zip(("", "Bold", "Italic", "BoldItalic"), paths, strict=True):
        pdfmetrics.registerFont(TTFont(FONT_NAME + suffix, str(path)))
    pdfmetrics.registerFontFamily(FONT_NAME, normal=FONT_NAME, bold=FONT_NAME + "Bold",
                                  italic=FONT_NAME + "Italic", boldItalic=FONT_NAME + "BoldItalic")
