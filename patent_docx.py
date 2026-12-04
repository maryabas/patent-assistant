from io import BytesIO
import re
from typing import TYPE_CHECKING, BinaryIO

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt, RGBColor
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from document_language import CYRILLIC, identifier_pattern, require_english_export
from patent_claims import grouped_assignments, parse_claims_text
from patent_notation import add_latex, add_notation, notation_blocks
from patent_schemes import SCHEME_MARKER, scheme_positions

if TYPE_CHECKING:
    from patent_data import PatentData


ActivityTable = tuple[list[str], list[list[str]]]


def display_activity_rows(rows: list[list[str]]) -> list[list[str]]:
    return [[value if value != "" else "—" for value in row] for row in rows]


def export_patent_docx(
    draft_sections: dict[str, str],
    target: str | BinaryIO,
    *,
    activity_table: ActivityTable | None = None,
    compounds: list | None = None,
    title: str = "DRAFT INTERNATIONAL PATENT APPLICATION",
    markush: dict | None = None,
    patent_data: "PatentData | None" = None,
    english_only: bool = True,
) -> None:
    draft_sections = {heading: text.replace("\r\n", "\n") for heading, text in draft_sections.items()}
    if patent_data is not None:
        if activity_table is None:
            activity_table = patent_data.activity_table
        if compounds is None:
            compounds = list(patent_data.in_scope())
        if markush is None:
            markush = patent_data.markush_evidence
    exempt_ids = None
    if english_only:
        source_ids = tuple(compound["original_id"] if isinstance(compound, dict) else compound.source_id
                           for compound in compounds or ())
        permit_ids = bool(patent_data and patent_data.disclosure_guard is not None and patent_data.include_source_ids)
        if permit_ids:
            source_ids += tuple(row[1] for row in patent_data.control_activity[1])
            exempt_ids = identifier_pattern(source_ids)
        require_english_export(draft_sections, activity_table or ([], []), title, source_ids, permit_ids=permit_ids)
    schemes = {scheme.marker: scheme for scheme in getattr(patent_data, "synthesis_schemes", ())}
    markers = [marker for _, marker in scheme_positions(draft_sections.get("EXAMPLES", ""))]
    if len(set(markers)) != len(markers) or any(marker not in schemes for marker in markers):
        raise ValueError("В разделе EXAMPLES есть повторная или неизвестная ссылка на схему синтеза.")
    if any(SCHEME_MARKER.search(text) for heading, text in draft_sections.items() if heading != "EXAMPLES"):
        raise ValueError("Схемы синтеза должны находиться в разделе EXAMPLES.")
    grouped = (markush or {}).get("formulas", ())
    records = tuple(getattr(patent_data.markush, "records", ())) if patent_data else ()
    if records:
        from patent_formula_integration import confirmed_records, validate_references
        confirmed_records(patent_data.markush, patent_data.compounds)
        validate_references(records, draft_sections)
    images = tuple(record.image for record in records) if records else (
        getattr(patent_data.markush, "formula_images", ()) if patent_data else ())
    if len(grouped) != len(images):
        raise ValueError("Для каждой групповой формулы нужен проверенный рисунок каркаса.")
    formula_images = dict(zip((formula["name"] for formula in grouped), images, strict=True))
    claim_bodies = parse_claims_text(draft_sections["CLAIMS"]) if "CLAIMS" in draft_sections else []
    document = Document()
    document.core_properties.language = "en-US"
    document.core_properties.title = title
    section = document.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.5)
    section.right_margin = section.top_margin = section.bottom_margin = Cm(2)
    section.header_distance = Cm(0.9)
    _add_page_number(section)
    _set_styles(document)
    document.add_heading(title, level=0)

    for heading, content in draft_sections.items():
        paragraph = document.add_heading(heading, level=1)
        if heading == "CLAIMS":
            paragraph.paragraph_format.page_break_before = True
            if grouped:
                _add_claims(document, claim_bodies, None if records else formula_images)
                continue
            if markush and any("Formula (I)" in body for body in claim_bodies):
                picture = draw_scaffold(markush["core_smiles_with_numbered_attachment_atoms"])
                _insert_picture(document, picture, "Formula (I)")
            _add_claims(document, claim_bodies, markush=bool(markush))
            continue
        if heading == "DETAILED DESCRIPTION" and markush:
            if grouped:
                from patent_data import render_markush_patent_text

                definitions = render_markush_patent_text(patent_data)
                if definitions not in content:
                    content = "\n\n".join(filter(str.strip, (definitions, content)))
            else:
                _add_formula(document, markush, patent_data, content)
        blocks = _description_blocks(content, grouped if heading == "DETAILED DESCRIPTION" and not records else ())
        for text, equation, formula in blocks:
            if formula:
                _add_markush_tables(document, formula)
                continue
            text = text.strip()
            if equation:
                _add_display_equation(document, text)
                continue
            if heading == "EXAMPLES" and text in schemes:
                scheme = schemes[text]
                _insert_picture(document, scheme.visible_image(), scheme.caption, max_width=Cm(15.8))
            elif heading == "DETAILED DESCRIPTION" and text in formula_images:
                document.add_heading(text, level=2)
                _insert_picture(document, formula_images[text], text + ". Scaffold and attachment positions.",
                                max_width=Cm(15.8))
                if records:
                    _add_record_definitions(document, next(record for record in records if record.name == text))
            elif heading in {"DETAILED DESCRIPTION", "EXAMPLES"} and text == "Biological Activity":
                document.add_heading(text, level=2)
            elif heading == "EXAMPLES" and (
                re.fullmatch(r"Example \d+ \(Compound \d+\)", text)
                or re.fullmatch(r"Biological Assay Protocol \d+", text)
                or text in {"Synthesis Notes with Unverified Compound Links", "Biological Assay Protocols",
                            "Source Analytical Records", "Shared Source Procedures"}
            ):
                document.add_heading(text, level=2)
            else:
                add_notation(document.add_paragraph(), text,
                             markush=bool(markush) and heading == "DETAILED DESCRIPTION")
        if records and heading == "SUMMARY":
            _insert_picture(document, records[0].image, records[0].name, max_width=Cm(12))
        if records and heading == "DETAILED DESCRIPTION":
            _add_formula_summary_table(document, records)
        if heading == "EXAMPLES":
            configured = patent_data is not None and patent_data.disclosure_guard is not None
            include_ids = patent_data is None or patent_data.include_source_ids
            if activity_table and activity_table[1]:
                _add_results(document, activity_table, patent_data.activity_legend if patent_data else (),
                             include_ids=include_ids, configured=configured)
            if patent_data is not None and patent_data.control_activity[1]:
                _add_results(document, patent_data.control_activity, include_ids=include_ids,
                             configured=configured, title="Control Samples")
            if compounds:
                _add_structures(document, compounds, include_ids=include_ids)
            if patent_data is not None and patent_data.control_structures:
                document.add_heading("Control Structures", level=2)
                for label, source_id, smiles in patent_data.control_structures:
                    molecule = Chem.MolFromSmiles(smiles)
                    if molecule is not None:
                        caption = f"{label} (source ID {source_id})" if include_ids else label
                        _add_molecule_picture(document, molecule, caption)
    if patent_data is not None and patent_data.disclosure_guard is not None:
        patent_data.disclosure_guard.validate(draft_sections)
    if english_only:
        for paragraph in document.element.body.xpath(".//w:p"):
            text = "".join(paragraph.xpath(".//w:t/text()"))
            if CYRILLIC.search(exempt_ids.sub("", text) if exempt_ids else text):
                raise ValueError("В добавленном при экспорте тексте осталась кириллица. Проверьте таблицы и подписи.")
    document.save(target)


def _description_blocks(content, formulas):
    """Lay out intact assignment lists from the verified evidence as tables."""
    tables = {}
    for formula in formulas:
        rows = grouped_assignments(formula)
        if rows:
            tables[rows[0]] = (rows, formula)
    blocks = [(text.strip(), equation) for text, equation in notation_blocks(content)]
    next_block = 0
    for index, (text, equation) in enumerate(blocks):
        if index < next_block:
            continue
        expected = tables.get(text)
        if expected and not equation:
            rows, formula = expected
            end = index + len(rows)
            if blocks[index:end] == [(row, False) for row in rows]:
                yield "", False, formula
                next_block = end
                continue
        yield text, equation, None


def _add_page_number(section):
    paragraph = section.header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run = paragraph.add_run("1")
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    field.append(run._r)
    paragraph._p.append(field)


def _set_styles(document):
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for name, size in (("Title", 16), ("Heading 1", 14), ("Heading 2", 12)):
        style = styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        fonts = style.element.rPr.rFonts
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attribute}"), None)
        formatting = style.paragraph_format
        formatting.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == "Title" else WD_ALIGN_PARAGRAPH.LEFT
        formatting.line_spacing = 1.25
        formatting.space_before = Pt(0 if name == "Title" else 9)
        formatting.space_after = Pt(6)
        formatting.keep_with_next = True
        for border in style.element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
    for name, size, alignment in (
        ("Patent Claim", 12, WD_ALIGN_PARAGRAPH.JUSTIFY),
        ("Patent Figure", 12, WD_ALIGN_PARAGRAPH.CENTER),
        ("Patent Equation", 12, WD_ALIGN_PARAGRAPH.CENTER),
        ("Patent Caption", 10, WD_ALIGN_PARAGRAPH.CENTER),
        ("Patent Table", 10, WD_ALIGN_PARAGRAPH.LEFT),
        ("Patent Note", 10, WD_ALIGN_PARAGRAPH.LEFT),
    ):
        style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = normal
        style.font.size = Pt(size)
        style.paragraph_format.alignment = alignment
        style.paragraph_format.space_after = Pt(6 if name in {"Patent Claim", "Patent Equation"} else 3)
        if name == "Patent Equation":
            style.paragraph_format.space_before = Pt(3)
        elif name != "Patent Claim":
            style.paragraph_format.line_spacing = 1.15
    styles["Patent Figure"].paragraph_format.keep_with_next = True


def _add_claims(document, bodies: list[str], pictures=None, *, markush=True):
    numbering = document.part.numbering_part.element
    abstract_id = max((int(node.get(qn("w:abstractNumId"))) for node in numbering.findall(qn("w:abstractNum"))),
                      default=-1) + 1
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    for tag, value in (("start", "1"), ("numFmt", "decimal"), ("lvlText", "%1."), ("lvlJc", "left")):
        child = OxmlElement(f"w:{tag}")
        child.set(qn("w:val"), value)
        level.append(child)
    formatting = OxmlElement("w:pPr")
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "420")
    indent.set(qn("w:hanging"), "420")
    formatting.append(indent)
    level.append(formatting)
    abstract.append(level)
    first_num = numbering.find(qn("w:num"))
    if first_num is None:
        numbering.append(abstract)
    else:
        first_num.addprevious(abstract)
    num_id = numbering.add_num(abstract_id).numId
    inserted = set()
    for body in bodies:
        for label, picture in (pictures or {}).items():
            if label in body and label not in inserted:
                _insert_picture(document, picture, label)
                inserted.add(label)
        paragraph = document.add_paragraph(style="Patent Claim")
        for index, (text, equation) in enumerate(notation_blocks(body)):
            if index:
                paragraph.add_run().add_break()
            if equation:
                if not add_latex(paragraph, text, display=True, max_width=446):
                    paragraph.add_run(r"\[" + text + r"\]")
            else:
                add_notation(paragraph, text.strip(), markush=markush, max_width=446)
        num = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        num.get_or_add_ilvl().val = 0
        num.get_or_add_numId().val = num_id


def _add_results(document, activity_table: ActivityTable, legend=(), *,
                 include_ids=True, configured=False, title="Experimental Results"):
    columns, rows = activity_table
    if not include_ids:
        columns = columns[:1] + columns[2:]
        rows = [row[:1] + row[2:] for row in rows]
    document.add_heading(title, level=2)
    document.add_paragraph("An em dash or an empty cell indicates that no verified value is reported."
                           if configured else
                           "An em dash indicates that no verified value is available for that compound and assay.")
    if any(column.endswith(" (category)") for column in columns):
        document.add_paragraph("Reported categories are reproduced from source records.")
    if legend:
        document.add_paragraph("Experimental result presentation rules")
        for rule in legend:
            add_notation(document.add_paragraph(), rule)
        document.add_paragraph("An interval or bound is classified only when it fits entirely within one category.")
    _add_table(document, columns, rows if configured else display_activity_rows(rows))


def _add_markush_tables(document, formula):
    positions = formula["positions"]
    for start in range(0, len(positions), 5):
        if start:
            gap = document.add_paragraph()
            gap.paragraph_format.line_spacing = Pt(4)
            gap.paragraph_format.space_after = Pt(0)
        stop = start + 5
        columns = ["Compound", *positions[start:stop]]
        rows = [[row[0], *row[start + 1:stop + 1]] for row in formula["rows"]]
        _add_table(document, columns, rows, markush=True)


def _add_record_definitions(document, record):
    """Depict substituents whose exact graph cannot be named unambiguously."""
    from markush_reports import _fragment_png

    for label, _, variants in record.substituents:
        for number, (smiles, description, _, _) in enumerate(variants, 1):
            if "manual review" in description or "verify structure" in description:
                _insert_picture(document, _fragment_png(smiles),
                                f"{record.name}, {label}.{number}. Exact observed substituent structure.",
                                max_width=Cm(9))


def _add_formula_summary_table(document, records):
    document.add_heading("Structural Formula Summary", level=2)
    table = document.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    table.autofit = False
    widths = (Cm(3.0), Cm(8.5), Cm(4.5))
    for column, width in zip(table.columns, widths, strict=True):
        column.width = width
    for cell, label in zip(table.rows[0].cells,
                           ("Group", "Markush Structure", "Source Compounds"), strict=True):
        cell.paragraphs[0].style = "Patent Table"
        cell.paragraphs[0].add_run(label).bold = True
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for record in records:
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell, width in zip(row.cells, widths, strict=True):
            cell.width = width
            cell.paragraphs[0].style = "Patent Table"
        row.cells[0].paragraphs[0].add_run(f"{record.group_name}\n{record.name}")
        image = Image.from_blob(record.image)
        picture_width = min(widths[1] - Cm(0.5), Cm(5.2) * image.px_width // image.px_height)
        row.cells[1].paragraphs[0].add_run().add_picture(BytesIO(record.image), width=picture_width)
        row.cells[2].paragraphs[0].add_run(", ".join(record.compound_ids))


def _add_table(document, columns, rows, *, markush=False):
    table = document.add_table(rows=0, cols=len(columns))
    table.style = "Table Grid"
    table.autofit = False
    section = document.sections[0]
    width = section.page_width - section.left_margin - section.right_margin
    ratios = (0.18, 0.11, 0.16, 0.16, 0.19, 0.20) if len(columns) == 6 and not markush else [1 / len(columns)] * len(columns)
    for column, ratio in zip(table.columns, ratios, strict=True):
        column.width = Emu(round(width * ratio))
    for index, values in enumerate([columns, *rows]):
        row = table.add_row()
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if index == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for column_index, (cell, value, ratio) in enumerate(zip(row.cells, values, ratios, strict=True)):
            cell.width = Emu(round(width * ratio))
            if index == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "F2F2F2")
                cell._tc.get_or_add_tcPr().append(shading)
            paragraph = cell.paragraphs[0]
            paragraph.style = "Patent Table"
            if index == 0 or (not markush and column_index >= 2):
                add_notation(paragraph, value, markush=markush, bold=index == 0,
                             max_width=max(16, cell.width.pt - 12))
            else:
                paragraph.add_run(value)


def _add_structures(document, compounds: list, *, include_ids=True):
    document.add_heading("Chemical Structures from the SDF", level=2)
    for number, compound in enumerate(compounds, start=1):
        patent_id = compound["patent_id"] if isinstance(compound, dict) else compound.patent_id
        source_id = compound["original_id"] if isinstance(compound, dict) else compound.source_id
        smiles = compound["smiles"] if isinstance(compound, dict) else compound.smiles
        caption = f"Figure {number}. {patent_id}" + (f" (source ID {source_id})" if include_ids else "")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            _add_molecule_picture(document, molecule, caption)


def _add_formula(document, report, patent_data=None, content=""):
    document.add_heading("Formula (I)", level=2)
    picture = draw_scaffold(report["core_smiles_with_numbered_attachment_atoms"])
    caption = "Formula (I). Verified compound structure." if report.get("single_structure") else (
        "Formula (I). Source scaffold and attachment positions."
    )
    _insert_picture(document, picture, caption)
    if patent_data is not None:
        from patent_data import render_markush_patent_text
        description = render_markush_patent_text(patent_data)
    else:
        positions = ", ".join(report.get("allowed_groups_per_position") or ())
        description = "Formula (I) is the Markush structure shown above."
        if positions:
            description += f" The variable substitution positions are {positions}."
    if description not in content:
        for paragraph in description.split("\n\n"):
            add_notation(document.add_paragraph(), paragraph, markush=True)


def _add_display_equation(document, expression):
    paragraph = document.add_paragraph(style="Patent Equation")
    if not add_latex(paragraph, expression, display=True):
        paragraph.add_run(r"\[" + expression + r"\]")


def _add_molecule_picture(document, molecule, caption):
    _insert_picture(document, _molecule_png(molecule), caption)


def draw_scaffold(smiles: str) -> bytes:
    core = Chem.MolFromSmiles(smiles)
    if core is None:
        raise ValueError("Проверенный каркас формулы не удалось открыть для рисунка.")
    for atom in core.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetProp("atomLabel", f"R<sub>{atom.GetAtomMapNum()}</sub>")
    return _molecule_png(core)


def _molecule_png(molecule) -> bytes:
    rdDepictor.Compute2DCoords(molecule)
    drawer = rdMolDraw2D.MolDraw2DCairo(760, 270)
    drawer.drawOptions().useBWAtomPalette()
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _insert_picture(document, image_bytes, caption, *, max_width=Cm(12)):
    picture = document.add_paragraph(style="Patent Figure")
    image = Image.from_blob(image_bytes)
    width = min(max_width, Cm(18) * image.px_width // image.px_height)
    picture.add_run().add_picture(BytesIO(image_bytes), width=width)
    document.add_paragraph(caption, style="Patent Caption")
