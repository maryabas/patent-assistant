"""English patent-style reports made only from verified Markush formula records."""

from io import BytesIO
from html import escape

from PIL import Image as PILImage, ImageChops
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _checked(record):
    if not record.verified or set(record.reconstructed) != set(record.compound_ids):
        raise ValueError("The formula has not passed reconstruction for every source compound.")


def _image(raw, max_width, max_height):
    source = PILImage.open(BytesIO(raw)).convert("RGB")
    difference = ImageChops.difference(source, PILImage.new("RGB", source.size, "white"))
    box = difference.getbbox()
    if box:
        margin = 24
        source = source.crop((max(0, box[0] - margin), max(0, box[1] - margin),
                              min(source.width, box[2] + margin), min(source.height, box[3] + margin)))
    output = BytesIO()
    source.save(output, format="PNG")
    output.seek(0)
    scale = min(max_width / source.width, max_height / source.height)
    return Image(output, width=source.width * scale, height=source.height * scale)


def _fragment_png(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("A substituent structure could not be drawn.")
    drawer = rdMolDraw2D.MolDraw2DCairo(680, 230)
    drawer.drawOptions().prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _variant_labels(record):
    return {(label, smiles): f"{label}.{index}"
            for label, _, variants in record.substituents
            for index, (smiles, _, _, _) in enumerate(variants, 1)}


def _assignment_text(label, value, variants):
    if isinstance(value, str):
        return value
    return ", ".join(variants[(label, smiles)] for smiles in value) if value else "absent"


def individual_txt(record):
    _checked(record)
    labels = _variant_labels(record)
    lines = [f"MARKUSH FORMULA - {record.name}", record.group_name, "",
             "SOURCE COMPOUNDS", ", ".join(record.compound_ids), "", "VARIABLE ATOMS"]
    lines += [f"{label} at position {position}: {', '.join(options)}"
              for label, position, options in record.variable_atoms] or ["No variable atoms identified."]
    lines += ["", "SUBSTITUENT DEFINITIONS"]
    for label, positions, variants in record.substituents:
        lines.append(f"{label} at position(s) {', '.join(map(str, positions))}:")
        for index, (smiles, description, members, bonds) in enumerate(variants, 1):
            name = ("Structure shown in the accompanying PDF" if "manual review" in description
                    or "verify structure" in description else description)
            lines.append(f"  {labels[(label, smiles)]}: {name}; attachment bond(s): {', '.join(bonds)}; "
                         f"observed in {', '.join(members)}")
    if not record.substituents:
        lines.append("No external substituents identified.")
    lines += ["", "OBSERVED COMBINATIONS"]
    for compound, assignment in record.observations:
        pieces = [f"{label}={_assignment_text(label, value, labels)}"
                  for label, value in assignment]
        lines.append(f"{compound}: " + "; ".join(pieces))
    lines += ["", "CHEMICAL VERIFICATION",
              f"Reconstructed {len(record.reconstructed)} of {len(record.compound_ids)} source compounds.",
              "Programmatically verified; user confirmed." if record.user_confirmed else
              "Programmatically verified; awaiting user confirmation."]
    lines += list(record.limitations) or ["Complex chemical cases still require expert review."]
    return ("\n".join(lines) + "\n").encode("utf-8")


def individual_pdf(record):
    _checked(record)
    labels = _variant_labels(record)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("MarkushTitle", parent=styles["Title"], fontName="Times-Bold",
                           fontSize=17, leading=20, alignment=TA_CENTER, spaceAfter=5 * mm)
    heading = ParagraphStyle("MarkushHeading", parent=styles["Heading2"], fontName="Times-Bold",
                             fontSize=10.5, leading=12, textColor=colors.HexColor("#17365D"),
                             spaceBefore=2 * mm, spaceAfter=1 * mm)
    body = ParagraphStyle("MarkushBody", parent=styles["BodyText"], fontName="Times-Roman",
                          fontSize=8.5, leading=10)
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm)
    picture_width, picture_height = ((150 * mm, 72 * mm) if len(record.compound_ids) > 6
                                     else (170 * mm, 85 * mm))
    story = [Paragraph(f"Markush Formula - {escape(record.name)}", title),
             _image(record.image, picture_width, picture_height),
             Paragraph("Source Compounds", heading),
             Paragraph(", ".join(map(escape, record.compound_ids)), body),
             Paragraph("Variable Atoms", heading)]
    for label, position, options in record.variable_atoms:
        story.append(Paragraph(f"<b>{escape(label)}</b> at position {position} = {', '.join(map(escape, options))}.", body))
    if not record.variable_atoms:
        story.append(Paragraph("No variable atoms identified.", body))
    story.append(Paragraph("Substituent Definitions", heading))
    for label, positions, variants in record.substituents:
        story.append(Paragraph(f"<b>{escape(label)}</b> at position(s) {', '.join(map(str, positions))}.", body))
        for smiles, description, members, bonds in variants:
            caption = (f"<b>{escape(labels[(label, smiles)])}</b>: {escape(description)}; "
                       f"attachment bond(s): {escape(', '.join(bonds))}; "
                       f"observed in {escape(', '.join(members))}.")
            height = 26 * mm if "manual review" in description or "verify structure" in description else 15 * mm
            story.append(KeepTogether([Paragraph(caption, body),
                                       _image(_fragment_png(smiles), 58 * mm, height), Spacer(1, 1 * mm)]))
    if not record.substituents:
        story.append(Paragraph("No external substituents identified.", body))
    story.append(Paragraph("Observed Combinations", heading))
    for compound, assignment in record.observations:
        pieces = [f"{escape(label)} = {escape(_assignment_text(label, value, labels))}"
                  for label, value in assignment]
        story.append(Paragraph(f"{escape(compound)}: {'; '.join(pieces)}.", body))
    verification = [Paragraph("Chemical Verification and Limitations", heading),
                    Paragraph(f"Reconstructed {len(record.reconstructed)} of {len(record.compound_ids)} source compounds. "
                              + ("Programmatically verified; user confirmed." if record.user_confirmed else
                                 "Programmatically verified; awaiting user confirmation."), body)]
    for limitation in record.limitations or ("Complex chemical cases still require expert review.",):
        verification.append(Paragraph(escape(limitation), body))
    story.append(KeepTogether(verification))
    doc.build(story)
    return output.getvalue()


def summary_pdf(records):
    records = tuple(records)
    if not records:
        raise ValueError("No verified formulas are available.")
    for record in records:
        _checked(record)
    styles = getSampleStyleSheet()
    cell = ParagraphStyle("MarkushCell", parent=styles["BodyText"], fontName="Times-Roman",
                          fontSize=9, leading=12)
    header = ParagraphStyle("MarkushHeader", parent=cell, fontName="Times-Bold", alignment=TA_CENTER)
    data = [[Paragraph(value, header) for value in ("Group", "Markush Structure", "Source Compounds")]]
    for record in records:
        group = f"{escape(record.group_name)}<br/>{escape(record.name)}"
        if record.kind == "general":
            group = "General formula<br/>" + escape(record.name)
        elif record.kind == "additional":
            group = "Additional subfamily<br/>" + escape(record.name)
        data.append([Paragraph(group, cell), _image(record.image, 140 * mm, 60 * mm),
                     Paragraph("<br/>".join(map(escape, record.compound_ids)), cell)])
    table = Table(data, colWidths=(37 * mm, 150 * mm, 87 * mm), repeatRows=1, hAlign="CENTER")
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6E6E6")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=landscape(A4), leftMargin=8 * mm,
                            rightMargin=8 * mm, topMargin=9 * mm, bottomMargin=9 * mm)
    doc.build([Paragraph("Summary of Markush Formulas", styles["Title"]), Spacer(1, 3 * mm), table])
    return output.getvalue()
