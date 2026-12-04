"""Patent-facing view of confirmed, reconstructed Markush records.

No grouping or scaffold search takes place here.  The same records drive the
description, claims, figure table and document checks.
"""

import re

from chem_review import _roman_number


FORMULA_REF = re.compile(r"\bFormula \(([A-Z0-9]+)\)")
def confirmed_records(report, compounds=()):
    records = tuple(getattr(report, "records", ()))
    if not records:
        return ()
    known = {item.patent_id if hasattr(item, "patent_id") else item["patent_id"] for item in compounds}
    names = [f"Formula ({_roman_number(index)})" for index in range(1, len(records) + 1)]
    if [record.name for record in records] != names:
        raise ValueError("Confirmed formulas must have consecutive document numbering.")
    if len({record.identifier for record in records}) != len(records):
        raise ValueError("Duplicate Markush formula identifiers.")
    formulas = tuple(getattr(report, "formulas", ()))
    images = tuple(getattr(report, "formula_images", ()))
    if len(formulas) != len(records) or len(images) != len(records):
        raise ValueError("Confirmed formula records, structures and images are out of sync.")
    if records[0].kind != "general" and any(record.kind == "general" for record in records):
        raise ValueError("A general formula must precede the structural families.")
    covered = set()
    for record in records:
        ids = set(record.compound_ids)
        if (not record.verified or not record.user_confirmed or not record.image.startswith(b"\x89PNG")
                or set(record.reconstructed) != ids or {item[0] for item in record.observations} != ids):
            raise ValueError(f"{record.name} lacks confirmation, image, observations or exact reconstruction.")
        if known and not ids <= known:
            raise ValueError(f"{record.name} refers to an unknown compound.")
        labels = {item[0] for item in record.variable_atoms} | {item[0] for item in record.substituents}
        if any(not options for _, _, options in record.variable_atoms):
            raise ValueError(f"{record.name} has an undefined variable atom.")
        if any(not variants for _, _, variants in record.substituents):
            raise ValueError(f"{record.name} has an undefined substituent.")
        variants = {(label, smiles) for label, _, items in record.substituents
                    for smiles, _, _, _ in items}
        for _, assignment in record.observations:
            if {label for label, _ in assignment} != labels:
                raise ValueError(f"{record.name} has an incomplete observed assignment.")
            if any((label, smiles) not in variants for label, value in assignment
                   if label.startswith("R") for smiles in value):
                raise ValueError(f"{record.name} has an unknown substituent in an observation.")
        covered.update(ids)
    for record, formula, image in zip(records, formulas, images, strict=True):
        if (formula["name"] != record.name or image != record.image
                or {row[0] for row in formula["rows"]} != set(record.compound_ids)
                or tuple(formula["positions"]) != tuple(
                    [item[0] for item in record.variable_atoms] +
                    [item[0] for item in record.substituents])):
            raise ValueError(f"{record.name} has stale formula evidence or an unrelated image.")
    if known and covered != known:
        raise ValueError("Confirmed formulas do not cover every source compound.")
    return records


def variant_labels(record):
    return {(label, smiles): f"{label}.{index}"
            for label, _, variants in record.substituents
            for index, (smiles, _, _, _) in enumerate(variants, 1)}


def assignments(record):
    names = variant_labels(record)
    for compound, assignment in record.observations:
        parts = []
        for label, value in assignment:
            display = value if isinstance(value, str) else (
                ", ".join(names[label, smiles] for smiles in value) if value else "absent")
            parts.append(f"{label} = {display}")
        yield f"{compound}: " + "; ".join(parts) + "."


def description(records):
    blocks = []
    for record in records:
        lines = [record.name, f"{record.group_name} includes {', '.join(record.compound_ids)}."]
        lines += [f"{label} at scaffold position {position} is " + " or ".join(options) + "."
                  for label, position, options in record.variable_atoms]
        for label, positions, variants in record.substituents:
            lines.append(f"{label} is attached at scaffold position(s) {', '.join(map(str, positions))}.")
            for number, (smiles, caption, members, bonds) in enumerate(variants, 1):
                safe_caption = ("the structure depicted below" if "manual review" in caption
                                or "verify structure" in caption else caption)
                lines.append(f"{label}.{number} is {safe_caption}; observed in {', '.join(members)}; "
                             f"attachment bond(s): {', '.join(bonds)}.")
        lines.append("Only the following complete X/R assignments are disclosed:")
        lines.extend(assignments(record))
        blocks.append("\n\n".join(lines))
    return "\n\n".join(blocks)


def claims(records):
    """Claim complete observed assignments; never infer independent mixing."""
    clauses = []
    for record in records:
        clauses.append(
            f"A compound of {record.name}, wherein the variables have one of the following "
            f"complete observed assignments: {' '.join(assignments(record))} "
            f"The compound is selected from {', '.join(record.compound_ids)}."
        )
    return "\n\n".join(f"{index}. {body}" for index, body in enumerate(clauses, 1))


def summary(records):
    names = ", ".join(record.name for record in records)
    elements = sorted({option for record in records for _, _, options in record.variable_atoms
                       for option in options})
    feature = (" Observed variable scaffold atoms include " + ", ".join(elements) + ".") if elements else ""
    if any(record.substituents for record in records):
        feature += " The depicted scaffolds carry defined external substituent fragments."
    return (f"The disclosed compounds are represented by {names}." + feature +
            " The complete observed structural assignments and the corresponding "
            "individual compounds are specified in the Detailed Description and Examples.")


def validate_references(records, sections):
    names = {record.name for record in records}
    for section, text in sections.items():
        if section not in {"SUMMARY", "DETAILED DESCRIPTION", "EXAMPLES", "CLAIMS"}:
            continue
        unknown = set(FORMULA_REF.findall(text)) - {name.removeprefix("Formula (").removesuffix(")") for name in names}
        if unknown:
            raise ValueError(f"{section} refers to a formula absent from confirmed records: {sorted(unknown)}")
    detailed = sections.get("DETAILED DESCRIPTION", "")
    for record in records:
        if record.name not in detailed:
            raise ValueError(f"Detailed Description omits {record.name}.")
        for line in assignments(record):
            if line not in detailed:
                raise ValueError(f"Detailed Description omits an observed assignment of {record.name}.")
    actual_claims = sections.get("CLAIMS", "").strip()
    if actual_claims and re.sub(r"\s+", " ", actual_claims) != re.sub(r"\s+", " ", claims(records)):
        raise ValueError("Claims differ from the complete assignments of confirmed formulas.")
