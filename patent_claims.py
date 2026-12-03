import re


CLAIM_ID = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")
PLACEHOLDER = re.compile(r"\[\[([^\[\]]+)\]\]")
NUMBERED = re.compile(r"(?m)^\s*(\d+)[.)][ \t]+")
REFERENCE = re.compile(
    r"\bclaims?\s+(?:(?:nos?\.?|numbers?)\s+)?"
    r"(\d+(?:\s*(?:[-–—,]|\b(?:and|or|to|through)\b)\s*\d+)*)",
    re.IGNORECASE,
)


def build_claims_text(payload: dict) -> str:
    """Resolve model-supplied claim IDs before assigning consecutive numbers."""
    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("Claims: модель должна вернуть непустой список claims.")

    positions = {}
    formatted = []
    for position, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            raise ValueError(f"Claims: пункт {position} должен быть объектом.")
        claim_id = claim.get("id")
        parents = claim.get("depends_on")
        body = claim.get("text")
        if not isinstance(claim_id, str) or not CLAIM_ID.fullmatch(claim_id) or claim_id in positions:
            raise ValueError(f"Claims: недопустимый или повторный ID пункта {position}.")
        if not isinstance(parents, list) or any(
            not isinstance(parent, str) or parent not in positions for parent in parents
        ):
            raise ValueError(f"Claims: у пункта {position} есть ссылка на неизвестный или последующий пункт.")
        if len(set(parents)) != len(parents):
            raise ValueError(f"Claims: в пункте {position} повторены зависимости.")
        if not isinstance(body, str) or not body.strip() or NUMBERED.match(body):
            raise ValueError(f"Claims: пункт {position} должен содержать текст без ручной нумерации.")
        if REFERENCE.search(body) or set(PLACEHOLDER.findall(body)) != set(parents):
            raise ValueError(f"Claims: ссылки в тексте пункта {position} должны совпадать с depends_on.")
        body = PLACEHOLDER.sub(lambda ref: f"claim {positions[ref[1]]}", body)
        formatted.append(f"{position}. {body.strip()}")
        positions[claim_id] = position

    text = "\n\n".join(formatted)
    parse_claims_text(text)
    return text


def parse_claims_text(text: str) -> list[str]:
    """Return the unnumbered bodies of an editable, validated list of claims."""
    text = text.strip()
    markers = list(NUMBERED.finditer(text))
    if not markers or markers[0].start() != 0:
        raise ValueError("Claims: начните список с пункта «1.» и пронумеруйте все пункты подряд.")

    bodies = []
    for position, marker in enumerate(markers, start=1):
        if marker[1] != str(position):
            raise ValueError(f"Claims: ожидается пункт {position}, найден {marker[1]}.")
        end = markers[position].start() if position < len(markers) else len(text)
        body = text[marker.end():end].strip()
        if not body or "[[" in body or "]]" in body:
            raise ValueError(f"Claims: в пункте {position} пустой текст или незаполненная ссылка.")
        for reference in REFERENCE.findall(body):
            numbers = [int(value) for value in re.findall(r"\d+", reference)]
            if any(number < 1 or number >= position for number in numbers):
                raise ValueError(f"Claims: пункт {position} ссылается на отсутствующий или последующий пункт.")
        bodies.append(body)
    return bodies


def build_structural_claims_text(evidence: dict) -> str:
    """Use only the selected scaffold, R groups and observed structural subsets."""
    if evidence.get("single_structure"):
        return "1. A compound having the structure shown in Formula (I)."
    if formulas := evidence.get("formulas"):
        text = "\n\n".join(
            f"{number}. A compound of {formula['name']}. {grouped_formula_text(formula)}\n"
            + "\n".join(grouped_assignments(formula))
            for number, formula in enumerate(formulas, start=1)
        )
        parse_claims_text(text)
        return text
    groups = evidence["allowed_groups_per_position"]
    observed = evidence["observed_combinations"]
    positions = tuple(groups)
    if not positions or not observed or any(set(combination) != set(positions) for combination in observed):
        raise ValueError("Claims: отсутствуют полные сочетания проверенных R-групп.")
    if evidence.get("scope") == "expanded":
        definition = "; ".join(f"{key} is selected from " + ", ".join(values)
                               for key, values in groups.items())
    else:
        tuples = ("(" + ", ".join(row[key] for key in positions) + ")" for row in observed)
        definition = f"the assignments ({', '.join(positions)}) are selected from " + "; ".join(tuples)
    clauses = [f"A compound of Formula (I), wherein {definition}."]
    for family in evidence.get("structural_subfamilies", ()):
        position = family["position"]
        group = family["group"]
        if group in groups.get(position, ()):
            clauses.append(f"The compound of claim 1, wherein {position} is {group}.")
    text = "\n\n".join(f"{i}. {clause}" for i, clause in enumerate(clauses, start=1))
    parse_claims_text(text)
    return text


def grouped_formula_text(formula: dict) -> str:
    attachments = ", ".join(
        f"{label} at scaffold atom{'s' if len(indices) > 1 else ''} "
        + " and ".join(str(index) for index in indices)
        for label, indices in formula["attachments"].items()
    )
    return (
        f"The positions ({', '.join(formula['positions'])}) have one of the complete assignments below. "
        f"Attachment positions are {attachments}. "
        "In each fragment SMILES, [*:n] denotes the bond to scaffold atom n. "
        "An absent entry indicates that no external fragment is attached at that position."
    )


def grouped_assignments(formula: dict) -> list[str]:
    return [f"{identifier}: (" + "; ".join(values) + ")." for identifier, *values in formula["rows"]]
