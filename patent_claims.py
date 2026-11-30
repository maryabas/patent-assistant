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
