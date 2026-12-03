"""Conservative, local extraction of proposed disclosure rules."""
from dataclasses import dataclass
import re

from patent_disclosure import (
    UNIT_ALIASES, UNIT_GROUPS, Disclosure, ResultRule, canonical_unit, make_interval, validate_rule,
)


_NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
_BOUND = re.compile(
    rf"(?P<direction>не\s+более|не\s+менее|больше|меньше|свыше|до|от|"
    rf"less than|greater than|at most|at least|up to|from|[<>]=?|[≤≥])\s*"
    rf"(?P<number>{_NUMBER}|нул(?:я|ь))(?P<inclusive>\s+(?:включительно|inclusive))?", re.I
)
_NAMED = re.compile(r"(?:^|;|:)\s*([A-Za-zА-Яа-яЁё][\w -]{0,40}?)\s+[—–-]\s+([^;]+)")
_HIDE = re.compile(r"(?:точн\w+\s+(?:цифр\w*|значен\w*)[^.]{0,90}не\s+раскры|без\s+точн\w+\s+цифр|"
                   r"не\s+раскры\w*[^.]{0,50}точн\w+\s+(?:цифр\w*|значен\w*)|"
                   r"without\s+exact|do\s+not\s+disclose\s+exact)", re.I)
_EXACT = re.compile(r"(?:цифры\s+с\s+единицами|точн\w+\s+(?:цифры|значения)\s+(?:остав|сохран)|"
                    r"(?:keep|report)\s+exact)", re.I)


@dataclass(frozen=True)
class RequirementProposal:
    config: Disclosure
    alternatives: tuple
    review: tuple[str, ...]
    source_id_conflict: bool = False
    missing_intervals: tuple = ()


def _interval(text, name=""):
    # A range beginning with "от" may use "до" or the second value directly.
    paired = re.search(
        rf"\b(?:от|from)\s+({_NUMBER})\s+(?:(?:до|to)\s+)?({_NUMBER})(\s+(?:включительно|inclusive))?",
        text, re.I,
    )
    if paired:
        return make_interval(paired[1], paired[2], True, bool(paired[3]), name)
    low, high, left, right = "", "", False, False
    for bound in _BOUND.finditer(text):
        direction, number = bound["direction"].lower(), bound["number"].lower()
        number = "0" if number.startswith("нул") else number
        if direction in {"от", "больше", "свыше", "не менее", "from", "greater than", "at least", ">", ">=", "≥"}:
            low, left = number, direction in {"от", "не менее", "from", "at least", ">=", "≥"} or bool(bound["inclusive"])
        else:
            high, right = number, direction in {"не более", "at most", "<=", "≤"} or bool(bound["inclusive"])
    return make_interval(low, high, left, right, name) if low or high else None


def _mentioned(text, name):
    aliases = {name, *name.split("/")}
    return any(alias and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text, re.I) for alias in aliases)


def extract_requirements(text, keys, control_keys=()):
    rules, controls, review = {}, {}, []
    hidden = set()
    hide_ids, show_ids = False, False
    keep_controls = True
    missing, claims = "dash", ""
    active = ()
    units = {key[2] for key in (*keys, *control_keys)} | set(UNIT_ALIASES) | {
        unit for quantities in UNIT_GROUPS for unit in quantities
    }
    unit_suffix = "|".join(re.escape(unit) for unit in sorted(units - {""}, key=lambda u: (-len(u), u)))
    unit_pattern = re.compile(rf"(?:\b(?:в|in)\s+|(?<=\d)\s+)({unit_suffix})(?!\w)", re.I)
    for paragraph in text.splitlines():
        if not paragraph.strip():
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            folded = sentence.casefold()
            if re.search(r"(?:внутренн\w+\s+(?:коды|идентификаторы)|internal (?:codes|ids))", folded):
                if re.search(r"не\s+(?:вывод|раскрыв|публиков)|(?:hide|omit|do not)", folded):
                    hide_ids = True
                elif re.search(r"(?:можно|нужно|следует)\s+(?:указать|включить|показать)|(?:show|include)", folded):
                    show_ids = True
            if "прочерк" in folded:
                missing = "dash"
            if re.search(r"композици\w*.*применен|claims?\b|притязан", folded):
                claims = (claims + "\n" + sentence).strip()
            if re.search(r"контрольн\w+\s+образц|\bcontrols?\b", folded):
                if re.search(r"остав\w*\s+цифр|exact", folded):
                    for key in control_keys:
                        choices = controls.setdefault(key, [])
                        rule = ResultRule()
                        if rule not in choices:
                            choices.append(rule)
                    continue
                if re.search(r"(?:исключить|omit|exclude)", folded):
                    keep_controls = False
                    continue
            mentioned = tuple(key for key in keys if _mentioned(sentence, key[0]))
            if re.search(r"клеток|клеточн\w+\s+(?:тест|линия)|cell[- ]line", folded):
                cell_keys = tuple(key for key in keys if re.search(r"[A-Za-z].*[-]\w*\d", key[0]))
                if len({key[0] for key in cell_keys}) == 1:
                    mentioned = tuple(dict.fromkeys((*mentioned, *cell_keys)))
                    review.append("Ссылка на клеточный тест сопоставлена с единственной найденной клеточной линией. Проверьте соответствие.")
                elif not mentioned:
                    review.append("Укажите вручную, к какому исследованию относится ссылка на клеточный тест.")
            if mentioned:
                active = mentioned
            elif not re.search(r"для\s+обоих|оба\s+тест|интервал|(?:both|thresholds?)", folded):
                active = ()
            named = tuple(item for name, body in _NAMED.findall(sentence)
                          if (item := _interval(body, name)) is not None)
            if _HIDE.search(sentence):
                hidden.update(active)
            unit_match = unit_pattern.search(sentence)
            unit = canonical_unit(unit_match[1]) if unit_match else ""
            mode = "category" if named else "exact" if _EXACT.search(sentence) else ""
            intervals = named
            if not mode and _HIDE.search(sentence) and re.search(r"[:;]", sentence):
                body = sentence.split(":", 1)[-1]
                parts = re.split(r";|,(?=\s)|\s+(?:и|and)\s+(?=(?:больше|меньше|свыше|от|greater|less|from)\s)", body)
                intervals = tuple(i for part in parts if (i := _interval(part)) is not None)
                if intervals:
                    mode = "range"
            if mode and active:
                mentioned_parameters = {key[1] for key in active if _mentioned(sentence, key[1])}
                relevant = tuple(key for key in active if not mentioned_parameters or key[1] in mentioned_parameters)
                for key in relevant:
                    rule = ResultRule(mode, intervals, unit)
                    try:
                        validate_rule(rule, key[2])
                    except ValueError as error:
                        review.append(f"{key[0]} · {key[1]}: {error} Проверьте правило вручную.")
                    else:
                        choices = rules.setdefault(key, [])
                        if rule not in choices:
                            choices.append(rule)
            elif mode or (_HIDE.search(sentence) and not active):
                review.append(f"Проверьте назначение правила из записки: {sentence.strip()}")
    if hide_ids and show_ids:
        review.append("Записка одновременно разрешает и запрещает раскрывать исходные коды. Выберите вариант.")
    alternatives = tuple((control, key, tuple(choices))
                         for control, group in ((False, rules), (True, controls))
                         for key, choices in group.items() if len(choices) > 1)
    missing_intervals = tuple(key for key in keys if key in hidden and not any(
        option.mode in {"category", "range"} for option in rules.get(key, ())
    ))
    return RequirementProposal(
        Disclosure(
            rules=tuple((key, choices[0]) for key, choices in rules.items() if len(choices) == 1),
            controls=tuple((key, choices[0]) for key, choices in controls.items() if len(choices) == 1),
            show_source_ids=show_ids and not hide_ids, keep_controls=keep_controls, missing=missing, claims=claims,
        ),
        alternatives, tuple(dict.fromkeys(review)), hide_ids and show_ids, missing_intervals,
    )
