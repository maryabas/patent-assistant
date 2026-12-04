from __future__ import annotations

from dataclasses import dataclass
import re


HEALTH_SECTIONS = ("TECHNICAL FIELD", "BACKGROUND", "SUMMARY")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_WORD = re.compile(r"\w+", re.UNICODE)
MIN_FRAGMENT_CHARS = 30
MIN_FRAGMENT_WORDS = 5


@dataclass(frozen=True)
class StageUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    requests: int = 0
    retries: int = 0

    @property
    def reported(self) -> bool:
        return self.requests > 0


@dataclass(frozen=True)
class StageDiagnostic:
    label: str
    section: str
    duration_seconds: float
    usage: StageUsage | None
    split: tuple[tuple[str, int], ...] | None
    split_ok: bool | None
    validation: str
    status: str
    json_result: str = "—"
    cache_hits: int = 0
    events: tuple[dict[str, object], ...] = ()

    def to_row(self) -> dict[str, object]:
        usage = self.usage if self.usage and self.usage.reported else None
        return {
            "Этап": self.label,
            "Раздел": self.section or "—",
            "Длительность, с": f"{self.duration_seconds:.2f}",
            "Запросов": usage.requests if usage else 0,
            "Повторов": usage.retries if usage else 0,
            "Из кэша": self.cache_hits,
            "Входные токены": _token_value(usage, "prompt_tokens"),
            "Выходные токены": _token_value(usage, "completion_tokens"),
            "Токены рассуждения": _token_value(usage, "reasoning_tokens"),
            "Сумма времени запросов, с": f"{sum(float(event.get('elapsed_seconds') or 0) for event in self.events if event.get('type') == 'request'):.2f}",
            "JSON и разделение": self.split_text(),
            "Валидация": self.validation,
            "Статус": self.status,
        }

    def split_text(self) -> str:
        if self.split is None:
            return self.json_result
        sizes = ", ".join(f"{section}: {characters}" for section, characters in self.split)
        return f"{self.json_result}. Символов в JSON: {sizes}"

    def to_text(self) -> str:
        usage = self.usage if self.usage and self.usage.reported else None
        return (
            f"{self.label} | раздел={self.section or '—'} | "
            f"длительность={self.duration_seconds:.2f}с | "
            f"вход={_token_value(usage, 'prompt_tokens')} | "
            f"выход={_token_value(usage, 'completion_tokens')} | "
            f"рассуждение={_token_value(usage, 'reasoning_tokens')} | "
            f"запросов={usage.requests if usage else 0} | повторов={usage.retries if usage else 0} | "
            f"из_кэша={self.cache_hits} | "
            f"разделение={self.split_text()} | валидация={self.validation} | статус={self.status}"
        )


@dataclass(frozen=True)
class TextHealth:
    characters: tuple[tuple[str, int], ...]
    missing_sections: tuple[str, ...]
    repeated_fragments: int
    repeated_sections: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing_sections and not self.repeated_fragments

    def to_text(self) -> str:
        sizes = ", ".join(f"{section}: {characters}" for section, characters in self.characters)
        missing = ", ".join(self.missing_sections) or "нет"
        repeated = ", ".join(self.repeated_sections) or "нет"
        return (
            f"Символов по разделам: {sizes}. "
            f"Пустые разделы: {missing}. "
            f"Повторяющихся фрагментов: {self.repeated_fragments}. "
            f"Разделы с повторами: {repeated}."
        )


def analyze_section_overlap(
    sections: dict[str, str], names: tuple[str, ...] = HEALTH_SECTIONS,
) -> TextHealth:
    characters = tuple((name, len(sections.get(name, ""))) for name in names)
    missing = tuple(name for name in names if not sections.get(name, "").strip())
    owners: dict[str, set[str]] = {}
    for name in names:
        for fragment in _fragments(sections.get(name, "")):
            owners.setdefault(fragment, set()).add(name)
    repeated = [fragment for fragment, found in owners.items() if len(found) > 1]
    repeated_sections = tuple(
        name for name in names if any(name in owners[fragment] for fragment in repeated)
    )
    return TextHealth(characters, missing, len(repeated), repeated_sections)


def _fragments(text: str):
    for sentence in _SENTENCE_BREAK.split(text):
        words = _WORD.findall(sentence.casefold())
        normalized = " ".join(words)
        if len(normalized) >= MIN_FRAGMENT_CHARS and len(words) >= MIN_FRAGMENT_WORDS:
            yield normalized


def _token_value(usage: StageUsage | None, name: str) -> str:
    if usage is None:
        return "—"
    value = getattr(usage, name, None)
    return "—" if value is None else str(value)
