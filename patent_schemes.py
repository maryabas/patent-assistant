"""Source images and stable references used by the synthesis editor."""

from dataclasses import dataclass
from io import BytesIO
import re

from PIL import Image


SCHEME_MARKER = re.compile(r"\[\[Synthesis scheme (\d+)\]\]")


@dataclass(frozen=True)
class SynthesisScheme:
    number: int
    content: bytes
    filename: str
    paragraph: int | None = None
    table: int | None = None
    crop: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def marker(self) -> str:
        return f"[[Synthesis scheme {self.number}]]"

    @property
    def caption(self) -> str:
        place = f"paragraph {self.paragraph}" if self.paragraph else f"table {self.table}"
        return f"Scheme {self.number}. Source synthesis document, {place}."

    def visible_image(self) -> bytes:
        """Render Word's crop into pixels so the same image is used by both exporters."""
        if not any(self.crop):
            return self.content
        left, top, right, bottom = self.crop
        with Image.open(BytesIO(self.content)) as source:
            width, height = source.size
            box = (round(width * left / 100_000), round(height * top / 100_000),
                   round(width * (1 - right / 100_000)), round(height * (1 - bottom / 100_000)))
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"{self.filename}: некорректная обрезка схемы {self.number}.")
            output = BytesIO()
            source.convert("RGBA").crop(box).save(output, "PNG")
            return output.getvalue()


def scheme_positions(text: str) -> tuple[tuple[str, str], ...]:
    """Track markers and their enclosing Examples headings after manual edits."""
    positions = []
    heading = ""
    for block in re.split(r"\r?\n[ \t]*\r?\n", text):
        block = block.strip()
        if re.fullmatch(r"Example \d+ \(Compound \d+\)|Synthesis Notes with Unverified Compound Links", block):
            heading = block
        if SCHEME_MARKER.search(block):
            if not SCHEME_MARKER.fullmatch(block):
                raise ValueError("Ссылка на схему синтеза должна стоять в отдельном абзаце раздела EXAMPLES.")
            positions.append((heading, block))
    return tuple(positions)


def require_scheme_positions(original: str, edited: str) -> None:
    if scheme_positions(edited) != scheme_positions(original):
        raise ValueError("Восстановите ссылки на схемы и их порядок в исходных примерах.")
