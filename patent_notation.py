"""Typeset explicit LaTeX and conservative scientific notation for Word export."""

from functools import lru_cache
from io import BytesIO
import re
from threading import Lock

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


DISPLAY = re.compile(r"(?m)^[ \t]*(?:\\\[(?P<bracket>[\s\S]+?)\\\]|\$\$(?P<dollar>[\s\S]+?)\$\$)[ \t]*$")
LATEX = re.compile(r"\\\((?P<bracket>.+?)\\\)|(?<!\$)\$(?P<dollar>[^\s$](?:[^$\n]*?[^\s$])?)\$(?!\$)")
SUBSCRIPT = "₀₁₂₃₄₅₆₇₈₉₊₋"
SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"
SCRIPT_DIGITS = "0123456789+−"
TO_SUBSCRIPT = str.maketrans("0123456789", SUBSCRIPT[:10])
NOTATION = re.compile(
    rf"(?P<sub>[{SUBSCRIPT}]+)|(?P<sup>[{SUPERSCRIPT}]+)"
    r"|(?<![\w-])(?P<assay>IC|EC|GI|CC|LC|ED|LD)(?:_)?(?P<assay_index>50|90)\b"
    r"|(?<!\w)(?P<isotope>1|2|13|15|19|31)(?=[HCNFP]\s*(?:\{\s*1H\s*\}\s*)?NMR\b)"
    r"|(?P<ion>\[M(?:[ +−-][A-Za-z0-9 +−-]+)?\])(?P<charge>[1-9]?[+−-])(?![\w/])"
    r"|(?<!\w)(?P<power_base>10|[cdm]?m|s|L)(?:\^\{(?P<braced>[+−-]?\d+)\}|\^(?P<power>[+−-]?\d+))(?!\w)"
    r"|(?<![\w\]@#])(?P<molecule>(?:[A-Z][a-z]?\d*){2,}|(?:H|N|O|F|Cl|Br|I)2)(?![\w\[@#])"
)
CHEM_PART = re.compile(r"([A-Z][a-z]?)(\d*)")
MARKUSH_POSITION = re.compile(r"(?<![\w-])([RX])(\d+)(?![\w-])")
COMMON_ELEMENTS = frozenset({"H", "D", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si",
                             "Na", "K", "Li", "Mg", "Ca", "Fe", "Zn", "Cu", "Al", "Mn", "Se"})
MATH_LOCK = Lock()


def notation_blocks(text):
    """Keep display equations together even when their source spans multiple lines."""
    cursor = 0
    for match in DISPLAY.finditer(text):
        yield from ((part, False) for part in re.split(r"\n[ \t]*\n", text[cursor:match.start()]) if part.strip())
        yield match["bracket"] or match["dollar"], True
        cursor = match.end()
    yield from ((part, False) for part in re.split(r"\n[ \t]*\n", text[cursor:]) if part.strip())


def add_notation(paragraph, text, *, markush=False, bold=None, max_width=468):
    cursor = 0
    for match in LATEX.finditer(text):
        _add_scientific_runs(paragraph, text[cursor:match.start()], markush, bold)
        if not add_latex(paragraph, match["bracket"] or match["dollar"], max_width=max_width):
            _add_run(paragraph, match[0], bold)
        cursor = match.end()
    _add_scientific_runs(paragraph, text[cursor:], markush, bold)


def _add_scientific_runs(paragraph, text, markush, bold):
    if markush:
        text = MARKUSH_POSITION.sub(lambda m: m[1] + m[2].translate(TO_SUBSCRIPT), text)
    cursor = 0
    for match in NOTATION.finditer(text):
        _add_run(paragraph, text[cursor:match.start()], bold)
        if match["sub"] or match["sup"]:
            chars = SUBSCRIPT if match["sub"] else SUPERSCRIPT
            _add_run(paragraph, match[0].translate(str.maketrans(chars, SCRIPT_DIGITS)), bold,
                     script="sub" if match["sub"] else "sup")
        elif match["assay"]:
            _add_run(paragraph, match["assay"], bold)
            _add_run(paragraph, match["assay_index"], bold, script="sub")
        elif match["isotope"]:
            _add_run(paragraph, match["isotope"], bold, script="sup")
        elif match["ion"]:
            _add_run(paragraph, match["ion"], bold)
            _add_run(paragraph, match["charge"], bold, script="sup")
        elif match["power_base"]:
            _add_run(paragraph, match["power_base"], bold)
            _add_run(paragraph, match["braced"] or match["power"], bold, script="sup")
        else:
            parts = CHEM_PART.findall(match["molecule"])
            elements = {element for element, _ in parts}
            if (markush or not elements <= COMMON_ELEMENTS or not elements & {"H", "D", "O", "F", "Cl", "Br", "I", "N"}
                    or not any(count for _, count in parts)):
                _add_run(paragraph, match[0], bold)
            else:
                for element, count in parts:
                    _add_run(paragraph, element, bold)
                    _add_run(paragraph, count, bold, script="sub")
        cursor = match.end()
    _add_run(paragraph, text[cursor:], bold)


def _add_run(paragraph, text, bold, *, script=None):
    if text:
        run = paragraph.add_run(text)
        if bold is not None:
            run.bold = bold
        if script == "sub":
            run.font.subscript = True
        elif script == "sup":
            run.font.superscript = True


def add_latex(paragraph, expression, *, display=False, max_width=468):
    """Render a LaTeX expression locally and keep its source in the figure description."""
    expression = " ".join(expression.split())
    if not expression or len(expression) > 1800:
        return False
    style_size = paragraph.style.font.size
    font_size = 13 if display else round(style_size.pt) if style_size else 12
    try:
        with MATH_LOCK:
            png, width, descent = _math_png(expression, font_size)
    except (ValueError, OverflowError, RecursionError):
        return False

    scale = min(1.0, max_width / width)
    run = paragraph.add_run()
    shape = run.add_picture(BytesIO(png), width=Pt(width * scale))
    shape._inline.docPr.set("descr", f"LaTeX: {expression}")
    if not display and descent:
        position = OxmlElement("w:position")
        position.set(qn("w:val"), str(-round(2 * descent * scale)))
        run._r.get_or_add_rPr().append(position)
    return True


@lru_cache(maxsize=256)
def _math_png(expression, font_size):
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    dpi = 360
    properties = FontProperties(size=font_size, math_fontfamily="stix")
    formula = "$" + expression + "$"
    width, height, descent, *_ = MathTextParser("path").parse(formula, dpi=72, prop=properties)
    width = max(width + 2, 2)
    height = max(height + 2, 2)
    figure = Figure(figsize=(width / 72, height / 72), dpi=dpi)
    figure.text(1 / width, (descent + 1) / height, formula, fontproperties=properties, usetex=False)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, transparent=True)
    return buffer.getvalue(), width, descent + 1
