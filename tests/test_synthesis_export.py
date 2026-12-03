import json
from io import BytesIO

from docx import Document
from docx.oxml import OxmlElement
from PIL import Image
import pytest

from document_language import prepare_english_document
from llm_service import YandexServiceError
from parser import DataParser
from patent_data import build_patent_data
from patent_docx import export_patent_docx
from patent_draft import DraftRun, DraftTask
from patent_schemes import require_scheme_positions


def _picture(colour):
    buffer = BytesIO()
    Image.new("RGB", (36, 12), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def test_synthesis_keeps_order_of_text_and_multiple_images_in_a_paragraph():
    images = [_picture("red"), _picture("blue")]
    source = Document()
    source.add_paragraph("Compound 1")
    paragraph = source.add_paragraph("Образец выдерживали 20 мин.")
    for image in images:
        paragraph.add_run().add_picture(BytesIO(image))
    paragraph.add_run("Затем выделили 1 г. LC–MS: [M+H]⁺ 445,2.")
    raw = BytesIO()
    source.save(raw)
    text, schemes = DataParser.parse_synthesis(raw.getvalue(), "synthesis.docx")
    assert [scheme.content for scheme in schemes] == images
    assert [scheme.paragraph for scheme in schemes] == [2, 2]

    class Translation:
        def generate_json(self, system, prompt, **kwargs):
            batch = json.loads(prompt)
            assert list(batch.values()) == [
                "Образец выдерживали 20 min.",
                "Затем выделили 1 g. LC–MS: [M+H]⁺ 445,2.",
            ]
            return dict(zip(batch, ("The sample was held for 20 min.",
                                    "Then 1 g was isolated. LC–MS: [M+H]⁺ 445,2."), strict=True))

    task = DraftTask("EXAMPLES", "EXAMPLE 1", "", 0, heading="Example 1 (Compound 1)",
                     verified_text=text, source_synthesis=True)
    run = DraftRun((task,), ("1",))
    run.advance(Translation(), lambda _: None)
    assert run.complete, run.error
    draft = run.sections()
    body = draft["EXAMPLES"]
    assert body.index("20 min.") < body.index(schemes[0].marker) < body.index(schemes[1].marker) < body.index("445,2")

    data = build_patent_data([], ([], []), text, "", synthesis_schemes=schemes)
    output = BytesIO()
    export_patent_docx(draft, output, patent_data=data)
    word = Document(BytesIO(output.getvalue()))
    assert [word.part.related_parts[s._inline.graphic.graphicData.pic.blipFill.blip.embed].blob
            for s in word.inline_shapes] == images
    with pytest.raises(ValueError, match="Восстановите"):
        require_scheme_positions(body, body.replace(schemes[0].marker, ""))
    with pytest.raises(ValueError, match="EXAMPLES"):
        export_patent_docx({"EXAMPLES": body + "\n\nПовтор."}, BytesIO(), patent_data=data)


@pytest.mark.parametrize("translation, problem", [
    ("The yield was 21 g and the ion was [M+H]⁺.", "числа"),
    ("The yield was 20 mg and the ion was [M+H]⁺.", "единицы"),
    ("The yield was 20 g and the ion was [M+H]⁻.", "заряда"),
])
def test_synthesis_translation_rejects_changed_source_facts(translation, problem):
    class Changed:
        def generate_json(self, system, prompt, **kwargs):
            return {key: translation for key in json.loads(prompt)}

    with pytest.raises(YandexServiceError, match=problem):
        prepare_english_document(Changed(), {"EXAMPLES": "Выход 20 г. Ион [M+H]⁺."}, ([], []), ())


def test_resume_accepts_equivalent_decimal_and_range_notation():
    class Translation:
        def __init__(self):
            self.calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            batch = json.loads(prompt)
            assert list(batch.values()) == ["Получили ≥150,00 mg. Диапазон −2,50–−1,25."]
            amount = "150.01" if self.calls == 1 else "150.0"
            return {key: f"Yield >={amount} mg. Range -2.5 - -1.25." for key in batch}

    finished = DraftTask("BACKGROUND", "Background", "", 0)
    example = DraftTask("EXAMPLES", "EXAMPLE 1", "", 0, source_synthesis=True,
                        verified_text="Procedure.\n\nПолучили ≥150,00 мг. Диапазон −2,50–−1,25.")
    run = DraftRun((finished, example), (), finished={finished.label: "Saved background."})
    service = Translation()

    run.advance(service, lambda _: None)
    assert "EXAMPLES, абзац 2" in run.error
    assert run.finished == {finished.label: "Saved background."}

    run.advance(service, lambda _: None)
    assert run.complete, run.error
    assert run.finished[finished.label] == "Saved background."
    assert ">=150.0 mg. Range -2.5 - -1.25." in run.finished[example.label]
    assert service.calls == 2


@pytest.mark.parametrize("original, translated", [
    ("Значение ≤0,50.", "Value <0.5."),
    ("Значение −0,50.", "Value 0.5."),
    ("Диапазон 2,05–2,02.", "Values 2.05, 2.02."),
    ("Образец 1,2-дихлорбензол.", "Sample 1.2-dichlorobenzene."),
])
def test_numeric_format_normalization_rejects_real_differences(original, translated):
    class Changed:
        def generate_json(self, system, prompt, **kwargs):
            return {key: translated for key in json.loads(prompt)}

    with pytest.raises(YandexServiceError, match="числа или математические знаки"):
        prepare_english_document(Changed(), {"EXAMPLES": original}, ([], []), ())


def test_english_export_checks_table_cells_and_preserves_raw_source_download():
    table = (["Compound", "Source ID", "Result"], [["Compound 1", "1", "нет данных"]])
    with pytest.raises(ValueError, match="строка таблицы 1"):
        export_patent_docx({"EXAMPLES": ""}, BytesIO(), activity_table=table)
    raw = BytesIO()
    export_patent_docx({"EXAMPLES": ""}, raw, activity_table=table, english_only=False)
    assert Document(BytesIO(raw.getvalue())).tables[0].cell(1, 2).text == "нет данных"


def test_synthesis_scheme_retains_word_crop():
    source = Document()
    original = _picture("red")
    picture = source.add_paragraph().add_run().add_picture(BytesIO(original))
    rectangle = OxmlElement("a:srcRect")
    rectangle.set("r", "25000")
    picture._inline.graphic.graphicData.pic.blipFill.blip.addnext(rectangle)
    original_docx = BytesIO()
    source.save(original_docx)
    text, (scheme,) = DataParser.parse_synthesis(original_docx.getvalue(), "synthesis.docx")
    assert scheme.content == original
    assert scheme.crop == (0, 0, 25000, 0)

    output = BytesIO()
    data = build_patent_data([], ([], []), text, "", synthesis_schemes=(scheme,))
    export_patent_docx({"EXAMPLES": text}, output, patent_data=data)
    exported = Document(BytesIO(output.getvalue()))
    blip = exported.inline_shapes[0]._inline.graphic.graphicData.pic.blipFill.blip
    with Image.open(BytesIO(exported.part.related_parts[blip.embed].blob)) as image:
        assert image.size == (27, 12)
