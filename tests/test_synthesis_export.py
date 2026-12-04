import json
import re
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from PIL import Image
import pytest

from document_language import (FACT_MARKER, _measurement_units, _prepare_prose,
                               _translation_problem, prepare_english_document,
                               verify_edited_source_translation)
from llm_service import TruncatedResponseError, YandexServiceError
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
            first, second = batch.values()
            duration, = FACT_MARKER.findall(first)
            weight, liquid, spectrometry, analytical = FACT_MARKER.findall(second)
            return dict(zip(batch, (f"The sample was held for {duration}.",
                                    f"Then {weight} was isolated. {liquid}–{spectrometry}: {analytical}."), strict=True))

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
    example = DraftTask("EXAMPLES", "EXAMPLE 1", "Prepare examples", 100)
    class Generation(Translation):
        def complete(self, system, prompt, **kwargs):
            return "Procedure.\n\nПолучили ≥150,00 мг. Диапазон −2,50–−1,25."
    run = DraftRun((finished, example), (), finished={finished.label: "Saved background."})
    service = Generation()

    run.advance(service, lambda _: None)
    assert "EXAMPLES, абзац 2" in run.error
    assert run.finished == {finished.label: "Saved background."}

    run.advance(service, lambda _: None)
    assert run.complete, run.error
    assert run.finished[finished.label] == "Saved background."
    assert ">=150.0 mg. Range -2.5 - -1.25." in run.finished[example.label]
    assert service.calls == 2


@pytest.mark.parametrize("label", ["compound 1", "Compound No. 1", "Compound (1)", "Compound #1"])
def test_resume_accepts_translated_compound_labels_and_keeps_saved_sections(label):
    class Translation:
        def generate_json(self, system, prompt, **kwargs):
            batch = json.loads(prompt)
            assert list(batch.values()) == ["Получение Compound 1. Добавили 150,00 mg."]
            return {key: f"Preparation of {label}. 150.00 mg was added." for key in batch}

        def complete(self, system, prompt, **kwargs):
            return "Получение соединения № 1. Добавили 150,00 мг."

    finished = DraftTask("BACKGROUND", "Background", "", 0)
    example = DraftTask("EXAMPLES", "EXAMPLES Compound 1 (1)", "Prepare example", 100)
    run = DraftRun((finished, example), ("Compound 1", "Compound 2"), finished={finished.label: "Saved background."})
    run.advance(Translation(), lambda _: None)
    assert run.complete, run.error
    assert run.finished[finished.label] == "Saved background."
    assert label in run.finished[example.label]


def test_synthesis_protects_locants_formulas_and_measurements_before_translation():
    source = "Метил-4-аминобензоат (3,00 г). При 0 °C добавили NaNO₂. Выход — 92%. LC–MS: [M+H]⁺ 167,1."
    expected = ["4", "3,00 g", "0 °C", "NaNO₂", "92%", "[M+H]⁺ 167,1"]

    class Translation:
        def generate_json(self, system, prompt, **kwargs):
            assert "Copy each token" in system
            batch = json.loads(prompt)
            text, = batch.values()
            assert all(value not in text for value in expected[1:])
            locant, mass, temperature, reagent, yield_, liquid, spectrometry, ion = FACT_MARKER.findall(text)
            return {key: (f"Methyl {locant}-aminobenzoate ({mass}). At {temperature}, {reagent} was added. "
                          f"Yield {yield_}. {liquid}–{spectrometry}: {ion}.") for key in batch}

    draft, _ = prepare_english_document(Translation(), {"EXAMPLES": source}, ([], []), (), protected=True)
    assert draft["EXAMPLES"] == "Methyl 4-aminobenzoate (3,00 g). At 0 °C, NaNO₂ was added. Yield 92%. LC–MS: [M+H]⁺ 167,1."


def test_resume_retries_only_rejected_source_paragraph_preserving_accepted_text():
    parts = ["Добавили раствор 3,00 г.", "При 0 °C перемешивали 45 мин.", "Выход 92%."]
    first, second, last = parts

    class Translation:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            batch = json.loads(prompt)
            if self.calls == 1:
                one, two, three = (FACT_MARKER.findall(value) for value in batch.values())
                return {"1": f"A solution of {one[0]} was added.", "2": f"Stirred at {two[0]}.", "3": f"Yield {three[0]}."}
            assert len(batch) == 1
            key, text = next(iter(batch.items()))
            assert "перемешивали" in text
            temperature, duration = FACT_MARKER.findall(text)
            return {key: f"At {temperature}, the mixture was stirred for {duration}."}

    task = DraftTask("EXAMPLES", "EXAMPLE 1", "", 0, source_synthesis=True, verified_text="\n\n".join(parts))
    run = DraftRun((task,), ())
    service = Translation()
    progress = []
    run.advance(service, progress.append)
    assert run.translation_issue[1].source == second
    assert "абзац 2" in run.error
    assert set(run.paragraph_translations[task.label]) == {first, last}
    assert progress[-1] == "Сохранено 0 из 1 этапов · EXAMPLE 1 · Перевод на английский · проверено 2 из 3 фрагментов"
    progress.clear()
    run.advance(service, progress.append)
    assert run.complete and run.translation_issue is None
    assert "EXAMPLE 1 · Перевод на английский · проверено 2 из 3 фрагментов" in progress[1]
    assert progress[-1].endswith("проверено 3 из 3 фрагментов")
    assert run.finished[task.label].split("\n\n") == [
        "A solution of 3,00 g was added.", "At 0 °C, the mixture was stirred for 45 min.", "Yield 92%.",
    ]


def test_source_translation_can_be_corrected_locally_but_chemical_formula_cannot_change():
    class Dropped:
        def generate_json(self, system, prompt, **kwargs):
            return {key: "The mixture was stirred." for key in json.loads(prompt)}

    class NoRequests:
        def generate_json(self, system, prompt, **kwargs):
            pytest.fail("The accepted paragraph must not be sent again")

    task = DraftTask("EXAMPLES", "EXAMPLE 1", "", 0, source_synthesis=True,
                     verified_text="При 0 °C добавили HCl (3,00 мл). Перемешивали 45 мин.")
    run = DraftRun((task,), ())
    run.advance(Dropped(), lambda _: None)
    with pytest.raises(ValueError, match="химические обозначения"):
        run.accept_edited_paragraph("At 0 °C, HBr (3.00 mL) was added. The mixture was stirred for 45 min.")
    run.accept_edited_paragraph("At 0 °C, HCl (3.00 mL) was added. The mixture was stirred for 45 min.")
    run.advance(NoRequests(), lambda _: None)
    assert run.complete


def test_source_translation_cannot_return_only_protected_facts():
    class DroppedProse:
        def generate_json(self, system, prompt, **kwargs):
            return {key: " ".join(FACT_MARKER.findall(value)) for key, value in json.loads(prompt).items()}

    with pytest.raises(YandexServiceError, match="пропустила текст абзаца"):
        prepare_english_document(DroppedProse(), {"EXAMPLES": "Промыли, добавили 3,00 г NaCl и высушили."},
                                 ([], []), (), protected=True)


@pytest.mark.parametrize("source_unit, english_unit", [
    ("М", "M"), ("ммоль", "mmol"), ("мкмоль", "µmol"), ("мМ", "mM"),
    ("мл", "mL"), ("мг", "mg"), ("ч", "h"), ("Гц", "Hz"),
])
def test_units_are_normalized_and_protected_before_the_request(source_unit, english_unit):
    class Translation:
        def generate_json(self, system, prompt, **kwargs):
            batch = json.loads(prompt)
            assert list(batch.values()) == ["Добавили ZXF1X1XZ."]
            return {key: value.replace("Добавили", "Added") for key, value in batch.items()}

    draft, _ = prepare_english_document(Translation(), {"EXAMPLES": f"Добавили 1 {source_unit}."},
                                        ([], []), (), protected=True)
    assert draft["EXAMPLES"] == f"Added 1 {english_unit}."


MOLAR_SOURCE = (
    "К раствору полученной гидразинилфенилуксусной кислоты (5,00 г) в гексафторизопропаноле "
    "(15 мл) при 0 °С под азотом добавил 1,1,1-трифторпентан-2,4-дион (4,64 г) и триэтиламин "
    "(6,09 г). Смесь перемешивал при 0 °С 1 ч. Затем добавил 1 М раствор HCl (15 мл), доведя "
    "pH до 5-6, и экстрагировал этилацетатом три раза по 15 мл. Получил 5,00 г вещества, выход 59%. "
    "LC-MS: [M+H]+ 285,0."
)
MOLAR_TRANSLATION = (
    "To a solution of the obtained hydrazinylphenylacetic acid (5.00 g) in "
    "hexafluoroisopropanol (15 mL) at 0 °C under nitrogen, 1,1,1-trifluoropentane-2,4-dione "
    "(4.64 g) and triethylamine (6.09 g) were added. The mixture was stirred at 0 °C 1 h. Then "
    "1 M solution of HCl (15 mL) was added, adjusting the pH to 5-6, and it was extracted with "
    "ethyl acetate three times with 15 mL each. 5.00 g of the product was obtained, yield 59%. "
    "LC-MS: [M+H]+ 285.0."
)


def test_cyrillic_molar_unit_is_not_mistaken_for_an_added_unit():
    """The Russian «1 М» uses Cyrillic М; the English «1 M» must compare as the same unit."""

    class Translation:
        def generate_json(self, system, prompt, **kwargs):
            return {key: MOLAR_TRANSLATION for key in json.loads(prompt)}

    draft, _ = prepare_english_document(Translation(), {"EXAMPLES": MOLAR_SOURCE}, ([], []), ())
    assert draft["EXAMPLES"] == MOLAR_TRANSLATION
    assert verify_edited_source_translation(MOLAR_SOURCE, MOLAR_TRANSLATION, ()) == MOLAR_TRANSLATION


def test_biological_notes_do_not_mistake_the_preposition_for_seconds():
    biology = Document(Path(__file__).resolve().parents[1] / "case_materials/ism/biology.docx")
    source = "\n\n".join(biology.paragraphs[i].text for i in (1, 3, 4, 5))
    prepared = _prepare_prose(source)
    expected = ["nM", "min", "nM", "°C", "h", "°C", "min", "min", "min"]
    assert _measurement_units(prepared) == expected
    assert "Sf21 с помощью" in prepared
    assert "L-15 с добавлением" in prepared
    candidate = re.sub(r"[\u0400-\u052f]+", "word", prepared)
    assert not _translation_problem(source, candidate, prepared, None)

    class FakeTranslation:
        def generate_json(self, system, prompt, **kwargs):
            return {key: re.sub(r"[\u0400-\u052f]+", "word", value)
                    for key, value in json.loads(prompt).items()}

    translated, _ = prepare_english_document(FakeTranslation(), {"EXAMPLES": source},
                                             ([], []), (), protected=True)
    assert _measurement_units(translated["EXAMPLES"]) == expected


def test_unit_after_numeric_range_is_still_recognized():
    assert _measurement_units("1-2 ч") == ["h"]
    assert _prepare_prose("1-2 ч") == "1-2 h"
    assert _measurement_units("L-15 с добавлением") == []


def test_unit_mismatch_reports_expected_and_received_units():
    class Changed:
        def generate_json(self, system, prompt, **kwargs):
            return {key: "The yield was 20 mg." for key in json.loads(prompt)}

    with pytest.raises(YandexServiceError) as error:
        prepare_english_document(Changed(), {"EXAMPLES": "Выход 20 г."}, ([], []), ())
    message = str(error.value)
    assert "Ожидались единицы «g»" in message
    assert "получены «mg»" in message


def test_standard_nmr_record_needs_no_api_but_narrative_still_does():
    class Translation:
        seen = []

        def generate_json(self, system, prompt, **kwargs):
            batch = json.loads(prompt)
            self.seen.extend(batch.values())
            assert len(batch) == 1 and "затем" in next(iter(batch.values()))
            return {key: value.replace("затем промыли", "then washed") for key, value in batch.items()}

    record = "¹H ЯМР (400 МГц, ДМСО-d₆): δ 9,24 (с, 1H), 7,35 (д, J = 8,0 Гц, 2H)."
    text = record + "\n\n¹H NMR (400 MHz): δ 9,24 (s, 1H), затем промыли."
    service = Translation()
    draft, _ = prepare_english_document(service, {"EXAMPLES": text}, ([], []), (), protected=True)
    assert draft["EXAMPLES"].startswith(
        "¹H NMR (400 MHz, DMSO-d₆): δ 9,24 (s, 1H), 7,35 (d, J = 8,0 Hz, 2H)."
    )
    assert draft["EXAMPLES"].endswith("then washed.")
    assert len(service.seen) == 1


def test_shared_translation_memory_avoids_repeating_verified_source():
    class Translation:
        calls = 0

        def generate_json(self, system, prompt, **kwargs):
            self.calls += 1
            return {key: value.replace("Промыли", "Washed") for key, value in json.loads(prompt).items()}

    tasks = tuple(DraftTask("EXAMPLES", f"EXAMPLE {i}", "", 0, source_synthesis=True,
                           verified_text="Промыли 15 мл.") for i in (1, 2))
    run = DraftRun(tasks, ())
    service = Translation()
    run.advance(service, lambda _: None)
    assert run.complete, run.error
    assert service.calls == 1
    assert list(run.finished.values()) == ["Washed 15 mL."] * 2


def test_truncated_source_batch_is_split_locally():
    class Translation:
        sizes = []

        def generate_json(self, system, prompt, **kwargs):
            batch = json.loads(prompt)
            self.sizes.append(len(batch))
            if len(batch) > 1:
                raise TruncatedResponseError("Truncated")
            return {key: f"Yield {FACT_MARKER.search(value)[0]}." for key, value in batch.items()}

    service = Translation()
    draft, _ = prepare_english_document(service, {"EXAMPLES": "Выход 92%.\n\nВыход 93%."}, ([], []), (),
                                        protected=True)
    assert draft["EXAMPLES"] == "Yield 92%.\n\nYield 93%."
    assert service.sizes == [2, 1, 1]


@pytest.mark.parametrize("translation", [
    "Compound 2. Source ID AB-13.",
    "Compound 1. Source ID AB-14.",
    "Result 1. Source ID AB-13.",
])
def test_translation_rejects_replaced_or_removed_compound_references(translation):
    class Changed:
        def generate_json(self, system, prompt, **kwargs):
            return {key: translation for key in json.loads(prompt)}

    with pytest.raises(YandexServiceError, match="идентификаторы соединений.*EXAMPLES, абзац 1"):
        prepare_english_document(Changed(), {"EXAMPLES": "Соединение 1. Исходный ID AB-13."},
                                 ([], []), ("Compound 1", "Compound 2", "AB-13", "AB-14"))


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
