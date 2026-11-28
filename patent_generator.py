import json
import logging
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import BinaryIO, Callable

import docx

from llm_service import (
    InvalidJSONResponseError,
    TruncatedResponseError,
    YandexQwenService,
    YandexServiceError,
)
from prompts import (
    BACKGROUND_PROMPT,
    CLAIMS_PROMPT,
    DETAILED_DESCRIPTION_PROMPT,
    EXAMPLES_PROMPT,
    MARKUSH_PROMPT,
    SUMMARY_PROMPT,
    SYSTEM_PATENT_EXPERT,
    TECHNICAL_FIELD_PROMPT,
)


logger = logging.getLogger("ai_assistant.generator")
COMPLETION_LIMITS = {
    "TECHNICAL FIELD": 1000,
    "BACKGROUND": 2000,
    "SUMMARY": 4000,
    "MARKUSH": 8000,
    "DETAILED DESCRIPTION": 6000,
    "EXAMPLES": 4000,
    "CLAIMS": 6000,
}
EXAMPLES_BATCH_SIZE = 5
SYNTHESIS_HEADING = re.compile(r"(?im)(?=^[ \t]*(?:соединение|compound|пример|example)[ \t]+\S+[ \t]*$)")
ActivityTable = tuple[list[str], list[list[str]]]


class PatentWorkflow:
    def __init__(self, llm_service: YandexQwenService):
        self.llm = llm_service

    def unify_compounds(self, sdf_data: list[dict], bio_data: list[dict]) -> list[dict]:
        bio_lookup = defaultdict(list)
        for row in bio_data:
            bio_lookup[str(row["source_id"]).strip().casefold()].append(row)

        id_counts = Counter(str(molecule["source_id"]).strip().casefold() for molecule in sdf_data)
        unified = []
        for idx, mol in enumerate(sdf_data, start=1):
            source_id = mol["source_id"]
            normalized_id = str(source_id).strip().casefold()
            ambiguous_source_id = id_counts[normalized_id] > 1
            matched_rows = [] if ambiguous_source_id else bio_lookup.get(normalized_id, [])
            unified.append({
                "patent_id": f"Compound {idx}",
                "original_id": source_id,
                "smiles": mol["smiles"],
                "mw": mol["mw"],
                "formula": mol["formula"],
                "bio_activity": matched_rows,
                "ambiguous_source_id": ambiguous_source_id,
            })

        matched_count = sum(bool(compound["bio_activity"]) for compound in unified)
        logger.info("Сопоставлено %d из %d структур с экспериментальными результатами.", matched_count, len(unified))
        return unified

    def draft_application(
        self,
        unified_compounds: list[dict],
        synthesis_text: str,
        bio_protocol: str,
        progress_callback: Callable[[str], None] | None = None,
    ) -> dict[str, str]:
        if not unified_compounds:
            raise ValueError("Для генерации нужна хотя бы одна структура.")

        synthesis_text = synthesis_text.strip()
        bio_protocol = bio_protocol.strip() or "No biological assay notes were supplied."
        if not any(compound["bio_activity"] for compound in unified_compounds):
            bio_protocol = (
                "No experimental results table was matched to the SDF structures. "
                "Use only measured results explicitly reported in the source notes. "
                "Do not infer activity values or categories from assay conditions.\n\n"
                + bio_protocol
            )

        compounds_summary = self._summarize_compounds(unified_compounds)
        markush_json = self._generate(
            "MARKUSH",
            MARKUSH_PROMPT.format(compounds_data=compounds_summary),
            self.llm.generate_json,
            progress_callback,
        )
        self._validate_markush(markush_json)
        markush_summary = json.dumps(markush_json, ensure_ascii=False, indent=2)

        section_prompts = {
            "TECHNICAL FIELD": TECHNICAL_FIELD_PROMPT.format(
                compounds_data=compounds_summary, biology_data=bio_protocol
            ),
            "BACKGROUND": BACKGROUND_PROMPT.format(biology_data=bio_protocol),
            "SUMMARY": SUMMARY_PROMPT.format(
                markush_info=markush_summary, compounds_data=compounds_summary
            ),
            "DETAILED DESCRIPTION": DETAILED_DESCRIPTION_PROMPT.format(markush_info=markush_summary),
        }
        draft = {
            section: self._generate(section, prompt, self.llm.complete, progress_callback)
            for section, prompt in section_prompts.items()
        }
        unlinked_synthesis = synthesis_text and any(
            compound.get("ambiguous_source_id") for compound in unified_compounds
        )
        if unlinked_synthesis:
            example_synthesis = (
                "The synthesis notes are handled separately because the SDF contains duplicate "
                "source identifiers. Do not link source example numbers to SDF record positions."
            )
        else:
            example_synthesis = synthesis_text or "No synthesis notes were supplied."

        draft["EXAMPLES"] = self._draft_examples(
            unified_compounds, example_synthesis, bio_protocol, progress_callback
        )
        if unlinked_synthesis:
            draft["EXAMPLES"] += self._draft_unlinked_synthesis(synthesis_text, progress_callback)
        draft["CLAIMS"] = self._generate(
            "CLAIMS",
            CLAIMS_PROMPT.format(markush_info=markush_summary, compounds_data=compounds_summary),
            self.llm.complete,
            progress_callback,
        )
        return draft

    def _generate(self, section, prompt, generate, progress_callback, *, task=None):
        task = task or section
        limit = COMPLETION_LIMITS[section]
        if progress_callback:
            progress_callback(f"Генерация {task}…")

        try:
            return generate(
                SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=limit, task=task
            )
        except TruncatedResponseError:
            retry_limit = limit * 2
            if progress_callback:
                progress_callback(f"Повтор {task} с лимитом {retry_limit} токенов…")
            return generate(
                SYSTEM_PATENT_EXPERT, prompt, max_completion_tokens=retry_limit, task=task
            )

    def _draft_examples(self, compounds, synthesis_text, bio_protocol, progress_callback) -> str:
        parts = []
        experiments_summary = ""
        batches_count = (len(compounds) + EXAMPLES_BATCH_SIZE - 1) // EXAMPLES_BATCH_SIZE
        for start in range(0, len(compounds), EXAMPLES_BATCH_SIZE):
            batch = compounds[start:start + EXAMPLES_BATCH_SIZE]
            task = f"EXAMPLES ({start // EXAMPLES_BATCH_SIZE + 1}/{batches_count})"
            expected_ids = [compound["patent_id"] for compound in batch]
            summarize_protocol = start == 0
            prompt = EXAMPLES_PROMPT.format(
                compounds_data=self._summarize_compounds(batch),
                synthesis_data=synthesis_text,
                biology_data=bio_protocol,
                protocol_instruction=(
                    "Summarize any supplied biological assay protocols in protocol_summary. "
                    "Use an empty string if no protocols were supplied."
                    if summarize_protocol else "Use an empty string for protocol_summary."
                ),
                response_template=json.dumps(
                    {"examples": dict.fromkeys(expected_ids, ""), "protocol_summary": ""},
                    ensure_ascii=False,
                    indent=2,
                ),
            )

            for attempt in range(2):
                try:
                    result = self._generate(
                        "EXAMPLES", prompt, self.llm.generate_json, progress_callback, task=task
                    )
                except InvalidJSONResponseError:
                    result = {"protocol_summary": None}

                received = result.get("examples")
                if not isinstance(received, dict):
                    received = {}

                examples = {
                    patent_id: value.strip()
                    for patent_id, value in received.items()
                    if patent_id in expected_ids and isinstance(value, str) and value.strip()
                }
                protocol_summary = result.get("protocol_summary", "")
                protocol_ok = not summarize_protocol or isinstance(protocol_summary, str)

                if len(examples) == len(expected_ids) == len(received) and protocol_ok:
                    break

                if attempt == 0:
                    if progress_callback:
                        progress_callback(f"{task}. Повтор группы из-за формата ответа…")
                    prompt += (
                        "\nThe previous response did not match the template. "
                        "Return an object under examples with every exact Compound key shown above, "
                        "a nonempty string for each value, and a string under protocol_summary."
                    )
            else:
                logger.warning(
                    "%s. Получено корректных примеров: %d из %d.",
                    task, len(examples), len(batch),
                )
                if progress_callback:
                    progress_callback(
                        f"{task}. Не удалось проверить весь ответ. "
                        "Проверьте этот раздел в черновике."
                    )

            for offset, compound in enumerate(batch, start=start + 1):
                patent_id = compound["patent_id"]
                content = examples.get(patent_id)
                if content is None:
                    content = (
                        f"The supplied SDF record has molecular formula {compound['formula']} "
                        f"and molar mass {compound['mw']} g/mol.\n\n"
                        f"SMILES: {compound['smiles']}\n\n"
                        "Draft note: The generated example could not be validated. "
                        "Review the source records and complete the example as needed."
                    )
                parts.append(f"Example {offset} ({patent_id})\n\n{content}")

            if summarize_protocol:
                experiments_summary = protocol_summary if protocol_ok else (
                    "Draft note: The generated assay protocol summary could not be validated."
                )

        if experiments_summary.strip():
            parts += ["Biological Assay Protocols", experiments_summary.strip()]
        return "\n\n".join(parts)

    def _draft_unlinked_synthesis(self, synthesis_text, progress_callback) -> str:
        source_examples = [
            fragment.strip() for fragment in SYNTHESIS_HEADING.split(synthesis_text)
            if fragment.strip()
        ]
        parts = [
            "Synthesis Procedures from the Laboratory Notes",
            "The source labels below are distinct from the Compound numbers assigned to SDF records. "
            "The correspondence could not be verified because the SDF contains duplicate identifiers.",
        ]
        for start in range(0, len(source_examples), EXAMPLES_BATCH_SIZE):
            excerpt = "\n\n".join(source_examples[start:start + EXAMPLES_BATCH_SIZE])
            prompt = (
                "Write the documented synthesis procedures in English patent style. "
                "Keep each source example under its original label, prefixed with Source example. "
                "Keep the reported procedures, analytical data, and quantities. "
                "Do not link these examples to SDF structures or add missing information.\n\n"
                + excerpt
            )
            parts.append(self._generate(
                "EXAMPLES",
                prompt,
                self.llm.complete,
                progress_callback,
                task=f"SYNTHESIS NOTES ({start // EXAMPLES_BATCH_SIZE + 1})",
            ))
        return "\n\n" + "\n\n".join(parts)

    @staticmethod
    def _summarize_compounds(compounds: list[dict]) -> str:
        return "\n".join(json.dumps(compound, ensure_ascii=False) for compound in compounds)

    @staticmethod
    def _validate_markush(data: dict) -> None:
        for field in ("core_scaffold_name", "markush_representation", "scope_rationale"):
            value = data.get(field)
            if not isinstance(value, str) or not value.strip():
                raise YandexServiceError(f"MARKUSH. Поле {field} должно быть непустой строкой.")

        substituents = data.get("substituents")
        if not isinstance(substituents, dict) or any(
            not isinstance(groups, list)
            or not groups
            or any(not isinstance(group, str) or not group.strip() for group in groups)
            for groups in substituents.values()
        ):
            raise YandexServiceError("MARKUSH. Для каждого радикала нужен список непустых строк.")

    @staticmethod
    def build_activity_table(compounds: list[dict]) -> ActivityTable:
        matched = [
            (compound, result)
            for compound in compounds
            for result in compound["bio_activity"]
        ]
        measurements = list(dict.fromkeys(
            field for _, result in matched for field in result if field != "source_id"
        ))
        if not measurements:
            return [], []

        # Пороговые категории применяются к IC50/EC50 с явно указанными нМ.
        category_fields = {
            field for field in measurements
            if re.search(r"(?<![a-z0-9])(?:ic|ec)50(?![a-z0-9])", field, re.I)
            and re.search(r"(?<![a-z])(?:nm|нм)(?![a-z])", field, re.I)
        }
        columns = ["Compound", "Source ID"]
        for field in measurements:
            columns.append(field)
            if field in category_fields:
                columns.append(f"{field} (category)")

        rows = []
        for compound, result in matched:
            row = [str(compound["patent_id"]), str(result["source_id"])]
            for field in measurements:
                value = str(result.get(field, ""))
                row.append(value)
                if field in category_fields:
                    row.append(PatentWorkflow._activity_category(value))
            rows.append(row)
        return columns, rows

    @staticmethod
    def _activity_category(value: str) -> str:
        try:
            number = Decimal(value)
        except InvalidOperation:
            return ""
        if not number.is_finite() or number < 0:
            return ""
        if number < 100:
            return "+++"
        return "++" if number <= 1000 else "+"

    @staticmethod
    def export_to_docx(
        draft_sections: dict[str, str],
        filepath: str | BinaryIO,
        *,
        activity_table: ActivityTable | None = None,
    ) -> None:
        doc = docx.Document()
        doc.core_properties.language = "en-US"
        doc.add_heading("DRAFT INTERNATIONAL PATENT APPLICATION", level=0)
        for section, content in draft_sections.items():
            doc.add_heading(section, level=1)
            for paragraph in content.split("\n\n"):
                if paragraph.strip():
                    doc.add_paragraph(paragraph.strip())

            if section == "EXAMPLES" and activity_table and activity_table[1]:
                columns, rows = activity_table
                doc.add_heading("Experimental Results", level=2)
                table = doc.add_table(rows=1, cols=len(columns))
                table.style = "Table Grid"
                for cell, heading in zip(table.rows[0].cells, columns):
                    cell.text = heading
                for row in rows:
                    for cell, value in zip(table.add_row().cells, row):
                        cell.text = value

        doc.save(filepath)