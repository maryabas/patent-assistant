import logging
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import BinaryIO

from parser import normalize_label
from patent_docx import ActivityTable, export_patent_docx


logger = logging.getLogger("ai_assistant.generator")


class PatentWorkflow:
    @staticmethod
    def unify_compounds(sdf_data: list[dict], bio_data: list[dict]) -> list[dict]:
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
                "_source_properties": mol.get("properties", {}),
                "ambiguous_source_id": ambiguous_source_id,
            })

        matched_count = sum(bool(compound["bio_activity"]) for compound in unified)
        logger.info("Сопоставлено %d из %d структур с экспериментальными результатами.", matched_count, len(unified))
        return unified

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

        reported_categories = []
        for compound, result in matched:
            properties = {
                normalize_label(key): str(value)
                for key, value in compound.get("_source_properties", {}).items()
            }
            reported_categories.append({
                field: PatentWorkflow._reported_category(field, result[field], properties)
                for field in measurements if field in result
            })
        category_fields = {
            field for categories in reported_categories
            for field, category in categories.items() if category
        }
        columns = ["Compound", "Source ID"]
        for field in measurements:
            columns.append(field)
            if field in category_fields:
                columns.append(f"{field} (category)")

        rows = []
        for (compound, result), categories in zip(matched, reported_categories):
            row = [str(compound["patent_id"]), str(result["source_id"])]
            for field in measurements:
                value = str(result.get(field, ""))
                row.append(value)
                if field in category_fields:
                    row.append(categories.get(field, ""))
            rows.append(row)
        return columns, rows

    @staticmethod
    def _reported_category(field: str, value: str, properties: dict[str, str]) -> str:
        measurement, _, unit = normalize_label(field).rpartition(" ")
        if unit not in {"nm", "нм"}:
            return ""
        field_key = f"{measurement} nm"
        source_value = properties.get(field_key, "")
        category = properties.get(f"{measurement} category", "")
        if not source_value or not category:
            return ""
        value = str(value)
        try:
            measured = Decimal(value)
            exact_match = measured.is_finite() and measured == Decimal(source_value)
        except InvalidOperation:
            exact_match = value == source_value
        return category if exact_match else ""

    @staticmethod
    def export_to_docx(
        draft_sections: dict[str, str],
        filepath: str | BinaryIO,
        *,
        activity_table: ActivityTable | None = None,
        compounds: list[dict] | None = None,
        title: str = "DRAFT INTERNATIONAL PATENT APPLICATION",
        markush: dict | None = None,
        patent_data=None,
    ) -> None:
        export_patent_docx(draft_sections, filepath, activity_table=activity_table,
                           compounds=compounds, title=title, markush=markush,
                           patent_data=patent_data)
