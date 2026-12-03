import logging
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import BinaryIO

from rdkit import Chem, rdBase

from parser import normalize_label, normalize_source_id
from patent_docx import ActivityTable, export_patent_docx


logger = logging.getLogger("ai_assistant.generator")


class PatentWorkflow:
    @staticmethod
    def unify_compounds(sdf_data: list[dict], bio_data: list[dict]) -> list[dict]:
        by_id = defaultdict(list)
        by_structure = defaultdict(list)
        for index, structure in enumerate(sdf_data):
            by_id[normalize_source_id(structure["source_id"])].append(index)
            by_structure[structure["smiles"]].append(index)

        matches = defaultdict(list)
        rejected = []
        for row in bio_data:
            source_id = normalize_source_id(row["source_id"])
            ids = by_id.get(source_id, [])
            raw_smiles = next((str(value) for key, value in row.items()
                               if normalize_label(key) in {"smiles", "canonical smiles"}), "")
            structure_ids = []
            if raw_smiles:
                with rdBase.BlockLogs():
                    molecule = Chem.MolFromSmiles(raw_smiles)
                if molecule is not None:
                    structure_ids = by_structure.get(Chem.MolToSmiles(molecule), [])
            candidates = ([item for item in ids if item in structure_ids] if ids and raw_smiles
                          else (structure_ids if raw_smiles else ids))
            if len(candidates) != 1:
                rejected.append(str(row["source_id"]))
                continue
            index = candidates[0]
            # The structural match is an explicit alias, not a row-position match.
            matches[index].append(row)

        unified = []
        for idx, mol in enumerate(sdf_data, start=1):
            source_id = mol["source_id"]
            ambiguous_source_id = len(by_id[normalize_source_id(source_id)]) > 1
            matched_rows = matches[idx - 1]
            unified.append({
                "patent_id": f"Compound {idx}",
                "original_id": source_id,
                "smiles": mol["smiles"],
                "mw": mol["mw"],
                "formula": mol["formula"],
                "bio_activity": matched_rows,
                "_source_properties": mol.get("properties", {}),
                "recovered_from_smiles": mol.get("recovered_from_smiles", False),
                "ambiguous_source_id": ambiguous_source_id,
            })

        if rejected:
            logger.warning("Несопоставленных строк результатов: %d.", len(rejected))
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
        from patent_data import CATEGORY_SUFFIX, parse_assay_label

        fields = list(dict.fromkeys(field for _, result in matched for field in result if field != "source_id"))
        # Keep ancillary result notes, while keeping structural identifiers and
        # derived whole-row indicators out of the assay columns.
        metadata = {"smiles", "canonical smiles", "name", "formula", "molecular formula",
                    "mw", "mw calc", "clog p", "example", "пример", "internal id", "номер"}
        measurements = [
            field for field in fields
            if not field.endswith(CATEGORY_SUFFIX) and normalize_label(field) not in metadata
            and not (parse_assay_label(field).parameter and not parse_assay_label(field).unit
                     and re.search(r"[<>=≤≥]", field))
        ]
        if not measurements:
            return [], []

        reported_categories = []
        for compound, result in matched:
            properties = {
                normalize_label(key): str(value)
                for key, value in compound.get("_source_properties", {}).items()
            }
            reported_categories.append({
                field: str(result.get(f"{field}{CATEGORY_SUFFIX}", "")) or
                PatentWorkflow._reported_category(field, result.get(field, ""), properties)
                for field in measurements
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
        english_only: bool = True,
    ) -> None:
        export_patent_docx(draft_sections, filepath, activity_table=activity_table,
                           compounds=compounds, title=title, markush=markush,
                           patent_data=patent_data, english_only=english_only)
