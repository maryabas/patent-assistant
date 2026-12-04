from __future__ import annotations

import re

from patent_data import (
    INTERNAL_FIELD_PATTERN,
    PatentData,
    ValidationIssue,
    ValidationReport,
    unsupported_disclaimers,
)
from patent_diagnostics import analyze_section_overlap


COMPOUND_ID = re.compile(r"Compound (\d+)\Z")


def _issue(severity, code, message, section=None, source_ref=None):
    return ValidationIssue(severity, code, message, section, source_ref)


def build_validation(data: PatentData, sections: dict[str, str] | None = None, *, complete: bool = False) -> ValidationReport:
    issues = []
    in_scope = data.in_scope()
    measurements = [item for assay in data.assays for item in assay.measurements]
    _, table_rows = data.activity_table

    issues.extend(_validate_data(data, in_scope, measurements))
    records = tuple(getattr(data.markush, "records", ()))
    if records:
        from patent_formula_integration import confirmed_records, validate_references
        try:
            confirmed_records(data.markush, data.compounds)
            if sections and complete:
                validate_references(records, sections)
        except ValueError as error:
            issues.append(_issue("error", "markush_inconsistency", str(error)))
    if sections:
        issues.extend(_validate_sections(data, sections))

    if complete:
        required = ("SUMMARY", "DETAILED DESCRIPTION", "EXAMPLES", "CLAIMS")
        if data.disclosure_guard is not None:
            required = ("TECHNICAL FIELD", "BACKGROUND", *required)
        for section in required:
            if not (sections or {}).get(section, "").strip():
                if section == "EXAMPLES" and table_rows:
                    continue
                issues.append(_issue("error", "missing_required_section",
                                     f"The draft lacks content for {section}.", section=section))

    evidence = data.markush_evidence or {}
    stats = {
        "structures": len(data.compounds),
        "in_scope": len(in_scope),
        "assays": len(data.assays),
        "measurements": len(measurements),
        "table_rows": len(table_rows),
        "targets": len(data.targets),
        "synthesis_note_chunks": len(data.synthesis_notes),
        "biology_note_chunks": len(data.biology_notes),
        "excluded_structures": len(data.compounds) - len(in_scope),
        "observed_combinations": evidence.get("observed_combination_count", 0),
        "covered_structures": len(evidence.get("covered_compounds") or ()),
    }
    return ValidationReport(tuple(issues), stats)


def _validate_data(data: PatentData, in_scope, measurements) -> list[ValidationIssue]:
    issues = []
    table_columns, table_rows = data.activity_table
    if not data.compounds:
        issues.append(_issue("error", "no_structures", "No structures were loaded."))
        return issues
    if not in_scope:
        issues.append(_issue("error", "empty_scope", "The selected Markush scope covers no structures."))
    if not data.assays:
        issues.append(_issue(
            "warning", "no_activity",
            "No experimental measurements are available for the structures in scope.",
            source_ref="activity table",
        ))

    identifiers = set()
    for compound in data.compounds:
        match = COMPOUND_ID.fullmatch(compound.patent_id)
        if not match:
            issues.append(_issue(
                "error", "bad_compound_id",
                f"Unexpected compound identifier: {compound.patent_id}.",
            ))
        elif compound.patent_id in identifiers:
            issues.append(_issue(
                "error", "duplicate_compound_id",
                f"Duplicate compound identifier: {compound.patent_id}.",
            ))
        identifiers.add(compound.patent_id)
        if compound.ambiguous_source_id:
            issues.append(_issue(
                "warning", "ambiguous_source_id",
                f"Source identifier {compound.source_id} is duplicated; measurements were not matched.",
                source_ref=compound.patent_id,
            ))

    in_scope_ids = {compound.patent_id for compound in in_scope}
    for assay in data.assays:
        if not assay.target:
            issues.append(_issue(
                "warning", "missing_target",
                f"The assay label {assay.label or assay.parameter} does not name a target.",
                source_ref="activity table",
            ))
        if not assay.measurements:
            issues.append(_issue(
                "error", "empty_assay",
                f"The assay {assay.label} has no measurements.",
            ))
        for measurement in assay.measurements:
            if measurement.compound_id not in in_scope_ids:
                issues.append(_issue(
                    "error", "out_of_scope_measurement",
                    f"A measurement for {measurement.compound_id} is outside the selected scope.",
                    source_ref=measurement.source_column,
                ))
            if not measurement.value.strip() and not measurement.category:
                issues.append(_issue(
                    "error", "empty_measurement",
                    f"An empty value is assigned to {measurement.compound_id} for {assay.label}.",
                ))

    if data.assays and (not table_columns or not table_rows):
        issues.append(_issue(
            "error", "missing_activity_table",
            "Assay data exist, but the export activity table is empty.",
            source_ref="activity table",
        ))
    if table_rows and len(table_rows) > len(in_scope):
        issues.append(_issue(
            "warning", "table_scope_mismatch",
            f"The activity table has {len(table_rows)} rows for {len(in_scope)} structures in scope.",
            source_ref="activity table",
        ))
    for row in table_rows:
        if not row or not COMPOUND_ID.fullmatch(str(row[0])):
            issues.append(_issue(
                "error", "bad_table_identifier",
                "Every activity table row must start with a Compound identifier.",
                source_ref="activity table",
            ))
            break

    if data.compounds and not data.targets:
        issues.append(_issue(
            "warning", "missing_targets",
            "No assay target could be determined from the supplied measurements.",
        ))
    if data.scope_variant == "expanded" and data.markush_evidence:
        combinations = data.markush_evidence.get("scope_combination_count")
        observed = data.markush_evidence.get("observed_combination_count")
        if combinations and observed and combinations > observed:
            issues.append(_issue(
                "info", "formal_combinations",
                f"The expanded scope contains {combinations} formal combinations; "
                f"only {observed} have a source example.",
            ))
    excluded = [compound.patent_id for compound in data.compounds if not compound.in_markush_scope]
    if excluded:
        issues.append(_issue(
            "info", "excluded_structures",
            f"Excluded from the draft and export: {', '.join(excluded)}.",
        ))
    if data.synthesis_notes and not any(chunk.linked for chunk in data.synthesis_notes):
        issues.append(_issue(
            "warning", "unlinked_synthesis_notes",
            "Synthesis notes could not be linked to source compound identifiers.",
            section="EXAMPLES",
        ))
    return issues


def _validate_sections(data: PatentData, sections: dict[str, str]) -> list[ValidationIssue]:
    issues = []
    if "FRONT MATTER" in sections:
        issues.append(_issue(
            "error", "unsplit_front_matter",
            "The combined front matter must be split into TECHNICAL FIELD and BACKGROUND.",
        ))
    overlap = analyze_section_overlap(sections)
    if overlap.repeated_fragments:
        issues.append(_issue(
            "warning", "repeated_front_sections",
            f"{overlap.repeated_fragments} repeated text fragment(s) across: "
            + ", ".join(overlap.repeated_sections) + ".",
        ))
    for section in ("TECHNICAL FIELD", "SUMMARY"):
        text = sections.get(section, "")
        if unsupported_disclaimers(text, data):
            issues.append(_issue(
                "error", "unsupported_disclaimer",
                "The section states that the supplied target or activity data are missing.",
                section=section,
            ))

    detailed = sections.get("DETAILED DESCRIPTION", "")
    leaked = INTERNAL_FIELD_PATTERN.findall(detailed)
    if leaked:
        issues.append(_issue(
            "error", "internal_field_leak",
            "The Detailed Description contains internal Markush field names: "
            + ", ".join(dict.fromkeys(leaked)) + ".",
            section="DETAILED DESCRIPTION",
        ))

    summary = sections.get("SUMMARY", "")
    technical = sections.get("TECHNICAL FIELD", "")
    if data.assays:
        missing_targets = [
            assay.target or assay.label for assay in data.assays
            if not _mentions(summary, assay.target or assay.label)
        ]
        if summary and missing_targets:
            issues.append(_issue(
                "error", "summary_missing_activity",
                "The Summary does not mention the supplied assay data: "
                + ", ".join(missing_targets) + ".",
                section="SUMMARY",
            ))
        if detailed and not any(_mentions(detailed, assay.target or assay.label) for assay in data.assays):
            issues.append(_issue(
                "warning", "detailed_missing_activity",
                "The Detailed Description does not mention the supplied assay data.",
                section="DETAILED DESCRIPTION",
            ))
    from patent_claims import parse_claims_text

    if claims := sections.get("CLAIMS"):
        try:
            parse_claims_text(claims)
        except ValueError as error:
            issues.append(_issue("error", "claims_numbering", str(error), "CLAIMS"))
        scoped_ids = {compound.patent_id for compound in data.in_scope()}
        unknown = set(re.findall(r"\bCompound\s+\d+\b", claims)) - scoped_ids
        if unknown:
            issues.append(_issue("error", "claim_unknown_compound",
                                 "Claims refer to a structure outside the reviewed scope: "
                                 + ", ".join(sorted(unknown)), "CLAIMS"))
        if data.markush is not None:
            formulas = data.markush_evidence.get("formulas") or ({"name": "Formula (I)"},)
            missing = [formula["name"] for formula in formulas if formula["name"] not in claims]
            if missing:
                issues.append(_issue("error", "claim_missing_formula",
                                     "Claims lack the reviewed " + ", ".join(missing) + ".", "CLAIMS"))

    for target in data.targets:
        if technical and _mentions(technical, target) is False:
            issues.append(_issue(
                "warning", "technical_field_missing_target",
                f"The Technical Field does not mention the target {target}.",
                section="TECHNICAL FIELD",
            ))
    return issues


def _mentions(text: str, value: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.IGNORECASE))
