"""Versioned, project-local JSON cache for verified Markush calculations.

The cache stores data and PNG/PDF bytes, never Python objects or executable
pickles.  Its keys omit display names and include the ordered chemical inputs.
"""

from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from chem_markush_engine import (MCS_MAX_MATCHES, MORGAN_FP_SIZE, MORGAN_RADIUS,
                                 MCS_TIMEOUT, analyse_group, substituent_definition_entries)
from chem_review import (GroupReview, GroupedMarkush, MarkushFormulaRecord,
                         StructureGroup, grouped_markush, review_group)


CHEM_ALGORITHM_VERSION = 5
CHEM_VALIDATION_VERSION = 3
REPORT_LAYOUT_VERSION = 1


def canonical_structure(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES in chemical cache input.")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def chemistry_key(compounds, group, kind="group", *, timeout=MCS_TIMEOUT):
    by_id = {item["patent_id"]: item for item in compounds}
    # A completed exhaustive MCS result is independent of the time budget.
    # Timed-out results are never written, so a larger retry reuses successes.
    return ("formula", CHEM_ALGORITHM_VERSION, CHEM_VALIDATION_VERSION,
            rdBase.rdkitVersion, MCS_MAX_MATCHES, kind,
            tuple((identifier, canonical_structure(by_id[identifier]["smiles"]))
                  for identifier in group.members))


def grouping_key(compounds, mode, count, threshold):
    return ("grouping", CHEM_ALGORITHM_VERSION, rdBase.rdkitVersion,
            MORGAN_RADIUS, MORGAN_FP_SIZE, mode, count if mode == "Заданное число" else None,
            threshold if mode == "Автоматическая" else None,
            tuple((item["patent_id"], canonical_structure(item["smiles"])) for item in compounds))


def _encode(value):
    if isinstance(value, bytes):
        return {"__bytes__": b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    return value


def _decode(value):
    if isinstance(value, dict):
        if set(value) == {"__bytes__"}:
            return b64decode(value["__bytes__"], validate=True)
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(_decode(item) for item in value)
    return value


def cache_group_result(store, key, report, overview, definitions):
    if store is None:
        return
    payload = {"report": _encode(asdict(report)), "overview": _encode(asdict(overview)),
               "definitions": list(definitions)}
    store.put_chemical(key, payload)


def restore_group_result(store, key, group, compounds=()):
    if store is None or (payload := store.get_chemical(key)) is None:
        return None
    try:
        raw_report = _decode(payload["report"])
        raw_overview = _decode(payload["overview"])
        report = GroupedMarkush(
            tuple(raw_report["formulas"]), tuple(raw_report["formula_images"]),
            tuple(MarkushFormulaRecord(**record) for record in raw_report["records"]),
        )
        by_id = {item["patent_id"]: item for item in compounds}
        rows = tuple((row[0], str(by_id[row[0]].get("original_id", row[0])), *row[2:])
                     if row[0] in by_id else row for row in raw_overview["rows"])
        overview = GroupReview(
            group, raw_overview["atoms"], raw_overview["bonds"], raw_overview["smarts"],
            raw_overview["columns"], rows, raw_overview["reconstructed"],
            raw_overview["positions"], raw_overview["ambiguity"], raw_overview["image"],
        )
        definitions = tuple(payload["definitions"])
        record, = report.records
        expected_identifier = sha256(repr((record.kind, group.members,
                                           record.core_smarts, record.observations))
                                     .encode("utf-8")).hexdigest()[:16]
        if (len(report.formulas) != 1 or len(report.formula_images) != 1 or
                report.formula_images[0] != record.image or record.compound_ids != group.members or
                set(record.reconstructed) != set(group.members) or
                set(overview.reconstructed) != set(group.members) or
                {row[0] for row in report.formulas[0]["rows"]} != set(group.members) or
                record.identifier != expected_identifier or
                record.user_confirmed or not record.verified or
                not record.image.startswith(b"\x89PNG") or not overview.image.startswith(b"\x89PNG")):
            return None
        return report, overview, definitions
    except (ValueError, KeyError, TypeError, IndexError, UnicodeError, Base64Error):
        return None


def prepare_formula_group(compounds, group, kind="group", *, store=None, mcs_timeout=MCS_TIMEOUT):
    """Calculate one group once, or restore its fully verified result."""
    started = perf_counter()
    key = chemistry_key(compounds, group, kind, timeout=mcs_timeout)
    if cached := restore_group_result(store, key, group, compounds):
        return (*cached, {"cache_hit": True, "total_s": perf_counter() - started})
    selected = {item["patent_id"]: item for item in compounds}
    molecules = [Chem.MolFromSmiles(selected[member]["smiles"]) for member in group.members]
    if any(molecule is None for molecule in molecules):
        raise ValueError("A group contains invalid SMILES.")
    timings = {}
    analysis = analyse_group(molecules, list(group.members), list(range(len(molecules))),
                             mcs_timeout=mcs_timeout, timings=timings)
    report = grouped_markush(compounds, (group,), formula_kind=kind,
                             analyses={group.members: analysis}, timings=timings)
    overview = review_group(compounds, group, analysis=analysis, timings=timings)
    if set(overview.reconstructed) != set(group.members):
        raise ValueError(f"{group.name}: exact reconstruction failed for at least one compound.")
    definitions = substituent_definition_entries(analysis)
    cache_group_result(store, key, report, overview, definitions)
    return report, overview, definitions, {"cache_hit": False,
                                           "total_s": perf_counter() - started, **timings}


def similarity_data(compounds, store=None):
    """Return reusable Morgan fingerprints and Tanimoto triangle.

    On small sets, SQLite lookup can cost more than recomputing the distances;
    the separate formula cache supplies the material runtime gain.
    """
    structures = tuple((item["patent_id"], canonical_structure(item["smiles"])) for item in compounds)
    started = perf_counter()
    fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_FP_SIZE)
    fingerprints = []
    fp_hits = 0
    for _, smiles in structures:
        key = ("morgan", CHEM_ALGORITHM_VERSION, rdBase.rdkitVersion,
               MORGAN_RADIUS, MORGAN_FP_SIZE, smiles)
        bits = store.get_chemical(key) if store else None
        if isinstance(bits, str) and len(bits) == MORGAN_FP_SIZE and set(bits) <= {"0", "1"}:
            fingerprints.append(DataStructs.CreateFromBitString(bits))
            fp_hits += 1
        else:
            fingerprint = fp_generator.GetFingerprint(Chem.MolFromSmiles(smiles))
            fingerprints.append(fingerprint)
            if store:
                store.put_chemical(key, fingerprint.ToBitString())
    fingerprint_s = perf_counter() - started
    started = perf_counter()
    matrix_key = ("tanimoto", CHEM_ALGORITHM_VERSION, rdBase.rdkitVersion,
                  MORGAN_RADIUS, MORGAN_FP_SIZE, structures)
    distances = store.get_chemical(matrix_key) if store else None
    expected = len(structures) * (len(structures) - 1) // 2
    matrix_hit = (isinstance(distances, list) and len(distances) == expected and
                  all(isinstance(item, (float, int)) and 0 <= item <= 1 for item in distances))
    if not matrix_hit:
        distances = [1.0 - DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
                     for i in range(1, len(fingerprints)) for j in range(i)]
        if store:
            store.put_chemical(matrix_key, distances)
    return fingerprints, distances, {"fingerprint_hits": fp_hits, "distance_hit": matrix_hit,
                                     "fingerprint_s": fingerprint_s,
                                     "similarity_s": perf_counter() - started}


def cached_report_bytes(store, kind, records, create):
    key = ("report", REPORT_LAYOUT_VERSION, kind,
           tuple((record.identifier, record.name, record.user_confirmed,
                  record.group_name) for record in records))
    if store is not None:
        encoded = store.get_chemical(key)
        if isinstance(encoded, str):
            try:
                result = b64decode(encoded, validate=True)
                if result.startswith(b"%PDF") or kind == "txt":
                    return result, True
            except (ValueError, Base64Error):
                pass
    result = create()
    if store is not None:
        store.put_chemical(key, b64encode(result).decode("ascii"))
    return result, False
