"""Persistent chemistry cache and single-pass group preparation regressions."""

import sqlite3
from dataclasses import replace

import pytest
from rdkit import Chem

import markush_chem_cache as cache
from chem_review import StructureGroup, grouped_markush, review_group
from markush_group_state import initial_groups
from markush_reports import individual_pdf, summary_pdf
from translation_store import TranslationStore


def _compounds():
    return [dict(patent_id=f"Compound {i}", original_id=f"src{i}", smiles=smiles)
            for i, smiles in enumerate(("CCO", "CCCO", "CCN", "CCCN"), 1)]


def _groups():
    return (StructureGroup("First", ("Compound 1", "Compound 2")),
            StructureGroup("Second", ("Compound 3", "Compound 4")))


def test_one_analysis_per_group_and_restart_reuses_verified_result(tmp_path, monkeypatch):
    compounds = _compounds()
    group = _groups()[0]
    store = TranslationStore(tmp_path / "chem.sqlite3", "project A")
    calls = 0
    original = cache.analyse_group

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cache, "analyse_group", counted)
    report, overview, definitions, metrics = cache.prepare_formula_group(compounds, group, store=store)
    assert calls == 1 and not metrics["cache_hit"] and metrics["mcs_s"] >= 0
    assert report == grouped_markush(compounds, (group,))
    assert overview == review_group(compounds, group)
    assert set(report.records[0].reconstructed) == set(group.members)
    store.close()

    reopened = TranslationStore(tmp_path / "chem.sqlite3", "project A")
    monkeypatch.setattr(cache, "analyse_group", lambda *a, **k: pytest.fail("recalculation"))
    renamed = StructureGroup("Renamed", group.members)
    restored, renamed_overview, restored_definitions, metrics = cache.prepare_formula_group(
        compounds, renamed, store=reopened, mcs_timeout=60)
    assert metrics["cache_hit"] and restored == report and restored_definitions == definitions
    assert renamed_overview.group.name == "Renamed"
    assert renamed_overview.rows == overview.rows
    assert cache.chemistry_key(compounds, group) == cache.chemistry_key(compounds, renamed, timeout=60)
    reopened.close()


def test_modified_group_recalculates_only_itself_and_project_isolation(tmp_path, monkeypatch):
    compounds = _compounds()
    first, second = _groups()
    store = TranslationStore(tmp_path / "chem.sqlite3", "project A")
    cache.prepare_formula_group(compounds, first, store=store)
    cache.prepare_formula_group(compounds, second, store=store)
    calls = 0
    original = cache.analyse_group

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cache, "analyse_group", counted)
    changed = StructureGroup("Changed", ("Compound 1", "Compound 2", "Compound 3"))
    _, _, _, changed_metrics = cache.prepare_formula_group(compounds, changed, store=store)
    _, _, _, old_metrics = cache.prepare_formula_group(compounds, second, store=store)
    assert calls == 1 and not changed_metrics["cache_hit"] and old_metrics["cache_hit"]
    other = TranslationStore(tmp_path / "chem.sqlite3", "project B")
    assert cache.restore_group_result(other, cache.chemistry_key(compounds, first), first) is None
    other.close()
    store.close()


def test_algorithm_and_structure_changes_invalidate_cache(tmp_path):
    compounds = _compounds()
    group = _groups()[0]
    store = TranslationStore(tmp_path / "chem.sqlite3", "project")
    cache.prepare_formula_group(compounds, group, store=store)
    baseline = cache.chemistry_key(compounds, group)
    altered = [dict(item) for item in compounds]
    altered[0]["smiles"] = "C[C@H](O)F"
    assert cache.chemistry_key(altered, group) != baseline
    assert cache.canonical_structure("[13CH3]C[NH3+]") != cache.canonical_structure("CCN")
    previous = cache.CHEM_ALGORITHM_VERSION
    try:
        cache.CHEM_ALGORITHM_VERSION += 1
        assert cache.restore_group_result(store, cache.chemistry_key(compounds, group), group) is None
    finally:
        cache.CHEM_ALGORITHM_VERSION = previous
    store.close()


def test_corrupt_cache_is_ignored_and_rebuilt(tmp_path):
    compounds = _compounds()
    group = _groups()[0]
    store = TranslationStore(tmp_path / "chem.sqlite3", "project")
    key = cache.chemistry_key(compounds, group)
    cache.prepare_formula_group(compounds, group, store=store)
    with store._lock, store._conn:
        store._conn.execute("UPDATE chemical_results SET payload='broken' WHERE project=?",
                            ("project",))
    assert cache.restore_group_result(store, key, group) is None
    _, _, _, metrics = cache.prepare_formula_group(compounds, group, store=store)
    assert not metrics["cache_hit"]
    store.close()


def test_timeout_never_caches_partial_formula_and_other_group_survives(tmp_path, monkeypatch):
    compounds = _compounds()
    first, second = _groups()
    store = TranslationStore(tmp_path / "chem.sqlite3", "project")
    cache.prepare_formula_group(compounds, first, store=store)
    monkeypatch.setattr(cache, "analyse_group", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("MCS timeout")))
    with pytest.raises(TimeoutError, match="timeout"):
        cache.prepare_formula_group(compounds, second, store=store, mcs_timeout=5)
    assert cache.restore_group_result(store, cache.chemistry_key(compounds, second), second) is None
    assert cache.restore_group_result(store, cache.chemistry_key(compounds, first), first) is not None
    store.close()


def test_fingerprint_distance_and_grouping_unchanged_with_cache(tmp_path):
    compounds = _compounds()
    store = TranslationStore(tmp_path / "chem.sqlite3", "project")
    _, distances, first = cache.similarity_data(compounds, store)
    _, reused, second = cache.similarity_data(compounds, store)
    assert distances == reused and first["fingerprint_hits"] == 0
    assert second["fingerprint_hits"] == len(compounds) and second["distance_hit"]
    assert initial_groups(compounds).groups == initial_groups(compounds, distance_triangle=distances).groups
    assert initial_groups(compounds, "Заданное число", count=2).groups == initial_groups(
        compounds, "Заданное число", count=2, distance_triangle=distances).groups
    store.close()


def test_report_download_reuses_bytes_without_chemistry(tmp_path, monkeypatch):
    compounds = _compounds()
    store = TranslationStore(tmp_path / "chem.sqlite3", "project")
    record = cache.prepare_formula_group(compounds, _groups()[0], store=store)[0].records[0]
    first, hit = cache.cached_report_bytes(store, "pdf", (record,), lambda: individual_pdf(record))
    assert first.startswith(b"%PDF") and not hit
    second, hit = cache.cached_report_bytes(store, "pdf", (record,), lambda: pytest.fail("report rebuilt"))
    assert hit and second == first
    summary, hit = cache.cached_report_bytes(store, "summary", (record,), lambda: summary_pdf((record,)))
    assert summary.startswith(b"%PDF") and not hit
    store.close()
