"""Local, project-scoped storage for verified translations and draft checkpoints."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from threading import RLock


STORE_VERSION = 1
CHEM_STORE_VERSION = 1


def default_store_path() -> Path:
    if override := os.getenv("CHEMRAR_TRANSLATION_STORE"):
        return Path(override)
    base = os.getenv("LOCALAPPDATA")
    if base:
        return Path(base) / "ChemRar" / "translation_cache.sqlite3"
    return Path.home() / ".local" / "share" / "ChemRar" / "translation_cache.sqlite3"


def stable_hash(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return sha256(encoded).hexdigest()


class TranslationStore:
    def __init__(self, path: Path, project: str):
        if not project:
            raise ValueError("Project identity is required for local storage")
        self.path = Path(path)
        self.project = project
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        with self._conn:
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.execute("CREATE TABLE IF NOT EXISTS translations ("
                               "project TEXT NOT NULL, cache_key TEXT NOT NULL, translated TEXT NOT NULL, "
                               "PRIMARY KEY(project, cache_key))")
            self._conn.execute("CREATE TABLE IF NOT EXISTS checkpoints ("
                               "project TEXT NOT NULL, signature TEXT NOT NULL, payload TEXT NOT NULL, "
                               "PRIMARY KEY(project, signature))")
            self._conn.execute("CREATE TABLE IF NOT EXISTS chemical_results ("
                               "project TEXT NOT NULL, cache_key TEXT NOT NULL, payload TEXT NOT NULL, "
                               "PRIMARY KEY(project, cache_key))")
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.chemical_hits = 0
        self.chemical_misses = 0

    def _key(self, source: str, context: object) -> str:
        return stable_hash((STORE_VERSION, source, context))

    def get(self, source: str, context: object) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT translated FROM translations WHERE project=? AND cache_key=?",
                (self.project, self._key(source, context)),
            ).fetchone()
            if row:
                self.hits += 1
                return row[0]
            self.misses += 1
            return None

    def put(self, source: str, context: object, translated: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO translations VALUES (?, ?, ?)",
                               (self.project, self._key(source, context), translated))
            self.writes += 1

    def reject_hit(self) -> None:
        with self._lock:
            self.hits -= 1
            self.misses += 1

    def save_checkpoint(self, signature: str, payload: dict) -> None:
        encoded = json.dumps({"version": STORE_VERSION, "data": payload}, ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?)",
                               (self.project, signature, encoded))

    def load_checkpoint(self, signature: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM checkpoints WHERE project=? AND signature=?",
                                     (self.project, signature)).fetchone()
        if not row:
            return None
        try:
            parsed = json.loads(row[0])
        except (TypeError, ValueError):
            return None
        return parsed.get("data") if parsed.get("version") == STORE_VERSION else None

    def clear_project(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM translations WHERE project=?", (self.project,))
            self._conn.execute("DELETE FROM checkpoints WHERE project=?", (self.project,))
            self._conn.execute("DELETE FROM chemical_results WHERE project=?", (self.project,))

    def get_chemical(self, key: object) -> object | None:
        digest = stable_hash((CHEM_STORE_VERSION, key))
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT payload FROM chemical_results WHERE project=? AND cache_key=?",
                    (self.project, digest),
                ).fetchone()
        except sqlite3.Error:
            self.chemical_misses += 1
            return None
        if row is None:
            self.chemical_misses += 1
            return None
        try:
            envelope = json.loads(row[0])
            payload = envelope["data"]
            canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if (envelope.get("version") != CHEM_STORE_VERSION or
                    envelope.get("checksum") != sha256(canonical.encode("utf-8")).hexdigest()):
                raise ValueError("Invalid chemical cache checksum")
        except (TypeError, ValueError, KeyError):
            self.chemical_misses += 1
            return None
        self.chemical_hits += 1
        return payload

    def put_chemical(self, key: object, payload: object) -> None:
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        envelope = {"version": CHEM_STORE_VERSION,
                    "checksum": sha256(canonical.encode("utf-8")).hexdigest(), "data": payload}
        digest = stable_hash((CHEM_STORE_VERSION, key))
        try:
            with self._lock, self._conn:
                self._conn.execute("INSERT OR REPLACE INTO chemical_results VALUES (?, ?, ?)",
                                   (self.project, digest, json.dumps(envelope, ensure_ascii=False)))
        except sqlite3.Error:
            return

    def close(self) -> None:
        with self._lock:
            self._conn.close()
