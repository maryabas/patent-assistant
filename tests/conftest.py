import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def isolate_translation_store(monkeypatch):
    """Keep local translation/checkpoint storage out of the developer's real cache."""
    with tempfile.TemporaryDirectory(prefix="chemrar-store-", ignore_cleanup_errors=True) as folder:
        monkeypatch.setenv("CHEMRAR_TRANSLATION_STORE", os.path.join(folder, "translation_cache.sqlite3"))
        yield
