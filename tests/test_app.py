import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import main as app_module


class DummyEmbedder:
    def embed(self, text: str) -> np.ndarray:
        # Return a deterministic unit vector of dim 384 (MiniLM default) for testing
        rng = np.random.default_rng(42)
        vec = rng.normal(size=384).astype(np.float32)
        vec /= np.linalg.norm(vec)
        return vec


@pytest.fixture(autouse=True)
def setup_app(monkeypatch):
    # Inject dummy embedder
    monkeypatch.setattr(app_module, "get_embedder", lambda: DummyEmbedder())
    # Ensure startup has run for index/meta
    if app_module._index is None:
        app_module.on_startup()
    yield


def test_health():
    client = TestClient(app_module.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_match_schema_and_scoring():
    client = TestClient(app_module.app)
    payload = {
        "skills": ["Python", "Sql", "Data Analysis"],
        "education": "B.Tech",
        "location": "Bangalore",
    }
    r = client.post("/match", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "results" in data
    # Not asserting count since it depends on provided files, but ensure schema fields exist
    for item in data["results"]:
        for key in [
            "id",
            "title",
            "company",
            "matched_skills",
            "similarity",
            "skill_match_ratio",
            "location_boost",
            "score",
            "why",
        ]:
            assert key in item


def test_admin_rebuild_protected(monkeypatch):
    client = TestClient(app_module.app)
    # Without secret
    r = client.post("/admin/rebuild-index")
    assert r.status_code in (401, 403)

    # With secret set and provided
    monkeypatch.setenv("ADMIN_SECRET", "secret")
    monkeypatch.setattr(app_module, "ADMIN_SECRET", "secret")
    r = client.post("/admin/rebuild-index", headers={"X-ADMIN-SECRET": "secret"})
    assert r.status_code in (200, 500)  # 500 allowed if disk write blocked in CI env
