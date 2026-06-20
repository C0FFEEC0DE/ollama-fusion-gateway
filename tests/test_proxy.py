"""Tests for OpenAI-compatible proxy endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ollama_fusion_gateway.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_list_models_no_ollama_connection(client: TestClient) -> None:
    # Without real Ollama Cloud this will fail with 502, which is expected.
    response = client.get("/v1/models")
    # Gateway may fail to reach Ollama; accept either 502 or success.
    assert response.status_code in (200, 502)


def test_fusion_presets(client: TestClient) -> None:
    response = client.get("/v1/fusion/presets")
    assert response.status_code == 200
    data = response.json()
    assert "data" in data
