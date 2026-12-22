from collections.abc import Iterator

import pandas as pd
import pytest
from conftest import make_toolbox
from fastapi.testclient import TestClient

from app import api


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    api.toolbox.cache_clear()
    yield TestClient(api.app)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_without_data_files(client: TestClient, monkeypatch: pytest.MonkeyPatch,
                                tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    resp = client.post("/ask", json={"question": "Forecast FOODS_3_090 at CA_1"})
    assert resp.status_code == 503
    assert "make pipeline" in resp.json()["detail"]


def test_ask_rejects_empty_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_answers_offline(client: TestClient, monkeypatch: pytest.MonkeyPatch,
                             sample: pd.DataFrame) -> None:
    box = make_toolbox(sample)
    monkeypatch.setattr(api, "toolbox", lambda: box)
    resp = client.post("/ask", json={"question": "Forecast FOODS_3_090 at TX_1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["tool"] == "get_forecast" and body["outputs"][0]["total_units"] == 35.0
