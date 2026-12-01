import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client(model_path):
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "healthy" and r.json()["model_loaded"] is True


def test_valid_prediction(client, valid_customer):
    r = client.post("/predict", json=valid_customer)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1) and 0 <= body["subscription_probability"] <= 1
    assert body["priority_tier"] in ("High", "Medium", "Low") and body["recommendation"]
    assert (body["prediction"] == 1) == (body["subscription_probability"] >= body["decision_threshold"])


def test_multiple_requests_are_consistent(client, valid_customer):
    probs = {client.post("/predict", json=valid_customer).json()["subscription_probability"] for _ in range(5)}
    assert len(probs) == 1


def test_missing_fields_rejected(client, valid_customer):
    bad = {k: v for k, v in valid_customer.items() if k not in ("age", "job")}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert {e["field"] for e in r.json()["errors"]} == {"age", "job"}


@pytest.mark.parametrize("field,value", [("age", "abc"), ("age", 5), ("job", "astronaut"), ("month", "xyz"),
                                         ("balance", "rich"), ("day", 40), ("campaign", 0)])
def test_invalid_values_rejected(client, valid_customer, field, value):
    r = client.post("/predict", json={**valid_customer, field: value})
    assert r.status_code == 422 and r.json()["errors"][0]["field"] == field


def test_duration_rejected_as_leakage(client, valid_customer):
    r = client.post("/predict", json={**valid_customer, "duration": 300})
    assert r.status_code == 422


def test_inconsistent_pdays_previous_rejected(client, valid_customer):
    assert client.post("/predict", json={**valid_customer, "pdays": 100, "previous": 0}).status_code == 422


def test_empty_and_malformed_body(client):
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", content="not json", headers={"Content-Type": "application/json"}).status_code == 422
