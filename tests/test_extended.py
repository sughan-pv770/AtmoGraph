"""Extended integration tests for rerouting, scenarios, CSV export, and NLP endpoints."""
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_preset_scenarios_endpoint():
    res = client.get("/api/scenarios")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    assert len(data) >= 4
    assert "headline" in data[0]


def test_nlp_analyze_and_predict_end_to_end():
    nlp_res = client.post(
        "/api/nlp/analyze",
        json={"text": "Dockworkers strike at Port of Rotterdam", "apply_to_graph": False},
    )
    assert nlp_res.status_code == 200
    body = nlp_res.json()
    assert "Rotterdam" in body["matched"]["ports"]
    assert len(body["seeds"]) >= 1

    pred_res = client.post("/api/predict/ripple", json={"seeds": body["seeds"]})
    assert pred_res.status_code == 200
    pred = pred_res.json()
    assert pred["summary"]["total_affected"] >= 1


def test_reroute_mitigation_and_csv_export():
    seed_id = "PORT-005"
    reroute_res = client.post(
        "/api/mitigate/reroute",
        json={"disrupted_ids": [seed_id], "predicted_delays": {seed_id: 24.0}},
    )
    assert reroute_res.status_code == 200
    rr = reroute_res.json()
    assert rr["disrupted_count"] == 1
    assert isinstance(rr["recommendations"], list)

    csv_res = client.post(
        "/api/export/report",
        json={"seeds": {seed_id: 0.9}, "horizon_days": 90},
    )
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert "Node ID,Entity Name" in csv_res.text
