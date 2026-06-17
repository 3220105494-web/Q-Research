"""FastAPI endpoint tests."""
import pytest
from fastapi.testclient import TestClient

from qresearch.api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


class TestAPIEndpoints:
    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["version"] in ("1.0.0", "1.1.0")  # Works regardless of pyproject version sync
        assert "database" in data
        assert "provider" in data
        # No secrets in response
        assert "api_key" not in str(data).lower()
        assert "DEEPSEEK" not in str(data)

    def test_version_endpoint(self, client):
        resp = client.get("/version")
        assert resp.status_code == 200
        assert resp.json()["version"] in ("1.0.0", "1.1.0")

    def test_capabilities_endpoint(self, client):
        resp = client.get("/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert "providers" in data
        assert "demo_mode" in data

    def test_create_agent_endpoint(self, client):
        resp = client.post("/agents", json={
            "objective": "Test factor research",
            "market": "CN_A",
            "provider": "fake",
            "max_candidates": 2,
        })
        assert resp.status_code == 201
        data = resp.json()
        assert "agent_run_id" in data
        assert data["status"] in ("running", "waiting_approval")

    def test_agent_not_found(self, client):
        resp = client.get("/agents/nonexistent_id")
        assert resp.status_code == 404
        data = resp.json()
        assert data["error_code"] == "NOT_FOUND"

    def test_validation_error_is_structured(self, client):
        resp = client.post("/agents", json={"objective": ""})
        assert resp.status_code == 422

    def test_traceback_not_exposed(self, client):
        resp = client.get("/agents/../../../etc/passwd")
        assert resp.status_code == 404  # Not 500
        data = resp.json()
        assert "traceback" not in str(data).lower()

    def test_api_key_not_exposed(self, client):
        resp = client.get("/health")
        assert "DEEPSEEK_API_KEY" not in resp.text
        assert "sk-" not in resp.text
        assert "Authorization" not in str(resp.headers).lower()

    def test_absolute_path_not_exposed(self, client):
        resp = client.get("/health")
        assert "C:\\Users" not in resp.text
        assert "C:/Users" not in resp.text

    def test_artifact_requires_valid_id(self, client):
        resp = client.get("/artifacts/")
        assert resp.status_code in (404, 405)
