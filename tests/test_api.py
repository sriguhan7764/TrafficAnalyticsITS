import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

# We cannot easily test the stream logic without a running engine, 
# but we can test the health endpoint and schema validations.

def test_health_check():
    # Since lifespan doesn't run fully in TestClient without proper setup,
    # app.state.engine might not be available or might be dummy.
    # We will mock it if it doesn't exist.
    if not hasattr(app.state, "engine"):
        class DummyEngine:
            class DummySource:
                running = True
            video_source = DummySource()
            processing_fps = 30.0
            latency_ms = 15.0
        app.state.engine = DummyEngine()
        
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "fps" in data
    assert "latency_ms" in data
    assert "uptime_seconds" in data

def test_post_zones():
    if not hasattr(app.state, "engine"):
        class DummyEngine:
            pass
        app.state.engine = DummyEngine()
        
    zones_payload = [
        {
            "id": "zone_1",
            "name": "Test Zone",
            "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]
        }
    ]
    
    # We mock the zone manager update
    response = client.post("/config/zones", json=zones_payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"
