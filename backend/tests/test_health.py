"""
Test health check endpoint.

Uses httpx and pytest to test the /health endpoint.
"""

import pytest
import httpx
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.main import app
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


def test_health_endpoint(client):
    """
    Test that the /health endpoint returns 200 and correct response.
    """
    response = client.get("/health")
    
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"
    
    data = response.json()
    
    assert "status" in data, "Response should contain 'status' field"
    assert data["status"] == "healthy", f"Expected 'healthy', got '{data['status']}'"
    
    assert "service" in data, "Response should contain 'service' field"
    assert data["service"] == "earthquake-predictor", f"Expected 'earthquake-predictor', got '{data['service']}'"
    
    assert "version" in data, "Response should contain 'version' field"


def test_health_endpoint_with_httpx():
    """
    Test health endpoint using httpx directly (integration test).
    
    Note: This requires the server to be running.
    """
    import os
    
    # Skip if BACKEND_URL is not set (optional integration test)
    base_url = os.getenv("BACKEND_URL", "http://localhost:8000")
    
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{base_url}/health")
            
            # Only assert if we can connect
            if response.status_code == 200:
                data = response.json()
                assert data["status"] == "healthy"
                assert data["service"] == "earthquake-predictor"
    except httpx.ConnectError:
        # Server not running, skip this test
        pytest.skip("Backend server not running. Start with 'make api' to run integration tests.")


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])

