import pytest
from fastapi.testclient import TestClient

from siftai import api
from tools.security import check_public_url


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.1/", "file:///etc/passwd", "ftp://example.com/",
])
def test_ssrf_blocked(url):
    with pytest.raises(ValueError):
        check_public_url(url)


def test_auth_required_when_key_set(monkeypatch):
    monkeypatch.setenv("SIFTAI_API_KEY", "secret")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    c = TestClient(api.app)
    assert c.post("/api/research", json={"question": "what is rag"}).status_code == 401
    assert c.get("/api/research/nope", headers={"X-API-Key": "secret"}).status_code == 404
