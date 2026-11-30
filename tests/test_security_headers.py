"""Security-header unit tests."""

import pytest
from flask import Flask, jsonify
from app.security import install_security_headers


@pytest.fixture
def secured_client():
    app = Flask(__name__)
    app.config["TESTING"] = True

    install_security_headers(app)

    @app.get("/")
    def index():
        return "<h1>MediPredict AI</h1>"

    @app.get("/api/example")
    def example():
        return jsonify(ok=True)

    return app.test_client()


def test_mime_sniffing_protection(secured_client):
    response = secured_client.get("/")
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_clickjacking_protection(secured_client):
    response = secured_client.get("/")
    assert response.headers["X-Frame-Options"] == "DENY"


def test_referrer_privacy(secured_client):
    response = secured_client.get("/")
    assert response.headers["Referrer-Policy"] == "no-referrer"


def test_browser_permissions(secured_client):
    response = secured_client.get("/")
    policy = response.headers["Permissions-Policy"]
    assert "camera=()" in policy
    assert "microphone=()" in policy
    assert "geolocation=()" in policy


def test_api_cache_protection(secured_client):
    response = secured_client.get("/api/example")
    assert "no-store" in response.headers["Cache-Control"]
    assert response.get_json()["ok"] is True


def test_html_cache_protection(secured_client):
    response = secured_client.get("/")
    assert "no-store" in response.headers["Cache-Control"]


def test_error_response_headers(secured_client):
    response = secured_client.get("/missing")
    assert response.status_code == 404
    assert response.headers["X-Frame-Options"] == "DENY"


def test_security_preserves_response(secured_client):
    response = secured_client.get("/")
    assert response.status_code == 200
    assert b"MediPredict AI" in response.data
