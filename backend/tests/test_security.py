from app.config import Settings, get_settings


def test_protected_endpoint_rejects_missing_or_wrong_api_key_when_configured(client):
    from app.main import app

    app.dependency_overrides[get_settings] = lambda: Settings(api_key="expected-secret")
    try:
        no_key_response = client.post("/query", json={"question": "test"})
        assert no_key_response.status_code == 401

        wrong_key_response = client.post("/query", json={"question": "test"}, headers={"X-API-Key": "wrong"})
        assert wrong_key_response.status_code == 401

        correct_key_response = client.post(
            "/query", json={"question": "test"}, headers={"X-API-Key": "expected-secret"}
        )
        assert correct_key_response.status_code == 200
    finally:
        del app.dependency_overrides[get_settings]


def test_health_check_never_requires_api_key(client):
    from app.main import app

    app.dependency_overrides[get_settings] = lambda: Settings(api_key="expected-secret")
    try:
        response = client.get("/")
        assert response.status_code == 200
    finally:
        del app.dependency_overrides[get_settings]


def test_query_endpoint_works_with_no_header_when_api_key_is_unconfigured(client):
    response = client.post("/query", json={"question": "test"})
    assert response.status_code == 200


def test_query_rate_limit_returns_429_after_exceeding_configured_limit(client):
    from app.main import settings as app_settings

    limit = int(app_settings.rate_limit_query.split("/")[0])

    for _ in range(limit):
        response = client.post("/query", json={"question": "test"})
        assert response.status_code == 200

    response = client.post("/query", json={"question": "test"})
    assert response.status_code == 429
