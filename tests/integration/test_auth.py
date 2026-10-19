def test_register_login_me(client):
    r = client.post("/api/v1/auth/register", json={"email": "A@Example.com", "password": "password123"})
    assert r.status_code == 201
    assert "password_hash" not in r.text
    assert client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": "password123"}).status_code == 409
    t = client.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "password123"}).json()["token"]
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {t}"}).json()["email"] == "a@example.com"


def test_bad_credentials_and_missing_token(client):
    assert client.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "wrongwrong"}).status_code == 401
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer junk"}).status_code == 401


def test_storage_requires_valid_signature(client):
    assert client.get("/api/v1/storage/models/x?sig=1.abc").status_code == 403
