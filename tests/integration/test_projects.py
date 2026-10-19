from tests.conftest import make_user


def test_project_lifecycle_and_config_versions(client, auth, project):
    pid = project["id"]
    assert project["config"]["version"] == 1
    r = client.post(f"/api/v1/projects/{pid}/config", json={"classes": ["fire", "smoke"], "ranking_metric": "map50"}, headers=auth)
    assert r.status_code == 201 and r.json()["version"] == 2
    assert r.json()["classes"] == {"0": "fire", "1": "smoke"}
    hist = client.get(f"/api/v1/projects/{pid}/config/history", headers=auth).json()
    assert [h["version"] for h in hist] == [2, 1]
    assert hist[1]["classes"] == {}  # old version untouched
    assert client.post(f"/api/v1/projects/{pid}/config", json={"ranking_metric": "bogus"}, headers=auth).status_code == 422
    assert client.post(f"/api/v1/projects/{pid}/config", json={"evaluation": {"image_size": 5}}, headers=auth).status_code == 422
    r = client.patch(f"/api/v1/projects/{pid}", json={"name": "Renamed"}, headers=auth)
    assert r.json()["name"] == "Renamed"
    client.patch(f"/api/v1/projects/{pid}", json={"archived": True}, headers=auth)
    assert pid not in [p["id"] for p in client.get("/api/v1/projects", headers=auth).json()]
    assert pid in [p["id"] for p in client.get("/api/v1/projects?include_archived=true", headers=auth).json()]


def test_rbac_and_isolation(client, auth, project):
    pid = project["id"]
    other, other_user = make_user(client, "other")
    assert client.get(f"/api/v1/projects/{pid}", headers=other).status_code == 404
    assert client.get("/api/v1/projects", headers=other).json() == []
    r = client.put(f"/api/v1/projects/{pid}/members", json={"email": other_user["email"], "role": "viewer"}, headers=auth)
    assert r.status_code == 200
    assert client.get(f"/api/v1/projects/{pid}", headers=other).status_code == 200
    assert client.post(f"/api/v1/projects/{pid}/config", json={"note": "x"}, headers=other).status_code == 403
    assert client.delete(f"/api/v1/projects/{pid}?confirm=nope", headers=other).status_code == 403
    # last owner cannot be demoted
    me = client.get("/api/v1/auth/me", headers=auth).json()
    assert client.put(f"/api/v1/projects/{pid}/members", json={"email": me["email"], "role": "admin"}, headers=auth).status_code == 409
    assert client.get(f"/api/v1/projects/{pid}/audit", headers=other).status_code == 403
    assert len(client.get(f"/api/v1/projects/{pid}/audit", headers=auth).json()) >= 2


def test_delete_requires_confirmation(client, auth, project):
    pid = project["id"]
    assert client.delete(f"/api/v1/projects/{pid}?confirm=wrong", headers=auth).status_code == 422
    assert client.delete(f"/api/v1/projects/{pid}?confirm={project['name']}", headers=auth).status_code == 200
    assert client.get(f"/api/v1/projects/{pid}", headers=auth).status_code == 404
