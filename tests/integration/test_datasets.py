from tests.conftest import make_user
from tests.helpers import good_files, make_zip


def mk_dataset(client, auth, pid, name="ds"):
    return client.post(f"/api/v1/projects/{pid}/datasets", json={"name": name}, headers=auth).json()


def up(client, auth, dsid, data, version=None, **form):
    d = dict(form)
    if version:
        d["version"] = version
    return client.post(f"/api/v1/datasets/{dsid}/versions", headers=auth,
                       files={"file": ("d.zip", data, "application/zip")}, data=d)


def test_upload_validate_preview_and_versioning(client, auth, project):
    pid = project["id"]
    ds = mk_dataset(client, auth, pid)
    r = up(client, auth, ds["id"], make_zip(good_files(5)))
    assert r.status_code == 201, r.text
    v = client.get(f"/api/v1/dataset-versions/{r.json()['id']}", headers=auth).json()
    assert v["status"] == "valid" and v["image_count"] == 5 and v["annotation_count"] == 10
    assert v["classes"] == {"0": "fire", "1": "smoke"} and "data.yaml" not in v["report"]["errors"]
    assert v["yaml_text"].startswith("path:")
    pv = client.get(f"/api/v1/dataset-versions/{v['id']}/preview?limit=3", headers=auth).json()
    assert pv["total"] == 5 and len(pv["items"]) == 3
    img = client.get(pv["items"][0]["url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(pv["items"][0]["url"][:-2] + "00").status_code == 403
    # immutable versions and exact duplicate version names
    assert up(client, auth, ds["id"], make_zip(good_files(5)), version=v["version"]).status_code == 409
    v2 = up(client, auth, ds["id"], make_zip(good_files(6))).json()
    assert v2["version"] == "v2"


def test_invalid_uploads(client, auth, project):
    pid = project["id"]
    ds = mk_dataset(client, auth, pid)

    def final(data, **kw):
        r = up(client, auth, ds["id"], data, **kw)
        assert r.status_code == 201, r.text
        return client.get(f"/api/v1/dataset-versions/{r.json()['id']}", headers=auth).json()

    f = good_files(2)
    f["data.yaml"] = "names: [oops\n"
    assert final(make_zip(f))["status"] == "invalid"
    assert final(make_zip(good_files(2, labels={0: "9 0.5 0.5 0.2 0.2\n"})))["status"] == "invalid"
    evil = final(make_zip(good_files(2), extra=[("../../escape.txt", "x")]))
    assert evil["status"] == "invalid" and "unsafe archive" in evil["report"]["errors"][0]
    assert up(client, auth, ds["id"], b"definitely not a zip").status_code == 422
    r = up(client, auth, ds["id"], make_zip(good_files(2)))
    assert r.status_code == 201
    bad_policy = up(client, auth, ds["id"], make_zip(good_files(2)), missing_labels="bogus")
    assert bad_policy.status_code == 422


def test_empty_vs_missing_labels_policy(client, auth, project):
    pid = project["id"]
    ds = mk_dataset(client, auth, pid)
    f = good_files(3, labels={0: ""})
    del f["labels/test/0002.txt"]
    r = up(client, auth, ds["id"], make_zip(f))
    v = client.get(f"/api/v1/dataset-versions/{r.json()['id']}", headers=auth).json()
    assert v["status"] == "invalid" and v["report"]["empty_label_images"] == 1 and v["report"]["missing_label_files"] == 1
    r = up(client, auth, ds["id"], make_zip(f), missing_labels="negative")
    v = client.get(f"/api/v1/dataset-versions/{r.json()['id']}", headers=auth).json()
    assert v["status"] == "valid" and v["report"]["missing_label_files"] == 1


def test_overlap_archive_delete_and_access(client, auth, project):
    pid = project["id"]
    a = mk_dataset(client, auth, pid, "a")
    b = mk_dataset(client, auth, pid, "b")
    va = up(client, auth, a["id"], make_zip(good_files(4))).json()
    vb = up(client, auth, b["id"], make_zip(good_files(3))).json()  # same seeds -> 3 shared images
    o = client.get(f"/api/v1/dataset-versions/{va['id']}/overlap?other={vb['id']}", headers=auth).json()
    assert o["overlap"] == 3 and o["a_images"] == 4
    assert client.patch(f"/api/v1/dataset-versions/{vb['id']}", json={"archived": True}, headers=auth).json()["archived"] is True
    assert vb["id"] not in [x["id"] for x in client.get(f"/api/v1/projects/{pid}/dataset-versions", headers=auth).json()]
    other, _ = make_user(client, "dsiso")
    assert client.get(f"/api/v1/dataset-versions/{va['id']}", headers=other).status_code == 404
    assert client.delete(f"/api/v1/dataset-versions/{va['id']}", headers=other).status_code == 404
    assert client.delete(f"/api/v1/dataset-versions/{va['id']}", headers=auth).status_code == 200
    assert client.post(f"/api/v1/projects/{pid}/datasets", json={"name": "a"}, headers=auth).status_code == 409


def test_class_override_rules(client, auth, project):
    ds = mk_dataset(client, auth, project["id"])
    v = up(client, auth, ds["id"], make_zip(good_files(2))).json()
    r = client.patch(f"/api/v1/dataset-versions/{v['id']}/classes", json={"classes": {"0": "flame", "1": "smoke"}}, headers=auth)
    assert r.status_code == 200 and r.json()["class_overrides"]["0"] == "flame"
    assert client.patch(f"/api/v1/dataset-versions/{v['id']}/classes", json={"classes": {"0": "x"}}, headers=auth).status_code == 422


def test_delete_wrong_upload_and_reupload(client, auth, project):
    pid = project["id"]
    ds = mk_dataset(client, auth, pid, "wrong")
    v = up(client, auth, ds["id"], make_zip(good_files(2))).json()
    assert client.delete(f"/api/v1/dataset-versions/{v['id']}", headers=auth).status_code == 200
    again = up(client, auth, ds["id"], make_zip(good_files(3)), version=v["version"])   # same version name is free again
    assert again.status_code == 201
    assert client.delete(f"/api/v1/datasets/{ds['id']}", headers=auth).json()["versions"] == 1
    assert client.get(f"/api/v1/projects/{pid}/datasets", headers=auth).json() == []
    assert mk_dataset(client, auth, pid, "wrong")["name"] == "wrong"              # name reusable
    other, _ = make_user(client, "delother")
    assert client.delete(f"/api/v1/datasets/{ds['id']}", headers=other).status_code == 404
