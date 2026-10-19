import io
import stat
import zipfile

import pytest

from evaluator import dataset_validator as dv
from tests.helpers import good_files, jpeg_bytes, make_zip, yaml_text


def extract_validate(tmp_path, files, **kw):
    z = tmp_path / "d.zip"
    z.write_bytes(make_zip(files))
    out = tmp_path / "out"
    dv.safe_extract(z, out, dv.Limits())
    return dv.validate_dataset(out, dv.Limits(), **kw)


def test_valid_dataset(tmp_path):
    r = extract_validate(tmp_path, good_files(4))
    assert r["status"] == "valid", r["errors"]
    assert r["image_count"] == 4 and r["annotation_count"] == 8
    assert r["class_counts"] == {"0": 4, "1": 4}


def test_empty_labels_are_negatives_not_errors(tmp_path):
    r = extract_validate(tmp_path, good_files(3, labels={1: ""}))
    assert r["status"] == "valid"
    assert r["empty_label_images"] == 1 and r["missing_label_files"] == 0


def test_missing_label_is_reported_and_policy_controls_severity(tmp_path):
    f = good_files(3)
    del f["labels/test/0002.txt"]
    r = extract_validate(tmp_path / "a", f) if (tmp_path / "a").mkdir() is None else None
    assert r["status"] == "invalid" and r["missing_label_files"] == 1 and r["empty_label_images"] == 0
    (tmp_path / "b").mkdir()
    r2 = extract_validate(tmp_path / "b", f, missing_labels="negative")
    assert r2["status"] == "valid" and r2["missing_label_files"] == 1


def test_unknown_class_and_bad_coordinates(tmp_path):
    r = extract_validate(tmp_path, good_files(2, labels={0: "7 0.5 0.5 0.2 0.2\n", 1: "0 1.5 0.5 0.2 0.2\n0 0.5 0.5\n"}))
    assert r["status"] == "invalid"
    assert r["unknown_class_ids"] == 1 and r["invalid_label_lines"] == 3


def test_malformed_yaml_and_missing_yaml(tmp_path):
    f = good_files(2)
    f["data.yaml"] = "names: [unclosed\n  - x: : :"
    assert extract_validate(tmp_path, f)["status"] == "invalid"
    (tmp_path / "n").mkdir()
    f2 = good_files(2)
    del f2["data.yaml"]
    assert "data.yaml not found" in extract_validate(tmp_path / "n", f2)["errors"][0]


def test_python_object_yaml_is_not_executed(tmp_path):
    f = good_files(2)
    f["data.yaml"] = "!!python/object/apply:os.system ['echo hi']\n"
    r = extract_validate(tmp_path, f)
    assert r["status"] == "invalid"


def test_duplicates_and_undecodable_images(tmp_path):
    f = good_files(2)
    f["images/test/dup.jpg"] = f["images/test/0000.jpg"]
    f["labels/test/dup.txt"] = "0 0.5 0.5 0.2 0.2\n"
    f["images/test/broken.jpg"] = b"not an image"
    f["labels/test/broken.txt"] = ""
    r = extract_validate(tmp_path, f)
    assert r["duplicate_images"] == 1 and r["unreadable_images"] == 1 and r["status"] == "invalid"


def test_nc_mismatch(tmp_path):
    f = good_files(2)
    f["data.yaml"] = yaml_text(nc=5)
    assert extract_validate(tmp_path, f)["status"] == "invalid"


@pytest.mark.parametrize("name", ["../evil.txt", "a/../../evil.txt", "/abs/evil.txt", "C:/evil.txt"])
def test_path_traversal_rejected(tmp_path, name):
    z = tmp_path / "t.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data.yaml", "x")
        zf.writestr(name, "boom")
    with pytest.raises(dv.UnsafeArchive):
        dv.safe_extract(z, tmp_path / "out", dv.Limits())
    assert not (tmp_path / "evil.txt").exists()


def test_symlink_nested_archive_and_limits(tmp_path):
    z = tmp_path / "s.zip"
    with zipfile.ZipFile(z, "w") as zf:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(dv.UnsafeArchive, match="symlink"):
        dv.inspect_zip(z, dv.Limits())
    z2 = tmp_path / "n.zip"
    z2.write_bytes(make_zip({"inner.zip": b"PK"}))
    with pytest.raises(dv.UnsafeArchive, match="nested"):
        dv.inspect_zip(z2, dv.Limits())
    z3 = tmp_path / "many.zip"
    z3.write_bytes(make_zip({f"f{i}.txt": "x" for i in range(10)}))
    with pytest.raises(dv.UnsafeArchive, match="too many"):
        dv.inspect_zip(z3, dv.Limits(max_files=5))
    with pytest.raises(dv.UnsafeArchive, match="extracted size"):
        dv.inspect_zip(z3, dv.Limits(max_extracted_bytes=5))
    z4 = tmp_path / "bomb.zip"
    z4.write_bytes(make_zip({"zeros.bin": b"\0" * 20_000_000}))
    with pytest.raises(dv.UnsafeArchive, match="compression ratio"):
        dv.inspect_zip(z4, dv.Limits())
    z5 = tmp_path / "bad.zip"
    z5.write_bytes(b"not a zip")
    with pytest.raises(dv.UnsafeArchive):
        dv.inspect_zip(z5, dv.Limits())


def test_wrapper_folder_supported(tmp_path):
    f = {f"wrapped/{k}": v for k, v in good_files(2).items()}
    assert extract_validate(tmp_path, f)["status"] == "valid"
