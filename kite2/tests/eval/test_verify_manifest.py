import hashlib

import pytest

from verify_manifest import main, verify


def write_manifest(root, files):
    lines = ["sha256\tbytes\tpath"]
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}\t{len(data)}\t{rel}")
    manifest = root / "MANIFEST_SHA256.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


@pytest.fixture
def tree(tmp_path):
    return tmp_path, write_manifest(tmp_path, {"a.txt": b"alpha\n", "sub/b.bin": b"\x00\x01\x02"})


def test_clean_tree_has_no_problems(tree):
    root, manifest = tree
    assert verify(manifest, root) == []
    assert main([str(manifest)]) == 0


def test_changed_byte_is_reported(tree):
    root, manifest = tree
    (root / "sub/b.bin").write_bytes(b"\x00\x01\x03")
    assert verify(manifest, root) == ["SHA sub/b.bin"]
    assert main([str(manifest)]) == 3


def test_size_change_is_reported(tree):
    root, manifest = tree
    (root / "a.txt").write_bytes(b"alpha!\n")
    assert verify(manifest, root) == ["SIZE a.txt"]


def test_missing_file_is_reported(tree):
    root, manifest = tree
    (root / "a.txt").unlink()
    assert verify(manifest, root) == ["MISSING a.txt"]


def test_bad_header_raises(tmp_path):
    manifest = tmp_path / "m.tsv"
    manifest.write_text("hash\tsize\tfile\n", encoding="utf-8")
    with pytest.raises(ValueError, match="E_MANIFEST_HEADER"):
        verify(manifest, tmp_path)
