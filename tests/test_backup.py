import pytest

from rag_system.backup import DATABASE, MANIFEST, file_digest, transfer
from rag_system.database import Database


def test_opening_archive_as_workspace_leaves_it_restorable(tmp_path):
    active = tmp_path / "active"
    Database(active / DATABASE)
    archive = tmp_path / "backup"
    transfer(active, archive)
    moved = archive.rename(tmp_path / "移走的备份")

    def fingerprints():
        return {path.relative_to(moved): file_digest(path)
                for path in moved.rglob("*") if path.is_file()}

    before = fingerprints()
    with pytest.raises(ValueError, match="备份目录"):
        Database(moved / DATABASE)
    assert fingerprints() == before
    restored = tmp_path / "restored"
    assert transfer(moved, restored, restoring=True) == 0
    assert Database(restored / DATABASE).documents() == []


def test_incomplete_archive_does_not_create_an_empty_database(tmp_path):
    marker = tmp_path / MANIFEST
    marker.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="备份目录"):
        Database(tmp_path / DATABASE)
    assert list(tmp_path.iterdir()) == [marker]
