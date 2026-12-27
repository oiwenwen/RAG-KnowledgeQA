import json
from pathlib import Path
from unittest.mock import patch

import pytest

from rag_system.database import Database


def test_log_export_matches_admin_log_order_and_limit(tmp_path):
    db = Database(tmp_path / "knowledge.db")
    target = db.export_logs()
    assert target.read_bytes() == b""
    with db.connect() as connection:
        connection.executemany("""
            INSERT INTO question_logs(session_id, question, answer, latency_ms, outcome, created_at,
                                      retrieved_chunk_ids)
            VALUES ('session', ?, 'answer', 12, 'answered', '2026-12-27', '')
        """, ((str(i),) for i in range(10000)))
    db.create_user("reader", "fixture-password", "user")
    db.log_question(db.users()[0]["id"], "session", "第一行\n第二行", "答复", 77, [], outcome="answered")
    assert db.export_logs() == target
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10000
    assert rows[:2] == db.recent_logs(2)
    assert rows[0]["username"] == "reader" and rows[0]["question"] == "第一行\n第二行"
    assert rows[-1]["question"] == "1"
    assert not list(tmp_path.glob(".question-logs-*.tmp"))


@pytest.mark.parametrize("failure", ["disk_full", "target_busy"])
def test_failed_export_preserves_the_previous_file(tmp_path, failure):
    db = Database(tmp_path / "knowledge.db")
    db.create_user("reader", "fixture-password", "user")
    user = db.users()[0]["id"]
    db.log_question(user, "s", "旧问题", "旧回答", 5, [])
    target = db.export_logs()
    previous = target.read_bytes()
    db.log_question(user, "s", "新问题", "新回答", 6, [])
    if failure == "disk_full":
        fault = patch("rag_system.database.os.fsync", side_effect=OSError(28, "disk full"))
    else:
        fault = patch.object(Path, "replace", side_effect=PermissionError("in use"))
    with fault, pytest.raises(OSError):
        db.export_logs()
    assert target.read_bytes() == previous
    assert not list(tmp_path.glob(".question-logs-*.tmp"))
    assert len(db.export_logs().read_text(encoding="utf-8").splitlines()) == 2
