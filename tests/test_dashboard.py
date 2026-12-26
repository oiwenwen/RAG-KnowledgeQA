from datetime import date, datetime, time, timedelta, timezone
import sqlite3
from unittest.mock import Mock

import pytest

from rag_system.analytics import dashboard
from rag_system.dashboard import render_dashboard
from rag_system.database import Database
from rag_system.service import ABSTAIN_TEXT, KnowledgeService


@pytest.fixture
def db(tmp_path):
    db = Database(tmp_path / "knowledge.db")
    db.create_user("reader", "reader-password", "user")
    return db


def test_empty_and_legacy_migration(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE question_logs(
            id INTEGER PRIMARY KEY,user_id INTEGER,session_id TEXT,question TEXT,answer TEXT,
            latency_ms INTEGER,retrieved_chunk_ids TEXT,created_at TEXT)""")
        conn.execute("INSERT INTO question_logs VALUES(1,NULL,'s','旧问题',?,120,'',?)",
                     (ABSTAIN_TEXT, datetime.now(timezone.utc).isoformat()))
    data = dashboard(Database(path))
    assert data["lifetime"] == data["refused"] == 1
    assert data["outcomes"]["legacy_refusal"] == 1
    assert data["tracked"] == data["cited"] == data["active"] == 0
    future = dashboard(Database(path), today=date.today() + timedelta(days=8))
    assert future["count"] == 0 and future["mean"] is None and future["p95"] is None
    assert "这个时间段还没有提问" in render_dashboard(future)


def test_calendar_boundaries_and_durations(db):
    today = date(2027, 1, 3)
    first = datetime.combine(today - timedelta(days=6), time.min)
    for i, ms in enumerate([999, 1000, 3000, 5000, 10000]):
        db.log_question(1, str(i), "相同问题？", "回答 [1]", ms, [], [{"citation": 1}], outcome="answered")
    edges = [first, first + timedelta(days=1), first + timedelta(days=6),
             first + timedelta(days=7) - timedelta(seconds=1), first + timedelta(days=2)]
    db.log_question(1, "older", "更早", ABSTAIN_TEXT, 10, [], outcome="no_hits")
    edges.append(first - timedelta(seconds=1))
    with db.connect() as conn:
        for i, when in enumerate(edges, 1):
            conn.execute("UPDATE question_logs SET created_at=? WHERE id=?",
                         (when.astimezone(timezone.utc).isoformat(timespec="seconds"), i))
    data = dashboard(db, today=today)
    assert len(data["trend"]) == 7 and data["today"] == 2
    assert list(data["bands"].values()) == [1] * 5
    assert data["count"] == data["tracked"] == data["cited"] == 5
    assert data["active"] == 1 and data["mean"] == 3999.8 and data["p95"] == 10000
    assert data["lifetime"] == 6 and data["refused"] == 0
    assert dashboard(db, 30, today=today)["refused"] == 1
    with pytest.raises(ValueError):
        dashboard(db, 0)


def test_gap_topics_scope_and_escaping(db):
    questions = ["年终奖如何计算？", "请问年终奖如何计算?", "年终奖什么时候发？"]
    for q in questions:
        db.log_question(1, "s", q, ABSTAIN_TEXT, 100, [], outcome="no_hits")
    db.log_question(1, "s", "今年年终奖有多少？", "答 [1]", 500, [], [{"citation": 1}], outcome="answered")
    for _ in range(2):
        db.log_question(1, "s", "申请培训", ABSTAIN_TEXT, 12, [], scope=[{"filename": "x"}], outcome="no_hits")
        db.log_question(1, "s", "<img src=x onerror=alert(1)>", ABSTAIN_TEXT, 12, [], outcome="invalid_citation")
        db.log_question(1, "s", "什么政策", "需要进一步确认", 1, [], outcome="clarify")
    data = dashboard(db)
    assert data["refused"] == 7 and data["scoped_misses"] == 2
    gap, = data["gaps"]
    assert (gap["topic"], gap["total"], gap["misses"]) == ("年终奖", 4, 3)
    assert data["frequent"][0]["count"] == 2
    html = render_dashboard(data)
    assert "<img" not in html and "&lt;img" in html and "4 次提问 · 3 次拒答" in html


def test_real_service_paths_do_not_confuse_clarifications_with_missing_evidence(db):
    service = KnowledgeService(Mock(), db)
    service.resolve_query = Mock(return_value=("clarify", "您指哪项？"))
    service.retrieve = Mock(return_value=[])
    user = {"id": 1}
    service.answer("哪一项？", user, "s")
    service.resolve_query.return_value = ("search", "查资料")
    service.answer("没有资料", user, "s")
    service.retrieve.return_value = [{"filename": "a.txt", "content": "样例资料", "id": 7}]
    for reply in [ABSTAIN_TEXT, "答案 [9]", "回答 [1]。" + ABSTAIN_TEXT, "资料 [1]"]:
        service.provider.generate.return_value = reply, {}
        service.answer("查资料", user, "s")
    data = dashboard(db)
    assert data["refused"] == 3 and data["cited"] == 2 and data["tracked"] == 6
    assert data["outcomes"] == dict.fromkeys(
        ["clarify", "no_hits", "insufficient", "invalid_citation", "partial", "answered"], 1)
    assert not data["gaps"]
