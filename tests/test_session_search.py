from rag_system.database import Database


def test_session_search_matches_any_question_but_not_answers_or_other_users(tmp_path):
    db = Database(tmp_path / "knowledge.db")
    for name in ("first", "second"):
        db.create_user(name, "local-fixture-password", "user")
    first, second = [row["id"] for row in db.users()]
    db.log_question(first, "a", "first", "private", 10, [])
    db.log_question(first, "b", "other", "A_10%", 10, [])
    db.log_question(first, "a", "A_10%", "", 10, [])
    db.log_question(first, "a", "latest", "", 10, [])
    db.log_question(second, "a", "private", "", 10, [])
    rows = db.sessions(first, "a_10%")
    assert [r["session_id"] for r in rows if r["matches"]] == ["a"]
    assert (rows[0]["question"], rows[0]["last_question"], rows[0]["turns"]) == ("first", "latest", 3)
    assert not any(r["matches"] for r in db.sessions(first, "private"))
    assert len(db.sessions(first)) == 2
    assert not any(r["matches"] for r in db.sessions(first, "first%"))
