"""Local, read-only summaries of the authenticated workspace's saved turns."""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
import re
import unicodedata

from rag_system.database import Database
from rag_system.retrieval import identifiers
from rag_system.service import ABSTAIN_TEXT

OUTCOMES = {
    "answered": "已引用", "clarify": "澄清", "partial": "附不足提示",
    "no_hits": "未检出资料", "insufficient": "依据不足", "invalid_citation": "引用校验未通过",
    "legacy_refusal": "历史拒答", "unknown": "历史未分类",
}
REFUSALS = {"no_hits", "insufficient", "invalid_citation", "legacy_refusal"}
LATENCY_BANDS = ("不足 1 秒", "1 至不足 3 秒", "3 至不足 5 秒", "5 至不足 10 秒", "10 秒及以上")


def _question_key(text: str) -> str:
    key = unicodedata.normalize("NFKC", text).casefold().strip()
    return re.sub(r"^请问[，,\s]*", "", " ".join(key.split())).rstrip("。?! ") or key


def _topics(question: str) -> set[str]:
    import jieba

    # Use whole words, never merge identifiers with different suffixes.
    terms = {t for t in jieba.lcut(question) if re.fullmatch(r"[一-鿿]{3,}", t)}
    terms -= {"为什么", "怎么样", "怎么办", "有没有", "是什么", "能不能", "可不可以", "多少钱", "什么样"}
    return terms | set(identifiers(question))


def _gaps(groups: dict) -> list[dict]:
    """Each question contributes to at most one suggestion. Keep actual examples for review."""
    if sum(group["misses"] for group in groups.values()) < 2:
        return []
    candidates = {}
    for key, group in groups.items():
        if group["total"]:
            for term in sorted(_topics(key)):
                candidates.setdefault(term, []).append(key)
    # Prefer a repeated, specific expression. A normalized repeated question also stands alone.
    candidates.update({key: [key] for key, group in groups.items()
                       if group["misses"] >= 2 and key not in candidates})
    used = set()
    results = []
    def priority(term):
        return (sum(groups[k]["misses"] for k in candidates[term]), len(term))
    for term in sorted(candidates, key=priority, reverse=True):
        keys = [k for k in candidates[term] if k not in used]
        misses = sum(groups[k]["misses"] for k in keys)
        if misses < 2:
            continue
        used.update(keys)
        results.append({
            "topic": term if len(keys) > 1 else groups[keys[0]]["text"],
            "misses": misses, "total": sum(groups[k]["total"] for k in keys),
            "no_hits": sum(groups[k]["no_hits"] for k in keys),
            "examples": [(groups[k]["miss_text"], groups[k]["misses"]) for k in keys if groups[k]["misses"]][:4],
        })
        if len(results) == 5:
            break
    return results


def dashboard(db: Database, days: int = 7, *, today: date | None = None) -> dict:
    if days not in (7, 30):
        raise ValueError("统计周期仅支持近 7 天或近 30 天")
    today = today or date.today()
    start = today - timedelta(days=days - 1)
    # Stored timestamps use UTC. Convert local calendar boundaries separately (including DST).
    def midnight(day):
        return datetime.combine(day, time.min).astimezone(timezone.utc).isoformat(timespec="seconds")

    with db.connect() as conn:
        conn.execute("BEGIN")
        inventory = dict(conn.execute("""
            SELECT (SELECT count(*) FROM users) AS users,
                   (SELECT count(*) FROM documents) AS documents,
                   (SELECT count(*) FROM chunks) AS chunks,
                   (SELECT count(*) FROM question_logs) AS lifetime
        """).fetchone())
        rows = conn.execute("""
            SELECT datetime(q.created_at, 'localtime') AS local_time, q.user_id, q.question, q.latency_ms,
                   COALESCE(q.outcome, CASE WHEN trim(q.answer)=? THEN 'legacy_refusal'
                                            ELSE 'unknown' END) AS outcome,
                   a.log_id IS NOT NULL AS scoped,
                   CASE WHEN json_valid(s.snapshot) THEN
                       CASE WHEN json_type(s.snapshot)='array' THEN json_array_length(s.snapshot)>0 END
                   END AS cited
            FROM question_logs q
            LEFT JOIN answer_sources s ON s.log_id=q.id
            LEFT JOIN answer_scope a ON a.log_id=q.id
            WHERE q.created_at >= ? AND q.created_at < ?
            ORDER BY q.created_at DESC, q.id DESC
        """, (ABSTAIN_TEXT, midnight(start), midnight(today + timedelta(days=1)))).fetchall()

    trend = {(start + timedelta(days=i)).isoformat(): [0, 0] for i in range(days)}
    counts = Counter()
    bands = [0] * len(LATENCY_BANDS)
    groups = {}
    refusals = []
    scoped_misses = 0
    for row in rows:
        outcome = row["outcome"]
        counts[outcome] += 1
        refused = outcome in REFUSALS
        day = row["local_time"][:10]
        trend[day][0] += 1
        trend[day][1] += int(refused)
        bands[sum(row["latency_ms"] >= t for t in (1000, 3000, 5000, 10000))] += 1
        question = row["question"]
        group = groups.setdefault(_question_key(question), {
            "text": question, "count": 0, "total": 0, "misses": 0, "no_hits": 0,
        })
        group["count"] += 1
        if refused and len(refusals) < 10:
            refusals.append((row["local_time"][:16], question, outcome, row["scoped"]))
        if row["scoped"]:
            scoped_misses += int(refused)
            continue
        group["total"] += 1
        if refused and outcome != "invalid_citation":
            group["misses"] += 1
            group["no_hits"] += int(outcome == "no_hits")
            group.setdefault("miss_text", question)

    durations = sorted(row["latency_ms"] for row in rows)
    n = len(rows)
    return {
        **inventory, "days": days, "trend": trend, "count": n, "today": trend[today.isoformat()][0],
        "active": len({r["user_id"] for r in rows if r["user_id"] is not None}),
        "refused": sum(counts[k] for k in REFUSALS), "outcomes": counts,
        "tracked": sum(r["cited"] is not None for r in rows), "cited": sum(r["cited"] or 0 for r in rows),
        "mean": sum(durations) / n if n else None,
        "p95": durations[(95 * n - 1) // 100] if n else None,
        "bands": dict(zip(LATENCY_BANDS, bands)), "scoped_misses": scoped_misses,
        "frequent": sorted((g for g in groups.values() if g["count"] >= 2),
                           key=lambda g: -g["count"])[:5],
        "refusals": refusals, "gaps": _gaps(groups),
    }
