from __future__ import annotations

from functools import cached_property
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


# Keep suffixes distinct (PD710 != PD710C), but accept case and separator variations.
_IDENTIFIER = re.compile(
    r"(?<![a-zA-Z0-9])([a-zA-Z]{1,12})[ \t_-]*(\d{2,}[a-zA-Z0-9]*)"
    r"(?:[ \t_-]+([a-zA-Z])(?![a-zA-Z0-9]))?(?![a-zA-Z0-9])"
)


def identifiers(text: str) -> list[str]:
    return list(dict.fromkeys((a + b + c).upper() for a, b, c in _IDENTIFIER.findall(text)))


def question_clauses(query: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"[。？?！!；;]", query) if len(part.strip()) >= 4]
    return parts[:4] if len(parts) > 1 else []


def _cover_clauses(ranked, candidates, matrix, clause_vectors, leaders, top_k, threshold):
    """Rescue a missing clause without widening the prompt or replacing the first result."""
    parts = np.asarray(clause_vectors, dtype=np.float32)
    if parts.shape != (len(leaders), matrix.shape[1]):
        raise ValueError("分句向量数量或维度不一致")
    norms = np.linalg.norm(parts, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("无效分句向量")

    # A fragment matching only a generic follow-up ("谁审批") is insufficient.
    full = np.asarray([candidates[i]["cosine_score"] for i in ranked])
    agreement = np.minimum(full[:, None], matrix[ranked] @ (parts / norms).T)
    protected = {0}
    proposed = {}
    for number, support in enumerate(agreement.T, 1):
        best_in = int(support[:top_k].argmax())
        peak = float(support.max())
        if peak < threshold:
            continue
        # If the best existing match also wins the clause's lexical search,
        # preserve its context rather than adding a similar rule for another scope.
        if support[best_in] >= threshold and ranked[best_in] in leaders[number - 1]:
            protected.add(best_in)
            continue
        # Keep the original ranking on near ties, including minor embedding drift.
        floor = max(threshold, peak - 0.01, float(support[best_in]) + 0.02)
        if peak < floor:
            if support[best_in] >= threshold:
                protected.add(best_in)
            continue
        winner = int(np.argmax(support >= floor))
        gain = float(support[winner] - support[best_in])
        proposed[winner] = max(proposed.get(winner, (0, 0)), (gain, number))

    extra = sorted(proposed, key=lambda pos: -proposed[pos][0])[:top_k - len(protected)]
    if not extra:
        return ranked
    keep = list(range(top_k))
    for pos, drop in zip(extra, (i for i in reversed(range(top_k)) if i not in protected)):
        keep.remove(drop)
        candidates[ranked[pos]]["supplement_for_clause"] = proposed[pos][1]
    return [ranked[i] for i in keep + extra]


def relative_scores(scores: dict[int, float], *, discount_common: bool = False) -> dict[int, float]:
    """Limit full-query bonuses when many candidates match the same terms."""
    positive = sorted((s for s in scores.values() if s > 0), reverse=True)
    if not positive:
        return {}
    # A fixed fifth-place baseline, independent of the requested result count.
    floor = positive[4] if discount_common and len(positive) >= 5 else 0.0
    return {i: (s - floor) / positive[0] for i, s in scores.items() if s > floor}


def tokenize(text: str) -> list[str]:
    """Split Chinese into characters and bigrams, and keep English words intact."""
    terms: list[str] = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9_]+", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            terms.extend(part)
            terms.extend(part[i:i + 2] for i in range(len(part) - 1))
        else:
            terms.append(part)
    return terms


class KeywordIndex:
    """BM25 over a fixed collection of passages."""

    def __init__(self, texts: list[str]):
        corpus = [tokenize(text) for text in texts]
        self.postings: dict[str, list[int]] = {}
        for index, terms in enumerate(corpus):
            for term in set(terms):
                self.postings.setdefault(term, []).append(index)
        self.bm25 = BM25Okapi(corpus) if self.postings else None

    def search(self, query: str, limit: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        terms = tokenize(query)
        indexes = {index for term in set(terms) for index in self.postings.get(term, ())}
        if allowed is not None:
            indexes.intersection_update(allowed)
        if not indexes:
            return []
        ordered = sorted(indexes)
        scores = self.bm25.get_batch_scores(terms, ordered)
        return sorted(zip(ordered, scores), key=lambda result: result[1], reverse=True)[:limit]


class RetrievalEngine:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.keyword = KeywordIndex([row["content"] for row in chunks])
        self.document_chunks: dict[str, set[int]] = {}
        self.code_chunks: dict[str, set[int]] = {}
        for index, chunk in enumerate(chunks):
            for code in identifiers(chunk["content"]):
                self.code_chunks.setdefault(code, set()).add(index)
            if "document_id" in chunk:
                self.document_chunks.setdefault(chunk["document_id"], set()).add(index)

    @cached_property
    def vectors(self) -> tuple[np.ndarray, faiss.IndexFlatIP]:
        vectors = [np.frombuffer(item["vector"], dtype=np.float32) for item in self.chunks]
        dimension = len(vectors[0])
        if not dimension or any(len(vector) != dimension for vector in vectors):
            raise ValueError("知识库向量维度不一致，请重新构建知识库")
        matrix = np.vstack(vectors)
        if not np.isfinite(matrix).all():
            raise ValueError("知识库包含无效向量，请重新构建知识库")
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)
        return matrix, index

    def search_documents(self, query: str, limit: int, document_id: str | None = None) -> list[dict]:
        allowed = self.document_chunks.get(document_id, set()) if document_id is not None else None
        return [{**self.chunks[i], "bm25_score": float(score)}
                for i, score in self.keyword.search(query, limit, allowed)]

    def _add_lexical_signals(self, query: str, candidates: dict[int, dict], limit: int,
                             allowed: set[int] | None) -> list[set[int]]:
        """Supplement the two recall lists. No extra embedding or generation calls."""
        lexical = relative_scores({i: r["bm25_score"] for i, r in candidates.items() if "bm25_score" in r},
                                  discount_common=True)
        for i, score in lexical.items():
            candidates[i]["lexical_score"] = score

        # An error code shared by many manuals carries less evidence than a unique model number.
        for code in identifiers(query)[:8]:
            matches = self.code_chunks.get(code, set())
            if allowed is not None:
                matches = matches & allowed
            if len(matches) > limit:
                continue
            for i in sorted(matches):
                row = candidates.setdefault(i, self.chunks[i].copy())
                row.setdefault("matched_codes", []).append(code)
                row["code_score"] = min(1.0, row.get("code_score", 0.0) + 1 / len(matches))

        # Let a short follow-up clause compete even when the other clause dominates BM25.
        leaders = []
        for part in dict.fromkeys(question_clauses(query)):
            scores = relative_scores(dict(self.keyword.search(part, limit, allowed)))
            leaders.append({i for i, score in scores.items() if score == 1.0})
            for i, score in scores.items():
                row = candidates.setdefault(i, self.chunks[i].copy())
                row["clause_score"] = max(score, row.get("clause_score", 0.0))
                # Full-query and clause leaders agree.
                if score == 1.0 and row.get("bm25_rank") == 1 and row.get("lexical_score"):
                    row["lexical_score"] = 1.0
        return leaders

    def coverage_queries(self, query: str, top_k: int, document_ids=None) -> list[str]:
        if top_k < 2 or len(self.chunks) <= top_k:
            return []
        if document_ids is not None:
            count = sum(len(self.document_chunks.get(i, ())) for i in set(document_ids))
            if count <= top_k:
                return []
        parts = list(dict.fromkeys(question_clauses(query)))
        return parts if len(parts) > 1 else []

    def retrieve(self, query: str, query_vector: list[float] | None, *, mode: str = "hybrid",
                 rerank: bool = True, top_k: int = 5, threshold: float = 0.35,
                 document_ids: list[str] | None = None, reranker: str = "balanced",
                 clause_vectors: list[list[float]] | None = None) -> list[dict]:
        if mode not in {"bm25", "vector", "hybrid"} or top_k < 1:
            raise ValueError("检索模式无效或结果数量小于 1")
        if reranker not in {"coverage", "balanced", "cosine"}:
            raise ValueError("HYBRID_RERANKER 必须为 coverage、balanced 或 cosine")
        allowed = None
        if document_ids is not None:
            allowed = set()
            for doc_id in document_ids:
                if doc_id not in self.document_chunks:
                    raise ValueError("所选资料已失效，请刷新并重新选择。")
                allowed.update(self.document_chunks[doc_id])
        count = len(self.chunks) if allowed is None else len(allowed)
        if not count:
            return []
        if mode == "bm25" and not rerank:
            return [{**self.chunks[i], "bm25_score": float(score)}
                    for i, score in self.keyword.search(query, top_k, allowed)]

        matrix, index = self.vectors
        values = np.asarray(query_vector, dtype=np.float32)
        if values.shape != (index.d,):
            raise ValueError("查询与知识库的向量维度不同，请检查嵌入模型配置")
        norm = float(np.linalg.norm(values))
        if not norm or not np.isfinite(norm):
            raise ValueError("嵌入服务返回了无效的查询向量")
        q = (values / norm).reshape(1, -1)
        candidate_count = min(top_k * 3, count)
        candidates: dict[int, dict] = {}

        if mode in {"vector", "hybrid"}:
            params = None
            if allowed is not None:
                # Filter before top-k so unrelated documents cannot crowd out the selection.
                selector = faiss.IDSelectorBatch(np.fromiter(allowed, dtype=np.int64))
                params = faiss.SearchParameters(sel=selector)
            scores, indexes = index.search(q, candidate_count, params=params)
            for rank, (score, idx) in enumerate(zip(scores[0], indexes[0]), 1):
                candidates[int(idx)] = {**self.chunks[idx], "vector_score": float(score), "vector_rank": rank}

        balanced = mode == "hybrid" and rerank and reranker in {"balanced", "coverage"}
        if mode in {"bm25", "hybrid"}:
            # Even top-1 needs a fifth lexical result, when available, to measure contrast.
            lexical_limit = max(5, candidate_count) if balanced else candidate_count
            for rank, (idx, score) in enumerate(self.keyword.search(query, lexical_limit, allowed), 1):
                record = candidates.setdefault(idx, {**self.chunks[idx], "vector_score": None, "vector_rank": None})
                record["bm25_score"] = float(score)
                record["bm25_rank"] = rank

        if balanced:
            leaders = self._add_lexical_signals(query, candidates, lexical_limit, allowed)
        ranked = list(candidates)
        if mode == "hybrid":
            for item in candidates.values():
                item["fusion_score"] = sum(
                    1.0 / (60 + item[key]) for key in ("vector_rank", "bm25_rank") if item.get(key)
                )
            ranked.sort(key=lambda idx: candidates[idx]["fusion_score"], reverse=True)

        if rerank and ranked:
            similarities = matrix[ranked] @ q[0]
            for idx, score in zip(ranked, similarities):
                row = candidates[idx]
                row["cosine_score"] = float(score)
                row["rerank_score"] = (float(score) + 0.20 * row.get("lexical_score", 0.0)
                                       + 0.45 * row.get("code_score", 0.0)
                                       + 0.10 * row.get("clause_score", 0.0))
            # The combined score is for ordering only. Keep the semantic refusal gate unchanged.
            ranked = [idx for idx in ranked if candidates[idx]["cosine_score"] >= threshold]
            ranked.sort(key=lambda idx: candidates[idx]["rerank_score"], reverse=True)
            if balanced and reranker == "coverage" and clause_vectors and 1 < top_k < len(ranked):
                ranked = _cover_clauses(ranked, candidates, matrix, clause_vectors, leaders, top_k, threshold)
        return [candidates[idx] for idx in ranked[:top_k]]

