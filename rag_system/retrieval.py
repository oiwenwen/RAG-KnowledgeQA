from __future__ import annotations

from functools import cached_property
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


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
        for index, chunk in enumerate(chunks):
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

    def retrieve(self, query: str, query_vector: list[float] | None, *, mode: str = "hybrid",
                 rerank: bool = True, top_k: int = 5, threshold: float = 0.35,
                 document_ids: list[str] | None = None) -> list[dict]:
        if mode not in {"bm25", "vector", "hybrid"} or top_k < 1:
            raise ValueError("检索模式无效或结果数量小于 1")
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

        if mode in {"bm25", "hybrid"}:
            for rank, (idx, score) in enumerate(self.keyword.search(query, candidate_count, allowed), 1):
                record = candidates.setdefault(idx, {**self.chunks[idx], "vector_score": None, "vector_rank": None})
                record["bm25_score"] = float(score)
                record["bm25_rank"] = rank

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
                candidates[idx]["rerank_score"] = float(score)
            ranked = [idx for idx in ranked if candidates[idx]["rerank_score"] >= threshold]
            ranked.sort(key=lambda idx: candidates[idx]["rerank_score"], reverse=True)
        return [candidates[idx] for idx in ranked[:top_k]]

