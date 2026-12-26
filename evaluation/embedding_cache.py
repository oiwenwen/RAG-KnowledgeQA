"""Opt-in reuse of embeddings for fixed evaluation datasets only."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sqlite3

import numpy as np

from rag_system.config import ROOT_DIR, settings
from rag_system.providers import DashScopeProvider

CACHE = ROOT_DIR / "data" / "evaluation" / "embeddings.sqlite3"


def cached_vectors(texts: list[str], path: Path = CACHE, *, provider=None) -> list[list[float]]:
    """Use the same float32 vectors across strategies. Never cache answers or workspace data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = settings.embedding_model
    endpoint = os.getenv("DASHSCOPE_BASE_URL", "").rstrip("/")
    keys = {text: hashlib.sha256(f"{endpoint}\0{model}\0{text}".encode()).digest() for text in texts}
    vectors = {}
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings (id BLOB PRIMARY KEY, vector BLOB NOT NULL)")
        for text, key in keys.items():
            row = db.execute("SELECT vector FROM embeddings WHERE id = ?", (key,)).fetchone()
            if row is not None:
                vectors[text] = row[0]
        missing = [text for text in keys if text not in vectors]
        if missing:
            provider = provider or DashScopeProvider(model, settings.generation_model)
        for start in range(0, len(missing), 10):
            batch = missing[start:start + 10]
            values = provider.embed_documents(batch)
            if len(values) != len(batch):
                raise ValueError("嵌入向量返回数量与评测样本数不符")
            with db:
                for text, value in zip(batch, values):
                    vector = np.asarray(value, dtype="<f4")
                    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.linalg.norm(vector):
                        raise ValueError("评测样本的嵌入向量无效")
                    vectors[text] = vector.tobytes()
                    db.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?)", (keys[text], vectors[text]))
    finally:
        db.close()
    if len({len(value) for value in vectors.values()}) > 1:
        raise ValueError("缓存中的向量维度不一致，请更换评测缓存路径")
    return [np.frombuffer(vectors[text], dtype="<f4").tolist() for text in texts]
