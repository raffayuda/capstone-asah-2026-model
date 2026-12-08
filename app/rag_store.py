"""Vector database ringan berbasis FAISS (IndexFlatIP) untuk layanan RAG depot."""

from __future__ import annotations

from functools import lru_cache
import threading
from typing import Any

import faiss
import numpy as np


class FaissRagStore:
    """Menyimpan embedding pengetahuan depot di memori memakai FAISS IndexFlatIP (cosine similarity)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP | None = None
        self._dim: int | None = None
        self._chunks: list[dict[str, Any]] = []
        self._version_hash: str | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "vector_backend": "faiss",
                "index_type": "IndexFlatIP",
                "indexed": self._index is not None and len(self._chunks) > 0,
                "total_chunks": len(self._chunks),
                "dimension": self._dim,
                "version_hash": self._version_hash,
            }

    def sync(self, chunks: list[dict[str, Any]], version_hash: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not chunks:
                self._index = None
                self._dim = None
                self._chunks = []
                self._version_hash = version_hash
                return self.status()

            dim = len(chunks[0]["embedding"])
            if dim <= 0:
                raise ValueError("Dimensi embedding harus lebih besar dari 0.")

            vectors: list[list[float]] = []
            stored_meta: list[dict[str, Any]] = []
            for item in chunks:
                vec = item["embedding"]
                if len(vec) != dim:
                    raise ValueError(
                        f"Dimensi embedding tidak seragam pada chunk '{item['chunk_id']}': "
                        f"diharapkan {dim}, diterima {len(vec)}."
                    )
                vectors.append(vec)
                stored_meta.append(
                    {
                        "chunk_id": item["chunk_id"],
                        "source_type": item["source_type"],
                        "source_id": item.get("source_id"),
                        "title": item["title"],
                        "content": item["content"],
                    }
                )

            mat = np.asarray(vectors, dtype=np.float32)
            faiss.normalize_L2(mat)
            index = faiss.IndexFlatIP(dim)
            index.add(mat)

            self._index = index
            self._dim = dim
            self._chunks = stored_meta
            self._version_hash = version_hash
            return self.status()

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 4,
        source_types: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._index is None or not self._chunks or self._dim is None:
                return {
                    "indexed": False,
                    "vector_backend": "faiss",
                    "dimension": self._dim,
                    "version_hash": self._version_hash,
                    "matches": [],
                }

            if len(query_embedding) != self._dim:
                raise ValueError(
                    f"Dimensi query embedding ({len(query_embedding)}) tidak cocok dengan indeks FAISS ({self._dim})."
                )

            q = np.asarray([query_embedding], dtype=np.float32)
            faiss.normalize_L2(q)

            total = len(self._chunks)
            allowed = {s for s in source_types if s} if source_types else None
            probe_k = total if allowed else min(top_k, total)
            scores, indices = self._index.search(q, probe_k)

            matches: list[dict[str, Any]] = []
            for raw_score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= total:
                    continue
                chunk = self._chunks[int(idx)]
                if allowed and chunk["source_type"] not in allowed:
                    continue
                matches.append(
                    {
                        **chunk,
                        "score": round(float(raw_score), 4),
                    }
                )
                if len(matches) >= top_k:
                    break

            return {
                "indexed": True,
                "vector_backend": "faiss",
                "dimension": self._dim,
                "version_hash": self._version_hash,
                "matches": matches,
            }


@lru_cache(maxsize=1)
def get_rag_store() -> FaissRagStore:
    return FaissRagStore()
