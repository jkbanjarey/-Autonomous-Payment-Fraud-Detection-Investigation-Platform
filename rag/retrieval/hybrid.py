"""Hybrid lexical + dense-vector (TF-IDF/LSA cosine) policy retriever with RRF reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.ingestion.chunker import PolicyChunk, load_policy_corpus
from sentinelpay_core.config import get_settings


class HybridPolicyRetriever:
    """Offline-capable hybrid retriever combining BM25-like TF-IDF lexical match and semantic SVD cosine similarity.

    Returns exact citations (document_id, title, section_title, chunk_id, version)
    and supports abstention when top relevance score falls below `min_score`.
    """

    def __init__(self, corpus_dir: Path | None = None, min_score: float = 0.08) -> None:
        settings = get_settings()
        self.corpus_dir = Path(corpus_dir or settings.rag_corpus_dir)
        self.min_score = min_score
        self.chunks: list[PolicyChunk] = load_policy_corpus(self.corpus_dir)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._tfidf_matrix: Any = None
        self._dense_matrix: np.ndarray | None = None
        self._svd: TruncatedSVD | None = None
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return
        corpus_texts = [
            f"{c.title} {c.section_title} {c.document_id} {c.content}" for c in self.chunks
        ]
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)
        n_features = self._tfidf_matrix.shape[1]
        n_samples = self._tfidf_matrix.shape[0]
        n_comp = min(16, n_features - 1, n_samples - 1)
        if n_comp >= 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self._dense_matrix = self._svd.fit_transform(self._tfidf_matrix)
        else:
            self._svd = None
            self._dense_matrix = None

    def get_chunk_by_id(self, chunk_id: str) -> PolicyChunk | None:
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None

    def search(self, query: str, top_k: int = 5, abstain_threshold: float | None = None) -> list[dict[str, Any]]:
        if not self.chunks or self._tfidf_matrix is None:
            return []
        min_thr = self.min_score if abstain_threshold is None else abstain_threshold

        q_tfidf = self._vectorizer.transform([query])
        lex_scores = cosine_similarity(q_tfidf, self._tfidf_matrix).ravel()

        if self._svd is not None and self._dense_matrix is not None:
            q_dense = self._svd.transform(q_tfidf)
            vec_scores = cosine_similarity(q_dense, self._dense_matrix).ravel()
        else:
            vec_scores = lex_scores.copy()

        # Reciprocal Rank Fusion (RRF) combining lexical and semantic rankings
        k_rrf = 30.0
        lex_order = np.argsort(lex_scores)[::-1]
        vec_order = np.argsort(vec_scores)[::-1]
        lex_rank = {int(idx): rank + 1 for rank, idx in enumerate(lex_order)}
        vec_rank = {int(idx): rank + 1 for rank, idx in enumerate(vec_order)}

        fused: list[tuple[int, float, float, float]] = []
        for idx in range(len(self.chunks)):
            raw_lex = float(lex_scores[idx])
            raw_vec = float(vec_scores[idx])
            if max(raw_lex, raw_vec) < min_thr:
                continue
            rrf_score = (1.0 / (k_rrf + lex_rank[idx])) + (1.0 / (k_rrf + vec_rank[idx]))
            # Weighted blend preserving score interpretability
            combined = 0.65 * raw_lex + 0.35 * max(0.0, raw_vec)
            if combined < min_thr:
                continue
            fused.append((idx, combined, raw_lex, rrf_score))

        fused.sort(key=lambda item: (item[3], item[1]), reverse=True)
        results: list[dict[str, Any]] = []
        for idx, combined, raw_lex, rrf_score in fused[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "version": chunk.version,
                    "section_title": chunk.section_title,
                    "content": chunk.content,
                    "source_path": chunk.source_path,
                    "score": round(combined, 4),
                    "lexical_score": round(raw_lex, 4),
                    "rrf_score": round(rrf_score, 5),
                    "citation": f"{chunk.document_id} v{chunk.version} — {chunk.section_title}",
                }
            )
        return results
