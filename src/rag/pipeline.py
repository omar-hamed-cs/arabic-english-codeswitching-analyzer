"""Bonus 5.2 — Hybrid Retrieval-Augmented Generation (RAG) Pipeline.

Combines:
  1. Lexical retrieval via TF-IDF (unigrams + bigrams, cosine similarity)
  2. Dense semantic retrieval via `sentence-transformers` (optional, graceful fallback to lexical)
  3. Reciprocal Rank Fusion (RRF) for robust hybrid ranking
  4. Strictly grounded answer synthesis citing exact `[source_file § section_title]` passages
     and exposing every retrieved chunk + score transparently in the UI.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.rag.knowledge_base import (
    DocChunk,
    load_dense_embedder,
    load_knowledge_base,
    resolve_rag_embedder_device,
)


@dataclass
class RetrievedChunk:
    chunk_id: str
    source_file: str
    section_title: str
    content: str
    lexical_score: float
    dense_score: float
    hybrid_score: float


class DocumentationRAGPipeline:
    """Grounded Documentation Q&A Pipeline with visible retrieved chunks & citations."""

    def __init__(
        self,
        project_root: str | Path,
        use_dense: bool = True,
        dense_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.project_root = Path(project_root)
        self.chunks: List[DocChunk] = load_knowledge_base(self.project_root)
        self.dense_model_name = dense_model_name
        self.dense_device: str = resolve_rag_embedder_device()
        self.dense_enabled = False
        self._embedder: Any = None
        self._dense_matrix: Optional[np.ndarray] = None

        # 1. Lexical index (always available, instant, zero network dependency)
        corpus = [f"{c.section_title}\n{c.content}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus) if corpus else None

        # 2. Optional dense semantic index (safe float32 on CPU for Apple Silicon, CUDA on GPU)
        if use_dense and corpus:
            try:
                self._embedder = load_dense_embedder(dense_model_name, device=self.dense_device)
                embs = self._embedder.encode(
                    corpus,
                    device=self.dense_device,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                self._dense_matrix = np.asarray(embs, dtype=np.float32)
                self.dense_enabled = True
            except Exception:
                self.dense_enabled = False

    def retrieve(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Retrieve top-k documentation chunks using hybrid Dense + TF-IDF Reciprocal Rank Fusion."""
        if not self.chunks or self._tfidf_matrix is None or not query.strip():
            return []

        n = len(self.chunks)
        q_vec = self._vectorizer.transform([query])
        lex_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        lex_ranks = np.argsort(-lex_scores)
        lex_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(lex_ranks)}

        if self.dense_enabled and self._embedder is not None and self._dense_matrix is not None:
            q_emb = np.asarray(
                self._embedder.encode(
                    [query],
                    device=self.dense_device,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            dense_scores = (self._dense_matrix @ q_emb[0]).astype(float)
            dense_ranks = np.argsort(-dense_scores)
            dense_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(dense_ranks)}
            rrf_k = 60.0
            hybrid_scores = np.array(
                [1.0 / (rrf_k + lex_rank_map[i]) + 1.0 / (rrf_k + dense_rank_map[i]) for i in range(n)],
                dtype=float,
            )
            # Blend tiny score tie-breaker
            combined = hybrid_scores + 0.05 * (0.5 * lex_scores + 0.5 * np.clip(dense_scores, 0, 1))
        else:
            dense_scores = np.zeros(n, dtype=float)
            combined = lex_scores

        top_indices = np.argsort(-combined)[: min(top_k, n)]
        results: List[RetrievedChunk] = []
        for i in top_indices:
            c = self.chunks[int(i)]
            results.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    source_file=c.source_file,
                    section_title=c.section_title,
                    content=c.content,
                    lexical_score=round(float(lex_scores[i]), 4),
                    dense_score=round(float(dense_scores[i]), 4),
                    hybrid_score=round(float(combined[i]), 4),
                )
            )
        return results

    def answer(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        """Generate a strictly grounded answer with inline citations and visible retrieved chunks."""
        retrieved = self.retrieve(query, top_k=top_k)
        if not retrieved:
            return {
                "query": query,
                "answer": "No documentation chunks are indexed yet.",
                "retrieval_mode": "hybrid_dense_tfidf" if self.dense_enabled else "lexical_tfidf",
                "retrieved_chunks": [],
            }

        best_lex = max(r.lexical_score for r in retrieved)
        best_dense = max(r.dense_score for r in retrieved)
        if best_lex < 0.03 and best_dense < 0.22:
            return {
                "query": query,
                "answer": (
                    "I could not find strong supporting evidence for that question in the project documentation. "
                    "Try asking about Model 1 (from-scratch Transformer), Model 2 (MARBERTv2 / XLM-RoBERTa-large), "
                    "Model 3 (Joint Multitask), datasets, Franco preprocessing, ablations, zero-shot transfer, robustness, or app usage."
                ),
                "retrieval_mode": "hybrid_dense_tfidf" if self.dense_enabled else "lexical_tfidf",
                "retrieved_chunks": [asdict(r) for r in retrieved],
            }

        # Extract highest-scoring grounded lines across top retrieved chunks (no hallucination!)
        query_terms = set(re.findall(r"[a-zA-Z0-9_\u0600-\u06FF]+", query.lower()))
        scored_facts: List[tuple[float, str, str]] = []
        for rank, chunk in enumerate(retrieved):
            raw_lines = [ln.strip() for ln in chunk.content.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            for ln in raw_lines:
                clean_ln = re.sub(r"^[-*•]\s*", "", ln)
                if len(clean_ln) < 20 or clean_ln.startswith("| :---") or clean_ln.startswith("```"):
                    continue
                ln_terms = set(re.findall(r"[a-zA-Z0-9_\u0600-\u06FF]+", clean_ln.lower()))
                overlap = len(query_terms & ln_terms) / max(1, len(query_terms))
                score = overlap + (0.35 / (rank + 1)) + 0.5 * chunk.lexical_score + 0.5 * chunk.dense_score
                cite = f"`{chunk.source_file}` § *{chunk.section_title}*"
                scored_facts.append((score, clean_ln, cite))

        scored_facts.sort(key=lambda x: -x[0])
        selected: List[tuple[str, str]] = []
        seen_prefix = set()
        for _, fact, cite in scored_facts:
            key = fact[:65].lower()
            if key not in seen_prefix:
                seen_prefix.add(key)
                selected.append((fact, cite))
            if len(selected) >= 5:
                break

        bullet_lines = [f"- {fact} ({cite})" for fact, cite in selected]
        top_src = f"`{retrieved[0].source_file}` (§ *{retrieved[0].section_title}*)"
        answer_text = (
            f"**Grounded Answer** (primary source: {top_src}):\n\n"
            + "\n".join(bullet_lines)
        )

        return {
            "query": query,
            "answer": answer_text,
            "retrieval_mode": "hybrid_dense_tfidf" if self.dense_enabled else "lexical_tfidf",
            "retrieved_chunks": [asdict(r) for r in retrieved],
        }
