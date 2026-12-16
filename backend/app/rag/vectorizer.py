from __future__ import annotations

import re
import numpy as np
import faiss
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class HybridFaissIndex:
    """
    V3.0 Entity-Focused Hybrid Semantic + Lexical FAISS Index (optimized for 4,000+ VisualNews articles).
    - Word n-gram (1..2) TF-IDF with English stopword removal prevents function words from diluting cosine scores
    - Char_wb (3..5) TF-IDF adds morphological/spelling resilience for international names (e.g. Binyamin/Benjamin)
    - 96-dim TruncatedSVD + FAISS IndexFlatIP delivers semantic recall while keeping Render Free Tier RAM < 380 MB
    """

    def __init__(self, dense_dim: int = 96) -> None:
        self.dense_dim = dense_dim
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            stop_words="english",
            token_pattern=r"(?u)\b[A-Za-z0-9\u4e00-\u9fa5]{2,}\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=22000,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=14000,
        )
        self.svd: TruncatedSVD | None = None
        self.sparse_matrix = None
        self.index: faiss.IndexFlatIP | None = None
        self.doc_ids: list[str] = []
        self.dim: int = 0

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"[\s\u3000]+", " ", text or "").strip().lower()

    def fit_documents(self, doc_ids: list[str], texts: list[str]) -> int:
        self.doc_ids = list(doc_ids)
        n_docs = len(texts)
        if n_docs == 0:
            self.index = None
            self.sparse_matrix = None
            self.svd = None
            self.dim = 0
            return 0

        norm_texts = [self._normalize_text(t) for t in texts]
        c_mat = self.char_vectorizer.fit_transform(norm_texts)
        try:
            w_mat = self.word_vectorizer.fit_transform(norm_texts)
            # Prioritize exact stopword-filtered word/bigram entity matches over subword noise
            combined_sparse = hstack([w_mat * 1.15, c_mat * 0.45]).tocsr()
        except ValueError:
            combined_sparse = c_mat.tocsr()

        self.sparse_matrix = normalize(combined_sparse, norm="l2", axis=1)

        n_features = combined_sparse.shape[1]
        if n_docs >= 40 and n_features > self.dense_dim:
            target_dim = min(self.dense_dim, n_docs - 2, n_features - 1)
            self.svd = TruncatedSVD(n_components=target_dim, random_state=42)
            dense = self.svd.fit_transform(self.sparse_matrix).astype("float32")
        else:
            self.svd = None
            dense = self.sparse_matrix.toarray().astype("float32")

        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        dense_norm = np.ascontiguousarray(dense / norms, dtype="float32")

        self.dim = int(dense_norm.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(dense_norm)
        return len(self.doc_ids)

    def _transform_sparse(self, query: str):
        norm_q = self._normalize_text(query)
        c_q = self.char_vectorizer.transform([norm_q])
        try:
            w_q = self.word_vectorizer.transform([norm_q])
            combined = hstack([w_q * 1.15, c_q * 0.45]).tocsr()
        except Exception:
            combined = c_q.tocsr()
        return normalize(combined, norm="l2", axis=1)

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        if self.index is None or self.sparse_matrix is None or not self.doc_ids:
            return []

        q_sparse = self._transform_sparse(query)
        if q_sparse.nnz == 0:
            return []

        lex_scores = (self.sparse_matrix @ q_sparse.T).toarray().ravel()

        if self.svd is not None:
            q_dense = self.svd.transform(q_sparse).astype("float32")
        else:
            q_dense = q_sparse.toarray().astype("float32")
        q_norm = np.linalg.norm(q_dense, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        q_dense_norm = np.ascontiguousarray(q_dense / q_norm, dtype="float32")

        cand_k = min(max(top_k * 10, 50), len(self.doc_ids))
        dense_scores, dense_indices = self.index.search(q_dense_norm, cand_k)

        lex_top_idx = (
            np.argpartition(lex_scores, -cand_k)[-cand_k:]
            if len(lex_scores) > cand_k
            else np.arange(len(lex_scores))
        )
        dense_map = {
            int(idx): float(max(0.0, sc))
            for idx, sc in zip(dense_indices[0], dense_scores[0])
            if idx >= 0
        }
        pool = set(dense_map.keys()) | {int(i) for i in lex_top_idx}

        fused: list[tuple[str, float]] = []
        for idx in pool:
            lex_sc = float(max(0.0, lex_scores[idx]))
            sem_sc = dense_map.get(idx, 0.0)
            if self.svd is not None:
                # Entity-gated hybrid fusion: reward exact entity match + semantic LSA corroboration
                score = (
                    (0.76 * lex_sc + 0.24 * sem_sc)
                    if lex_sc >= 0.10
                    else (0.88 * lex_sc + 0.12 * sem_sc * lex_sc)
                )
            else:
                score = lex_sc
            fused.append((self.doc_ids[idx], float(min(1.0, max(0.0, score)))))

        fused.sort(key=lambda x: x[1], reverse=True)
        return fused[:top_k]
