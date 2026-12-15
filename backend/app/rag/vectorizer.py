from __future__ import annotations

import re
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack


class HybridFaissIndex:
    """
    Lightweight bilingual (Chinese + English) text vector index backed by FAISS IndexFlatIP.
    Combines character n-grams (2..4) and word tokens with L2 normalization so Inner Product == Cosine Similarity.
    """

    def __init__(self) -> None:
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            sublinear_tf=True,
            max_features=4096,
        )
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=2048,
        )
        self.index: faiss.IndexFlatIP | None = None
        self.doc_ids: list[str] = []
        self.dim: int = 0

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = re.sub(r"[\s\u3000]+", " ", text or "").strip().lower()
        return text

    def fit_documents(self, doc_ids: list[str], texts: list[str]) -> int:
        self.doc_ids = list(doc_ids)
        if not texts:
            self.index = None
            self.dim = 0
            return 0

        norm_texts = [self._normalize_text(t) for t in texts]
        c_mat = self.char_vectorizer.fit_transform(norm_texts)
        try:
            w_mat = self.word_vectorizer.fit_transform(norm_texts)
            # Weight char n-grams slightly higher for Chinese coverage + word n-grams for exact entities
            combined = hstack([c_mat * 0.85, w_mat * 0.55]).toarray().astype("float32")
        except ValueError:
            combined = c_mat.toarray().astype("float32")

        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = combined / norms

        self.dim = int(normalized.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(normalized)
        return len(self.doc_ids)

    def encode_query(self, query: str) -> np.ndarray:
        norm_q = self._normalize_text(query)
        c_q = self.char_vectorizer.transform([norm_q])
        try:
            w_q = self.word_vectorizer.transform([norm_q])
            combined = hstack([c_q * 0.85, w_q * 0.55]).toarray().astype("float32")
        except Exception:
            combined = c_q.toarray().astype("float32")

        norm = np.linalg.norm(combined, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return combined / norm

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        if self.index is None or not self.doc_ids:
            return []
        q_vec = self.encode_query(query)
        k = min(top_k, len(self.doc_ids))
        scores, indices = self.index.search(q_vec, k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.doc_ids):
                continue
            results.append((self.doc_ids[idx], float(max(0.0, min(1.0, score)))))
        return results
