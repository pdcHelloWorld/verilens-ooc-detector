from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.config import DATA_DIR, settings
from app.database import SessionLocal
from app.models import KnowledgeArticle
from app.rag.vectorizer import HybridFaissIndex
from app.schemas import KnowledgeArticleCreate, RetrievedEvidence

logger = logging.getLogger(__name__)


class KnowledgeBaseService:
    """
    Manages the anti-leakage VisualNews + Chinese News knowledge base in MySQL/SQLite
    and maintains an in-memory V2.0 Hybrid Semantic+Lexical FAISS cosine index for Top-K RAG retrieval.
    """

    def __init__(self) -> None:
        self.faiss_index = HybridFaissIndex(dense_dim=128)
        self.articles_by_id: dict[str, dict[str, Any]] = {}
        self._initialized = False

    def _load_seed_files(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for fname in ("knowledge_base.json", "visualnews_kb_train.json"):
            p = DATA_DIR / fname
            if p.exists():
                loaded = json.loads(p.read_text(encoding="utf-8"))
                items.extend(loaded)
        return items

    def initialize(self) -> None:
        if self._initialized and self.faiss_index.index is not None:
            return
        db = SessionLocal()
        try:
            seed_items = self._load_seed_files()
            existing_ids = {r[0] for r in db.query(KnowledgeArticle.id).all()}
            new_rows: list[KnowledgeArticle] = []
            for item in seed_items:
                if item.get("data_split", "train") != "train":
                    logger.warning("Skipping non-train item %s for anti-leakage", item.get("id"))
                    continue
                if item["id"] in existing_ids:
                    continue
                existing_ids.add(item["id"])
                new_rows.append(
                    KnowledgeArticle(
                        id=item["id"],
                        source_dataset=item.get("source_dataset", "VisualNews_Train"),
                        source_image_id=item.get("source_image_id", ""),
                        data_split=item.get("data_split", "train"),
                        title=item["title"][:500],
                        content=item["content"],
                        publish_date=item.get("publish_date", "")[:32],
                        location=item.get("location", "")[:128],
                        entities=item.get("entities", []),
                        scene_tags=item.get("scene_tags", []),
                        source_outlet=item.get("source_outlet", "")[:128],
                        source_url=item.get("source_url", "")[:500],
                    )
                )
            if new_rows:
                db.bulk_save_objects(new_rows)
                db.commit()
                logger.info("Seeded %d new anti-leakage knowledge articles into DB.", len(new_rows))
            self.rebuild_index(db)
            self._initialized = True
        finally:
            db.close()

    @staticmethod
    def _article_to_dict(row: KnowledgeArticle) -> dict[str, Any]:
        return {
            "id": row.id,
            "source_dataset": row.source_dataset,
            "source_image_id": row.source_image_id,
            "data_split": row.data_split,
            "title": row.title,
            "content": row.content,
            "publish_date": row.publish_date,
            "location": row.location,
            "entities": row.entities or [],
            "scene_tags": row.scene_tags or [],
            "source_outlet": row.source_outlet,
            "source_url": row.source_url,
            "created_at": row.created_at.isoformat() if row.created_at else "",
        }

    @staticmethod
    def _build_index_text(art: dict[str, Any]) -> str:
        entities = " ".join(art.get("entities") or [])
        scenes = " ".join(art.get("scene_tags") or [])
        return (
            f"{art.get('title', '')} {art.get('title', '')} "
            f"{art.get('location', '')} {art.get('publish_date', '')} "
            f"{entities} {scenes} {art.get('content', '')}"
        )

    def rebuild_index(self, db: Session | None = None) -> int:
        own_session = db is None
        session = db or SessionLocal()
        try:
            rows = (
                session.query(KnowledgeArticle)
                .filter(KnowledgeArticle.data_split == "train")
                .order_by(KnowledgeArticle.id.asc())
                .all()
            )
            self.articles_by_id = {}
            doc_ids: list[str] = []
            texts: list[str] = []
            for row in rows:
                d = self._article_to_dict(row)
                self.articles_by_id[d["id"]] = d
                doc_ids.append(d["id"])
                texts.append(self._build_index_text(d))
            indexed = self.faiss_index.fit_documents(doc_ids, texts)
            logger.info(
                "Hybrid FAISS cosine index built with %d documents (dense_dim=%d).",
                indexed,
                self.faiss_index.dim,
            )
            return indexed
        finally:
            if own_session:
                session.close()

    def list_articles(self, db: Session, keyword: str = "", limit: int = 80) -> list[dict[str, Any]]:
        query = db.query(KnowledgeArticle).order_by(KnowledgeArticle.id.asc())
        rows = query.all()
        items = [self._article_to_dict(r) for r in rows]
        if keyword.strip():
            kw = keyword.strip().lower()
            items = [
                x
                for x in items
                if kw in x["title"].lower()
                or kw in x["content"].lower()
                or kw in x["location"].lower()
                or kw in x["id"].lower()
                or kw in x["source_dataset"].lower()
            ]
        return items[:limit]

    def add_article(self, db: Session, payload: KnowledgeArticleCreate) -> dict[str, Any]:
        if payload.data_split != "train":
            raise ValueError("Anti-leakage policy: only data_split='train' records may enter the RAG knowledge base.")
        article_id = payload.id or f"E{uuid.uuid4().hex[:6].upper()}"
        existing = db.query(KnowledgeArticle).filter(KnowledgeArticle.id == article_id).first()
        if existing:
            raise ValueError(f"Article ID {article_id} already exists.")
        row = KnowledgeArticle(
            id=article_id,
            source_dataset="Custom_Train_Entry",
            source_image_id=payload.source_image_id or f"CUSTOM_IMG_{article_id}",
            data_split="train",
            title=payload.title,
            content=payload.content,
            publish_date=payload.publish_date,
            location=payload.location,
            entities=payload.entities,
            scene_tags=payload.scene_tags,
            source_outlet=payload.source_outlet,
            source_url=payload.source_url,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        self.rebuild_index(db)
        return self._article_to_dict(row)

    def delete_article(self, db: Session, article_id: str) -> bool:
        row = db.query(KnowledgeArticle).filter(KnowledgeArticle.id == article_id).first()
        if not row:
            return False
        db.delete(row)
        db.commit()
        self.rebuild_index(db)
        return True

    def search_multi_queries(
        self,
        queries: list[str],
        top_k: int | None = None,
        threshold: float | None = None,
        round_num: int = 1,
    ) -> tuple[list[RetrievedEvidence], list[RetrievedEvidence]]:
        if not self._initialized:
            self.initialize()

        k = top_k or settings.runtime.rag_top_k
        thr = settings.runtime.rag_similarity_threshold if threshold is None else threshold

        best_by_id: dict[str, tuple[float, str]] = {}
        for q in queries:
            if not q or not q.strip():
                continue
            hits = self.faiss_index.search(q, top_k=k)
            for doc_id, score in hits:
                prev = best_by_id.get(doc_id)
                if prev is None or score > prev[0]:
                    best_by_id[doc_id] = (score, q)

        ranked = sorted(best_by_id.items(), key=lambda x: x[1][0], reverse=True)[:k]
        candidates: list[RetrievedEvidence] = []
        valid: list[RetrievedEvidence] = []
        for doc_id, (score, matched_q) in ranked:
            art = self.articles_by_id.get(doc_id)
            if not art:
                continue
            passed = score >= thr
            ev = RetrievedEvidence(
                evidence_id=art["id"],
                title=art["title"],
                content=art["content"],
                publish_date=art.get("publish_date", ""),
                location=art.get("location", ""),
                source_outlet=art.get("source_outlet", ""),
                source_url=art.get("source_url", ""),
                similarity_score=round(score, 4),
                passed_threshold=passed,
                round_found=round_num,
                matched_query=matched_q,
            )
            candidates.append(ev)
            if passed:
                valid.append(ev)

        return candidates, valid

    def audit_anti_leakage(self) -> dict[str, Any]:
        """Verify strictly zero ID overlap between local RAG KB and all eval/val datasets."""
        if not self._initialized:
            self.initialize()

        eval_items: list[dict] = []
        for fname in ("newsclippings_eval_subset.json", "newsclippings_val_subset.json", "eval_dataset.json"):
            p = DATA_DIR / fname
            if p.exists():
                eval_items.extend(json.loads(p.read_text(encoding="utf-8")))

        kb_article_ids = set(self.articles_by_id.keys())
        kb_image_ids = {
            a.get("source_image_id", "")
            for a in self.articles_by_id.values()
            if a.get("source_image_id")
        }
        eval_article_ids = {x.get("article_id", "") for x in eval_items if x.get("article_id")}
        eval_image_ids = {x.get("image_id", "") for x in eval_items if x.get("image_id")}

        article_overlap = sorted(kb_article_ids & eval_article_ids)
        image_overlap = sorted(kb_image_ids & eval_image_ids)
        non_train = [a["id"] for a in self.articles_by_id.values() if a.get("data_split") != "train"]
        real_vn_count = sum(
            1 for a in self.articles_by_id.values() if a.get("source_dataset") == "VisualNews_Train_Real"
        )

        return {
            "kb_total_articles": len(self.articles_by_id),
            "kb_visualnews_real_articles": real_vn_count,
            "faiss_vector_dim": self.faiss_index.dim,
            "eval_total_samples": len(eval_items),
            "article_id_overlap_count": len(article_overlap),
            "image_id_overlap_count": len(image_overlap),
            "non_train_entries_count": len(non_train),
            "anti_leakage_passed": len(article_overlap) == 0
            and len(image_overlap) == 0
            and len(non_train) == 0,
            "similarity_threshold": settings.runtime.rag_similarity_threshold,
            "top_k": settings.runtime.rag_top_k,
        }


kb_service = KnowledgeBaseService()
