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
    V3.0 Pure VisualNews Anti-Leakage Knowledge Base Manager (MySQL/SQLite + Hybrid FAISS).
    Only authentic VisualNews train records (and user-added train entries) are indexed.
    """

    def __init__(self) -> None:
        self.faiss_index = HybridFaissIndex(dense_dim=96)
        self.articles_by_id: dict[str, dict[str, Any]] = {}
        self._initialized = False

    def _load_seed_files(self) -> list[dict[str, Any]]:
        p = DATA_DIR / "visualnews_kb_train.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return []

    def initialize(self) -> None:
        if self._initialized and self.faiss_index.index is not None:
            return
        db = SessionLocal()
        try:
            # Remove any legacy V1 synthetic Chinese seed entries (source_dataset == 'VisualNews_Train')
            deleted = (
                db.query(KnowledgeArticle)
                .filter(KnowledgeArticle.source_dataset == "VisualNews_Train")
                .delete(synchronize_session=False)
            )
            if deleted:
                db.commit()
                logger.info("Removed %d legacy V1 synthetic KB entries.", deleted)

            seed_items = [
                item for item in self._load_seed_files() if item.get("data_split", "train") == "train"
            ]
            seed_ids = {item["id"] for item in seed_items}

            # Reconcile VisualNews_Train_Real rows when visualnews_kb_train.json is rebuilt (e.g., 3000 -> 3500)
            if seed_ids:
                stale_ids = [
                    r[0]
                    for r in db.query(KnowledgeArticle.id)
                    .filter(KnowledgeArticle.source_dataset == "VisualNews_Train_Real")
                    .all()
                    if r[0] not in seed_ids
                ]
                if stale_ids:
                    for i in range(0, len(stale_ids), 500):
                        (
                            db.query(KnowledgeArticle)
                            .filter(KnowledgeArticle.id.in_(stale_ids[i : i + 500]))
                            .delete(synchronize_session=False)
                        )
                    db.commit()
                    logger.info("Pruned %d stale VisualNews_Train_Real KB rows prior to re-sync.", len(stale_ids))

            existing_ids = {r[0] for r in db.query(KnowledgeArticle.id).all()}
            new_rows: list[KnowledgeArticle] = []
            for item in seed_items:
                if item["id"] in existing_ids:
                    continue
                existing_ids.add(item["id"])
                new_rows.append(
                    KnowledgeArticle(
                        id=item["id"],
                        source_dataset=item.get("source_dataset", "VisualNews_Train_Real"),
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
                # Batch insert in chunks of 500 for smooth SQLite/MySQL compatibility
                for i in range(0, len(new_rows), 500):
                    db.bulk_save_objects(new_rows[i : i + 500])
                db.commit()
                logger.info("Seeded %d real anti-leakage VisualNews articles into DB.", len(new_rows))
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
        return f"{art.get('title', '')} {entities} {art.get('content', '')}"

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
                "V3.0 Hybrid FAISS cosine index built with %d real VisualNews documents (dense_dim=%d).",
                indexed,
                self.faiss_index.dim,
            )
            return indexed
        finally:
            if own_session:
                session.close()

    def list_articles(self, db: Session, keyword: str = "", limit: int = 80) -> list[dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        items = list(self.articles_by_id.values())
        if keyword.strip():
            kw = keyword.strip().lower()
            items = [
                x
                for x in items
                if kw in x["title"].lower()
                or kw in x["content"].lower()
                or kw in x["location"].lower()
                or kw in x["id"].lower()
                or kw in x["source_outlet"].lower()
            ]
        return items[:limit]

    def add_article(self, db: Session, payload: KnowledgeArticleCreate) -> dict[str, Any]:
        if payload.data_split != "train":
            raise ValueError("Anti-leakage policy: only data_split='train' records may enter the RAG knowledge base.")
        article_id = payload.id or f"VN_CUSTOM_{uuid.uuid4().hex[:6].upper()}"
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

    @staticmethod
    def _extract_numeric_id(raw: Any) -> int | None:
        if isinstance(raw, int):
            return raw
        s = str(raw or "").strip()
        if not s:
            return None
        digits = "".join(ch for ch in s.rsplit("_", 1)[-1] if ch.isdigit())
        return int(digits) if digits else None

    def audit_anti_leakage(self) -> dict[str, Any]:
        """Verify strictly zero ID overlap (prefixed AND raw numeric VisualNews IDs) between KB and val/test sets."""
        if not self._initialized:
            self.initialize()

        test_p = DATA_DIR / "newsclippings_eval_subset.json"
        val_p = DATA_DIR / "newsclippings_val_subset.json"
        test_items: list[dict] = json.loads(test_p.read_text(encoding="utf-8")) if test_p.exists() else []
        val_items: list[dict] = json.loads(val_p.read_text(encoding="utf-8")) if val_p.exists() else []
        eval_items: list[dict] = [*test_items, *val_items]

        kb_article_ids = set(self.articles_by_id.keys())
        kb_image_ids = {
            a.get("source_image_id", "")
            for a in self.articles_by_id.values()
            if a.get("source_image_id")
        }
        kb_raw_ids = {
            nid
            for aid in kb_article_ids
            if (nid := self._extract_numeric_id(aid)) is not None
        } | {
            nid
            for iid in kb_image_ids
            if (nid := self._extract_numeric_id(iid)) is not None
        }

        eval_article_ids = {x.get("article_id", "") for x in eval_items if x.get("article_id")}
        eval_image_ids = {x.get("image_id", "") for x in eval_items if x.get("image_id")}
        eval_cap_raw_ids = {
            nid
            for x in eval_items
            if (nid := self._extract_numeric_id(x.get("visualnews_caption_id") or x.get("article_id"))) is not None
        }
        eval_img_raw_ids = {
            nid
            for x in eval_items
            if (nid := self._extract_numeric_id(x.get("visualnews_image_id") or x.get("image_id"))) is not None
        }

        article_overlap = sorted(kb_article_ids & eval_article_ids)
        image_overlap = sorted(kb_image_ids & eval_image_ids)
        raw_cap_overlap = sorted(kb_raw_ids & eval_cap_raw_ids)
        raw_img_overlap = sorted(kb_raw_ids & eval_img_raw_ids)

        non_train = [a["id"] for a in self.articles_by_id.values() if a.get("data_split") != "train"]
        real_vn_count = sum(
            1 for a in self.articles_by_id.values() if a.get("source_dataset") == "VisualNews_Train_Real"
        )

        total_art_overlap = len(article_overlap) + len(raw_cap_overlap)
        total_img_overlap = len(image_overlap) + len(raw_img_overlap)

        return {
            "kb_total_articles": len(self.articles_by_id),
            "kb_visualnews_real_articles": real_vn_count,
            "faiss_vector_dim": self.faiss_index.dim,
            "eval_test_samples": len(test_items),
            "eval_val_samples": len(val_items),
            "eval_total_samples": len(eval_items),
            "article_id_overlap_count": total_art_overlap,
            "image_id_overlap_count": total_img_overlap,
            "raw_visualnews_id_overlap_count": len(raw_cap_overlap) + len(raw_img_overlap),
            "non_train_entries_count": len(non_train),
            "anti_leakage_passed": total_art_overlap == 0
            and total_img_overlap == 0
            and len(non_train) == 0,
            "similarity_threshold": round(float(settings.runtime.rag_similarity_threshold), 2),
            "top_k": settings.runtime.rag_top_k,
        }


kb_service = KnowledgeBaseService()
