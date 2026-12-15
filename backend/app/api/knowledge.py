from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.rag.knowledge_base import kb_service
from app.schemas import KnowledgeArticleCreate, KnowledgeSearchRequest

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


@router.get("")
def list_knowledge(keyword: str = "", db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return kb_service.list_articles(db, keyword=keyword)


@router.get("/stats")
def knowledge_stats() -> dict[str, Any]:
    return kb_service.audit_anti_leakage()


@router.post("")
def create_knowledge(
    payload: KnowledgeArticleCreate,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return kb_service.add_article(db, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{article_id}")
def delete_knowledge(article_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    ok = kb_service.delete_article(db, article_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到知识条目 {article_id}")
    return {"deleted": True, "id": article_id}


@router.post("/search")
def search_knowledge(req: KnowledgeSearchRequest) -> dict[str, Any]:
    candidates, valid = kb_service.search_multi_queries(
        queries=[req.query],
        top_k=req.top_k,
        threshold=req.threshold,
        round_num=1,
    )
    return {
        "query": req.query,
        "top_k": req.top_k,
        "threshold": req.threshold,
        "candidates": [c.model_dump() for c in candidates],
        "valid_count": len(valid),
    }
