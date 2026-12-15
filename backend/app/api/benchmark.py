from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agents.single_model import run_full_benchmark
from app.config import DATA_DIR
from app.database import get_db
from app.models import BenchmarkRun
from app.rag.knowledge_base import kb_service

router = APIRouter(prefix="/api/v1/benchmark", tags=["benchmark"])


class BenchmarkTriggerRequest(BaseModel):
    run_name: str = "NewsCLIPpings 防泄漏多方案对比与消融评测"
    similarity_threshold: float | None = None


def _row_to_dict(row: BenchmarkRun) -> dict[str, Any]:
    return {
        "id": row.id,
        "run_name": row.run_name,
        "dataset_name": row.dataset_name,
        "sample_count": row.sample_count,
        "similarity_threshold": row.similarity_threshold,
        "anti_leakage_verified": row.anti_leakage_verified,
        "metrics": row.metrics_json,
        "case_studies": row.case_studies_json or [],
        "created_at": row.created_at.isoformat() if row.created_at else "",
    }


@router.get("/dataset")
def get_eval_dataset() -> dict[str, Any]:
    eval_path = DATA_DIR / "eval_dataset.json"
    items = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []
    audit = kb_service.audit_anti_leakage()
    return {
        "dataset_name": "NewsCLIPpings_Merged_Balanced_Mini",
        "anti_leakage_audit": audit,
        "samples": items,
    }


@router.get("/runs")
async def list_benchmark_runs(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).limit(10).all()
    if not rows:
        # Auto-run initial benchmark on first view so thesis charts are populated immediately
        result = await run_full_benchmark()
        row = BenchmarkRun(
            id=result["id"],
            run_name=result["run_name"],
            dataset_name=result["dataset_name"],
            sample_count=result["sample_count"],
            similarity_threshold=result["similarity_threshold"],
            anti_leakage_verified=result["anti_leakage_audit"]["anti_leakage_passed"],
            metrics_json={
                "schemes": result["schemes"],
                "anti_leakage_audit": result["anti_leakage_audit"],
                "positive_count": result["positive_count"],
                "negative_count": result["negative_count"],
            },
            case_studies_json=result["case_studies"],
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        rows = [row]
    return [_row_to_dict(r) for r in rows]


@router.post("/run")
async def trigger_benchmark(
    req: BenchmarkTriggerRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    result = await run_full_benchmark(
        run_name=req.run_name,
        threshold=req.similarity_threshold,
    )
    row = BenchmarkRun(
        id=result["id"],
        run_name=result["run_name"],
        dataset_name=result["dataset_name"],
        sample_count=result["sample_count"],
        similarity_threshold=result["similarity_threshold"],
        anti_leakage_verified=result["anti_leakage_audit"]["anti_leakage_passed"],
        metrics_json={
            "schemes": result["schemes"],
            "anti_leakage_audit": result["anti_leakage_audit"],
            "positive_count": result["positive_count"],
            "negative_count": result["negative_count"],
        },
        case_studies_json=result["case_studies"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _row_to_dict(row)
