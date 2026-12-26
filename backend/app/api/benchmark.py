from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agents.single_model import run_full_benchmark, run_live_newsclippings_benchmark
from app.config import DATA_DIR
from app.database import get_db
from app.models import BenchmarkRun
from app.rag.knowledge_base import kb_service

router = APIRouter(prefix="/api/v1/benchmark", tags=["benchmark"])


class BenchmarkTriggerRequest(BaseModel):
    run_name: str = "NewsCLIPpings 防泄漏多方案对比与消融评测"
    similarity_threshold: float | None = None
    mode: Literal["local_engine", "live_mllm"] = "local_engine"
    max_samples: int = 20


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


def _persist_run(db: Session, result: dict[str, Any]) -> BenchmarkRun:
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
            "model_name": result.get("model_name", "local_engine"),
            "evaluation_mode": result.get("evaluation_mode", "local_engine"),
        },
        case_studies_json=result["case_studies"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.get("/dataset")
def get_eval_dataset() -> dict[str, Any]:
    nc_path = DATA_DIR / "newsclippings_eval_subset.json"
    val_path = DATA_DIR / "newsclippings_val_subset.json"
    nc_items = json.loads(nc_path.read_text(encoding="utf-8")) if nc_path.exists() else []
    val_items = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else []
    audit = kb_service.audit_anti_leakage()
    return {
        "dataset_name": "NewsCLIPpings_Merged_Balanced_Real",
        "test_count": len(nc_items),
        "val_count": len(val_items),
        "anti_leakage_audit": audit,
        "samples": nc_items[:30],
    }


@router.get("/runs")
async def list_benchmark_runs(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    # Auto-seed pre-computed real live MLLM benchmark JSON if DB doesn't have it yet
    live_json_p = DATA_DIR / "live_benchmark_latest.json"
    if live_json_p.exists():
        live_data = json.loads(live_json_p.read_text(encoding="utf-8"))
        exists = db.query(BenchmarkRun).filter(BenchmarkRun.id == live_data["id"]).first()
        if not exists:
            _persist_run(db, live_data)

    rows = db.query(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).limit(12).all()
    if not rows:
        result = await run_full_benchmark()
        rows = [_persist_run(db, result)]
    return [_row_to_dict(r) for r in rows]


@router.post("/run")
async def trigger_benchmark(
    req: BenchmarkTriggerRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if req.mode == "live_mllm":
        try:
            result = await run_live_newsclippings_benchmark(
                max_samples=max(4, min(200, req.max_samples)),
                threshold=req.similarity_threshold,
                run_name=req.run_name,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        result = await run_full_benchmark(
            run_name=req.run_name,
            threshold=req.similarity_threshold,
        )
    row = _persist_run(db, result)
    return _row_to_dict(row)


@router.get("/export/{run_id}", response_class=PlainTextResponse)
def export_benchmark_markdown(run_id: str, db: Session = Depends(get_db)) -> PlainTextResponse:
    row = db.query(BenchmarkRun).filter(BenchmarkRun.id == run_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="未找到该实验批次")

    schemes = row.metrics_json.get("schemes", [])
    audit = row.metrics_json.get("anti_leakage_audit", {})
    lines = [
        f"# {row.run_name}",
        "",
        f"- **评测数据集**: `{row.dataset_name}`",
        f"- **样本规模**: 共 {row.sample_count} 条（1:1 正负均衡）",
        f"- **评测基座**: `{row.metrics_json.get('model_name', 'local_engine')}` (`{row.metrics_json.get('evaluation_mode', 'local_engine')}`)",
        f"- **RAG 余弦阈值**: `{row.similarity_threshold}` | 知识库总量: {audit.get('kb_total_articles', '-')} 条",
        f"- **防同源泄漏校验**: `{'PASS (0重叠)' if row.anti_leakage_verified else 'FAIL'}`",
        "",
        "## 一、主实验与消融实验对比表（论文第5章三线表素材）",
        "",
        "| 评测方案 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | TP | TN | FP | FN | Hit@5 (%) | 补检触发 (%) | 证据不足 (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in schemes:
        lines.append(
            f"| {s['name']} | {s['tag']} | **{s['accuracy']:.2f}** | {s['precision']:.2f} | {s['recall']:.2f} | "
            f"**{s['macro_f1']:.2f}** | {s.get('tp', '-')} | {s.get('tn', '-')} | {s.get('fp', '-')} | {s.get('fn', '-')} | "
            f"{s['hit_at_5']:.1f} | {s.get('feedback_trigger_rate', 0.0):.1f} | {s['insufficient_ratio']:.1f} |"
        )

    lines.extend(["", "## 二、典型案例证据链对比", ""])
    for cs in row.case_studies_json or []:
        lines.extend(
            [
                f"### `{cs['sample_id']}` ({cs.get('ooc_type', '')})",
                f"- **配文**: {cs['caption']}",
                f"- **真实标签**: {cs['ground_truth']}",
                f"- **单模型直判**: {cs['single_model']['prediction']} ({'正确' if cs['single_model']['correct'] else '误判'}) — {cs['single_model']['explanation']}",
                f"- **去补检消融**: {cs['ablation_no_feedback']['prediction']} ({'正确' if cs['ablation_no_feedback']['correct'] else '误判'}) — {cs['ablation_no_feedback']['explanation']}",
                f"- **本文多智能体**: {cs['multi_agent_full']['prediction']} ({'正确' if cs['multi_agent_full']['correct'] else '误判'}) — {cs['multi_agent_full']['explanation']}",
                "",
            ]
        )

    return PlainTextResponse(
        content="\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="verilens_benchmark_{run_id[:8]}.md"'},
    )
