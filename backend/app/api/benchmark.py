from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agents.single_model import run_live_newsclippings_benchmark
from app.config import DATA_DIR
from app.database import get_db
from app.models import BenchmarkRun
from app.rag.knowledge_base import kb_service

router = APIRouter(prefix="/api/v1/benchmark", tags=["benchmark"])


class BenchmarkTriggerRequest(BaseModel):
    run_name: str = "NewsCLIPpings 防泄漏多方案对比与消融评测"
    similarity_threshold: float | None = None
    mode: Literal["live_mllm"] = "live_mllm"
    max_samples: int = 150


def _fmt_utc_iso(dt: Any) -> str:
    if not dt:
        return ""
    s = dt.isoformat()
    if s.endswith("Z") or "+" in s[10:]:
        return s
    return s + "Z"


def _row_to_dict(row: BenchmarkRun) -> dict[str, Any]:
    return {
        "id": row.id,
        "run_name": row.run_name,
        "dataset_name": row.dataset_name,
        "sample_count": row.sample_count,
        "similarity_threshold": round(float(row.similarity_threshold), 2),
        "anti_leakage_verified": row.anti_leakage_verified,
        "metrics": row.metrics_json,
        "case_studies": row.case_studies_json or [],
        "created_at": _fmt_utc_iso(row.created_at),
    }


def _persist_run(db: Session, result: dict[str, Any]) -> BenchmarkRun:
    row = BenchmarkRun(
        id=result["id"],
        run_name=result["run_name"],
        dataset_name=result["dataset_name"],
        sample_count=result["sample_count"],
        similarity_threshold=round(float(result["similarity_threshold"]), 2),
        anti_leakage_verified=result["anti_leakage_audit"]["anti_leakage_passed"],
        metrics_json={
            "schemes": result["schemes"],
            "anti_leakage_audit": result["anti_leakage_audit"],
            "positive_count": result["positive_count"],
            "negative_count": result["negative_count"],
            "model_name": result.get("model_name", "deepseek-flash"),
            "evaluation_mode": "live_mllm",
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
    live_json_p = DATA_DIR / "live_benchmark_latest.json"
    canonical_id: str | None = None
    if live_json_p.exists():
        live_data = json.loads(live_json_p.read_text(encoding="utf-8"))
        canonical_id = live_data["id"]
        exists = db.query(BenchmarkRun).filter(BenchmarkRun.id == canonical_id).first()
        if not exists:
            _persist_run(db, live_data)
        else:
            # Keep archived canonical run synced with live_benchmark_latest.json
            exists.run_name = live_data["run_name"]
            exists.dataset_name = live_data["dataset_name"]
            exists.sample_count = live_data["sample_count"]
            exists.similarity_threshold = round(float(live_data["similarity_threshold"]), 2)
            exists.metrics_json = {
                "schemes": live_data["schemes"],
                "anti_leakage_audit": live_data["anti_leakage_audit"],
                "positive_count": live_data["positive_count"],
                "negative_count": live_data["negative_count"],
                "model_name": live_data.get("model_name", "deepseek-flash"),
                "evaluation_mode": "live_mllm",
            }
            exists.case_studies_json = live_data.get("case_studies", [])
            db.commit()

    rows = db.query(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).limit(20).all()
    filtered = [
        r for r in rows if (r.metrics_json or {}).get("evaluation_mode") == "live_mllm"
    ]
    # Guarantee canonical 150-sample archived run appears first by default
    if canonical_id:
        filtered.sort(key=lambda r: (r.id != canonical_id,))
    return [_row_to_dict(r) for r in filtered[:12]]


@router.post("/run")
async def trigger_benchmark(
    req: BenchmarkTriggerRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        result = await run_live_newsclippings_benchmark(
            max_samples=max(4, min(200, req.max_samples)),
            threshold=req.similarity_threshold,
            run_name=req.run_name,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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
        f"- **归档实测样本规模**: 共 {row.sample_count} 条（1:1 正负均衡，抽取自 200 条隔离测试池）",
        f"- **评测基座**: `{row.metrics_json.get('model_name', 'deepseek-flash')}` (`live_mllm`)",
        f"- **RAG 余弦阈值**: `{row.similarity_threshold:.2f}` | 知识库总量: {audit.get('kb_total_articles', '-')} 条",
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

    lines.extend(
        [
            "",
            "> 注：消融组1（w/o RAG）与核心基线（Single-Model Direct）按架构定义未接入外部 RAG 知识库，故 Hit@5 恒为 0.0%（非检索失败）。",
            "",
            "## 二、典型案例证据链对比",
            "",
        ]
    )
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
