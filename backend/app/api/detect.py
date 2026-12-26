from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session

from app.agents.orchestrator import orchestrator
from app.agents.single_model import run_single_model_direct
from app.config import DATA_DIR, NEWSCLIPPINGS_IMAGE_DIR, UPLOAD_DIR
from app.database import SessionLocal, get_db
from app.llm.client import mllm_client
from app.models import DetectionRecord
from app.schemas import DetectionResponse
from app.utils.pdf_report import generate_detection_pdf

router = APIRouter(prefix="/api/v1", tags=["detection"])


def _require_api_ready() -> None:
    if not mllm_client.is_live_ready():
        raise HTTPException(status_code=400, detail="请先在模型配置中填入 API Key")


def _fmt_utc_iso(dt: Any) -> str:
    if not dt:
        return ""
    s = dt.isoformat()
    if s.endswith("Z") or "+" in s[10:]:
        return s
    return s + "Z"


async def _resolve_image(
    image: UploadFile | None,
    sample_image_file: str | None,
) -> tuple[Path, str, str]:
    """Save uploaded image or resolve real NewsCLIPpings image."""
    if image is not None and image.filename:
        raw = await image.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传的图片文件为空")
        ext = Path(image.filename).suffix.lower() or ".jpg"
        if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            raise HTTPException(status_code=400, detail=f"不支持的图片格式: {ext}")
        fname = f"upload_{uuid.uuid4().hex[:12]}{ext}"
        dest = UPLOAD_DIR / fname
        dest.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        return dest, f"/static/uploads/{fname}", digest

    if sample_image_file:
        safe_name = Path(sample_image_file).name
        nc_p = NEWSCLIPPINGS_IMAGE_DIR / safe_name
        if nc_p.exists():
            digest = hashlib.sha256(nc_p.read_bytes()).hexdigest()
            return nc_p, f"/static/newsclippings/{safe_name}", digest
        raise HTTPException(status_code=404, detail=f"样例图片不存在: {safe_name}")

    raise HTTPException(status_code=400, detail="请上传一张图片或选择内置 NewsCLIPpings 样例")


def _persist_detection(db: Session, resp: DetectionResponse, image_hash: str) -> None:
    row = DetectionRecord(
        id=resp.record_id,
        image_path=resp.image_url,
        image_hash=image_hash,
        caption=resp.caption,
        engine_mode=resp.engine_mode,
        llm_provider=resp.llm_provider,
        display_status=resp.display_status,
        binary_label=resp.binary_label,
        confidence=resp.confidence,
        insufficient_evidence=resp.insufficient_evidence,
        re_retrieval_triggered=resp.re_retrieval_triggered,
        retrieval_rounds=resp.retrieval_rounds,
        visual_output=resp.visual_output.model_dump(),
        text_output=resp.text_output.model_dump(),
        retrieval_output=resp.retrieval_output.model_dump(),
        arbitration_output=resp.arbitration_output.model_dump(),
        evidence_summary=resp.arbitration_output.verdict_summary,
        latency_ms=resp.latency_ms,
    )
    db.add(row)
    db.commit()


@router.get("/samples")
def get_demo_samples(limit: int = 8) -> list[dict[str, Any]]:
    """
    Return authentic official NewsCLIPpings (Merged/Balanced) preset cases.
    Defaults to 8 curated showcase cases (4 OOC + 4 Pristine) for compact consumers,
    and supports limit=60 to serve the full 60-sample drag-and-drop asset library.
    """
    nc_path = DATA_DIR / "newsclippings_eval_subset.json"
    if not nc_path.exists():
        return []
    nc_items = json.loads(nc_path.read_text(encoding="utf-8"))
    by_id = {x["sample_id"]: x for x in nc_items}
    safe_limit = max(1, min(int(limit), len(nc_items)))

    preferred_ids = [
        "NC_TEST_004",  # OOC: Obama & Netanyahu (Guardian)
        "NC_TEST_016",  # OOC: Kaya Henderson DC Schools (Washington Post)
        "NC_TEST_020",  # OOC: 88th Scripps Spelling Bee (USA Today)
        "NC_TEST_002",  # OOC: Ben Carson autograph (Guardian)
        "NC_TEST_001",  # Pristine: Elissa Silverman & WUSA 9 Bruce Johnson (Washington Post)
        "NC_TEST_003",  # Pristine: George W. Bush watching baseball (Washington Post)
        "NC_TEST_005",  # Pristine: Anton Yelchin & Felicity Jones (Washington Post)
        "NC_TEST_007",  # Pristine: Real VisualNews press case
    ]
    picked = [by_id[sid] for sid in preferred_ids if sid in by_id][:safe_limit]
    if len(picked) < safe_limit:
        used = {x["sample_id"] for x in picked}
        for x in nc_items:
            if x["sample_id"] not in used:
                picked.append(x)
                used.add(x["sample_id"])
            if len(picked) >= safe_limit:
                break

    result: list[dict[str, Any]] = []
    for nc in picked:
        is_ooc = nc["label"] == 1
        short_cap = nc["caption"][:48] + ("..." if len(nc["caption"]) > 48 else "")
        result.append(
            {
                "id": nc["sample_id"],
                "title": f"{nc['sample_id']} · {nc['source'].upper()} · {short_cap}",
                "short_caption": short_cap,
                "source": nc["source"].upper(),
                "topic": nc.get("topic", "news"),
                "tag": "OOC 失实" if is_ooc else "图文一致",
                "tag_type": "inconsistent" if is_ooc else "consistent",
                "image_url": nc["image_url"],
                "image_file": nc["image_file"],
                "caption": nc["caption"],
                "ground_truth": "INCONSISTENT" if is_ooc else "CONSISTENT",
                "category": "ooc" if is_ooc else "pristine",
            }
        )
    return result


@router.post("/detect", response_model=DetectionResponse)
async def detect_sync(
    caption: str = Form(...),
    image: UploadFile | None = File(None),
    sample_image_file: str | None = Form(None),
    enable_feedback: bool = Form(True),
    enable_web_search: bool = Form(False),
    similarity_threshold: float | None = Form(None),
    db: Session = Depends(get_db),
) -> DetectionResponse:
    _require_api_ready()
    if not caption.strip():
        raise HTTPException(status_code=400, detail="请输入待检图文配文内容")
    img_path, img_url, img_hash = await _resolve_image(image, sample_image_file)
    resp = await orchestrator.run(
        image_path=img_path,
        image_url=img_url,
        caption=caption.strip(),
        use_rag=True,
        enable_feedback=enable_feedback,
        enable_web_search=enable_web_search,
        similarity_threshold=similarity_threshold,
    )
    _persist_detection(db, resp, img_hash)
    return resp


@router.post("/detect/single")
async def detect_single_only(
    caption: str = Form(...),
    image: UploadFile | None = File(None),
    sample_image_file: str | None = Form(None),
) -> dict[str, Any]:
    """Run ONLY single-model direct baseline without re-running multi-agent or duplicating history."""
    _require_api_ready()
    if not caption.strip():
        raise HTTPException(status_code=400, detail="请输入待检图文配文内容")
    img_path, _, _ = await _resolve_image(image, sample_image_file)
    single_res = await run_single_model_direct(image_path=img_path, caption=caption.strip())
    return {"single_model": single_res}


@router.post("/detect/compare")
async def detect_compare_side_by_side(
    caption: str = Form(...),
    image: UploadFile | None = File(None),
    sample_image_file: str | None = Form(None),
    enable_feedback: bool = Form(True),
    enable_web_search: bool = Form(False),
    similarity_threshold: float | None = Form(None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    _require_api_ready()
    if not caption.strip():
        raise HTTPException(status_code=400, detail="请输入待检图文配文内容")
    img_path, img_url, img_hash = await _resolve_image(image, sample_image_file)

    single_task = run_single_model_direct(image_path=img_path, caption=caption.strip())
    multi_task = orchestrator.run(
        image_path=img_path,
        image_url=img_url,
        caption=caption.strip(),
        use_rag=True,
        enable_feedback=enable_feedback,
        enable_web_search=enable_web_search,
        similarity_threshold=similarity_threshold,
    )
    single_res, multi_res = await asyncio.gather(single_task, multi_task)
    _persist_detection(db, multi_res, img_hash)
    return {
        "single_model": single_res,
        "multi_agent": multi_res.model_dump(),
    }


@router.post("/detect/stream")
async def detect_stream(
    caption: str = Form(...),
    image: UploadFile | None = File(None),
    sample_image_file: str | None = Form(None),
    enable_feedback: bool = Form(True),
    enable_web_search: bool = Form(False),
    similarity_threshold: float | None = Form(None),
):
    _require_api_ready()
    if not caption.strip():
        raise HTTPException(status_code=400, detail="请输入待检图文配文内容")
    img_path, img_url, img_hash = await _resolve_image(image, sample_image_file)

    async def event_generator():
        try:
            async for evt in orchestrator.run_stream(
                image_path=img_path,
                image_url=img_url,
                caption=caption.strip(),
                use_rag=True,
                enable_feedback=enable_feedback,
                enable_web_search=enable_web_search,
                similarity_threshold=similarity_threshold,
                pacing_ms=0,
            ):
                if evt["event"] == "workflow_complete":
                    resp_obj = DetectionResponse(**evt["data"])
                    db = SessionLocal()
                    try:
                        _persist_detection(db, resp_obj, img_hash)
                    finally:
                        db.close()
                payload = json.dumps(evt["data"], ensure_ascii=False)
                yield f"event: {evt['event']}\ndata: {payload}\n\n"
        except Exception as exc:
            err_payload = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: workflow_error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history")
def list_history(
    status: str | None = None,
    keyword: str = "",
    limit: int = 50,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    q = db.query(DetectionRecord).order_by(DetectionRecord.created_at.desc())
    if status and status != "ALL":
        q = q.filter(DetectionRecord.display_status == status)
    rows = q.limit(limit).all()
    out = []
    kw = keyword.strip().lower()
    for r in rows:
        if kw and kw not in r.caption.lower() and kw not in (r.evidence_summary or "").lower():
            continue
        out.append(
            {
                "record_id": r.id,
                "image_url": r.image_path,
                "caption": r.caption,
                "engine_mode": r.engine_mode,
                "llm_provider": r.llm_provider,
                "display_status": r.display_status,
                "binary_label": r.binary_label,
                "confidence": r.confidence,
                "insufficient_evidence": r.insufficient_evidence,
                "re_retrieval_triggered": r.re_retrieval_triggered,
                "retrieval_rounds": r.retrieval_rounds,
                "evidence_summary": r.evidence_summary,
                "latency_ms": r.latency_ms,
                "created_at": _fmt_utc_iso(r.created_at),
            }
        )
    return out


@router.get("/history/{record_id}")
def get_history_detail(record_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    r = db.query(DetectionRecord).filter(DetectionRecord.id == record_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="未找到该检测记录")
    return {
        "record_id": r.id,
        "image_url": r.image_path,
        "caption": r.caption,
        "engine_mode": r.engine_mode,
        "llm_provider": r.llm_provider,
        "display_status": r.display_status,
        "binary_label": r.binary_label,
        "confidence": r.confidence,
        "insufficient_evidence": r.insufficient_evidence,
        "re_retrieval_triggered": r.re_retrieval_triggered,
        "retrieval_rounds": r.retrieval_rounds,
        "visual_output": r.visual_output,
        "text_output": r.text_output,
        "retrieval_output": r.retrieval_output,
        "arbitration_output": r.arbitration_output,
        "evidence_summary": r.evidence_summary,
        "latency_ms": r.latency_ms,
        "created_at": _fmt_utc_iso(r.created_at),
    }


@router.get("/history/{record_id}/export-pdf")
def export_history_pdf(record_id: str, db: Session = Depends(get_db)) -> Response:
    r = db.query(DetectionRecord).filter(DetectionRecord.id == record_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="未找到该检测记录")

    rec_dict = {
        "record_id": r.id,
        "image_url": r.image_path,
        "caption": r.caption,
        "engine_mode": r.engine_mode,
        "llm_provider": r.llm_provider,
        "display_status": r.display_status,
        "binary_label": r.binary_label,
        "confidence": r.confidence,
        "insufficient_evidence": r.insufficient_evidence,
        "re_retrieval_triggered": r.re_retrieval_triggered,
        "retrieval_rounds": r.retrieval_rounds,
        "visual_output": r.visual_output,
        "text_output": r.text_output,
        "retrieval_output": r.retrieval_output,
        "arbitration_output": r.arbitration_output,
        "evidence_summary": r.evidence_summary,
        "latency_ms": r.latency_ms,
        "created_at": _fmt_utc_iso(r.created_at),
    }
    img_disk: Path | None = None
    if r.image_path.startswith("/static/newsclippings/"):
        img_disk = NEWSCLIPPINGS_IMAGE_DIR / Path(r.image_path).name
    elif r.image_path.startswith("/static/uploads/"):
        img_disk = UPLOAD_DIR / Path(r.image_path).name

    pdf_bytes = generate_detection_pdf(rec_dict, image_path=img_disk)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="verilens_report_{record_id[:8]}.pdf"'},
    )


@router.delete("/history/{record_id}")
def delete_history(record_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    r = db.query(DetectionRecord).filter(DetectionRecord.id == record_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="未找到该检测记录")
    db.delete(r)
    db.commit()
    return {"deleted": True, "record_id": record_id}
