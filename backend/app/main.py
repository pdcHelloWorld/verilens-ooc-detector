from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import benchmark, detect, knowledge, settings as settings_api
from app.config import NEWSCLIPPINGS_IMAGE_DIR, UPLOAD_DIR, settings
from app.database import SessionLocal, active_db_backend, init_db
from app.llm.client import mllm_client
from app.rag.knowledge_base import kb_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        settings.load_persisted_from_db(db)
    finally:
        db.close()
    kb_service.initialize()
    logger.info(
        "VeriLens V5.1 Ready | DB=%s | LLM_MODE=%s | KB=%d VisualNews articles",
        active_db_backend,
        settings.runtime.llm_mode,
        len(kb_service.articles_by_id),
    )
    yield


app = FastAPI(
    title="基于多智能体的图文失实信息检测系统 API",
    description="A Multi-Agent System for Detecting Image-Text Inconsistency in Misinformation (V5.1 - 150-Sample NewsCLIPpings Benchmark & 3.5K Anti-Leakage KB)",
    version="5.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_html_cache(request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/index.html") or "text/html" in response.headers.get("content-type", ""):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


app.mount("/static/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploaded_images")
app.mount(
    "/static/newsclippings",
    StaticFiles(directory=str(NEWSCLIPPINGS_IMAGE_DIR)),
    name="newsclippings_images",
)

app.include_router(detect.router)
app.include_router(knowledge.router)
app.include_router(benchmark.router)
app.include_router(settings_api.router)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "version": "5.1.0",
        "db_backend": active_db_backend,
        "llm_mode": "live_mllm",
        "api_configured": mllm_client.is_live_ready(),
        "kb_articles": len(kb_service.articles_by_id),
        "faiss_dim": kb_service.faiss_index.dim,
    }


_FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend_spa")
