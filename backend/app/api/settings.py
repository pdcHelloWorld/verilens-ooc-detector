from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import OPENAI_PROVIDER_PRESETS, settings
from app.database import active_db_backend, get_db
from app.llm.client import mllm_client, normalize_openai_base_url
from app.schemas import SettingsUpdateRequest

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])


class ConnectionTestRequest(BaseModel):
    mllm_api_base: str | None = None
    mllm_api_key: str | None = None
    mllm_text_model: str | None = None


class ListModelsRequest(BaseModel):
    mllm_api_base: str | None = None
    mllm_api_key: str | None = None


def _mask_api_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}...{k[-4:]}"


def _serialize_settings() -> dict[str, Any]:
    cfg = settings.runtime
    return {
        "llm_mode": cfg.llm_mode,
        "mllm_api_base": cfg.mllm_api_base,
        "has_api_key": bool(cfg.mllm_api_key.strip()),
        "api_key_masked": _mask_api_key(cfg.mllm_api_key),
        "mllm_vision_model": cfg.mllm_vision_model,
        "mllm_text_model": cfg.mllm_text_model,
        "rag_top_k": cfg.rag_top_k,
        "rag_similarity_threshold": round(float(cfg.rag_similarity_threshold), 2),
        "agent_max_json_retries": cfg.agent_max_json_retries,
        "max_retrieval_rounds": cfg.max_retrieval_rounds,
        "live_mllm_ready": mllm_client.is_live_ready(),
        "active_db_backend": active_db_backend,
        "provider_presets": OPENAI_PROVIDER_PRESETS,
    }


@router.get("")
def get_settings() -> dict[str, Any]:
    return _serialize_settings()


@router.put("")
def update_settings(
    req: SettingsUpdateRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    updates = req.model_dump(exclude_none=True)
    # Keep existing API key if user leaves input blank while updating other fields
    if "mllm_api_key" in updates:
        if updates["mllm_api_key"] == "__CLEAR__":
            updates["mllm_api_key"] = ""
        elif updates["mllm_api_key"].strip() == "":
            updates.pop("mllm_api_key")
    if "mllm_api_base" in updates:
        updates["mllm_api_base"] = normalize_openai_base_url(updates["mllm_api_base"])

    settings.update_runtime(updates)
    settings.save_persisted_to_db(db)
    return _serialize_settings()


@router.post("/test-connection")
async def test_connection(req: ConnectionTestRequest | None = None) -> dict[str, Any]:
    api_base = req.mllm_api_base if req and req.mllm_api_base else None
    api_key = req.mllm_api_key if (req and req.mllm_api_key and req.mllm_api_key.strip()) else None
    model = req.mllm_text_model if req and req.mllm_text_model else None
    return await mllm_client.test_connection(api_base=api_base, api_key=api_key, model=model)


@router.post("/list-models")
async def list_models(req: ListModelsRequest | None = None) -> dict[str, Any]:
    api_base = req.mllm_api_base if req and req.mllm_api_base else None
    api_key = req.mllm_api_key if (req and req.mllm_api_key and req.mllm_api_key.strip()) else None
    return await mllm_client.list_remote_models(api_base=api_base, api_key=api_key)
