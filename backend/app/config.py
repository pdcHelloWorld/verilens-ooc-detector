from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLE_IMAGE_DIR = DATA_DIR / "sample_images"
NEWSCLIPPINGS_IMAGE_DIR = DATA_DIR / "newsclippings_images"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
NEWSCLIPPINGS_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

# Built-in OpenAI-compatible provider presets for 1-click fill in the UI (never stores user keys)
OPENAI_PROVIDER_PRESETS = [
    {
        "id": "micuapi",
        "name": "DeepSeek 推荐节点 (deepseek-flash)",
        "api_base": "https://api.micuapi.ai/v1",
        "vision_model": "deepseek-flash",
        "text_model": "deepseek-flash",
    },
    {
        "id": "google_ai_studio",
        "name": "Google AI Studio 免费层 (gemini-3.5-flash-lite)",
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "vision_model": "gemini-3.5-flash-lite",
        "text_model": "gemini-3.5-flash-lite",
    },
    {
        "id": "dashscope",
        "name": "阿里云百炼 / 通义千问 (DashScope)",
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "vision_model": "qwen-vl-max",
        "text_model": "qwen-plus",
    },
    {
        "id": "openai",
        "name": "OpenAI 官方节点",
        "api_base": "https://api.openai.com/v1",
        "vision_model": "gpt-4o",
        "text_model": "gpt-4o-mini",
    },
    {
        "id": "siliconflow",
        "name": "硅基流动 (SiliconFlow)",
        "api_base": "https://api.siliconflow.cn/v1",
        "vision_model": "Qwen/Qwen2.5-VL-72B-Instruct",
        "text_model": "Qwen/Qwen2.5-72B-Instruct",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter 多模型聚合",
        "api_base": "https://openrouter.ai/api/v1",
        "vision_model": "openai/gpt-4o",
        "text_model": "google/gemini-2.5-flash",
    },
    {
        "id": "ollama",
        "name": "本地 Ollama / vLLM (OpenAI 兼容)",
        "api_base": "http://127.0.0.1:11434/v1",
        "vision_model": "qwen2.5vl:7b",
        "text_model": "qwen2.5:7b",
    },
]


class RuntimeConfig(BaseModel):
    llm_mode: Literal["live_mllm"] = "live_mllm"
    mllm_api_base: str = "https://api.micuapi.ai/v1"
    mllm_api_key: str = ""
    mllm_vision_model: str = "deepseek-flash"
    mllm_text_model: str = "deepseek-flash"
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.24
    agent_max_json_retries: int = 2
    max_retrieval_rounds: int = 2


def _resolve_default_rag_threshold() -> float:
    explicit = os.getenv("VERILENS_RAG_THRESHOLD", "").strip()
    if explicit:
        return round(float(explicit), 2)
    legacy = os.getenv("RAG_SIMILARITY_THRESHOLD", "").strip()
    if legacy:
        val = round(float(legacy), 2)
        # Upgrade stale V3/V4 Render env var default (0.22) cleanly to V5.1 canonical 0.24
        return 0.24 if val == 0.22 else val
    return 0.24


class AppSettings:
    def __init__(self) -> None:
        self.database_url: str = os.getenv(
            "DATABASE_URL",
            "mysql+pymysql://ooc_user:ooc_pass_2026@127.0.0.1:3306/ooc_detector?charset=utf8mb4",
        )
        self.sqlite_fallback_url: str = os.getenv(
            "SQLITE_FALLBACK_URL",
            f"sqlite:///{DATA_DIR / 'ooc_detector.db'}",
        )
        self.runtime = RuntimeConfig(
            llm_mode="live_mllm",
            mllm_api_base=os.getenv("MLLM_API_BASE", "https://api.micuapi.ai/v1"),
            mllm_api_key=os.getenv("MLLM_API_KEY", ""),
            mllm_vision_model=os.getenv("MLLM_VISION_MODEL", "deepseek-flash"),
            mllm_text_model=os.getenv("MLLM_TEXT_MODEL", "deepseek-flash"),
            rag_top_k=int(os.getenv("RAG_TOP_K", "5")),
            rag_similarity_threshold=_resolve_default_rag_threshold(),
            agent_max_json_retries=int(os.getenv("AGENT_MAX_JSON_RETRIES", "2")),
            max_retrieval_rounds=int(os.getenv("MAX_RETRIEVAL_ROUNDS", "2")),
        )

    def load_persisted_from_db(self, db_session) -> None:
        """Load saved runtime config from MySQL/SQLite system_settings table if present."""
        from app.models import SystemSetting

        try:
            row = (
                db_session.query(SystemSetting)
                .filter(SystemSetting.setting_key == "runtime_config")
                .first()
            )
            if row and row.setting_value:
                saved = json.loads(row.setting_value)
                self.update_runtime(saved)
                logger.info("Loaded persisted runtime_config from database.")
        except Exception as exc:
            logger.warning("Failed to load persisted runtime_config: %s", exc)

    def save_persisted_to_db(self, db_session) -> None:
        """Persist runtime config to MySQL/SQLite system_settings table."""
        from app.models import SystemSetting

        payload = json.dumps(self.runtime.model_dump(), ensure_ascii=False)
        row = (
            db_session.query(SystemSetting)
            .filter(SystemSetting.setting_key == "runtime_config")
            .first()
        )
        if row:
            row.setting_value = payload
        else:
            db_session.add(SystemSetting(setting_key="runtime_config", setting_value=payload))
        db_session.commit()

    def update_runtime(self, updates: dict) -> RuntimeConfig:
        merged = self.runtime.model_dump()
        for k, v in updates.items():
            if k in merged and v is not None:
                if k == "llm_mode":
                    v = "live_mllm"
                elif k == "mllm_api_base" and isinstance(v, str):
                    v = v.strip().rstrip("/")
                elif k == "rag_similarity_threshold":
                    v = round(float(v), 2)
                merged[k] = v
        merged["llm_mode"] = "live_mllm"
        self.runtime = RuntimeConfig(**merged)
        return self.runtime


settings = AppSettings()
