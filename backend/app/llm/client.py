from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM text output (supports markdown fenced code blocks)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError(f"Could not extract valid JSON object from response: {text[:200]}")


def encode_image_to_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    suffix = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix or 'png'}"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def normalize_openai_base_url(base_url: str) -> str:
    """Normalize user-entered Base URL for OpenAI-compatible endpoints."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return "https://api.openai.com/v1"
    # If user pasted full /chat/completions path, strip it cleanly
    for suffix in ("/chat/completions", "/completions", "/models"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


class MLLMClient:
    """
    OpenAI-compatible MLLM client supporting custom Base URL & API Key (OpenAI, DashScope/Qwen-VL,
    OpenRouter, SiliconFlow, DeepSeek, local Ollama/vLLM, or any OpenAI-compatible relay).
    Implements strict JSON schema prompting with automatic retry (up to AGENT_MAX_JSON_RETRIES=2).
    """

    def is_live_ready(self) -> bool:
        cfg = settings.runtime
        return cfg.llm_mode == "live_mllm" and bool(cfg.mllm_api_base.strip()) and (
            bool(cfg.mllm_api_key.strip()) or "127.0.0.1" in cfg.mllm_api_base or "localhost" in cfg.mllm_api_base
        )

    def _build_client(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> AsyncOpenAI:
        cfg = settings.runtime
        resolved_base = normalize_openai_base_url(api_base or cfg.mllm_api_base)
        resolved_key = (api_key if api_key is not None else cfg.mllm_api_key).strip() or "sk-local-ollama"
        return AsyncOpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=60.0,
        )

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: str | Path | None = None,
        use_vision: bool = False,
        temperature: float = 0.1,
    ) -> tuple[dict[str, Any], int]:
        cfg = settings.runtime
        client = self._build_client()
        model = cfg.mllm_vision_model if use_vision else cfg.mllm_text_model
        max_retries = max(0, cfg.agent_max_json_retries)

        if use_vision and image_path is not None:
            data_url = encode_image_to_data_url(image_path)
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        else:
            user_content = user_prompt

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                )
                raw = resp.choices[0].message.content or ""
                parsed = extract_json_object(raw)
                return parsed, attempt
            except Exception as exc:
                last_err = exc
                logger.warning("MLLM JSON parse/call attempt %d failed: %s", attempt + 1, exc)
                if attempt < max_retries:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"上一次输出未能解析为合法 JSON 对象（错误：{exc}）。"
                                "请严格只输出纯 JSON 对象，不要包含任何解释性前后缀或非法换行。"
                            ),
                        }
                    )

        raise RuntimeError(f"MLLM failed after {max_retries + 1} attempts: {last_err}")

    async def test_connection(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        cfg = settings.runtime
        resolved_base = normalize_openai_base_url(api_base or cfg.mllm_api_base)
        resolved_key = (api_key if api_key is not None else cfg.mllm_api_key).strip()
        resolved_model = (model or cfg.mllm_text_model).strip()
        if not resolved_key and "127.0.0.1" not in resolved_base and "localhost" not in resolved_base:
            return {
                "ok": False,
                "message": "请先填写 API Key（本地 Ollama/vLLM 节点可留空）。",
                "resolved_base": resolved_base,
            }
        try:
            client = self._build_client(api_base=resolved_base, api_key=resolved_key)
            resp = await client.chat.completions.create(
                model=resolved_model,
                messages=[{"role": "user", "content": '请仅回复 JSON: {"status":"ok"}'}],
                max_tokens=40,
                temperature=0,
            )
            txt = (resp.choices[0].message.content or "").strip()
            return {
                "ok": True,
                "message": f"连接成功！节点 {resolved_base} 模型 {resolved_model} 正常响应：{txt[:80]}",
                "resolved_base": resolved_base,
            }
        except Exception as exc:
            return {
                "ok": False,
                "message": f"节点 {resolved_base} 连接测试失败：{exc}",
                "resolved_base": resolved_base,
            }

    async def list_remote_models(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Query OpenAI-compatible GET /models endpoint so users can select models directly in UI."""
        cfg = settings.runtime
        resolved_base = normalize_openai_base_url(api_base or cfg.mllm_api_base)
        resolved_key = (api_key if api_key is not None else cfg.mllm_api_key).strip()
        if not resolved_key and "127.0.0.1" not in resolved_base and "localhost" not in resolved_base:
            return {"ok": False, "models": [], "message": "请先填写 API Key 后再拉取模型列表。"}
        try:
            client = self._build_client(api_base=resolved_base, api_key=resolved_key)
            pager = await client.models.list()
            model_ids = sorted({m.id for m in pager.data if getattr(m, "id", None)})
            return {
                "ok": True,
                "models": model_ids[:150],
                "message": f"成功拉取 {len(model_ids)} 个可用模型",
            }
        except Exception as exc:
            return {
                "ok": False,
                "models": [],
                "message": f"拉取 /models 列表失败（部分中转站不支持该接口，可直接手动输入模型名）：{exc}",
            }


mllm_client = MLLMClient()
