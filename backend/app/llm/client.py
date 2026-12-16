from __future__ import annotations

import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from PIL import Image

from app.config import settings

logger = logging.getLogger(__name__)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output (handles fenced blocks and reasoning wrappers)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    # Prefer fenced ```json ... ``` blocks (take the last valid block if model thought before outputting)
    fenced_matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for block in reversed(fenced_matches):
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError(f"Could not extract valid JSON object from response: {text[:240]}")


def encode_image_to_data_url(image_path: str | Path, max_side: int = 1024) -> str:
    """Resize large images cleanly (max_side=1024) before base64 encoding for fast, reliable MLLM vision calls."""
    path = Path(image_path)
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if max(rgb.width, rgb.height) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        suffix = path.suffix.lower().lstrip(".")
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix or 'png'}"
        b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{b64}"


def normalize_openai_base_url(base_url: str) -> str:
    """Normalize user-entered Base URL for OpenAI-compatible endpoints."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return "https://api.openai.com/v1"
    for suffix in ("/chat/completions", "/completions", "/models"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


def _extract_message_text(msg: Any) -> str:
    """
    Extract text from OpenAI-compatible response message, supporting both standard models
    and thinking/reasoning models (like deepseek-flash / deepseek-r1) that expose reasoning_content.
    """
    content = (getattr(msg, "content", None) or "").strip()
    if content:
        return content
    # Reasoning models may occasionally place partial output in reasoning_content if max_tokens hit
    reasoning = getattr(msg, "reasoning_content", None)
    if not reasoning and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
        reasoning = msg.model_extra.get("reasoning_content")
    return (reasoning or "").strip()


BIGMODEL_TEXT_ONLY_MODELS = {
    "glm-4.7-flash",
    "glm-4.7",
    "glm-4.6",
    "glm-4.5-flash",
    "glm-4.5-air",
    "glm-4.5-airx",
    "glm-4.5",
    "glm-4-flash",
    "glm-4-plus",
    "glm-4-air",
}
BIGMODEL_THINKING_PREFIXES = ("glm-4.7", "glm-4.6v", "glm-4.6", "glm-4.5", "glm-4.1v-thinking")


def is_bigmodel_endpoint(api_base: str) -> bool:
    return "open.bigmodel.cn" in (api_base or "").lower()


def resolve_vision_model(model: str, api_base: str) -> str:
    """
    BigModel's glm-4.7-flash is text-only (input modality: text).
    If a user enters a text-only GLM model in the vision slot for open.bigmodel.cn,
    automatically route image calls to BigModel's free vision peer glm-4.6v-flash.
    """
    m = (model or "").strip()
    if is_bigmodel_endpoint(api_base) and m.lower() in BIGMODEL_TEXT_ONLY_MODELS:
        logger.warning(
            "BigModel model '%s' is text-only and does not accept image inputs; "
            "automatically routing vision call to free vision model 'glm-4.6v-flash'.",
            m,
        )
        return "glm-4.6v-flash"
    return m


def build_provider_extra_body(
    model: str,
    api_base: str,
    *,
    enable_thinking: bool = True,
) -> dict[str, Any] | None:
    """Attach provider-specific extra parameters (e.g. BigModel GLM thinking mode)."""
    m = (model or "").strip().lower()
    if is_bigmodel_endpoint(api_base) and any(m.startswith(p) for p in BIGMODEL_THINKING_PREFIXES):
        return {"thinking": {"type": "enabled" if enable_thinking else "disabled"}}
    return None


class MLLMClient:
    """
    OpenAI-compatible MLLM client supporting custom Base URL & API Key (Zhipu BigModel
    glm-4.7-flash / glm-4.6v-flash, MicuAPI deepseek-flash, OpenAI, DashScope/Qwen-VL,
    OpenRouter, SiliconFlow, local Ollama/vLLM, etc.).
    Fully compatible with reasoning/thinking models and strict JSON retry (up to AGENT_MAX_JSON_RETRIES=2).
    """

    def is_live_ready(self) -> bool:
        cfg = settings.runtime
        return cfg.llm_mode == "live_mllm" and bool(cfg.mllm_api_base.strip()) and (
            bool(cfg.mllm_api_key.strip())
            or "127.0.0.1" in cfg.mllm_api_base
            or "localhost" in cfg.mllm_api_base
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
            timeout=90.0,
        )

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: str | Path | None = None,
        use_vision: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> tuple[dict[str, Any], int]:
        """
        Call MLLM and enforce JSON object output with generous token budget for thinking models.
        Returns (parsed_json_dict, retry_count).
        """
        cfg = settings.runtime
        resolved_base = normalize_openai_base_url(cfg.mllm_api_base)
        client = self._build_client(api_base=resolved_base)
        raw_model = cfg.mllm_vision_model if use_vision else cfg.mllm_text_model
        model = resolve_vision_model(raw_model, resolved_base) if use_vision else raw_model
        extra_body = build_provider_extra_body(model, resolved_base, enable_thinking=True)
        effective_max_tokens = max(max_tokens, 8192) if extra_body else max_tokens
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
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": effective_max_tokens,
                }
                if extra_body:
                    kwargs["extra_body"] = extra_body
                resp = await client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                raw = _extract_message_text(msg)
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
                                "请直接且仅输出一个完整的纯 JSON 对象，不要包含额外解释。"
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
            extra_body = build_provider_extra_body(
                resolved_model, resolved_base, enable_thinking=False
            )
            kwargs: dict[str, Any] = {
                "model": resolved_model,
                "messages": [{"role": "user", "content": '请仅回复 JSON: {"status":"ok"}'}],
                "max_tokens": 1024,
                "temperature": 0.1,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = await client.chat.completions.create(**kwargs)
            txt = _extract_message_text(resp.choices[0].message)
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
