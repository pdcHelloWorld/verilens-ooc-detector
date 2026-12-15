from __future__ import annotations

import time
from typing import Any

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.schemas import VisualAgentOutput

VISUAL_SYSTEM_PROMPT = """你是一名客观严谨的“视觉理解 Agent”，服务于图文失实信息（Out-of-Context Misinformation）检测系统。
你的唯一职责是：严格基于输入图片本身进行客观描述，绝不臆测画面中未出现的时间、人物身份或新闻背景。
请严格输出如下 JSON 格式（不要输出任何额外解释文本）：
{
  "summary": "客观详细的画面描述（80~150字）",
  "entities": ["主要人物/物体/建筑/交通工具列表"],
  "scene": "场景类别与环境特征",
  "ocr_text": ["画面中清晰可见的文字/路牌/标语，无则空数组"],
  "time_weather_cues": "白天/黄昏/夜间、天气与季节线索",
  "location_cues": "建筑风格、植被地貌或可辨识地标线索（若无则写“无明确可唯一识别地标”）"
}"""


class VisualAgent:
    name = "visual_agent"
    title = "视觉理解 Agent"

    async def run(self, ctx: SharedContext) -> VisualAgentOutput:
        t0 = time.perf_counter()
        if mllm_client.is_live_ready() and ctx.image_path and ctx.image_path.exists() and not ctx.visual_override:
            user_prompt = "请客观解析这张待核验图片的人物主体、场景地标、画面文字(OCR)、动作与时空线索，严格按 JSON 返回。"
            parsed, retries = await mllm_client.chat_json(
                system_prompt=VISUAL_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_path=ctx.image_path,
                use_vision=True,
                temperature=0.1,
            )
            meta = local_engine._inspect_image_meta(ctx.image_path)
            result = VisualAgentOutput(
                summary=str(parsed.get("summary", "")).strip() or "已解析图像画面内容。",
                entities=_to_str_list(parsed.get("entities")),
                scene=str(parsed.get("scene", "")),
                ocr_text=_to_str_list(parsed.get("ocr_text")),
                time_weather_cues=str(parsed.get("time_weather_cues", "")),
                location_cues=str(parsed.get("location_cues", "")),
                image_meta=meta,
                retry_count=retries,
            )
        else:
            result = local_engine.analyze_image(
                image_path=ctx.image_path,
                caption=ctx.caption,
                visual_override=ctx.visual_override,
            )

        result.latency_ms = max(12, int((time.perf_counter() - t0) * 1000))
        ctx.visual_output = result
        return result


def _to_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []
