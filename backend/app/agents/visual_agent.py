from __future__ import annotations

import time
from typing import Any

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.schemas import VisualAgentOutput

VISUAL_SYSTEM_PROMPT = """你是一名客观严谨的“视觉理解 Agent”，服务于图文失实信息（Out-of-Context Misinformation）检测系统。
你的唯一职责是：在完全不看配文的前提下，严格基于输入图片本身进行高信息密度客观解析，为下游跨模态核验提供精细视觉证据。
重点描述：
1. 人物特征：人数、性别、大致年龄、发色/肤色、是否戴眼镜、服饰（西装/球衣/制服等）；若是明确可辨识的知名公众人物（如前总统、政治人物、体育明星等），可客观注明“外貌高度疑似某知名人物（如 George W. Bush / Barack Obama）”，但不确定时绝不臆测。
2. 动作与互动：人物正在做什么（握手、演讲、拥抱、看比赛、签名、举奖杯等）。
3. 场景与环境：室内/室外、建筑风格、球场/议事厅/街头/竞选现场、天气与光照。
4. 画面文字（OCR）：清晰可读的标语、麦克风台标、胸牌、横幅或队标。

请严格输出如下纯 JSON 格式（不要输出任何额外解释文本）：
{
  "summary": "客观详细的画面描述（90~160字）",
  "entities": ["主要人物外貌特征或已知公众人物/核心物体/机构标识列表"],
  "scene": "场景类别与环境特征",
  "ocr_text": ["画面中清晰可见的文字/标语/台标，无则空数组"],
  "time_weather_cues": "白天/夜晚、季节与天气光照线索",
  "location_cues": "建筑风格、国旗/地标或地理环境线索"
}"""


class VisualAgent:
    name = "visual_agent"
    title = "视觉理解 Agent"

    async def run(self, ctx: SharedContext) -> VisualAgentOutput:
        t0 = time.perf_counter()
        if mllm_client.is_live_ready() and ctx.image_path and ctx.image_path.exists() and not ctx.visual_override:
            user_prompt = "请客观精细解析这张待核验图片的人物外貌与动作、场景环境、画面文字(OCR)及可辨识地标/公众人物线索，严格按 JSON 返回。"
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
