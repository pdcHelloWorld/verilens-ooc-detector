from __future__ import annotations

import time
from typing import Any

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.schemas import TextAgentOutput

TEXT_SYSTEM_PROMPT = """你是图文失实信息检测系统中的「文本抽取 Agent」。
请拆解新闻配文中的核心声称要素（主体、声称时间、声称地点、关键事件主张），并生成 2~3 条简明、高信息密度的外部事实检索 Query（尽量使用英文专有名词/人物/地点/事件关键词，以便匹配英文新闻档案库）。
严格返回纯 JSON：
{
  "subject_entities": ["核心人物/机构/主体"],
  "claimed_time": "配文声称的时间（未提及写“未明确提及”）",
  "claimed_location": "配文声称的地点（未提及写“未明确提及”）",
  "key_claims": ["可核验的关键事件声明1", "关键声明2"],
  "retrieval_queries": ["高密度英文检索Query1", "高密度英文检索Query2"]
}"""


class TextAgent:
    name = "text_agent"
    title = "文本抽取 Agent"

    async def run(self, ctx: SharedContext) -> TextAgentOutput:
        t0 = time.perf_counter()
        if not mllm_client.is_live_ready():
            raise RuntimeError("请先在模型配置中填入有效的 API Key。")

        parsed, retries = await mllm_client.chat_json(
            system_prompt=TEXT_SYSTEM_PROMPT,
            user_prompt=f"待核验新闻配文：\n{ctx.caption}\n\n请抽取核心声明要素并生成 2~3 条简明英文检索 Query，严格输出 JSON。",
            use_vision=False,
            temperature=0.1,
        )
        result = TextAgentOutput(
            subject_entities=_to_list(parsed.get("subject_entities")),
            claimed_time=str(parsed.get("claimed_time", "未明确提及") or "未明确提及"),
            claimed_location=str(parsed.get("claimed_location", "未明确提及") or "未明确提及"),
            key_claims=_to_list(parsed.get("key_claims")),
            retrieval_queries=_to_list(parsed.get("retrieval_queries"))[:3],
            retry_count=retries,
        )
        if not result.retrieval_queries:
            result.retrieval_queries = [ctx.caption[:64]]

        result.latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        ctx.text_output = result
        return result


def _to_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []
