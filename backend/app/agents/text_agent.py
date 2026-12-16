from __future__ import annotations

import time
from typing import Any

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.schemas import TextAgentOutput

TEXT_SYSTEM_PROMPT = """你是一名精准的“文本抽取 Agent”，负责从待检新闻配文中抽取可核验的事件要素并生成用于外部知识库检索的简明 Query。
以下为少样本示例（Few-Shot）：
示例输入：
"2026年8月强台风登陆上海陆家嘴地铁站导致严重积水倒灌，消防人员正划橡皮艇转移被困市民。"
示例输出：
{
  "subject_entities": ["台风", "陆家嘴地铁站", "消防人员", "橡皮艇"],
  "claimed_time": "2026年8月",
  "claimed_location": "上海陆家嘴地铁站",
  "key_claims": ["2026年8月强台风登陆上海", "陆家嘴地铁站严重积水倒灌", "消防人员划橡皮艇转移市民"],
  "retrieval_queries": ["2026年8月 上海 陆家嘴地铁站 台风 内涝", "上海 地铁站 橡皮艇 暴雨救援"]
}

重要语言规则：
- 若输入配文为英文新闻（如 NewsCLIPpings / VisualNews），`retrieval_queries` 必须保留原始英文专有名词（人名、地名、机构、赛事与事件词），切勿翻译为中文，以便精准命中英文新闻知识库；`subject_entities`、`claimed_location` 也可保留英文原文。
请对用户输入配文严格返回同样结构的纯 JSON 对象（生成 2~3 条简明检索 Query，不要输出多余文字）。"""


class TextAgent:
    name = "text_agent"
    title = "文本抽取 Agent"

    async def run(self, ctx: SharedContext) -> TextAgentOutput:
        t0 = time.perf_counter()
        if mllm_client.is_live_ready() and not ctx.visual_override:
            parsed, retries = await mllm_client.chat_json(
                system_prompt=TEXT_SYSTEM_PROMPT,
                user_prompt=f"待检配文：\n{ctx.caption}",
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
                result.retrieval_queries = [ctx.caption[:48]]
        else:
            result = local_engine.extract_text(ctx.caption)

        result.latency_ms = max(8, int((time.perf_counter() - t0) * 1000))
        ctx.text_output = result
        return result


def _to_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []
