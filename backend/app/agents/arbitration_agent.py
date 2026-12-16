from __future__ import annotations

import json
import time

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.schemas import ArbitrationOutput, DimensionVerdict, ReasoningStep

REWRITE_SYSTEM_PROMPT = """你是图文失实检测系统的“仲裁 Agent（Query 改写子模块）”。
首轮仅根据配文检索外部知识库时，未能命中高于阈值的有效证据（可能由于配文含虚构专名、模糊指代或移花接木）。
请结合【视觉理解 Agent 的客观画面特征】与【配文核心要素】，改写出 2 条更聚焦视觉地标/场景特征/客观主体或知名人物身份的简明检索 Query，用于发起第 2 轮补充检索。
重要：若配文为英文新闻，改写的 Query 必须使用英文关键词（可结合视觉识别出的著名人物/地标/机构英文名）；若配文为中文则使用中文。
严格返回 JSON：{"rewritten_queries": ["Query1", "Query2"]}"""

ARBITRATION_SYSTEM_PROMPT = """你是图文失实检测系统的“仲裁 Agent”。你需要综合以下三方信息：
1. 视觉理解 Agent 的客观画面描述（人物数量/外貌特征/服装/动作、具体场景、地标、画面文字OCR、时间天气线索）
2. 文本抽取 Agent 的配文声明要素（声称人物、时间、地点、事件动作）
3. 证据检索 Agent 从外部知识库召回的带编号证据（如 [E001]、[VN_TR_12345]）

请从【主体一致性】【时空一致性】【事件逻辑一致性】三个维度逐一交叉裁决，判断该图文是否存在“张冠李戴 / 旧图新用 / 异地错位 / 人物或事件不符”等脱离语境失实（Out-of-Context, OOC）。
关键裁决规则：
1. 仔细比对画面实际呈现的人物身份/性别/人数/动作/职业/场景与配文声明是否匹配。只要画面中的关键人物、核心物体、动作或场景环境与配文声明存在明确不一致（例如：配文写人物A做某事，画面实为人物B或完全无关场景；或配文声称某事件/地点，画面特征或外部档案明确指向另一事件），必须果断判定 `display_status: "INCONSISTENT"` 且 `binary_label: 1`。
2. 只有在主体、场景与事件逻辑均与图片高度吻合且未被外部证据证伪时，才判为 `CONSISTENT`（`binary_label: 0`）。
3. 若外部有效证据为空：须切换保守模式将 `insufficient_evidence` 设为 `true`；若图文内生逻辑已存在明显矛盾（人物/物体/场景/动作不符），仍应判 `display_status: "INCONSISTENT"`、`binary_label: 1`；仅当画面与配文内生高度吻合但缺乏外部报道佐证时，判 `display_status: "INSUFFICIENT_EVIDENCE"`、`binary_label: 0`。
4. 若引用外部证据，每条基于外部事实的判据必须在 `cited_evidence_ids` 中严格绑定输入的真实证据编号，绝不编造不存在的编号。

请严格返回以下纯 JSON 结构（不要输出多余解释）：
{
  "display_status": "CONSISTENT | INCONSISTENT | INSUFFICIENT_EVIDENCE",
  "display_label_zh": "图文一致 | 脱离语境失实 | 证据不足待核",
  "binary_label": 0 或 1,
  "confidence": 0.0~1.0之间的浮点数,
  "insufficient_evidence": true 或 false,
  "verdict_summary": "一句清晰精准的中文总结核心判定、冲突点及关键证据",
  "dimensions": [
    {"dimension": "subject", "label": "主体一致性", "status": "MATCH|CONFLICT|UNCERTAIN", "explanation": "...", "cited_evidence_ids": []},
    {"dimension": "spatiotemporal", "label": "时空一致性", "status": "MATCH|CONFLICT|UNCERTAIN", "explanation": "...", "cited_evidence_ids": []},
    {"dimension": "event_logic", "label": "事件逻辑一致性", "status": "MATCH|CONFLICT|UNCERTAIN", "explanation": "...", "cited_evidence_ids": []}
  ],
  "reasoning_steps": [
    {"step_index": 1, "title": "...", "detail": "...", "cited_evidence_ids": []},
    {"step_index": 2, "title": "...", "detail": "...", "cited_evidence_ids": []}
  ],
  "cited_evidence_ids": [],
  "conservative_mode_note": "若触发保守模式请说明，否则空字符串"
}"""


class ArbitrationAgent:
    name = "arbitration_agent"
    title = "仲裁 Agent"

    async def rewrite_queries(self, ctx: SharedContext) -> list[str]:
        assert ctx.visual_output is not None and ctx.text_output is not None
        if mllm_client.is_live_ready() and not ctx.visual_override:
            user_prompt = json.dumps(
                {
                    "visual": ctx.visual_output.model_dump(exclude={"image_meta", "latency_ms", "retry_count"}),
                    "text": ctx.text_output.model_dump(exclude={"latency_ms", "retry_count"}),
                },
                ensure_ascii=False,
            )
            try:
                parsed, _ = await mllm_client.chat_json(
                    system_prompt=REWRITE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    use_vision=False,
                    temperature=0.2,
                )
                rewritten = parsed.get("rewritten_queries", [])
                if isinstance(rewritten, list) and rewritten:
                    return [str(q).strip() for q in rewritten if str(q).strip()][:2]
            except Exception:
                pass
        return local_engine.rewrite_queries_for_feedback(ctx.visual_output, ctx.text_output)

    async def run(self, ctx: SharedContext) -> ArbitrationOutput:
        assert ctx.visual_output is not None and ctx.text_output is not None
        t0 = time.perf_counter()
        evidences = ctx.retrieval_output.final_evidences if ctx.retrieval_output else []
        re_triggered = bool(ctx.retrieval_output and ctx.retrieval_output.re_retrieval_triggered)

        if mllm_client.is_live_ready() and not ctx.visual_override:
            payload = {
                "caption": ctx.caption,
                "visual_analysis": ctx.visual_output.model_dump(exclude={"image_meta", "latency_ms", "retry_count"}),
                "text_extraction": ctx.text_output.model_dump(exclude={"latency_ms", "retry_count"}),
                "retrieved_evidences": [
                    {
                        "evidence_id": e.evidence_id,
                        "title": e.title,
                        "content": e.content,
                        "publish_date": e.publish_date,
                        "location": e.location,
                        "source_outlet": e.source_outlet,
                        "similarity_score": e.similarity_score,
                        "round_found": e.round_found,
                    }
                    for e in evidences
                ],
                "re_retrieval_triggered": re_triggered,
                "rewritten_queries": ctx.rewritten_queries,
            }
            parsed, _ = await mllm_client.chat_json(
                system_prompt=ARBITRATION_SYSTEM_PROMPT,
                user_prompt=json.dumps(payload, ensure_ascii=False),
                use_vision=False,
                temperature=0.1,
            )
            result = _parse_live_arbitration(
                parsed,
                valid_evidence_ids={e.evidence_id for e in evidences},
                re_triggered=re_triggered,
                rewritten_queries=ctx.rewritten_queries,
            )
        else:
            result = local_engine.arbitrate(
                visual=ctx.visual_output,
                text=ctx.text_output,
                evidences=evidences,
                re_retrieval_triggered=re_triggered,
                rewritten_queries=ctx.rewritten_queries,
                caption=ctx.caption,
                use_rag=ctx.use_rag,
            )

        result.latency_ms = max(10, int((time.perf_counter() - t0) * 1000))
        ctx.arbitration_output = result
        return result


def _parse_live_arbitration(
    parsed: dict,
    valid_evidence_ids: set[str],
    re_triggered: bool,
    rewritten_queries: list[str],
) -> ArbitrationOutput:
    status = str(parsed.get("display_status", "INSUFFICIENT_EVIDENCE")).upper()
    if status not in ("CONSISTENT", "INCONSISTENT", "INSUFFICIENT_EVIDENCE"):
        status = "INSUFFICIENT_EVIDENCE"

    label_map = {
        "CONSISTENT": "图文一致",
        "INCONSISTENT": "脱离语境失实",
        "INSUFFICIENT_EVIDENCE": "证据不足待核",
    }
    binary_label = int(parsed.get("binary_label", 1 if status == "INCONSISTENT" else 0))
    binary_label = 1 if binary_label == 1 else 0
    conf = float(parsed.get("confidence", 0.75))
    conf = max(0.0, min(1.0, conf))

    def _clean_cites(raw) -> list[str]:
        if not isinstance(raw, list):
            return []
        return [str(x).strip("[] ") for x in raw if str(x).strip("[] ") in valid_evidence_ids]

    dims: list[DimensionVerdict] = []
    for d in parsed.get("dimensions", []):
        dim_key = str(d.get("dimension", "subject"))
        if dim_key not in ("subject", "spatiotemporal", "event_logic"):
            continue
        d_status = str(d.get("status", "UNCERTAIN")).upper()
        if d_status not in ("MATCH", "CONFLICT", "UNCERTAIN"):
            d_status = "UNCERTAIN"
        dims.append(
            DimensionVerdict(
                dimension=dim_key,  # type: ignore[arg-type]
                label=str(d.get("label", dim_key)),
                status=d_status,  # type: ignore[arg-type]
                explanation=str(d.get("explanation", "")),
                cited_evidence_ids=_clean_cites(d.get("cited_evidence_ids")),
            )
        )

    steps: list[ReasoningStep] = []
    for i, s in enumerate(parsed.get("reasoning_steps", []), start=1):
        steps.append(
            ReasoningStep(
                step_index=int(s.get("step_index", i)),
                title=str(s.get("title", f"步骤 {i}")),
                detail=str(s.get("detail", "")),
                cited_evidence_ids=_clean_cites(s.get("cited_evidence_ids")),
            )
        )

    insuff = bool(parsed.get("insufficient_evidence", len(valid_evidence_ids) == 0))
    return ArbitrationOutput(
        display_status=status,  # type: ignore[arg-type]
        display_label_zh=str(parsed.get("display_label_zh") or label_map[status]),
        binary_label=binary_label,
        confidence=round(conf, 3),
        insufficient_evidence=insuff,
        re_retrieval_triggered=re_triggered,
        rewritten_queries=rewritten_queries,
        verdict_summary=str(parsed.get("verdict_summary", "")),
        dimensions=dims,
        reasoning_steps=steps,
        cited_evidence_ids=_clean_cites(parsed.get("cited_evidence_ids")),
        conservative_mode_note=str(parsed.get("conservative_mode_note", "")),
    )
