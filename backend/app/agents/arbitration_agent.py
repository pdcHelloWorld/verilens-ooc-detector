from __future__ import annotations

import json
import time

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.schemas import ArbitrationOutput, DimensionVerdict, ReasoningStep

REWRITE_SYSTEM_PROMPT = """你是图文失实检测系统的“仲裁 Agent（Query 改写子模块）”。
首轮仅根据配文检索外部知识库时，未能命中高于阈值的有效证据（可能由于配文过于具体、含错位事件或偏门表述）。
请结合【视觉理解 Agent 识别出的客观人物/场景/地标特征】与【配文中最核心的 2~3 个专有名词】，改写出 2 条更简洁聚焦核心实体与主题词的英文检索 Query，以便从 VisualNews 外部历史新闻库中召回背景佐证。
严格返回 JSON：{"rewritten_queries": ["Query1", "Query2"]}"""

ARBITRATION_SYSTEM_PROMPT = """你是图文失实检测系统的“仲裁 Agent”。你需要综合以下三方信息：
1. 视觉理解 Agent 的客观画面解析（独立看图得出的人物外貌/身份线索、动作、场景、OCR 与环境）
2. 文本抽取 Agent 的配文声明要素（声称的人物、机构、时间、地点与事件）
3. 证据检索 Agent 从防同源泄漏 VisualNews 外部知识库召回的带编号背景档案（如 [VN_TR_12345]）

重要背景说明（防泄漏 RAG 评测规范）：
- 外部知识库经过严格防同源泄漏去重，因此**绝不会**包含待检图片本身或原配文的逐字拷贝，而是包含同一人物、机构、地点或相关历史事件的独立背景报道。
- 请基于“背景档案佐证 + 客观视觉与配文逻辑交叉核验”综合裁决，**不要因为知识库里没有逐字一模一样的原新闻就机械判为“证据不足”！**

裁决规则（严格执行）：
1. **脱离语境失实（`display_status: "INCONSISTENT"`, `binary_label: 1`）**：
   只要满足以下任一条件，必须果断判为失实：
   - 画面中呈现的人物身份/外貌特征（如性别、年龄、肤色、发色、人数）、核心物体、动作或场景环境与配文声明存在明确矛盾；
   - 或外部背景档案揭示配文中的人物、时间、地点、届次或事件语境与画面实际场景不符（张冠李戴 / 旧图新用 / 异地错位）。
2. **图文一致（`display_status: "CONSISTENT"`, `binary_label: 0`）**：
   当画面客观主体、人物特征、动作及场景环境与配文核心声明高度吻合、未见任何跨模态冲突，且召回的外部背景证据支持相关人物/机构/活动背景（或常识与视觉线索充分支持且无外部证伪）时，应明确判为 `CONSISTENT`，并在 `cited_evidence_ids` 中绑定相关佐证档案编号。
3. **证据不足待核（`display_status: "INSUFFICIENT_EVIDENCE"`, `binary_label: 0`, `insufficient_evidence: true`）**：
   **仅当**经过两轮检索后外部有效证据完全为空（`retrieved_evidences` 为空数组），**且**画面本身缺乏足够可辨识的人物/地标/动作线索以至于无法从图文逻辑确认一致性或冲突时，才切换保守模式标记 `INSUFFICIENT_EVIDENCE`。
4. **证据编号绑定规范**：
   `cited_evidence_ids` 中只能填写本次输入 `retrieved_evidences` 里真实存在的 `evidence_id`，严禁编造编号。

请严格返回以下纯 JSON 结构（不要输出多余解释）：
{
  "display_status": "CONSISTENT | INCONSISTENT | INSUFFICIENT_EVIDENCE",
  "display_label_zh": "图文一致 | 脱离语境失实 | 证据不足待核",
  "binary_label": 0 或 1,
  "confidence": 0.0~1.0之间的浮点数,
  "insufficient_evidence": true 或 false,
  "verdict_summary": "一句清晰精准的中文总结核心判定、三维度比对结论及引用证据编号",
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
  "conservative_mode_note": "仅当 display_status 为 INSUFFICIENT_EVIDENCE 或无外部有效证据时说明，否则为空字符串"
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

    # Guardrail: if valid external evidences WERE found and verdict is CONSISTENT/INCONSISTENT, insufficient_evidence is False
    has_ev = len(valid_evidence_ids) > 0
    insuff = bool(parsed.get("insufficient_evidence", not has_ev))
    if status in ("CONSISTENT", "INCONSISTENT") and has_ev:
        insuff = False
    if status == "INSUFFICIENT_EVIDENCE":
        insuff = True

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
        conservative_mode_note=str(parsed.get("conservative_mode_note", "")) if insuff else "",
    )
