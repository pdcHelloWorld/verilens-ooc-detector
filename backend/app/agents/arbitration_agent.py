from __future__ import annotations

import json
import re
import time

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.schemas import ArbitrationOutput, DimensionVerdict, ReasoningStep

_EVIDENCE_ID_RE = re.compile(r"(VN_TR_\d+|WEB_LIVE_\d+|VN_CUSTOM_[A-Z0-9]+)")

REWRITE_SYSTEM_PROMPT = """你是图文失实检测系统的“仲裁 Agent（纯视觉侧补检 Query 改写模块）”。
首轮仅根据“配文”检索的外部证据为空，或与“视觉理解 Agent 独立识别的画面内容”对齐度较低。
你需要构造 2 条简洁精准的**英文**检索 Query，**严格仅依据画面客观视觉线索**从 VisualNews 历史档案库中反查图片本身的真实出处：
- **严禁污染铁律**：输入只提供盲视视觉分析结果，**绝对不要引入或猜测任何配文中的人名、事件名或场馆名**，以确保第2轮召回的 `visual_side_round2` 证据完全独立于配文！
- **Query 1（视觉物体 / OCR / 服饰时代线索）**：提取画面 OCR 文字、独特服装/制服/年代道具/车辆/标志性建筑/国旗/标语等英文关键词。
- **Query 2（人物动作与场馆环境线索）**：提取画面中明确可确认的著名公众人物（切忌把对侧脸或模糊人脸的猜测姓名写入 Query）、核心动作与具体环境特征的英文关键词。
严格返回纯 JSON：{"rewritten_queries": ["Pure Visual Query 1", "Pure Visual Query 2"]}"""

ARBITRATION_SYSTEM_PROMPT = """你是图文失实检测系统的“仲裁 Agent（双向证据反偏误裁决器）”。你需要综合以下输入：
1. 视觉理解 Agent 的第1轮独立客观画面解析（未看配文时提取的人物性别/年龄/族裔/人数、服饰、动作、物品、场景、OCR）
2. 文本抽取 Agent 的配文声明要素（声称人物、机构、时间、地点、具体事件）
3. 证据检索 Agent 召回的外部 VisualNews 档案（严格区分 `evidence_role`）：
   - `caption_side_round1`（第1轮·配文侧证据）：由配文检索而来，仅能证明“配文所述人物/事件在现实中存在”，**绝不能单独用来证明当前图片就是该事件！**
   - `visual_side_round2`（第2轮·纯视觉侧补检证据）：严格仅由画面视觉特征反查而来，用于核验图片本身的真实出处与历史背景。
4. `targeted_visual_recheck`（可选，仅在第2轮反馈触发时提供）：由视觉理解 Agent 对照第1轮盲视观察重看原图像素生成的对抗式复核报告（包含 `visual_verdict: HARD_CONFLICT | COMPATIBLE`、置信度与像素级发现）。

【精准裁决准则（兼顾反确认偏误、像素级复核与低误报）】：
1. **反确认偏误铁律**：脱离语境（Out-of-Context）失实新闻常使用完全真实的配文搭配另一场合的历史照片。绝不能因为第1轮配文侧证据证明“配文人物/事件确有其事”就直接判为图文一致！必须逐项核验画面客观事实与配文是否真正吻合。
2. **明确客观矛盾 → 果断判定 `INCONSISTENT`（`binary_label: 1`）**：
   只要存在以下**至少一项确凿矛盾**，即判为 `INCONSISTENT`：
   - 人物基本客观属性或角色造型不符（人数、性别、族裔、明显年龄段、合影对象、时代服饰/道具与配文人物或作品明显矛盾）；
   - 拍摄形态与主体身份语境明显不符（例如灰底便服警方嫌疑人登记照 mugshot 配执勤警官报道，或娱乐/体育演出全景配特定个人演讲报道）；
   - 核心可视动作/中心视觉物件/核心事件明显不符（如配文明确描述画面展示演讲者发言、观看视频屏幕上的远程证人、举奖杯、签字等，但画面中完全缺失该中心视觉主体或物件，实为无关活动）；
   - 场景/场馆/室内外环境/昼夜光照/画面 OCR 文字、标语、队服、封面与配文明显冲突；
   - 第2轮视觉侧补检证据提供了反证，表明画面实际属于另一事件、另一时间或另一地点；
   - **第2轮对抗式定向像素复核（`targeted_visual_recheck`）给出了 `HARD_CONFLICT`、置信度 ≥ 0.72 且指出了具体确凿的像素级事实矛盾**，应充分采信并判为 `INCONSISTENT`！
3. **防止“盲识人脸猜测”与“比喻过度解读”导致误报（极重要！）**：
   - 第1轮中视觉 Agent 故意看不到配文，若仅在首轮对侧脸/远景盲猜了相似姓名，但人物客观属性、服饰、动作、场景均兼容且未出现像素级硬矛盾，切忌误判为 `INCONSISTENT`；
   - 若配文仅包含未入镜的背景前因、修辞比喻或无法单凭普通讲台/肖像照证伪的具体年份，而画面核心人物与场合均吻合，应判为 `CONSISTENT`（`binary_label: 0`）！
4. **证据不足待核（`INSUFFICIENT_EVIDENCE`）**：仅当两轮有效证据均为空 **且** 画面本身极其模糊/缺乏可辨识主体与场景线索时才使用。
5. **证据编号绑定**：`cited_evidence_ids` 仅可填写输入 `retrieved_evidences` 中真实存在的 `evidence_id`。

请严格返回以下纯 JSON 结构（不要输出多余解释）：
{
  "display_status": "CONSISTENT | INCONSISTENT | INSUFFICIENT_EVIDENCE",
  "display_label_zh": "图文一致 | 脱离语境失实 | 证据不足待核",
  "binary_label": 0 或 1,
  "confidence": 0.0~1.0之间的浮点数,
  "insufficient_evidence": true 或 false,
  "verdict_summary": "一句清晰精准的中文总结核心判定、关键视觉/证据依据及引用证据编号",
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
  "conservative_mode_note": "仅当 display_status 为 INSUFFICIENT_EVIDENCE 时说明，否则为空字符串"
}"""


class ArbitrationAgent:
    name = "arbitration_agent"
    title = "仲裁 Agent"

    async def rewrite_queries(self, ctx: SharedContext) -> list[str]:
        assert ctx.visual_output is not None and ctx.text_output is not None
        if not mllm_client.is_live_ready():
            raise RuntimeError("请先在模型配置中填入有效的 API Key。")
        user_prompt = json.dumps(
            {
                "visual_independent_analysis": ctx.visual_output.model_dump(
                    exclude={"image_meta", "latency_ms", "retry_count", "targeted_visual_check"}
                ),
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
        # Deterministic visual-only fallback query from Round-1 visual entities/OCR
        parts = list(ctx.visual_output.entities[:3]) + list(ctx.visual_output.ocr_text[:2])
        if ctx.visual_output.location_cues:
            parts.append(ctx.visual_output.location_cues)
        fallback = " ".join(p for p in parts if p).strip() or ctx.visual_output.scene or "news scene"
        return [fallback[:120]]

    async def run(self, ctx: SharedContext) -> ArbitrationOutput:
        assert ctx.visual_output is not None and ctx.text_output is not None
        if not mllm_client.is_live_ready():
            raise RuntimeError("请先在模型配置中填入有效的 API Key。")
        t0 = time.perf_counter()
        evidences = ctx.retrieval_output.final_evidences if ctx.retrieval_output else []
        re_triggered = bool(ctx.retrieval_output and ctx.retrieval_output.re_retrieval_triggered)

        payload = {
            "caption": ctx.caption,
            "visual_analysis": ctx.visual_output.model_dump(
                exclude={"image_meta", "latency_ms", "retry_count", "targeted_visual_check"}
            ),
            "text_extraction": ctx.text_output.model_dump(exclude={"latency_ms", "retry_count"}),
            "retrieved_evidences": [
                {
                    "evidence_id": e.evidence_id,
                    "source_type": e.source_type,
                    "evidence_role": (
                        "live_web_supplement"
                        if e.source_type == "live_web"
                        else ("visual_side_round2" if e.round_found > 1 else "caption_side_round1")
                    ),
                    "title": e.title,
                    "content": e.content,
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
        if ctx.targeted_visual_check is not None:
            payload["targeted_visual_recheck"] = ctx.targeted_visual_check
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

        result.latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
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
    raw_bin = int(parsed.get("binary_label", 1 if status == "INCONSISTENT" else 0))
    if status == "INCONSISTENT":
        binary_label = 1
    elif status == "CONSISTENT":
        binary_label = 0
    else:
        binary_label = 1 if raw_bin == 1 else 0
    conf = float(parsed.get("confidence", 0.75))
    conf = max(0.0, min(1.0, conf))

    def _clean_cites(raw, fallback_text: str = "") -> list[str]:
        out: list[str] = []
        if isinstance(raw, list):
            for x in raw:
                cid = str(x).strip("[] ")
                if cid in valid_evidence_ids and cid not in out:
                    out.append(cid)
        if fallback_text:
            for m in _EVIDENCE_ID_RE.findall(fallback_text):
                if m in valid_evidence_ids and m not in out:
                    out.append(m)
        return out

    dims: list[DimensionVerdict] = []
    for d in parsed.get("dimensions", []):
        dim_key = str(d.get("dimension", "subject"))
        if dim_key not in ("subject", "spatiotemporal", "event_logic"):
            continue
        d_status = str(d.get("status", "UNCERTAIN")).upper()
        if d_status not in ("MATCH", "CONFLICT", "UNCERTAIN"):
            d_status = "UNCERTAIN"
        exp_text = str(d.get("explanation", ""))
        dims.append(
            DimensionVerdict(
                dimension=dim_key,  # type: ignore[arg-type]
                label=str(d.get("label", dim_key)),
                status=d_status,  # type: ignore[arg-type]
                explanation=exp_text,
                cited_evidence_ids=_clean_cites(d.get("cited_evidence_ids"), exp_text),
            )
        )

    steps: list[ReasoningStep] = []
    for i, s in enumerate(parsed.get("reasoning_steps", []), start=1):
        detail_text = str(s.get("detail", ""))
        steps.append(
            ReasoningStep(
                step_index=int(s.get("step_index", i)),
                title=str(s.get("title", f"步骤 {i}")),
                detail=detail_text,
                cited_evidence_ids=_clean_cites(s.get("cited_evidence_ids"), detail_text),
            )
        )

    has_ev = len(valid_evidence_ids) > 0
    insuff = bool(parsed.get("insufficient_evidence", not has_ev))
    if status in ("CONSISTENT", "INCONSISTENT") and has_ev:
        insuff = False
    if status == "INSUFFICIENT_EVIDENCE":
        insuff = True

    verdict_summary = str(parsed.get("verdict_summary", ""))
    top_cites = _clean_cites(parsed.get("cited_evidence_ids"), verdict_summary)
    for d in dims:
        for c in d.cited_evidence_ids:
            if c not in top_cites:
                top_cites.append(c)
    for st in steps:
        for c in st.cited_evidence_ids:
            if c not in top_cites:
                top_cites.append(c)

    return ArbitrationOutput(
        display_status=status,  # type: ignore[arg-type]
        display_label_zh=str(parsed.get("display_label_zh") or label_map[status]),
        binary_label=binary_label,
        confidence=round(conf, 3),
        insufficient_evidence=insuff,
        re_retrieval_triggered=re_triggered,
        rewritten_queries=rewritten_queries,
        verdict_summary=verdict_summary,
        dimensions=dims,
        reasoning_steps=steps,
        cited_evidence_ids=top_cites,
        conservative_mode_note=str(parsed.get("conservative_mode_note", "")) if insuff else "",
    )
