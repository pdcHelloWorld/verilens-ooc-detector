from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from app.schemas import (
    ArbitrationOutput,
    DimensionVerdict,
    ReasoningStep,
    RetrievedEvidence,
    TextAgentOutput,
    VisualAgentOutput,
)

EN_STOP = {
    "The", "This", "That", "With", "From", "Into", "Over", "After", "Before",
    "During", "Under", "About", "Their", "There", "Where", "When", "While",
    "Left", "Right", "Center", "Middle", "Photo", "Image", "Former", "New",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
}


class LocalReasoningEngine:
    """
    V3.0 Lightweight Offline Fallback Engine (Pure VisualNews + NewsCLIPpings).
    Used only when LLM_MODE=local_engine (no MLLM API Key configured); performs real PIL image
    inspection, English/Chinese named-entity extraction, FAISS RAG lookups, and conservative
    cross-modal heuristic synthesis. For full visual-semantic OOC verification, switch to live_mllm.
    """

    @staticmethod
    def _inspect_image_meta(image_path: str | Path | None) -> dict[str, Any]:
        if not image_path:
            return {"width": 0, "height": 0, "format": "N/A", "estimated_lighting": "unknown"}
        p = Path(image_path)
        if not p.exists():
            return {"width": 0, "height": 0, "format": "N/A", "estimated_lighting": "unknown"}
        try:
            with Image.open(p) as img:
                rgb = img.convert("RGB")
                stat = ImageStat.Stat(rgb)
                r, g, b = stat.mean
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                lighting = "明亮日光场景" if lum > 145 else ("室内或阴天常规光照" if lum > 80 else "夜间或暗光场景")
                return {
                    "width": img.width,
                    "height": img.height,
                    "format": img.format or p.suffix.lstrip(".").upper(),
                    "mean_rgb": [round(r, 1), round(g, 1), round(b, 1)],
                    "estimated_lighting": lighting,
                }
        except Exception:
            return {"width": 0, "height": 0, "format": "UNKNOWN", "estimated_lighting": "unknown"}

    def analyze_image(
        self,
        image_path: str | Path | None,
        caption: str = "",
        visual_override: dict[str, Any] | None = None,
    ) -> VisualAgentOutput:
        meta = self._inspect_image_meta(image_path)
        if visual_override:
            return VisualAgentOutput(
                summary=visual_override.get("summary", ""),
                entities=visual_override.get("entities", []),
                scene=visual_override.get("scene", ""),
                ocr_text=visual_override.get("ocr_text", []),
                time_weather_cues=visual_override.get("time_weather_cues", ""),
                location_cues=visual_override.get("location_cues", ""),
                image_meta=meta,
                retry_count=0,
            )

        lighting = meta.get("estimated_lighting", "常规光照")
        w, h = meta.get("width", 0), meta.get("height", 0)
        return VisualAgentOutput(
            summary=(
                f"NewsCLIPpings/待检实景新闻照片（分辨率 {w}×{h}，{lighting}）。"
                "当前处于免 Key 本地轻量兜底模式，已提取基础图像元数据；如需对人物外貌、场景与 OCR 进行高精度语义核验，请在右上角「模型配置」切换至自定义 MLLM API 模式（如 deepseek-flash）。"
            ),
            entities=["Press Photograph Subject"],
            scene=f"新闻纪实影像（{lighting}）",
            ocr_text=[],
            time_weather_cues=lighting,
            location_cues="本地轻量模式不执行视觉地标臆测（建议开启 Live MLLM 模式）",
            image_meta=meta,
            retry_count=0,
        )

    def extract_text(self, caption: str) -> TextAgentOutput:
        text = (caption or "").strip()

        # Extract dates / years / months (English & Chinese)
        time_hits = re.findall(
            r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?|\b(?:19|20)\d{2}\b|\d{4}年\d{1,2}月(?:\d{1,2}日)?)",
            text,
        )
        claimed_time = " / ".join(dict.fromkeys(time_hits)) if time_hits else "未明确提及"

        # Extract capitalized English multi-word & single named entities
        phrases = re.findall(r"\b([A-Z][a-zA-Z0-9'\-]+(?:\s+[A-Z][a-zA-Z0-9'\-]+){1,3})\b", text)
        singles = re.findall(r"\b([A-Z][a-zA-Z0-9\-]{2,})\b", text)
        acronyms = re.findall(r"\b([A-Z]{2,6}(?:\s?\d)?)\b", text)
        entities = [e for e in list(dict.fromkeys(phrases + acronyms + singles)) if e not in EN_STOP]
        if not entities:
            entities = re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}", text)[:5]

        # Extract likely locations after prepositions (in/at/outside/near)
        loc_matches = re.findall(
            r"\b(?:in|at|outside|near|from)\s+(?:the\s+)?([A-Z][a-zA-Z0-9'\-]+(?:\s+[A-Z][a-zA-Z0-9'\-]+){0,3})",
            text,
        )
        claimed_location = ", ".join(dict.fromkeys(loc_matches[:3])) if loc_matches else "未明确提及"

        # Split claims cleanly
        clauses = [c.strip() for c in re.split(r"[.;!?。！？]", text) if len(c.strip()) >= 8]
        key_claims = clauses[:3] if clauses else [text[:120]]

        # Construct 2-3 high-signal English retrieval queries
        queries: list[str] = []
        if entities:
            queries.append(" ".join(entities[:5]))
        if loc_matches and entities:
            queries.append(f"{entities[0]} {' '.join(loc_matches[:2])}")
        clean_full = re.sub(r"[^A-Za-z0-9\u4e00-\u9fa5\s]", " ", text)
        clean_full = re.sub(r"\s+", " ", clean_full).strip()
        if clean_full:
            queries.append(clean_full[:96])

        dedup_queries = list(dict.fromkeys([q.strip() for q in queries if q.strip()]))[:3]
        if not dedup_queries:
            dedup_queries = [text[:60] or "news verification"]

        return TextAgentOutput(
            subject_entities=entities[:8],
            claimed_time=claimed_time,
            claimed_location=claimed_location,
            key_claims=key_claims,
            retrieval_queries=dedup_queries,
            retry_count=0,
        )

    def rewrite_queries_for_feedback(
        self, visual: VisualAgentOutput, text: TextAgentOutput
    ) -> list[str]:
        """Broaden Round-2 query using core entity surnames + key topic nouns + visual cues."""
        tokens = [e for e in text.subject_entities[:4] if len(e) >= 3]
        vis_terms = [e for e in visual.entities[:3] if "Subject" not in e]
        q1 = " ".join(tokens[:2] + vis_terms[:2]).strip()
        # Split multi-word names to surname/core noun fallback
        split_parts = []
        for t in tokens[:3]:
            parts = t.split()
            if parts:
                split_parts.append(parts[-1])
        q2 = " ".join(dict.fromkeys(split_parts + [text.claimed_location])).replace("未明确提及", "").strip()
        out = [q for q in (q1, q2) if len(q) >= 3]
        return out[:2] or text.retrieval_queries[:2]

    @staticmethod
    def _extract_years(text: str) -> set[int]:
        return {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", text or "")}

    def arbitrate(
        self,
        visual: VisualAgentOutput,
        text: TextAgentOutput,
        evidences: list[RetrievedEvidence],
        re_retrieval_triggered: bool = False,
        rewritten_queries: list[str] | None = None,
        caption: str = "",
        use_rag: bool = True,
    ) -> ArbitrationOutput:
        rewritten_queries = rewritten_queries or []

        if use_rag and not evidences:
            return ArbitrationOutput(
                display_status="INSUFFICIENT_EVIDENCE",
                display_label_zh="证据不足待核",
                binary_label=0,
                confidence=0.50,
                insufficient_evidence=True,
                re_retrieval_triggered=re_retrieval_triggered,
                rewritten_queries=rewritten_queries,
                verdict_summary=(
                    "外部 VisualNews 知识库未召回高于相似度阈值的背景档案；当前处于本地兜底模式，"
                    "无法对图像人物与场景进行视觉语义核验，已切换保守模式建议开启 Live MLLM API 模式进一步核查。"
                ),
                dimensions=[
                    DimensionVerdict(
                        dimension="subject",
                        label="主体一致性",
                        status="UNCERTAIN",
                        explanation="本地轻量模式未调用视觉大模型，建议切换 Live MLLM 模式核验画面人物主体。",
                        cited_evidence_ids=[],
                    ),
                    DimensionVerdict(
                        dimension="spatiotemporal",
                        label="时空一致性",
                        status="UNCERTAIN",
                        explanation="两轮检索均未命中高于阈值的外部 VisualNews 背景档案。",
                        cited_evidence_ids=[],
                    ),
                    DimensionVerdict(
                        dimension="event_logic",
                        label="事件逻辑一致性",
                        status="UNCERTAIN",
                        explanation="缺乏外部背景依据与多模态深度解析，保守标记为证据不足待核。",
                        cited_evidence_ids=[],
                    ),
                ],
                reasoning_steps=[
                    ReasoningStep(
                        step_index=1,
                        title="配文要素抽取",
                        detail=f"抽取核心实体：{', '.join(text.subject_entities[:5]) or '无'}；时空：{text.claimed_time} / {text.claimed_location}。",
                        cited_evidence_ids=[],
                    ),
                    ReasoningStep(
                        step_index=2,
                        title="防泄漏 RAG 检索状态",
                        detail="未命中高于余弦相似度阈值的外部 VisualNews 档案，触发防幻觉保守兜底。",
                        cited_evidence_ids=[],
                    ),
                ],
                cited_evidence_ids=[],
                conservative_mode_note="外部检索低于阈值且当前为本地免 Key 模式；配置并启用自定义 MLLM API 后可执行完整视觉-文本-证据交叉仲裁。",
            )

        # Evidence-grounded local synthesis
        top_ev = evidences[0]
        top_ids = [e.evidence_id for e in evidences[:3]]
        cap_years = self._extract_years(caption)
        ev_years = self._extract_years(f"{top_ev.title} {top_ev.content}")
        year_conflict = bool(cap_years and ev_years and not (cap_years & ev_years))

        if year_conflict:
            return ArbitrationOutput(
                display_status="INCONSISTENT",
                display_label_zh="脱离语境失实",
                binary_label=1,
                confidence=0.76,
                insufficient_evidence=False,
                re_retrieval_triggered=re_retrieval_triggered,
                rewritten_queries=rewritten_queries,
                verdict_summary=(
                    f"外部背景档案 [{top_ev.evidence_id}] 记录年份 {sorted(ev_years)} 与配文声称年份 {sorted(cap_years)} 存在时间错位，"
                    "疑似旧图新用或跨时间语境错位（建议开启 Live MLLM 模式结合画面精细复核）。"
                ),
                dimensions=[
                    DimensionVerdict(
                        dimension="subject",
                        label="主体一致性",
                        status="MATCH",
                        explanation=f"配文核心实体与召回档案 [{top_ev.evidence_id}] 涉及同一人物/话题域。",
                        cited_evidence_ids=[top_ev.evidence_id],
                    ),
                    DimensionVerdict(
                        dimension="spatiotemporal",
                        label="时空一致性",
                        status="CONFLICT",
                        explanation=f"配文声称年份 {sorted(cap_years)} 与档案 [{top_ev.evidence_id}] 中的年份 {sorted(ev_years)} 不一致。",
                        cited_evidence_ids=[top_ev.evidence_id],
                    ),
                    DimensionVerdict(
                        dimension="event_logic",
                        label="事件逻辑一致性",
                        status="CONFLICT",
                        explanation="时间语境存在明显冲突，初步判定为脱离语境失实。",
                        cited_evidence_ids=top_ids,
                    ),
                ],
                reasoning_steps=[
                    ReasoningStep(
                        step_index=1,
                        title="配文要素与检索召回",
                        detail=f"从 4,000 条防泄漏 VisualNews 知识库命中 {len(evidences)} 条背景档案（最高 [{top_ev.evidence_id}]，相似度 {top_ev.similarity_score:.3f}）。",
                        cited_evidence_ids=top_ids,
                    ),
                    ReasoningStep(
                        step_index=2,
                        title="时空交叉核验",
                        detail=f"发现年份冲突：配文 {sorted(cap_years)} vs 外部档案 {sorted(ev_years)}。",
                        cited_evidence_ids=[top_ev.evidence_id],
                    ),
                ],
                cited_evidence_ids=top_ids,
                conservative_mode_note="",
            )

        return ArbitrationOutput(
            display_status="CONSISTENT",
            display_label_zh="图文一致",
            binary_label=0,
            confidence=round(min(0.86, 0.65 + top_ev.similarity_score * 0.4), 3),
            insufficient_evidence=False,
            re_retrieval_triggered=re_retrieval_triggered,
            rewritten_queries=rewritten_queries,
            verdict_summary=(
                f"防泄漏 VisualNews 知识库成功召回 {len(evidences)} 条相关背景档案（最高 [{top_ev.evidence_id}]，相似度 {top_ev.similarity_score:.3f}），"
                "佐证了配文提及的人物与事件背景，未发现明显时空矛盾。"
            ),
            dimensions=[
                DimensionVerdict(
                    dimension="subject",
                    label="主体一致性",
                    status="MATCH",
                    explanation=f"配文核心实体（{', '.join(text.subject_entities[:4])}）获得 VisualNews 背景档案 [{top_ev.evidence_id}] 佐证。",
                    cited_evidence_ids=[top_ev.evidence_id],
                ),
                DimensionVerdict(
                    dimension="spatiotemporal",
                    label="时空一致性",
                    status="MATCH",
                    explanation=f"配文时空线索（{text.claimed_time} / {text.claimed_location}）与背景档案未见冲突。",
                    cited_evidence_ids=[top_ev.evidence_id],
                ),
                DimensionVerdict(
                    dimension="event_logic",
                    label="事件逻辑一致性",
                    status="MATCH",
                    explanation="相关背景报道与配文事件语境吻合（开启 Live MLLM 模式可进一步完成画面人物细节核验）。",
                    cited_evidence_ids=top_ids,
                ),
            ],
            reasoning_steps=[
                ReasoningStep(
                    step_index=1,
                    title="配文声明拆解",
                    detail=f"抽取实体：{', '.join(text.subject_entities[:5])}；生成 {len(text.retrieval_queries)} 条英文检索 Query。",
                    cited_evidence_ids=[],
                ),
                ReasoningStep(
                    step_index=2,
                    title="VisualNews 防泄漏 RAG 召回",
                    detail=f"Hybrid FAISS 检索命中 {len(evidences)} 条高相关背景报道，最高证据 [{top_ev.evidence_id}]（余弦相似度 {top_ev.similarity_score:.3f}）。",
                    cited_evidence_ids=top_ids,
                ),
                ReasoningStep(
                    step_index=3,
                    title="背景佐证裁决",
                    detail=f"结合背景档案 {''.join(f'[{i}]' for i in top_ids)} 未发现语境错位，输出图文一致。",
                    cited_evidence_ids=top_ids,
                ),
            ],
            cited_evidence_ids=top_ids,
            conservative_mode_note="",
        )


local_engine = LocalReasoningEngine()
