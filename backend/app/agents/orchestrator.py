from __future__ import annotations

import asyncio
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator

from app.agents.arbitration_agent import ArbitrationAgent
from app.agents.context import SharedContext
from app.agents.retrieval_agent import RetrievalAgent
from app.agents.text_agent import TextAgent
from app.agents.visual_agent import VisualAgent
from app.config import settings
from app.llm.client import mllm_client
from app.schemas import DetectionResponse, RetrievalAgentOutput, RetrievedEvidence, VisualAgentOutput, WorkflowNodeTrace

_STOP_EN = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "after", "before",
    "man", "woman", "men", "women", "person", "people", "wearing", "suit", "shirt", "photo",
    "image", "scene", "background", "standing", "sitting", "looking", "holding", "white",
    "black", "blue", "grey", "gray", "dark", "light", "indoor", "outdoor", "daytime",
}


def compute_visual_evidence_alignment(
    visual: VisualAgentOutput,
    evidences: list[RetrievedEvidence],
) -> tuple[float, list[str]]:
    """
    Cross-Modal Evidence Coverage Check:
    Measures whether Round-1 (caption-driven) VisualNews KB evidences actually cover the distinctive
    entities/OCR/cues observed independently by VisualAgent.
    """
    kb_evidences = [e for e in evidences if getattr(e, "source_type", "knowledge_base") == "knowledge_base"]
    if not kb_evidences:
        return 0.0, []

    vis_text = " ".join(
        [visual.summary, visual.scene, visual.location_cues]
        + list(visual.entities or [])
        + list(visual.ocr_text or [])
    )
    vis_tokens = {
        tok.lower()
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{2,}\b", vis_text)
        if tok.lower() not in _STOP_EN
    }
    if not vis_tokens:
        return 0.0, []

    ev_blob = " ".join(f"{e.title} {e.content}" for e in kb_evidences).lower()
    matched = sorted(tok for tok in vis_tokens if tok in ev_blob)
    coverage = len(matched) / max(1, min(len(vis_tokens), 6))
    return round(min(1.0, coverage), 3), matched


def _fmt_retrieval_summary(round_label: str, kb_cnt: int, web_cnt: int, max_sim: float, threshold: float, vis_align: float | None = None) -> str:
    if kb_cnt == 0 and web_cnt == 0:
        return f"{round_label}未命中高于阈值 {threshold:.2f} 的有效证据（KB 最高 {max_sim:.2f}）"
    parts = [f"VisualNews 知识库 {kb_cnt} 条"]
    if web_cnt > 0:
        parts.append(f"实时联网 Wikipedia {web_cnt} 条")
    tail = f"最高 {max_sim:.2f}"
    if vis_align is not None:
        tail += f"，视觉对齐度 {vis_align:.2f}"
    return f"{round_label}命中 {' + '.join(parts)}（{tail}）"


class MultiAgentOrchestrator:
    """
    Lightweight Python Async Orchestration Engine:
    Shared Context + Sequential Main Pipeline + Single-Round Dual-Channel Cross-Modal Feedback Loop.
    """

    def __init__(self) -> None:
        self.visual_agent = VisualAgent()
        self.text_agent = TextAgent()
        self.retrieval_agent = RetrievalAgent()
        self.arbitration_agent = ArbitrationAgent()

    async def run_stream(
        self,
        image_path: Path | None,
        image_url: str,
        caption: str,
        use_rag: bool = True,
        enable_feedback: bool = True,
        enable_web_search: bool = False,
        visual_override: dict[str, Any] | None = None,
        similarity_threshold: float | None = None,
        pacing_ms: int = 0,
    ) -> AsyncGenerator[dict[str, Any], None]:
        if not mllm_client.is_live_ready():
            raise RuntimeError("请先在模型配置中填入 API Key")

        t_start = time.perf_counter()
        record_id = str(uuid.uuid4())
        provider = f"live_mllm ({settings.runtime.mllm_vision_model})"
        eff_threshold = round(
            float(settings.runtime.rag_similarity_threshold if similarity_threshold is None else similarity_threshold),
            2,
        )

        ctx = SharedContext(
            record_id=record_id,
            image_path=image_path,
            image_url=image_url,
            caption=caption,
            engine_mode="multi_agent",
            use_rag=use_rag,
            enable_feedback=enable_feedback,
            enable_web_search=enable_web_search,
            visual_override=visual_override,
            similarity_threshold=eff_threshold,
        )

        yield {
            "event": "workflow_start",
            "data": {
                "record_id": record_id,
                "llm_provider": provider,
                "threshold": eff_threshold,
            },
        }

        # Step 1: Visual Understanding Agent (Round 1 - strictly blind to caption)
        yield {
            "event": "node_start",
            "data": {"node_id": "visual_agent", "title": self.visual_agent.title, "round": 1},
        }
        vis_out = await self.visual_agent.run(ctx)
        vis_total_ms = vis_out.latency_ms
        ctx.workflow_trace.append(
            WorkflowNodeTrace(
                node_id="visual_agent",
                title=self.visual_agent.title,
                status="completed",
                round=1,
                latency_ms=vis_out.latency_ms,
                summary=f"识别出 {len(vis_out.entities)} 个画面实体，场景：{vis_out.scene[:36]}",
            )
        )
        yield {
            "event": "node_complete",
            "data": {
                "node_id": "visual_agent",
                "title": self.visual_agent.title,
                "round": 1,
                "latency_ms": vis_total_ms,
                "output": vis_out.model_dump(),
            },
        }

        # Step 2: Text Extraction Agent
        yield {
            "event": "node_start",
            "data": {"node_id": "text_agent", "title": self.text_agent.title, "round": 1},
        }
        txt_out = await self.text_agent.run(ctx)
        txt_total_ms = txt_out.latency_ms
        ctx.workflow_trace.append(
            WorkflowNodeTrace(
                node_id="text_agent",
                title=self.text_agent.title,
                status="completed",
                round=1,
                latency_ms=txt_out.latency_ms,
                summary=f"抽取时空（{txt_out.claimed_time} / {txt_out.claimed_location}），生成 {len(txt_out.retrieval_queries)} 条 Query",
            )
        )
        yield {
            "event": "node_complete",
            "data": {
                "node_id": "text_agent",
                "title": self.text_agent.title,
                "round": 1,
                "latency_ms": txt_total_ms,
                "output": txt_out.model_dump(),
            },
        }

        # Step 3: Evidence Retrieval Agent (Round 1 - Caption-driven)
        r1_log = None
        vis_align = 1.0
        matched_vis_toks: list[str] = []
        ret_total_ms = 0
        if use_rag:
            yield {
                "event": "node_start",
                "data": {"node_id": "retrieval_agent", "title": self.retrieval_agent.title, "round": 1},
            }
            r1_log = await self.retrieval_agent.run_round(ctx, queries=txt_out.retrieval_queries, round_num=1)
            ret_total_ms += r1_log.latency_ms
            vis_align, matched_vis_toks = compute_visual_evidence_alignment(vis_out, r1_log.valid_evidences)

            r1_empty = len(r1_log.valid_evidences) == 0
            r1_status = "warning" if r1_empty else "completed"
            ctx.workflow_trace.append(
                WorkflowNodeTrace(
                    node_id="retrieval_agent",
                    title=f"{self.retrieval_agent.title}（第1轮·配文侧）",
                    status=r1_status,  # type: ignore[arg-type]
                    round=1,
                    latency_ms=r1_log.latency_ms,
                    summary=_fmt_retrieval_summary(
                        "配文侧",
                        r1_log.kb_valid_count,
                        r1_log.web_valid_count,
                        r1_log.max_similarity,
                        r1_log.threshold,
                        vis_align=vis_align,
                    ),
                )
            )
            yield {
                "event": "node_complete",
                "data": {
                    "node_id": "retrieval_agent",
                    "title": self.retrieval_agent.title,
                    "round": 1,
                    "status": r1_status,
                    "latency_ms": ret_total_ms,
                    "output": ctx.retrieval_output.model_dump() if ctx.retrieval_output else {},
                },
            }
        else:
            ctx.retrieval_output = RetrievalAgentOutput()

        # Step 4: Arbitration Agent (Round 1 Preliminary Synthesis)
        yield {
            "event": "node_start",
            "data": {"node_id": "arbitration_agent", "title": self.arbitration_agent.title, "round": 1},
        }
        arb_out = await self.arbitration_agent.run(ctx)
        arb_total_ms = arb_out.latency_ms

        # Dual-Condition Single-Round Cross-Modal Feedback Gate
        need_r2 = False
        feedback_reason = ""
        if use_rag and enable_feedback and r1_log is not None:
            if r1_log.kb_valid_count == 0:
                need_r2 = True
                feedback_reason = (
                    f"首轮 VisualNews 知识库最高相似度 {r1_log.max_similarity:.2f} 低于阈值 {r1_log.threshold:.2f}，"
                    "触发仲裁 Agent 发起单轮「视觉侧 Query 改写补检 + 视觉定向像素复核」闭环"
                )
            elif arb_out.binary_label == 0 and arb_out.confidence <= 0.78 and vis_align < 0.20:
                need_r2 = True
                feedback_reason = (
                    f"首轮盲视解析未检出表层冲突，但视觉对齐度较低（{vis_align:.2f}）且仲裁置信度偏低（{arb_out.confidence:.2f}），"
                    "触发仲裁 Agent 发起单轮「视觉定向像素复核 + 跨模态证据补检」"
                )

        fb_wall_ms = 0
        if need_r2:
            yield {
                "event": "feedback_trigger",
                "data": {
                    "from_node": "arbitration_agent",
                    "to_node": "retrieval_agent",
                    "reason": feedback_reason,
                    "visual_alignment": vis_align,
                    "matched_visual_tokens": matched_vis_toks,
                },
            }

            t_fb = time.perf_counter()
            rewritten, vis_recheck = await asyncio.gather(
                self.arbitration_agent.rewrite_queries(ctx),
                self.visual_agent.verify_targeted(ctx),
            )
            fb_wall_ms = max(1, int((time.perf_counter() - t_fb) * 1000))
            ctx.rewritten_queries = rewritten
            ctx.workflow_trace.append(
                WorkflowNodeTrace(
                    node_id="query_rewrite",
                    title="单轮跨模态反馈（补检改写 + 定向视觉复核）",
                    status="feedback",
                    round=2,
                    latency_ms=fb_wall_ms,
                    summary=(
                        f"改写 {len(rewritten)} 条补检 Query；视觉定向复核："
                        f"{'发现确凿像素冲突' if vis_recheck.get('visual_verdict') == 'HARD_CONFLICT' else '像素基本兼容'}"
                        f"（置信度 {int(float(vis_recheck.get('confidence', 0.7)) * 100)}%）"
                    ),
                )
            )
            yield {
                "event": "node_start",
                "data": {
                    "node_id": "retrieval_agent",
                    "title": f"{self.retrieval_agent.title}（第2轮·视觉侧补检）",
                    "round": 2,
                    "rewritten_queries": rewritten,
                },
            }
            r2_log = await self.retrieval_agent.run_round(ctx, queries=rewritten, round_num=2)
            ret_total_ms += r2_log.latency_ms
            r2_status = "completed" if (r2_log.valid_evidences or (r1_log and r1_log.valid_evidences)) else "warning"
            ctx.workflow_trace.append(
                WorkflowNodeTrace(
                    node_id="retrieval_agent_r2",
                    title=f"{self.retrieval_agent.title}（第2轮·视觉侧补检）",
                    status=r2_status,  # type: ignore[arg-type]
                    round=2,
                    latency_ms=r2_log.latency_ms,
                    summary=_fmt_retrieval_summary(
                        "视觉侧补检",
                        r2_log.kb_valid_count,
                        r2_log.web_valid_count,
                        r2_log.max_similarity,
                        r2_log.threshold,
                    ),
                )
            )
            yield {
                "event": "node_complete",
                "data": {
                    "node_id": "retrieval_agent",
                    "title": self.retrieval_agent.title,
                    "round": 2,
                    "status": r2_status,
                    "latency_ms": ret_total_ms,
                    "rewritten_queries": rewritten,
                    "output": ctx.retrieval_output.model_dump() if ctx.retrieval_output else {},
                },
            }

            # Round-2 Final Arbitration synthesizing Round-1 + Round-2 RAG + Targeted Visual Re-Inspection
            yield {
                "event": "node_start",
                "data": {"node_id": "arbitration_agent", "title": f"{self.arbitration_agent.title}（终审）", "round": 2},
            }
            arb_out = await self.arbitration_agent.run(ctx)
            arb_total_ms += arb_out.latency_ms
            arb_out.latency_ms = arb_total_ms

        ctx.workflow_trace.append(
            WorkflowNodeTrace(
                node_id="arbitration_agent",
                title=self.arbitration_agent.title,
                status="warning" if arb_out.insufficient_evidence else "completed",
                round=2 if need_r2 else 1,
                latency_ms=arb_total_ms,
                summary=f"裁定：{arb_out.display_label_zh}（置信度 {int(arb_out.confidence * 100)}%）",
            )
        )
        yield {
            "event": "node_complete",
            "data": {
                "node_id": "arbitration_agent",
                "title": self.arbitration_agent.title,
                "round": 2 if need_r2 else 1,
                "latency_ms": arb_total_ms,
                "output": arb_out.model_dump(),
            },
        }

        wall_ms = max(1, int((time.perf_counter() - t_start) * 1000))
        node_sum_ms = vis_total_ms + txt_total_ms + ret_total_ms + arb_total_ms + fb_wall_ms
        trace_sum_ms = sum(t.latency_ms for t in ctx.workflow_trace)
        total_ms = max(wall_ms, node_sum_ms, trace_sum_ms)

        response = DetectionResponse(
            record_id=record_id,
            image_url=image_url,
            caption=caption,
            engine_mode=ctx.engine_mode,
            llm_provider=provider,
            display_status=arb_out.display_status,
            binary_label=arb_out.binary_label,
            confidence=arb_out.confidence,
            insufficient_evidence=arb_out.insufficient_evidence,
            re_retrieval_triggered=arb_out.re_retrieval_triggered,
            retrieval_rounds=len(ctx.retrieval_output.rounds) if ctx.retrieval_output else 0,
            visual_output=vis_out,
            text_output=txt_out,
            retrieval_output=ctx.retrieval_output or RetrievalAgentOutput(),
            arbitration_output=arb_out,
            workflow_trace=ctx.workflow_trace,
            latency_ms=total_ms,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        yield {"event": "workflow_complete", "data": response.model_dump()}

    async def run(
        self,
        image_path: Path | None,
        image_url: str,
        caption: str,
        use_rag: bool = True,
        enable_feedback: bool = True,
        enable_web_search: bool = False,
        visual_override: dict[str, Any] | None = None,
        similarity_threshold: float | None = None,
    ) -> DetectionResponse:
        final_payload: dict[str, Any] | None = None
        async for evt in self.run_stream(
            image_path=image_path,
            image_url=image_url,
            caption=caption,
            use_rag=use_rag,
            enable_feedback=enable_feedback,
            enable_web_search=enable_web_search,
            visual_override=visual_override,
            similarity_threshold=similarity_threshold,
            pacing_ms=0,
        ):
            if evt["event"] == "workflow_complete":
                final_payload = evt["data"]
        assert final_payload is not None
        return DetectionResponse(**final_payload)


orchestrator = MultiAgentOrchestrator()
