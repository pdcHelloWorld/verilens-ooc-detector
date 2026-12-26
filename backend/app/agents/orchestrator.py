from __future__ import annotations

import asyncio
import re
import time
import uuid
from datetime import datetime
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
    V4.0 Cross-Modal Evidence Coverage Check:
    Measures whether Round-1 (caption-driven) evidences actually cover the distinctive entities/OCR/cues
    observed independently by VisualAgent.
    In Out-of-Context misinformation, Round-1 often matches the misleading CAPTION, while showing
    near-zero overlap with the IMAGE's actual person/venue/OCR — which should trigger Round-2
    visual-grounded supplementary retrieval!
    """
    if not evidences:
        return 0.0, []

    vis_text = " ".join(
        [visual.summary, visual.scene, visual.location_cues]
        + list(visual.entities or [])
        + list(visual.ocr_text or [])
    )
    # Extract distinctive English proper nouns / OCR tokens / acronyms from visual output
    vis_tokens = {
        tok.lower()
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{2,}\b", vis_text)
        if tok.lower() not in _STOP_EN
    }
    if not vis_tokens:
        # No English proper nouns/OCR observed by VisualAgent -> zero verified entity overlap with English KB
        return 0.0, []

    ev_blob = " ".join(f"{e.title} {e.content}" for e in evidences).lower()
    matched = sorted(tok for tok in vis_tokens if tok in ev_blob)
    coverage = len(matched) / max(1, min(len(vis_tokens), 6))
    return round(min(1.0, coverage), 3), matched


class MultiAgentOrchestrator:
    """
    V4.0 Lightweight Python Async Orchestration Engine:
    Shared Context + Sequential Main Pipeline + Single-Round Dual-Channel Cross-Modal Feedback Loop.
    Round-1 runs completely blind visual parsing -> text claim extraction -> caption RAG -> Round-1 Arbitration.
    Round-2 Feedback triggers ONLY when EITHER:
      (A) Round-1 caption-driven retrieval finds 0 evidences above threshold, OR
      (B) Round-1 Arbitration found no surface contradiction (binary_label == 0) with modest confidence (<= 0.78)
          AND low visual-evidence alignment (vis_align < 0.20).
    When triggered, ArbitrationAgent initiates BOTH:
      1) Visual-grounded RAG Query Rewriting -> RetrievalAgent Round-2, AND
      2) Targeted Pixel Re-Inspection -> VisualAgent Round-2 (verify_targeted),
    followed by Final Round-2 Arbitration Synthesis!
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
        pacing_ms: int = 220,
    ) -> AsyncGenerator[dict[str, Any], None]:
        t_start = time.perf_counter()
        record_id = str(uuid.uuid4())
        provider = "live_mllm" if (mllm_client.is_live_ready() and not visual_override) else "local_engine"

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
            similarity_threshold=similarity_threshold,
        )

        async def _pace() -> None:
            if pacing_ms > 0 and provider == "local_engine":
                await asyncio.sleep(pacing_ms / 1000.0)

        yield {
            "event": "workflow_start",
            "data": {
                "record_id": record_id,
                "llm_provider": provider,
                "threshold": similarity_threshold or settings.runtime.rag_similarity_threshold,
            },
        }

        # Step 1: Visual Understanding Agent (Round 1 - strictly blind to caption to prevent hallucination)
        yield {
            "event": "node_start",
            "data": {"node_id": "visual_agent", "title": self.visual_agent.title, "round": 1},
        }
        await _pace()
        vis_out = await self.visual_agent.run(ctx)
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
                "latency_ms": vis_out.latency_ms,
                "output": vis_out.model_dump(),
            },
        }

        # Step 2: Text Extraction Agent
        yield {
            "event": "node_start",
            "data": {"node_id": "text_agent", "title": self.text_agent.title, "round": 1},
        }
        await _pace()
        txt_out = await self.text_agent.run(ctx)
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
                "latency_ms": txt_out.latency_ms,
                "output": txt_out.model_dump(),
            },
        }

        # Step 3: Evidence Retrieval Agent (Round 1 - Caption-driven)
        r1_log = None
        vis_align = 1.0
        matched_vis_toks: list[str] = []
        if use_rag:
            yield {
                "event": "node_start",
                "data": {"node_id": "retrieval_agent", "title": self.retrieval_agent.title, "round": 1},
            }
            await _pace()
            r1_log = await self.retrieval_agent.run_round(ctx, queries=txt_out.retrieval_queries, round_num=1)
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
                    summary=(
                        f"配文侧命中 {len(r1_log.valid_evidences)} 条（最高 {r1_log.max_similarity:.2f}，视觉对齐度 {vis_align:.2f}）"
                        if r1_log.valid_evidences
                        else f"首轮未命中高于阈值 {r1_log.threshold:.2f} 的有效证据（最高 {r1_log.max_similarity:.2f}）"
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
                    "latency_ms": r1_log.latency_ms,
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
        await _pace()
        arb_out = await self.arbitration_agent.run(ctx)

        # V4.0 Dual-Condition Single-Round Cross-Modal Feedback Gate
        need_r2 = False
        feedback_reason = ""
        if use_rag and enable_feedback and r1_log is not None:
            if len(r1_log.valid_evidences) == 0:
                need_r2 = True
                feedback_reason = (
                    f"首轮配文检索最高相似度 {r1_log.max_similarity:.2f} 低于阈值 {r1_log.threshold:.2f}，"
                    "触发仲裁 Agent 发起单轮「视觉侧 Query 改写补检 + 视觉定向像素复核」闭环"
                )
            elif arb_out.binary_label == 0 and arb_out.confidence <= 0.78 and vis_align < 0.20:
                need_r2 = True
                feedback_reason = (
                    f"首轮盲视解析未检出表层冲突，但视觉对齐度较低（{vis_align:.2f}）且仲裁置信度偏低（{arb_out.confidence:.2f}），"
                    "触发仲裁 Agent 发起单轮「视觉定向像素复核 + 跨模态证据补检」"
                )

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
            await _pace()

            # Execute Dual-Channel Feedback in parallel: (1) Query Rewrite + R2 RAG, (2) Targeted Pixel Re-Inspection
            rewritten, vis_recheck = await asyncio.gather(
                self.arbitration_agent.rewrite_queries(ctx),
                self.visual_agent.verify_targeted(ctx),
            )
            ctx.rewritten_queries = rewritten
            ctx.workflow_trace.append(
                WorkflowNodeTrace(
                    node_id="query_rewrite",
                    title="单轮跨模态反馈（补检改写 + 定向视觉复核）",
                    status="feedback",
                    round=2,
                    latency_ms=vis_recheck.get("latency_ms", 20),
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
            await _pace()
            r2_log = await self.retrieval_agent.run_round(ctx, queries=rewritten, round_num=2)
            r2_status = "completed" if (r2_log.valid_evidences or (r1_log and r1_log.valid_evidences)) else "warning"
            ctx.workflow_trace.append(
                WorkflowNodeTrace(
                    node_id="retrieval_agent_r2",
                    title=f"{self.retrieval_agent.title}（第2轮·视觉侧补检）",
                    status=r2_status,  # type: ignore[arg-type]
                    round=2,
                    latency_ms=r2_log.latency_ms,
                    summary=(
                        f"视觉侧补检命中 {len(r2_log.valid_evidences)} 条外部档案（最高 {r2_log.max_similarity:.2f}）"
                        if r2_log.valid_evidences
                        else f"第 2 轮视觉补检未新增高于阈值 {r2_log.threshold:.2f} 的证据"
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
                    "latency_ms": r2_log.latency_ms,
                    "rewritten_queries": rewritten,
                    "output": ctx.retrieval_output.model_dump() if ctx.retrieval_output else {},
                },
            }

            # Round-2 Final Arbitration synthesizing Round-1 + Round-2 RAG + Targeted Visual Re-Inspection
            yield {
                "event": "node_start",
                "data": {"node_id": "arbitration_agent", "title": f"{self.arbitration_agent.title}（终审）", "round": 2},
            }
            await _pace()
            arb_out = await self.arbitration_agent.run(ctx)

        ctx.workflow_trace.append(
            WorkflowNodeTrace(
                node_id="arbitration_agent",
                title=self.arbitration_agent.title,
                status="warning" if arb_out.insufficient_evidence else "completed",
                round=2 if need_r2 else 1,
                latency_ms=arb_out.latency_ms,
                summary=f"裁定：{arb_out.display_label_zh}（置信度 {int(arb_out.confidence * 100)}%）",
            )
        )
        yield {
            "event": "node_complete",
            "data": {
                "node_id": "arbitration_agent",
                "title": self.arbitration_agent.title,
                "round": 2 if need_r2 else 1,
                "latency_ms": arb_out.latency_ms,
                "output": arb_out.model_dump(),
            },
        }

        total_ms = max(1, int((time.perf_counter() - t_start) * 1000))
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
            created_at=datetime.utcnow().isoformat(),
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
