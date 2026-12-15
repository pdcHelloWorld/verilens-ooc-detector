from __future__ import annotations

import asyncio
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
from app.schemas import DetectionResponse, RetrievalAgentOutput, WorkflowNodeTrace


class MultiAgentOrchestrator:
    """
    Lightweight Python async orchestration engine:
    Shared Context + Sequential Main Pipeline + Single-Round Evidence Re-retrieval Feedback Loop.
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
        visual_override: dict[str, Any] | None = None,
        similarity_threshold: float | None = None,
        pacing_ms: int = 240,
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

        # Step 1: Visual Understanding Agent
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

        # Step 3: Evidence Retrieval Agent (Round 1)
        if use_rag:
            yield {
                "event": "node_start",
                "data": {"node_id": "retrieval_agent", "title": self.retrieval_agent.title, "round": 1},
            }
            await _pace()
            r1_log = await self.retrieval_agent.run_round(ctx, queries=txt_out.retrieval_queries, round_num=1)
            r1_status = "completed" if r1_log.valid_evidences else "warning"
            ctx.workflow_trace.append(
                WorkflowNodeTrace(
                    node_id="retrieval_agent",
                    title=f"{self.retrieval_agent.title}（第1轮）",
                    status=r1_status,  # type: ignore[arg-type]
                    round=1,
                    latency_ms=r1_log.latency_ms,
                    summary=(
                        f"Top-{settings.runtime.rag_top_k} 召回中命中 {len(r1_log.valid_evidences)} 条有效证据（最高相似度 {r1_log.max_similarity:.2f}）"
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

            # Conditional Feedback Branch: Single-Round Query Rewrite + Supplementary Retrieval
            if enable_feedback and len(r1_log.valid_evidences) == 0:
                yield {
                    "event": "feedback_trigger",
                    "data": {
                        "from_node": "arbitration_agent",
                        "to_node": "retrieval_agent",
                        "reason": f"首轮检索最高相似度 {r1_log.max_similarity:.2f} 低于阈值 {r1_log.threshold:.2f}，触发仲裁 Agent 改写 Query 发起第 2 轮补检",
                    },
                }
                await _pace()
                rewritten = await self.arbitration_agent.rewrite_queries(ctx)
                ctx.rewritten_queries = rewritten
                ctx.workflow_trace.append(
                    WorkflowNodeTrace(
                        node_id="query_rewrite",
                        title="单轮补检反馈（Query改写）",
                        status="feedback",
                        round=2,
                        latency_ms=15,
                        summary=f"融合视觉线索改写 {len(rewritten)} 条补检 Query",
                    )
                )
                yield {
                    "event": "node_start",
                    "data": {
                        "node_id": "retrieval_agent",
                        "title": f"{self.retrieval_agent.title}（第2轮补检）",
                        "round": 2,
                        "rewritten_queries": rewritten,
                    },
                }
                await _pace()
                r2_log = await self.retrieval_agent.run_round(ctx, queries=rewritten, round_num=2)
                r2_status = "completed" if r2_log.valid_evidences else "warning"
                ctx.workflow_trace.append(
                    WorkflowNodeTrace(
                        node_id="retrieval_agent_r2",
                        title=f"{self.retrieval_agent.title}（第2轮补检）",
                        status=r2_status,  # type: ignore[arg-type]
                        round=2,
                        latency_ms=r2_log.latency_ms,
                        summary=(
                            f"补检成功命中 {len(r2_log.valid_evidences)} 条有效证据（最高相似度 {r2_log.max_similarity:.2f}）"
                            if r2_log.valid_evidences
                            else f"第 2 轮补检仍无高于阈值 {r2_log.threshold:.2f} 的证据，将切换保守模式"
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
        else:
            ctx.retrieval_output = RetrievalAgentOutput()

        # Step 4: Arbitration Agent
        yield {
            "event": "node_start",
            "data": {"node_id": "arbitration_agent", "title": self.arbitration_agent.title, "round": 1},
        }
        await _pace()
        arb_out = await self.arbitration_agent.run(ctx)
        ctx.workflow_trace.append(
            WorkflowNodeTrace(
                node_id="arbitration_agent",
                title=self.arbitration_agent.title,
                status="warning" if arb_out.insufficient_evidence else "completed",
                round=len(ctx.retrieval_output.rounds) if ctx.retrieval_output else 1,
                latency_ms=arb_out.latency_ms,
                summary=f"裁定：{arb_out.display_label_zh}（置信度 {int(arb_out.confidence * 100)}%）",
            )
        )
        yield {
            "event": "node_complete",
            "data": {
                "node_id": "arbitration_agent",
                "title": self.arbitration_agent.title,
                "round": 1,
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
            visual_override=visual_override,
            similarity_threshold=similarity_threshold,
            pacing_ms=0,
        ):
            if evt["event"] == "workflow_complete":
                final_payload = evt["data"]
        assert final_payload is not None
        return DetectionResponse(**final_payload)


orchestrator = MultiAgentOrchestrator()
