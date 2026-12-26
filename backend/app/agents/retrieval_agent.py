from __future__ import annotations

import time

from app.agents.context import SharedContext
from app.config import settings
from app.rag.knowledge_base import kb_service
from app.rag.web_search import search_live_web_evidence
from app.schemas import RetrievalAgentOutput, RetrievalRoundLog, RetrievedEvidence


class RetrievalAgent:
    name = "retrieval_agent"
    title = "证据检索 Agent (RAG)"

    async def run_round(
        self,
        ctx: SharedContext,
        queries: list[str],
        round_num: int = 1,
    ) -> RetrievalRoundLog:
        t0 = time.perf_counter()
        threshold = round(
            float(
                ctx.similarity_threshold
                if ctx.similarity_threshold is not None
                else settings.runtime.rag_similarity_threshold
            ),
            2,
        )
        top_k = settings.runtime.rag_top_k

        kb_candidates, kb_valid = kb_service.search_multi_queries(
            queries=queries,
            top_k=top_k,
            threshold=threshold,
            round_num=round_num,
        )
        for item in kb_candidates:
            item.source_type = "knowledge_base"
        for item in kb_valid:
            item.source_type = "knowledge_base"

        web_hits: list[RetrievedEvidence] = []
        if ctx.enable_web_search and round_num == 1:
            web_hits = await search_live_web_evidence(queries=queries, max_results=3, round_num=round_num)

        # Keep VisualNews KB hits and live web hits strictly separated in counts!
        all_candidates = list(kb_candidates) + web_hits
        all_valid = list(kb_valid) + web_hits
        max_sim = max((c.similarity_score for c in kb_candidates), default=0.0)
        elapsed = max(1, int((time.perf_counter() - t0) * 1000))

        round_log = RetrievalRoundLog(
            round=round_num,
            queries=queries,
            top_k_candidates=all_candidates,
            valid_evidences=all_valid,
            kb_valid_count=len(kb_valid),
            web_valid_count=len(web_hits),
            max_similarity=round(max_sim, 4),
            threshold=threshold,
            latency_ms=elapsed,
        )

        if ctx.retrieval_output is None:
            ctx.retrieval_output = RetrievalAgentOutput(
                rounds=[round_log],
                final_evidences=list(all_valid),
                kb_valid_count=len(kb_valid),
                web_valid_count=len(web_hits),
                total_candidates_scanned=len(kb_service.articles_by_id),
                re_retrieval_triggered=round_num > 1,
                latency_ms=elapsed,
            )
        else:
            ctx.retrieval_output.rounds.append(round_log)
            merged: dict[str, RetrievedEvidence] = {
                e.evidence_id: e for e in ctx.retrieval_output.final_evidences
            }
            for e in all_valid:
                prev = merged.get(e.evidence_id)
                if prev is None or e.similarity_score > prev.similarity_score:
                    merged[e.evidence_id] = e
            final_list = sorted(
                merged.values(),
                key=lambda x: (x.source_type == "live_web", -x.similarity_score),
            )
            ctx.retrieval_output.final_evidences = final_list
            ctx.retrieval_output.kb_valid_count = sum(
                1 for e in final_list if e.source_type != "live_web"
            )
            ctx.retrieval_output.web_valid_count = sum(
                1 for e in final_list if e.source_type == "live_web"
            )
            ctx.retrieval_output.re_retrieval_triggered = (
                ctx.retrieval_output.re_retrieval_triggered or round_num > 1
            )
            ctx.retrieval_output.latency_ms += elapsed

        return round_log
