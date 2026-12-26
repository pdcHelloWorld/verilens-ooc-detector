from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.agents.orchestrator import orchestrator
from app.config import DATA_DIR, NEWSCLIPPINGS_IMAGE_DIR, settings
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.rag.knowledge_base import kb_service

SINGLE_MODEL_DIRECT_SYSTEM_PROMPT = """你是一名图文新闻事实核查助手。请仅根据输入的图片和配文，直接判断是否存在“图文不符 / 脱离语境失实（Out-of-Context, OOC）”。
注意：你没有外部知识库，只能基于自身知识直接作答。
请严格返回纯 JSON：
{
  "binary_label": 0 或 1（0表示图文一致 Pristine，1表示脱离语境失实 Out-of-Context）,
  "confidence": 0.0到1.0之间的浮点数,
  "explanation": "简明说明你的判断理由（60~120字）"
}"""

NO_DECOMP_RAG_SYSTEM_PROMPT = """你是一名图文新闻事实核查助手。系统已直接用原始配文检索到若干外部参考片段（未经视觉与文本分步拆解）。
请结合图片、配文与参考片段，直接输出二分类判定。
严格返回纯 JSON：
{
  "binary_label": 0 或 1（0表示图文一致 Pristine，1表示脱离语境失实 Out-of-Context）,
  "confidence": 0.0到1.0之间的浮点数,
  "cited_evidence_ids": ["引用的证据ID，无则空数组"],
  "explanation": "简明说明判断理由（60~120字）"
}"""


def _compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "macro_f1": 0.0, "tp": 0, "tn": 0, "fp": 0, "fn": 0}

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    acc = (tp + tn) / n
    prec1 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_1 = (2 * prec1 * rec1 / (prec1 + rec1)) if (prec1 + rec1) > 0 else 0.0

    prec0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_0 = (2 * prec0 * rec0 / (prec0 + rec0)) if (prec0 + rec0) > 0 else 0.0

    macro_f1 = (f1_1 + f1_0) / 2.0
    return {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec1 * 100, 2),
        "recall": round(rec1 * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


async def run_single_model_direct(
    image_path: Path | None,
    caption: str,
    visual_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Core Baseline: Single-Model Direct Prompting (同基座单模型直判).
    Calls the configured MLLM directly in 1 shot when live_mllm is ready; falls back to conservative baseline offline.
    """
    t0 = time.perf_counter()
    if mllm_client.is_live_ready() and image_path and image_path.exists() and not visual_override:
        parsed, retries = await mllm_client.chat_json(
            system_prompt=SINGLE_MODEL_DIRECT_SYSTEM_PROMPT,
            user_prompt=f"待检图文配文：\n{caption}\n\n请结合图片直接判断是否脱离语境失实，严格输出 JSON。",
            image_path=image_path,
            use_vision=True,
            temperature=0.1,
        )
        bin_label = 1 if int(parsed.get("binary_label", 0)) == 1 else 0
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.7))))
        exp = str(parsed.get("explanation", "")).strip() or "单模型直判完成。"
        return {
            "engine_mode": "single_model_direct",
            "llm_provider": f"live_mllm ({settings.runtime.mllm_vision_model})",
            "display_status": "INCONSISTENT" if bin_label == 1 else "CONSISTENT",
            "display_label_zh": "脱离语境失实" if bin_label == 1 else "图文一致",
            "binary_label": bin_label,
            "confidence": round(conf, 3),
            "explanation": exp,
            "cited_evidence_ids": [],
            "retry_count": retries,
            "latency_ms": max(10, int((time.perf_counter() - t0) * 1000)),
        }

    return {
        "engine_mode": "single_model_direct",
        "llm_provider": "local_engine",
        "display_status": "CONSISTENT",
        "display_label_zh": "图文一致",
        "binary_label": 0,
        "confidence": 0.62,
        "explanation": "当前处于免 Key 本地兜底模式，单模型直判无外部知识核查且未调用视觉大模型，倾向于输出表面一致（请配置 Live MLLM API 体验真实同屏对比）。",
        "cited_evidence_ids": [],
        "retry_count": 0,
        "latency_ms": max(15, int((time.perf_counter() - t0) * 1000)),
    }


async def run_ablation_no_decomp_live(
    image_path: Path,
    caption: str,
    threshold: float,
) -> dict[str, Any]:
    """Ablation 2 (Live MLLM): Raw caption RAG without Visual/Text Agent decomposition or Round-2 feedback."""
    t0 = time.perf_counter()
    candidates, valid = kb_service.search_multi_queries(
        queries=[caption],
        top_k=settings.runtime.rag_top_k,
        threshold=threshold,
        round_num=1,
    )
    ev_block = [
        {"evidence_id": e.evidence_id, "title": e.title, "content": e.content[:240], "score": e.similarity_score}
        for e in valid
    ]
    user_prompt = json.dumps(
        {"caption": caption, "retrieved_evidences": ev_block},
        ensure_ascii=False,
    )
    parsed, _ = await mllm_client.chat_json(
        system_prompt=NO_DECOMP_RAG_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        image_path=image_path,
        use_vision=True,
        temperature=0.1,
    )
    bin_label = 1 if int(parsed.get("binary_label", 0)) == 1 else 0
    return {
        "binary_label": bin_label,
        "confidence": round(max(0.0, min(1.0, float(parsed.get("confidence", 0.7)))), 3),
        "explanation": str(parsed.get("explanation", "")),
        "insufficient_evidence": len(valid) == 0,
        "hit_ids": [c.evidence_id for c in candidates],
        "valid_count": len(valid),
        "latency_ms": max(10, int((time.perf_counter() - t0) * 1000)),
    }


async def run_live_newsclippings_benchmark(
    max_samples: int = 60,
    threshold: float | None = None,
    concurrency: int = 5,
    run_name: str | None = None,
    cache_namespace: str = "v4",
    seed_from_namespace: str | None = None,
) -> dict[str, Any]:
    """
    Paired Controlled Ablation Benchmark on official NewsCLIPpings (Merged/Balanced) photographs +
    Anti-Leakage VisualNews RAG KB!
    - Full Multi-Agent, w/o Feedback, and w/o RAG share the exact same independent VisualAgent + TextAgent
      parse per sample (eliminating stochastic MLLM variance so ablation deltas purely reflect RAG & Round-2
      visual-grounded feedback).
    - Single-Model Direct and w/o Decomposition run completely independently from raw image + caption.
    """
    if not mllm_client.is_live_ready():
        raise RuntimeError("请先在模型配置中启用 live_mllm 并填写有效的 OpenAI 兼容 API Key。")

    kb_service.initialize()
    subset_path = DATA_DIR / "newsclippings_eval_subset.json"
    all_samples: list[dict[str, Any]] = json.loads(subset_path.read_text(encoding="utf-8"))
    samples = all_samples[:max_samples]
    thr = settings.runtime.rag_similarity_threshold if threshold is None else threshold
    model_tag = f"{settings.runtime.mllm_vision_model}"
    cache_path = DATA_DIR / "live_benchmark_cache.json"
    cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def save_cache():
        async with lock:
            tmp_p = cache_path.with_suffix(".json.tmp")
            tmp_p.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_p.replace(cache_path)

    from app.agents.context import SharedContext
    from app.schemas import RetrievalAgentOutput, TextAgentOutput, VisualAgentOutput

    async def eval_one(sample: dict[str, Any]) -> dict[str, Any]:
        from app.agents.orchestrator import compute_visual_evidence_alignment
        from app.schemas import RetrievalRoundLog

        sid = sample["sample_id"]
        ckey = f"{cache_namespace}|{model_tag}|{thr:.2f}|{sid}"
        if (
            ckey in cache
            and cache[ckey].get("_full_v4_dual")
            and all(k in cache[ckey] for k in ("full", "no_feedback", "no_decomp", "no_rag", "single"))
        ):
            return cache[ckey]

        img_path = NEWSCLIPPINGS_IMAGE_DIR / sample["image_file"]
        caption = sample["caption"]
        entry = cache.get(ckey, {"sample_id": sid, "label": int(sample["label"])})

        # Optional paired seeding from a base namespace for unchanged upstream components
        if seed_from_namespace and ckey not in cache:
            seed_key = f"{seed_from_namespace}|{model_tag}|{thr:.2f}|{sid}"
            seed = cache.get(seed_key)
            if seed:
                for k in ("_vis_dump", "_txt_dump", "_r1_round", "no_decomp", "single"):
                    if k in seed:
                        entry[k] = seed[k]

        async with sem:
            # 1. Paired Round-1 Pipeline (Ablation 3: w/o Feedback Loop = Blind Visual + Text + R1 RAG + R1 Arbitration)
            if "no_feedback" not in entry or "_vis_dump" not in entry or "_r1_round" not in entry:
                if "_vis_dump" in entry and "_txt_dump" in entry and "_r1_round" in entry:
                    vis_obj0 = VisualAgentOutput(**entry["_vis_dump"])
                    txt_obj0 = TextAgentOutput(**entry["_txt_dump"])
                    r1_log0 = RetrievalRoundLog(**entry["_r1_round"]) if entry.get("_r1_round") else None
                    ctx_r1 = SharedContext(
                        record_id=f"r1-{sid}",
                        image_path=img_path,
                        image_url=sample["image_url"],
                        caption=caption,
                        use_rag=True,
                        enable_feedback=False,
                        similarity_threshold=thr,
                        visual_output=vis_obj0.model_copy(deep=True),
                        text_output=txt_obj0.model_copy(deep=True),
                        retrieval_output=RetrievalAgentOutput(
                            rounds=[r1_log0] if r1_log0 else [],
                            final_evidences=list(r1_log0.valid_evidences) if r1_log0 else [],
                            total_candidates_scanned=len(r1_log0.top_k_candidates) if r1_log0 else 0,
                            re_retrieval_triggered=False,
                        ),
                    )
                    arb_r1 = await orchestrator.arbitration_agent.run(ctx_r1)
                    entry["no_feedback"] = {
                        "binary_label": arb_r1.binary_label,
                        "display_status": arb_r1.display_status,
                        "display_label_zh": arb_r1.display_label_zh,
                        "confidence": arb_r1.confidence,
                        "insufficient_evidence": arb_r1.insufficient_evidence,
                        "re_retrieval_triggered": False,
                        "cited_evidence_ids": arb_r1.cited_evidence_ids,
                        "verdict_summary": arb_r1.verdict_summary,
                        "valid_ev_count": len(r1_log0.valid_evidences) if r1_log0 else 0,
                        "latency_ms": (vis_obj0.latency_ms or 0) + (txt_obj0.latency_ms or 0) + arb_r1.latency_ms,
                    }
                else:
                    res_nf = await orchestrator.run(
                        image_path=img_path,
                        image_url=sample["image_url"],
                        caption=caption,
                        use_rag=True,
                        enable_feedback=False,
                        similarity_threshold=thr,
                    )
                    entry["_vis_dump"] = res_nf.visual_output.model_dump()
                    entry["_txt_dump"] = res_nf.text_output.model_dump()
                    entry["_r1_round"] = (
                        res_nf.retrieval_output.rounds[0].model_dump()
                        if res_nf.retrieval_output.rounds
                        else None
                    )
                    entry["no_feedback"] = {
                        "binary_label": res_nf.binary_label,
                        "display_status": res_nf.display_status,
                        "display_label_zh": res_nf.arbitration_output.display_label_zh,
                        "confidence": res_nf.confidence,
                        "insufficient_evidence": res_nf.insufficient_evidence,
                        "re_retrieval_triggered": False,
                        "cited_evidence_ids": res_nf.arbitration_output.cited_evidence_ids,
                        "verdict_summary": res_nf.arbitration_output.verdict_summary,
                        "valid_ev_count": len(res_nf.retrieval_output.final_evidences),
                        "latency_ms": res_nf.latency_ms,
                    }
                cache[ckey] = entry
                await save_cache()

            vis_obj = VisualAgentOutput(**entry["_vis_dump"])
            txt_obj = TextAgentOutput(**entry["_txt_dump"])
            r1_log = RetrievalRoundLog(**entry["_r1_round"]) if entry.get("_r1_round") else None

            # 2. Full Multi-Agent V4.0: Paired Post-R1 Dual-Channel Cross-Modal Feedback Loop
            if not entry.get("_full_v4_dual"):
                nf = entry["no_feedback"]
                vis_align, _ = compute_visual_evidence_alignment(
                    vis_obj, list(r1_log.valid_evidences) if r1_log else []
                )
                need_r2 = (r1_log is None or len(r1_log.valid_evidences) == 0) or (
                    nf["binary_label"] == 0 and nf["confidence"] <= 0.78 and vis_align < 0.20
                )
                if not need_r2:
                    entry["full"] = {
                        **nf,
                        "re_retrieval_triggered": False,
                        "rewritten_queries": [],
                        "targeted_visual_verdict": None,
                    }
                else:
                    ctx_fb = SharedContext(
                        record_id=f"v4fb-{sid}",
                        image_path=img_path,
                        image_url=sample["image_url"],
                        caption=caption,
                        use_rag=True,
                        enable_feedback=True,
                        similarity_threshold=thr,
                        visual_output=vis_obj.model_copy(deep=True),
                        text_output=txt_obj.model_copy(deep=True),
                        retrieval_output=RetrievalAgentOutput(
                            rounds=[r1_log] if r1_log else [],
                            final_evidences=list(r1_log.valid_evidences) if r1_log else [],
                            total_candidates_scanned=len(r1_log.top_k_candidates) if r1_log else 0,
                            re_retrieval_triggered=False,
                        ),
                    )
                    rewritten, vis_recheck = await asyncio.gather(
                        orchestrator.arbitration_agent.rewrite_queries(ctx_fb),
                        orchestrator.visual_agent.verify_targeted(ctx_fb),
                    )
                    ctx_fb.rewritten_queries = rewritten
                    await orchestrator.retrieval_agent.run_round(ctx_fb, queries=rewritten, round_num=2)
                    arb_r2 = await orchestrator.arbitration_agent.run(ctx_fb)
                    entry["full"] = {
                        "binary_label": arb_r2.binary_label,
                        "display_status": arb_r2.display_status,
                        "display_label_zh": arb_r2.display_label_zh,
                        "confidence": arb_r2.confidence,
                        "insufficient_evidence": arb_r2.insufficient_evidence,
                        "re_retrieval_triggered": True,
                        "rewritten_queries": rewritten,
                        "targeted_visual_verdict": vis_recheck.get("visual_verdict"),
                        "targeted_visual_summary": vis_recheck.get("contradiction_summary", ""),
                        "cited_evidence_ids": arb_r2.cited_evidence_ids,
                        "verdict_summary": arb_r2.verdict_summary,
                        "valid_ev_count": len(ctx_fb.retrieval_output.final_evidences),
                        "latency_ms": nf["latency_ms"] + arb_r2.latency_ms + vis_recheck.get("latency_ms", 0),
                    }
                entry["_full_v4_dual"] = True
                cache[ckey] = entry
                await save_cache()

            # 3. Ablation 2: w/o Decomposition (raw caption RAG + 1-shot MLLM)
            if "no_decomp" not in entry:
                entry["no_decomp"] = await run_ablation_no_decomp_live(img_path, caption, threshold=thr)
                cache[ckey] = entry
                await save_cache()

            # 4. Paired Ablation 1: w/o RAG (exact same Visual+Text, empty retrieval)
            if "no_rag" not in entry:
                ctx_nr = SharedContext(
                    record_id=f"nr-{sid}",
                    image_path=img_path,
                    image_url=sample["image_url"],
                    caption=caption,
                    use_rag=False,
                    enable_feedback=False,
                    similarity_threshold=thr,
                    visual_output=vis_obj,
                    text_output=txt_obj,
                    retrieval_output=RetrievalAgentOutput(),
                )
                arb_nr = await orchestrator.arbitration_agent.run(ctx_nr)
                entry["no_rag"] = {
                    "binary_label": arb_nr.binary_label,
                    "display_label_zh": arb_nr.display_label_zh,
                    "verdict_summary": arb_nr.verdict_summary,
                    "latency_ms": arb_nr.latency_ms,
                }
                cache[ckey] = entry
                await save_cache()

            # 5. Core Baseline: Single-Model Direct (1-shot image+caption)
            if "single" not in entry:
                entry["single"] = await run_single_model_direct(img_path, caption)
                cache[ckey] = entry
                await save_cache()

        nonlocal done_count
        done_count += 1
        if done_count % 10 == 0 or done_count == len(samples):
            print(
                f"   [Progress] {done_count}/{len(samples)} samples done "
                f"(last={sid}, full={entry['full']['binary_label']}, label={sample['label']})",
                flush=True,
            )
        return entry

    done_count = 0
    results = await asyncio.gather(*(eval_one(s) for s in samples))
    audit = kb_service.audit_anti_leakage()
    y_true = [int(s["label"]) for s in samples]
    n = len(samples)

    preds_full = [r["full"]["binary_label"] for r in results]
    preds_nf = [r["no_feedback"]["binary_label"] for r in results]
    preds_nd = [r["no_decomp"]["binary_label"] for r in results]
    preds_nr = [r["no_rag"]["binary_label"] for r in results]
    preds_sm = [r["single"]["binary_label"] for r in results]

    hit_full = sum(1 for r in results if r["full"].get("valid_ev_count", 0) > 0)
    hit_nf = sum(1 for r in results if r["no_feedback"].get("valid_ev_count", 0) > 0)
    hit_nd = sum(1 for r in results if r["no_decomp"].get("valid_count", 0) > 0)
    insuff_full = sum(1 for r in results if r["full"].get("insufficient_evidence"))
    insuff_nf = sum(1 for r in results if r["no_feedback"].get("insufficient_evidence"))
    insuff_nd = sum(1 for r in results if r["no_decomp"].get("insufficient_evidence"))
    fb_count = sum(1 for r in results if r["full"].get("re_retrieval_triggered"))

    case_studies: list[dict[str, Any]] = []
    ordered_pairs = sorted(
        zip(samples, results),
        key=lambda p: (
            (p[1]["full"]["binary_label"] == int(p[0]["label"]))
            and (p[1]["no_feedback"]["binary_label"] != int(p[0]["label"])),
            (p[1]["full"]["binary_label"] == int(p[0]["label"]))
            and (p[1]["single"]["binary_label"] != int(p[0]["label"])),
            p[1]["full"].get("re_retrieval_triggered", False),
            p[0]["label"] == 1,
        ),
        reverse=True,
    )
    for s, r in ordered_pairs[:4]:
        case_studies.append(
            {
                "sample_id": s["sample_id"],
                "ooc_type": f"NewsCLIPpings ({s['source']} · {s['ooc_type']})",
                "image_url": s["image_url"],
                "caption": s["caption"],
                "ground_truth": "脱离语境失实 (OOC)" if s["label"] == 1 else "图文一致 (Pristine)",
                "single_model": {
                    "prediction": r["single"]["display_label_zh"],
                    "correct": r["single"]["binary_label"] == int(s["label"]),
                    "explanation": r["single"]["explanation"],
                },
                "ablation_no_feedback": {
                    "prediction": r["no_feedback"]["display_label_zh"],
                    "correct": r["no_feedback"]["binary_label"] == int(s["label"]),
                    "cited_evidences": r["no_feedback"].get("cited_evidence_ids", []),
                    "explanation": r["no_feedback"]["verdict_summary"],
                },
                "multi_agent_full": {
                    "prediction": r["full"]["display_label_zh"],
                    "correct": r["full"]["binary_label"] == int(s["label"]),
                    "re_retrieval_triggered": r["full"]["re_retrieval_triggered"],
                    "rewritten_queries": r["full"].get("rewritten_queries", []),
                    "cited_evidences": r["full"].get("cited_evidence_ids", []),
                    "explanation": r["full"]["verdict_summary"],
                },
            }
        )

    kb_total = int(audit.get("kb_total_articles", 3500))
    schemes = [
        {
            "key": "multi_agent_full",
            "name": f"本文多智能体方案 V5.0（{model_tag}）",
            "tag": f"4-Agent + {kb_total:,} RAG + 双通道单轮反馈",
            **_compute_binary_metrics(y_true, preds_full),
            "hit_at_5": round((hit_full / n) * 100, 2) if n else 0.0,
            "insufficient_ratio": round((insuff_full / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": round((fb_count / n) * 100, 2) if n else 0.0,
            "explainable": True,
        },
        {
            "key": "ablation_no_feedback",
            "name": "消融组3：去单轮补检反馈",
            "tag": "w/o Feedback Loop",
            **_compute_binary_metrics(y_true, preds_nf),
            "hit_at_5": round((hit_nf / n) * 100, 2) if n else 0.0,
            "insufficient_ratio": round((insuff_nf / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": 0.0,
            "explainable": True,
        },
        {
            "key": "ablation_no_decomp",
            "name": "消融组2：去分步拆解",
            "tag": "w/o Decomposition",
            **_compute_binary_metrics(y_true, preds_nd),
            "hit_at_5": round((hit_nd / n) * 100, 2) if n else 0.0,
            "insufficient_ratio": round((insuff_nd / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": 0.0,
            "explainable": False,
        },
        {
            "key": "ablation_no_rag",
            "name": "消融组1：去外部 RAG",
            "tag": "w/o RAG",
            **_compute_binary_metrics(y_true, preds_nr),
            "hit_at_5": 0.0,
            "insufficient_ratio": 100.0,
            "feedback_trigger_rate": 0.0,
            "explainable": False,
        },
        {
            "key": "single_model_baseline",
            "name": f"核心基线：同基座单模型直判（{model_tag}）",
            "tag": "Single-Model Direct",
            **_compute_binary_metrics(y_true, preds_sm),
            "hit_at_5": 0.0,
            "insufficient_ratio": 100.0,
            "feedback_trigger_rate": 0.0,
            "explainable": False,
        },
    ]

    output = {
        "id": str(uuid.uuid4()),
        "run_name": run_name or f"V5.0 NewsCLIPpings 实测（{model_tag} · {kb_total:,}条防泄漏KB · {n}条均衡集）",
        "dataset_name": f"NewsCLIPpings_Merged_Balanced_Real ({n} Samples · {kb_total:,} VisualNews KB)",
        "model_name": model_tag,
        "evaluation_mode": "live_mllm",
        "sample_count": n,
        "positive_count": sum(y_true),
        "negative_count": n - sum(y_true),
        "similarity_threshold": thr,
        "anti_leakage_audit": audit,
        "schemes": schemes,
        "case_studies": case_studies,
        "created_at": datetime.utcnow().isoformat(),
    }
    (DATA_DIR / "live_benchmark_latest.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output


async def run_full_benchmark(
    run_name: str = "NewsCLIPpings 4K防泄漏KB 本地检索与快速校验",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Offline fallback evaluation on real NewsCLIPpings test subset (without calling paid MLLM API)."""
    kb_service.initialize()
    subset_path = DATA_DIR / "newsclippings_eval_subset.json"
    samples: list[dict[str, Any]] = json.loads(subset_path.read_text(encoding="utf-8"))[:20]
    thr = settings.runtime.rag_similarity_threshold if threshold is None else threshold
    audit = kb_service.audit_anti_leakage()

    y_true = [int(s["label"]) for s in samples]
    n = len(samples)
    hit_full = 0
    insuff_full = 0
    fb_count = 0
    preds_local: list[int] = []

    for s in samples:
        txt = local_engine.extract_text(s["caption"])
        _, valid_r1 = kb_service.search_multi_queries(txt.retrieval_queries, threshold=thr, round_num=1)
        valid_all = list(valid_r1)
        if not valid_r1:
            fb_count += 1
            vis_stub = local_engine.analyze_image(NEWSCLIPPINGS_IMAGE_DIR / s["image_file"], s["caption"])
            rw = local_engine.rewrite_queries_for_feedback(vis_stub, txt)
            _, valid_r2 = kb_service.search_multi_queries(rw, threshold=thr, round_num=2)
            valid_all.extend(valid_r2)
        if valid_all:
            hit_full += 1
        else:
            insuff_full += 1
        preds_local.append(0)

    schemes = [
        {
            "key": "multi_agent_full",
            "name": "本地离线检索校验（无MLLM视觉推理）",
            "tag": "Offline RAG Recall Check",
            **_compute_binary_metrics(y_true, preds_local),
            "hit_at_5": round((hit_full / n) * 100, 2) if n else 0.0,
            "insufficient_ratio": round((insuff_full / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": round((fb_count / n) * 100, 2) if n else 0.0,
            "explainable": True,
        }
    ]
    return {
        "id": str(uuid.uuid4()),
        "run_name": run_name,
        "dataset_name": "NewsCLIPpings_Merged_Balanced_Real (Offline Recall Check)",
        "evaluation_mode": "local_engine",
        "sample_count": n,
        "positive_count": sum(y_true),
        "negative_count": n - sum(y_true),
        "similarity_threshold": thr,
        "anti_leakage_audit": audit,
        "schemes": schemes,
        "case_studies": [],
        "created_at": datetime.utcnow().isoformat(),
    }
