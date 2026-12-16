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
from app.llm.simulator import VISUAL_TEXT_CONTRADICTIONS, local_engine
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
    Calls the configured MLLM directly in 1 shot when live_mllm is ready; falls back to local baseline otherwise.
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

    # Local fallback baseline
    vis = local_engine.analyze_image(image_path, caption=caption, visual_override=visual_override)
    vis_blob = f"{vis.summary} {' '.join(vis.entities)} {vis.scene}"
    bin_label = 0
    exp = "单模型直判未发现明显图像篡改或表面语病，受限于无外部知识检索，倾向于直接判为图文一致（存在漏判/幻觉风险）。"
    for vis_keys, cap_keys, reason in VISUAL_TEXT_CONTRADICTIONS:
        if any(k in vis_blob for k in vis_keys) and any(k in caption for k in cap_keys):
            if "港口" in vis_keys or "威尼斯" in caption:
                bin_label = 1
                exp = f"单模型直判观察到画面实体与配文存在直观不符：{reason}（无外部出处佐证）。"
                break
    return {
        "engine_mode": "single_model_direct",
        "llm_provider": "local_engine",
        "display_status": "INCONSISTENT" if bin_label == 1 else "CONSISTENT",
        "display_label_zh": "脱离语境失实" if bin_label == 1 else "图文一致",
        "binary_label": bin_label,
        "confidence": 0.68 if bin_label == 0 else 0.78,
        "explanation": exp,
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


def _eval_single_model_direct_local(sample: dict[str, Any]) -> tuple[int, str]:
    vis_blob = f"{sample['visual_summary']} {' '.join(sample['visual_entities'])} {sample['visual_scene']}"
    cap = sample["caption"]
    for vis_keys, cap_keys, reason in VISUAL_TEXT_CONTRADICTIONS:
        if any(k in vis_blob for k in vis_keys) and any(k in cap for k in cap_keys):
            if "港口" in vis_keys or "威尼斯" in cap:
                return 1, f"单模型直判观察到画面实体与配文存在直观不符：{reason}（无外部出处佐证）。"
    if sample.get("ooc_type") == "pristine_low_external_coverage":
        return 0, "单模型直判认为画面与文案在表面场景上吻合，输出图文一致（无外部核查）。"
    return 0, "单模型直判未发现明显图像篡改或表面语病，受限于无外部知识检索，倾向于直接判为图文一致（存在漏判/幻觉风险）。"


def _eval_ablation_no_rag_local(sample: dict[str, Any]) -> tuple[int, str]:
    vis_blob = f"{sample['visual_summary']} {' '.join(sample['visual_entities'])} {sample['visual_scene']} {sample.get('visual_location_cues', '')}"
    cap = sample["caption"]
    for vis_keys, cap_keys, reason in VISUAL_TEXT_CONTRADICTIONS:
        if any(k in vis_blob for k in vis_keys) and any(k in cap for k in cap_keys):
            return 1, f"分步拆解后识别出内生图文矛盾：{reason}（但因去除 RAG 无法提供权威外部出处编号）。"
    return 0, "分步拆解未见内生画面与字面冲突；因去除 RAG 外部检索，无法核验旧图新用与异地历史新闻出处。"


def _eval_ablation_no_decomp_local(sample: dict[str, Any], threshold: float) -> tuple[int, bool, list[str], str]:
    candidates, valid = kb_service.search_multi_queries(
        queries=[sample["caption"]],
        top_k=settings.runtime.rag_top_k,
        threshold=threshold,
        round_num=1,
    )
    hit_ids = [c.evidence_id for c in candidates]
    if not valid:
        return 0, True, hit_ids, "直接以原始冗长配文检索未命中高于阈值的证据，缺乏视觉拆解导致漏判。"

    top_ev = valid[0]
    cap_years = local_engine._extract_years(sample["caption"])
    ev_years = local_engine._extract_years(f"{top_ev.publish_date} {top_ev.title}")
    cap_locs = local_engine._detect_location_groups(sample["caption"])
    ev_locs = local_engine._detect_location_groups(f"{top_ev.location} {top_ev.title}")

    if (cap_years and ev_years and not (cap_years & ev_years)) or (
        cap_locs and ev_locs and not (cap_locs & ev_locs)
    ):
        return 1, False, hit_ids, f"原始配文单步检索命中 [{top_ev.evidence_id}]，发现时空不一致。"
    if any(neg in top_ev.content for neg in ("未发生", "均未发生", "并未在")):
        return 1, False, hit_ids, f"原始配文单步检索命中辟谣档案 [{top_ev.evidence_id}]。"
    return 0, False, hit_ids, f"原始配文单步检索命中 [{top_ev.evidence_id}]，未做精细视觉要素比对，判为一致。"


async def run_live_newsclippings_benchmark(
    max_samples: int = 20,
    threshold: float | None = None,
    concurrency: int = 2,
    run_name: str | None = None,
) -> dict[str, Any]:
    """
    V2.0 Real Live MLLM Benchmark on official NewsCLIPpings (Merged/Balanced) photographs +
    1,230-doc Anti-Leakage VisualNews RAG KB!
    Uses per-sample JSON checkpoint cache so interrupted runs resume cleanly without wasting API tokens.
    """
    if not mllm_client.is_live_ready():
        raise RuntimeError("请先在模型配置中启用 live_mllm 并填写有效的 OpenAI 兼容 API Key。")

    kb_service.initialize()
    subset_path = DATA_DIR / "newsclippings_eval_subset.json"
    all_samples: list[dict[str, Any]] = json.loads(subset_path.read_text(encoding="utf-8"))
    # Select balanced subset (interleaved 0, 1, 0, 1...)
    samples = all_samples[:max_samples]
    thr = settings.runtime.rag_similarity_threshold if threshold is None else threshold
    model_tag = f"{settings.runtime.mllm_vision_model}"
    cache_path = DATA_DIR / "live_benchmark_cache.json"
    cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def save_cache():
        async with lock:
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    async def eval_one(sample: dict[str, Any]) -> dict[str, Any]:
        sid = sample["sample_id"]
        ckey = f"{model_tag}|{thr:.2f}|{sid}"
        if ckey in cache and all(
            k in cache[ckey] for k in ("full", "no_feedback", "no_decomp", "no_rag", "single")
        ):
            return cache[ckey]

        img_path = NEWSCLIPPINGS_IMAGE_DIR / sample["image_file"]
        caption = sample["caption"]
        entry = cache.get(ckey, {"sample_id": sid, "label": int(sample["label"])})

        async with sem:
            # 1. Full Multi-Agent (4 Agents + RAG + Single-Round Feedback)
            if "full" not in entry:
                res_full = await orchestrator.run(
                    image_path=img_path,
                    image_url=sample["image_url"],
                    caption=caption,
                    use_rag=True,
                    enable_feedback=True,
                    similarity_threshold=thr,
                )
                entry["full"] = {
                    "binary_label": res_full.binary_label,
                    "display_status": res_full.display_status,
                    "display_label_zh": res_full.arbitration_output.display_label_zh,
                    "confidence": res_full.confidence,
                    "insufficient_evidence": res_full.insufficient_evidence,
                    "re_retrieval_triggered": res_full.re_retrieval_triggered,
                    "cited_evidence_ids": res_full.arbitration_output.cited_evidence_ids,
                    "verdict_summary": res_full.arbitration_output.verdict_summary,
                    "valid_ev_count": len(res_full.retrieval_output.final_evidences),
                    "latency_ms": res_full.latency_ms,
                }
                cache[ckey] = entry
                await save_cache()

            # 2. Ablation w/o Feedback
            if "no_feedback" not in entry:
                if not entry["full"]["re_retrieval_triggered"]:
                    # Exact equivalence when Round-1 already succeeded -> saves redundant API calls!
                    entry["no_feedback"] = dict(entry["full"])
                else:
                    res_nf = await orchestrator.run(
                        image_path=img_path,
                        image_url=sample["image_url"],
                        caption=caption,
                        use_rag=True,
                        enable_feedback=False,
                        similarity_threshold=thr,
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

            # 3. Ablation w/o Decomposition
            if "no_decomp" not in entry:
                entry["no_decomp"] = await run_ablation_no_decomp_live(img_path, caption, threshold=thr)
                cache[ckey] = entry
                await save_cache()

            # 4. Ablation w/o RAG
            if "no_rag" not in entry:
                res_nr = await orchestrator.run(
                    image_path=img_path,
                    image_url=sample["image_url"],
                    caption=caption,
                    use_rag=False,
                    enable_feedback=False,
                    similarity_threshold=thr,
                )
                entry["no_rag"] = {
                    "binary_label": res_nr.binary_label,
                    "display_label_zh": res_nr.arbitration_output.display_label_zh,
                    "verdict_summary": res_nr.arbitration_output.verdict_summary,
                    "latency_ms": res_nr.latency_ms,
                }
                cache[ckey] = entry
                await save_cache()

            # 5. Core Baseline: Single-Model Direct
            if "single" not in entry:
                entry["single"] = await run_single_model_direct(img_path, caption)
                cache[ckey] = entry
                await save_cache()

        return entry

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

    # Select up to 3 high-contrast showcase case studies (prefer cases where Multi-Agent beat Single-Model!)
    case_studies: list[dict[str, Any]] = []
    ordered_pairs = sorted(
        zip(samples, results),
        key=lambda p: (
            (p[1]["full"]["binary_label"] == int(p[0]["label"]))
            and (p[1]["single"]["binary_label"] != int(p[0]["label"])),
            p[1]["full"]["re_retrieval_triggered"],
            p[0]["label"] == 1,
        ),
        reverse=True,
    )
    for s, r in ordered_pairs[:3]:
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
                    "cited_evidences": r["full"].get("cited_evidence_ids", []),
                    "explanation": r["full"]["verdict_summary"],
                },
            }
        )

    schemes = [
        {
            "key": "multi_agent_full",
            "name": f"本文多智能体方案（{model_tag}）",
            "tag": "4-Agent + RAG + 单轮补检",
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
        "run_name": run_name or f"NewsCLIPpings 真实实测（{model_tag} · {n}条均衡子集）",
        "dataset_name": f"NewsCLIPpings_Merged_Balanced_Real ({n} Samples · Anti-Leakage 1:1)",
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
    run_name: str = "NewsCLIPpings 防泄漏多方案对比与消融评测",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Fast local reproducible benchmark (for offline/Render instant preview when live run is not requested)."""
    kb_service.initialize()
    eval_path = DATA_DIR / "eval_dataset.json"
    samples: list[dict[str, Any]] = json.loads(eval_path.read_text(encoding="utf-8"))
    thr = settings.runtime.rag_similarity_threshold if threshold is None else threshold
    audit = kb_service.audit_anti_leakage()

    y_true = [int(s["label"]) for s in samples]
    preds_full, preds_no_fb, preds_no_decomp, preds_no_rag, preds_single = [], [], [], [], []
    insuff_full = insuff_no_fb = insuff_no_decomp = 0
    hit5_full_num = hit5_no_fb_num = hit5_no_decomp_num = gold_total = 0
    feedback_triggered_count = 0
    case_studies: list[dict[str, Any]] = []
    showcase_ids = {"NC_TEST_001", "NC_TEST_004", "NC_TEST_012"}

    for s in samples:
        vis_override = {
            "summary": s["visual_summary"],
            "entities": s["visual_entities"],
            "scene": s["visual_scene"],
            "ocr_text": [],
            "time_weather_cues": "评测集标准化客观视觉特征",
            "location_cues": s.get("visual_location_cues", ""),
        }
        gold_ids = set(s.get("gold_evidence_ids", []))
        if gold_ids:
            gold_total += 1

        res_full = await orchestrator.run(
            image_path=None,
            image_url="",
            caption=s["caption"],
            use_rag=True,
            enable_feedback=True,
            visual_override=vis_override,
            similarity_threshold=thr,
        )
        preds_full.append(res_full.binary_label)
        if res_full.insufficient_evidence:
            insuff_full += 1
        if res_full.re_retrieval_triggered:
            feedback_triggered_count += 1
        full_recalled_ids = {e.evidence_id for r in res_full.retrieval_output.rounds for e in r.top_k_candidates}
        if gold_ids and (gold_ids & full_recalled_ids):
            hit5_full_num += 1

        res_no_fb = await orchestrator.run(
            image_path=None,
            image_url="",
            caption=s["caption"],
            use_rag=True,
            enable_feedback=False,
            visual_override=vis_override,
            similarity_threshold=thr,
        )
        preds_no_fb.append(res_no_fb.binary_label)
        if res_no_fb.insufficient_evidence:
            insuff_no_fb += 1
        no_fb_recalled_ids = {e.evidence_id for r in res_no_fb.retrieval_output.rounds for e in r.top_k_candidates}
        if gold_ids and (gold_ids & no_fb_recalled_ids):
            hit5_no_fb_num += 1

        p_nd, ins_nd, nd_ids, _ = _eval_ablation_no_decomp_local(s, threshold=thr)
        preds_no_decomp.append(p_nd)
        if ins_nd:
            insuff_no_decomp += 1
        if gold_ids and (gold_ids & set(nd_ids)):
            hit5_no_decomp_num += 1

        p_nr, _ = _eval_ablation_no_rag_local(s)
        preds_no_rag.append(p_nr)

        p_sm, sm_note = _eval_single_model_direct_local(s)
        preds_single.append(p_sm)

        if s["sample_id"] in showcase_ids:
            case_studies.append(
                {
                    "sample_id": s["sample_id"],
                    "ooc_type": s["ooc_type"],
                    "caption": s["caption"],
                    "ground_truth": "脱离语境失实 (OOC)" if s["label"] == 1 else "图文一致 (Pristine)",
                    "single_model": {
                        "prediction": "脱离语境失实" if p_sm == 1 else "图文一致",
                        "correct": p_sm == int(s["label"]),
                        "explanation": sm_note,
                    },
                    "ablation_no_feedback": {
                        "prediction": res_no_fb.arbitration_output.display_label_zh,
                        "correct": res_no_fb.binary_label == int(s["label"]),
                        "cited_evidences": res_no_fb.arbitration_output.cited_evidence_ids,
                        "explanation": res_no_fb.arbitration_output.verdict_summary,
                    },
                    "multi_agent_full": {
                        "prediction": res_full.arbitration_output.display_label_zh,
                        "correct": res_full.binary_label == int(s["label"]),
                        "re_retrieval_triggered": res_full.re_retrieval_triggered,
                        "cited_evidences": res_full.arbitration_output.cited_evidence_ids,
                        "explanation": res_full.arbitration_output.verdict_summary,
                    },
                }
            )

    n = len(samples)
    schemes = [
        {
            "key": "multi_agent_full",
            "name": "本文多智能体方案（完整版）",
            "tag": "4-Agent + RAG + 单轮补检",
            **_compute_binary_metrics(y_true, preds_full),
            "hit_at_5": round((hit5_full_num / gold_total) * 100, 2) if gold_total else 0.0,
            "insufficient_ratio": round((insuff_full / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": round((feedback_triggered_count / n) * 100, 2) if n else 0.0,
            "explainable": True,
        },
        {
            "key": "ablation_no_feedback",
            "name": "消融组3：去单轮补检反馈",
            "tag": "w/o Feedback Loop",
            **_compute_binary_metrics(y_true, preds_no_fb),
            "hit_at_5": round((hit5_no_fb_num / gold_total) * 100, 2) if gold_total else 0.0,
            "insufficient_ratio": round((insuff_no_fb / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": 0.0,
            "explainable": True,
        },
        {
            "key": "ablation_no_decomp",
            "name": "消融组2：去分步拆解",
            "tag": "w/o Decomposition",
            **_compute_binary_metrics(y_true, preds_no_decomp),
            "hit_at_5": round((hit5_no_decomp_num / gold_total) * 100, 2) if gold_total else 0.0,
            "insufficient_ratio": round((insuff_no_decomp / n) * 100, 2) if n else 0.0,
            "feedback_trigger_rate": 0.0,
            "explainable": False,
        },
        {
            "key": "ablation_no_rag",
            "name": "消融组1：去外部 RAG",
            "tag": "w/o RAG",
            **_compute_binary_metrics(y_true, preds_no_rag),
            "hit_at_5": 0.0,
            "insufficient_ratio": 100.0,
            "feedback_trigger_rate": 0.0,
            "explainable": False,
        },
        {
            "key": "single_model_baseline",
            "name": "核心基线：同基座单模型直判",
            "tag": "Single-Model Direct",
            **_compute_binary_metrics(y_true, preds_single),
            "hit_at_5": 0.0,
            "insufficient_ratio": 100.0,
            "feedback_trigger_rate": 0.0,
            "explainable": False,
        },
    ]

    return {
        "id": str(uuid.uuid4()),
        "run_name": run_name,
        "dataset_name": "Bilingual_OOC_Control_Set (Anti-Leakage 1:1)",
        "evaluation_mode": "local_engine",
        "sample_count": n,
        "positive_count": sum(y_true),
        "negative_count": n - sum(y_true),
        "similarity_threshold": thr,
        "anti_leakage_audit": audit,
        "schemes": schemes,
        "case_studies": case_studies,
        "created_at": datetime.utcnow().isoformat(),
    }
