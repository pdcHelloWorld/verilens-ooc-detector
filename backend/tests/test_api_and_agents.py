from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.config import OPENAI_PROVIDER_PRESETS, RuntimeConfig, settings
from app.main import app


def _make_mock_chat_json(ev_id: str = "VN_TR_0001"):
    """Deterministic async mock for mllm_client.chat_json covering all 4 agents + single-model."""

    async def _fake_chat_json(system_prompt: str, user_prompt: str, **kwargs):
        if "纯视觉侧补检 Query 改写模块" in system_prompt:
            return ({"rewritten_queries": ["George W Bush baseball stadium", "Texas Rangers Arlington"]}, 0)
        if "你是图文失实检测系统的“仲裁 Agent" in system_prompt:
            import re

            m = re.search(r"(VN_TR_\d+)", user_prompt)
            cid = m.group(1) if m else ev_id
            return (
                {
                    "display_status": "CONSISTENT",
                    "display_label_zh": "图文一致",
                    "binary_label": 0,
                    "confidence": 0.88,
                    "insufficient_evidence": False,
                    "verdict_summary": f"结合档案{cid}与画面解析，主体与场景基本一致。",
                    "dimensions": [
                        {
                            "dimension": "subject",
                            "label": "主体一致性",
                            "status": "MATCH",
                            "explanation": f"画面人物与证据{cid}记载一致。",
                            "cited_evidence_ids": [],
                        },
                        {
                            "dimension": "spatiotemporal",
                            "label": "时间与地点一致性",
                            "status": "MATCH",
                            "explanation": f"场地特征与[{cid}]吻合。",
                            "cited_evidence_ids": [cid],
                        },
                        {
                            "dimension": "event_logic",
                            "label": "事件逻辑一致性",
                            "status": "MATCH",
                            "explanation": "观赛事件逻辑成立。",
                            "cited_evidence_ids": [cid],
                        },
                    ],
                    "reasoning_steps": [
                        {
                            "step_index": 1,
                            "title": "跨模态证据比对",
                            "detail": f"VisualNews 档案[{cid}]支持当前图文语境。",
                            "cited_evidence_ids": [cid],
                        }
                    ],
                    "cited_evidence_ids": [cid],
                    "conservative_mode_note": "",
                },
                0,
            )
        if "视觉理解 Agent（第2轮" in system_prompt:
            return (
                {
                    "visual_verdict": "COMPATIBLE",
                    "confidence": 0.82,
                    "checked_claims": ["George W. Bush", "baseball"],
                    "key_findings": ["画面人物外貌与棒球场观赛场景与配文兼容。"],
                    "contradiction_summary": "",
                },
                0,
            )
        if "视觉理解 Agent" in system_prompt:
            return (
                {
                    "summary": "Former president George W. Bush sitting in a baseball stadium in Arlington watching Texas Rangers.",
                    "entities": ["George W. Bush", "Texas Rangers", "Arlington"],
                    "scene": "baseball stadium",
                    "ocr_text": ["RANGERS"],
                    "time_weather_cues": "evening stadium lights",
                    "location_cues": "Arlington Texas Rangers ballpark",
                },
                0,
            )
        if "文本抽取 Agent" in system_prompt:
            return (
                {
                    "claimed_time": "2010年",
                    "claimed_location": "Arlington, Texas",
                    "subject_entities": ["George W. Bush", "Texas Rangers"],
                    "core_claim": "George W. Bush watching Texas Rangers baseball game",
                    "key_claims": ["George W. Bush attended a Texas Rangers baseball game"],
                    "retrieval_queries": [
                        "George W Bush Texas Rangers baseball Arlington",
                        "George Bush baseball stadium",
                    ],
                },
                0,
            )
        # Single-model direct baseline
        return (
            {
                "binary_label": 0,
                "confidence": 0.84,
                "explanation": "单模型直判认为图片人物与配文描述相符。",
            },
            0,
        )

    return AsyncMock(side_effect=_fake_chat_json)


def test_health_and_pure_visualnews_anti_leakage():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["version"] == "5.1.0"
        assert body["llm_mode"] == "live_mllm"
        assert "api_configured" in body
        assert body["kb_articles"] >= 3500
        assert body["faiss_dim"] > 0

        st = client.get("/api/v1/knowledge/stats")
        assert st.status_code == 200
        audit = st.json()
        assert audit["anti_leakage_passed"] is True
        assert audit["article_id_overlap_count"] == 0
        assert audit["image_id_overlap_count"] == 0
        assert audit["raw_visualnews_id_overlap_count"] == 0
        assert audit["kb_visualnews_real_articles"] >= 3500
        assert audit["eval_test_samples"] == 200
        assert audit["eval_val_samples"] == 20
        assert audit["eval_total_samples"] == 220
        assert audit["similarity_threshold"] == 0.24


def test_missing_api_key_rejected_cleanly():
    with TestClient(app) as client:
        prev_key = settings.runtime.mllm_api_key
        prev_base = settings.runtime.mllm_api_base
        settings.runtime.mllm_api_key = ""
        settings.runtime.mllm_api_base = "https://api.micuapi.ai/v1"
        try:
            samples = client.get("/api/v1/samples").json()
            s0 = samples[0]
            for ep in ("/api/v1/detect", "/api/v1/detect/single", "/api/v1/detect/compare", "/api/v1/detect/stream"):
                r = client.post(
                    ep,
                    data={"caption": s0["caption"], "sample_image_file": s0["image_file"]},
                )
                assert r.status_code == 400
                assert "API Key" in r.json()["detail"]
        finally:
            settings.runtime.mllm_api_key = prev_key
            settings.runtime.mllm_api_base = prev_base


def test_detect_single_reuse_latency_citations_and_pdf():
    with TestClient(app) as client:
        prev_key = settings.runtime.mllm_api_key
        settings.runtime.mllm_api_key = "sk-test-pytest-mock-key"
        mock_chat = _make_mock_chat_json()
        try:
            with patch("app.llm.client.mllm_client.chat_json", new=mock_chat):
                samples = client.get("/api/v1/samples?limit=60").json()
                assert len(samples) == 60
                s_bush = next(s for s in samples if s["id"] == "NC_TEST_003")

                # 1. Multi-Agent detect
                r1 = client.post(
                    "/api/v1/detect",
                    data={
                        "caption": s_bush["caption"],
                        "sample_image_file": s_bush["image_file"],
                        "enable_feedback": "true",
                    },
                )
                assert r1.status_code == 200
                d1 = r1.json()
                assert d1["display_status"] == "CONSISTENT"
                assert d1["created_at"].endswith("Z")
                assert len(d1["retrieval_output"]["final_evidences"]) >= 1
                assert d1["retrieval_output"]["kb_valid_count"] >= 1
                assert d1["retrieval_output"]["web_valid_count"] == 0

                # Self-consistent latency: total_ms >= sum of displayed node latencies
                node_sum = (
                    d1["visual_output"]["latency_ms"]
                    + d1["text_output"]["latency_ms"]
                    + d1["retrieval_output"]["latency_ms"]
                    + d1["arbitration_output"]["latency_ms"]
                )
                assert d1["latency_ms"] >= node_sum

                # Inline CJK-adjacent VN_TR_ ID extraction on dimension[0]
                assert len(d1["arbitration_output"]["dimensions"][0]["cited_evidence_ids"]) >= 1

                hist_before = len(client.get("/api/v1/history").json())

                # 2. Single-Model only endpoint MUST NOT duplicate history rows
                rs = client.post(
                    "/api/v1/detect/single",
                    data={"caption": s_bush["caption"], "sample_image_file": s_bush["image_file"]},
                )
                assert rs.status_code == 200
                assert "single_model" in rs.json()
                hist_after = len(client.get("/api/v1/history").json())
                assert hist_after == hist_before

                # 3. PDF export works cleanly
                pdf_resp = client.get(f"/api/v1/history/{d1['record_id']}/export-pdf")
                assert pdf_resp.status_code == 200
                assert "application/pdf" in pdf_resp.headers["content-type"]
                assert pdf_resp.content.startswith(b"%PDF-")

                # Cleanup
                client.delete(f"/api/v1/history/{d1['record_id']}")
        finally:
            settings.runtime.mllm_api_key = prev_key


def test_sse_streaming_endpoint():
    with TestClient(app) as client:
        prev_key = settings.runtime.mllm_api_key
        settings.runtime.mllm_api_key = "sk-test-pytest-mock-key"
        mock_chat = _make_mock_chat_json()
        try:
            with patch("app.llm.client.mllm_client.chat_json", new=mock_chat):
                samples = client.get("/api/v1/samples").json()
                s0 = samples[0]
                with client.stream(
                    "POST",
                    "/api/v1/detect/stream",
                    data={"caption": s0["caption"], "sample_image_file": s0["image_file"]},
                ) as resp:
                    assert resp.status_code == 200
                    raw = "".join(resp.iter_text())
                assert "event: workflow_start" in raw
                assert "event: node_complete" in raw
                assert "event: workflow_complete" in raw

                hist = client.get("/api/v1/history").json()
                if hist and hist[0]["caption"] == s0["caption"]:
                    client.delete(f"/api/v1/history/{hist[0]['record_id']}")
        finally:
            settings.runtime.mllm_api_key = prev_key


def test_settings_micuapi_default_and_threshold_rounding():
    import os
    from app.config import _resolve_default_rag_threshold
    from app.llm.client import normalize_openai_base_url

    primary = OPENAI_PROVIDER_PRESETS[0]
    assert primary["api_base"] == "https://api.micuapi.ai/v1"
    assert primary["vision_model"] == "deepseek-flash"
    assert primary["text_model"] == "deepseek-flash"

    # Exact provider preset allowlist (Google AI Studio free tier + Ollama/vLLM preserved)
    preset_ids = [p["id"] for p in OPENAI_PROVIDER_PRESETS]
    assert preset_ids == [
        "micuapi",
        "google_ai_studio",
        "dashscope",
        "openai",
        "siliconflow",
        "openrouter",
        "ollama",
    ]
    g_preset = next(p for p in OPENAI_PROVIDER_PRESETS if p["id"] == "google_ai_studio")
    assert g_preset["api_base"] == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert g_preset["vision_model"] == "gemini-3.5-flash-lite"
    assert g_preset["text_model"] == "gemini-3.5-flash-lite"

    # Google AI Studio URL auto-normalization
    assert (
        normalize_openai_base_url("https://generativelanguage.googleapis.com/v1beta")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert (
        normalize_openai_base_url("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )

    # Stale V3/V4 Render env var RAG_SIMILARITY_THRESHOLD=0.22 upgrades cleanly to 0.24
    with patch.dict(os.environ, {"RAG_SIMILARITY_THRESHOLD": "0.22"}, clear=False):
        os.environ.pop("VERILENS_RAG_THRESHOLD", None)
        assert _resolve_default_rag_threshold() == 0.24

    default_cfg = RuntimeConfig()
    assert default_cfg.mllm_api_base == "https://api.micuapi.ai/v1"
    assert default_cfg.rag_similarity_threshold == 0.24

    with TestClient(app) as client:
        orig_cfg = settings.runtime.model_dump()
        try:
            updated = client.put(
                "/api/v1/settings",
                json={
                    "llm_mode": "live_mllm",
                    "mllm_api_base": "https://api.micuapi.ai/v1/chat/completions",
                    "mllm_api_key": "sk-test-1234567890",
                    "rag_similarity_threshold": 0.21999999999999997,
                },
            ).json()
            assert updated["mllm_api_base"] == "https://api.micuapi.ai/v1"
            assert updated["rag_similarity_threshold"] == 0.22
            assert updated["api_key_masked"] == "sk-t...7890"
        finally:
            client.put("/api/v1/settings", json=orig_cfg)


def test_google_aistudio_omits_temperature_and_strips_models_prefix():
    import asyncio
    from types import SimpleNamespace
    from app.llm.client import mllm_client

    orig_cfg = settings.runtime.model_dump()
    captured_kwargs = {}

    async def _fake_create(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"status": "ok"}'))]
        )

    async def _fake_list():
        return SimpleNamespace(
            data=[
                SimpleNamespace(id="models/gemini-3.5-flash-lite"),
                SimpleNamespace(id="models/gemini-3.6-flash"),
            ]
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)),
        models=SimpleNamespace(list=_fake_list),
    )

    try:
        settings.update_runtime(
            {
                "mllm_api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
                "mllm_api_key": "AIzaSyTestKeyForUnitTestOnly",
                "mllm_vision_model": "models/gemini-3.5-flash-lite",
                "mllm_text_model": "models/gemini-3.5-flash-lite",
            }
        )
        with patch.object(mllm_client, "_build_client", return_value=fake_client):
            parsed, retries = asyncio.run(
                mllm_client.chat_json(system_prompt="sys", user_prompt="usr", use_vision=False)
            )
            assert parsed == {"status": "ok"}
            assert retries == 0
            assert captured_kwargs["model"] == "gemini-3.5-flash-lite"
            assert "temperature" not in captured_kwargs

            listed = asyncio.run(mllm_client.list_remote_models())
            assert listed["ok"] is True
            assert "gemini-3.5-flash-lite" in listed["models"]
            assert "gemini-3.6-flash" in listed["models"]
    finally:
        settings.update_runtime(orig_cfg)


def test_wikipedia_relevance_filter_blocks_generic_park_noise():
    from app.rag.web_search import _compute_web_relevance

    # Generic single-word "Park" hit must be rejected (0.0)
    bad_score = _compute_web_relevance(
        "Protest rally near Central Park New York",
        "Park",
        "A park is an area of natural, semi-natural or planted space set aside for human enjoyment.",
    )
    assert bad_score == 0.0

    # Specific proper-noun entity hit passes relevance filter
    good_score = _compute_web_relevance(
        "George W. Bush watching Texas Rangers baseball game in Arlington",
        "Texas Rangers (baseball)",
        "The Texas Rangers are an American professional baseball team based in Arlington, Texas, formerly co-owned by George W. Bush.",
    )
    assert good_score >= 0.40


def test_knowledge_crud_and_benchmark_export_footnote():
    with TestClient(app) as client:
        bad = client.post(
            "/api/v1/knowledge",
            json={"title": "leak", "content": "leak", "data_split": "test"},
        )
        assert bad.status_code == 400

        srch = client.post(
            "/api/v1/knowledge/search",
            json={"query": "George W Bush Texas Rangers baseball Arlington", "top_k": 5, "threshold": 0.24},
        ).json()
        assert srch["valid_count"] >= 2

        runs = client.get("/api/v1/benchmark/runs").json()
        assert len(runs) >= 1
        top_run = runs[0]
        assert top_run["anti_leakage_verified"] is True
        assert top_run["sample_count"] == 150
        assert top_run["similarity_threshold"] == 0.24
        schemes_by_key = {s["key"]: s for s in top_run["metrics"]["schemes"]}
        assert schemes_by_key["multi_agent_full"]["accuracy"] == 80.67
        assert schemes_by_key["multi_agent_full"]["recall"] == 76.0
        assert schemes_by_key["single_model_baseline"]["accuracy"] == 84.67
        assert schemes_by_key["single_model_baseline"]["recall"] == 73.33
        assert all(r["metrics"].get("evaluation_mode") == "live_mllm" for r in runs)

        exp = client.get(f"/api/v1/benchmark/export/{top_run['id']}")
        assert exp.status_code == 200
        assert "Macro-F1" in exp.text
        assert "Hit@5 恒为 0.0%" in exp.text


def test_visual_evidence_alignment_and_arbitration_sync():
    from app.agents.arbitration_agent import _parse_live_arbitration
    from app.agents.orchestrator import compute_visual_evidence_alignment
    from app.schemas import RetrievedEvidence, VisualAgentOutput

    ev = [
        RetrievedEvidence(
            evidence_id="VN_TR_1",
            title="Manhattan skyline photographed from Brooklyn Bridge Park",
            content="New York Manhattan dusk skyline over East River",
            similarity_score=0.62,
            passed_threshold=True,
            source_type="knowledge_base",
        )
    ]
    vis_cn = VisualAgentOutput(
        summary="夜晚滨水城市天际线，中央矗立蓝色灯光尖塔，深黑色夜空。",
        entities=["蓝色灯光高塔", "滨水建筑群"],
        scene="城市夜景",
    )
    score_cn, _ = compute_visual_evidence_alignment(vis_cn, ev)
    assert score_cn == 0.0

    vis_aligned = VisualAgentOutput(
        summary="Manhattan skyline seen from Brooklyn Bridge Park",
        entities=["Manhattan", "Brooklyn"],
        scene="New York dusk",
    )
    score_ok, matched_ok = compute_visual_evidence_alignment(vis_aligned, ev)
    assert score_ok >= 0.5
    assert "manhattan" in matched_ok

    arb = _parse_live_arbitration(
        {"display_status": "INCONSISTENT", "binary_label": 0, "confidence": 0.85, "verdict_summary": "冲突证据VN_TR_1"},
        valid_evidence_ids={"VN_TR_1"},
        re_triggered=False,
        rewritten_queries=[],
    )
    assert arb.display_status == "INCONSISTENT"
    assert arb.binary_label == 1
    assert "VN_TR_1" in arb.cited_evidence_ids
