from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def test_health_and_pure_visualnews_anti_leakage():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["version"] == "4.2.0"
        assert body["kb_articles"] >= 3000
        assert body["faiss_dim"] > 0

        st = client.get("/api/v1/knowledge/stats")
        assert st.status_code == 200
        audit = st.json()
        assert audit["anti_leakage_passed"] is True
        assert audit["article_id_overlap_count"] == 0
        assert audit["image_id_overlap_count"] == 0
        assert audit["kb_visualnews_real_articles"] >= 3000


def test_pure_newsclippings_samples_and_compare():
    with TestClient(app) as client:
        prev_mode = settings.runtime.llm_mode
        settings.runtime.llm_mode = "local_engine"
        try:
            samples = client.get("/api/v1/samples").json()
            assert len(samples) == 8
            assert all(s["id"].startswith("NC_TEST_") for s in samples)
            assert all(s["image_url"].startswith("/static/newsclippings/") for s in samples)

            all_assets = client.get("/api/v1/samples?limit=60").json()
            assert len(all_assets) == 60
            assert all(a["image_file"] and a["caption"] for a in all_assets)

            # Test detection on NC_TEST_003 (George W Bush baseball) -> should retrieve real VisualNews records
            s_bush = next(s for s in samples if s["id"] == "NC_TEST_003")
            r1 = client.post(
                "/api/v1/detect",
                data={"caption": s_bush["caption"], "sample_image_file": s_bush["image_file"], "enable_feedback": "true"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert len(d1["retrieval_output"]["final_evidences"]) >= 1
            assert d1["display_status"] == "CONSISTENT"

            # Side-by-side compare endpoint
            s_obama = next(s for s in samples if s["id"] == "NC_TEST_004")
            rc = client.post(
                "/api/v1/detect/compare",
                data={"caption": s_obama["caption"], "sample_image_file": s_obama["image_file"]},
            )
            assert rc.status_code == 200
            cmp_data = rc.json()
            assert "single_model" in cmp_data and "multi_agent" in cmp_data
            assert len(cmp_data["multi_agent"]["retrieval_output"]["final_evidences"]) >= 1

            # Cleanup test records
            for rid in (d1["record_id"], cmp_data["multi_agent"]["record_id"]):
                client.delete(f"/api/v1/history/{rid}")
        finally:
            settings.runtime.llm_mode = prev_mode


def test_sse_streaming_endpoint():
    with TestClient(app) as client:
        prev_mode = settings.runtime.llm_mode
        settings.runtime.llm_mode = "local_engine"
        try:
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
            settings.runtime.llm_mode = prev_mode


def test_custom_openai_compatible_settings_persistence():
    with TestClient(app) as client:
        orig_cfg = settings.runtime.model_dump()
        try:
            orig = client.get("/api/v1/settings").json()
            assert len(orig["provider_presets"]) >= 5
            updated = client.put(
                "/api/v1/settings",
                json={
                    "llm_mode": "live_mllm",
                    "mllm_api_base": "https://my-custom-openai-relay.example.com/v1/chat/completions",
                    "mllm_api_key": "sk-test-1234567890",
                    "mllm_vision_model": "deepseek-flash",
                    "mllm_text_model": "deepseek-flash",
                    "rag_similarity_threshold": 0.24,
                },
            ).json()
            assert updated["mllm_api_base"] == "https://my-custom-openai-relay.example.com/v1"
            assert updated["has_api_key"] is True
            assert updated["api_key_masked"] == "sk-t...7890"
        finally:
            client.put("/api/v1/settings", json=orig_cfg)


def test_knowledge_crud_and_benchmark_export():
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
        assert runs[0]["anti_leakage_verified"] is True

        exp = client.get(f"/api/v1/benchmark/export/{runs[0]['id']}")
        assert exp.status_code == 200
        assert "Macro-F1" in exp.text


def test_v4_visual_evidence_alignment_gate():
    from app.agents.orchestrator import compute_visual_evidence_alignment
    from app.schemas import RetrievedEvidence, VisualAgentOutput

    ev = [
        RetrievedEvidence(
            evidence_id="VN_TR_1",
            title="Manhattan skyline photographed from Brooklyn Bridge Park",
            content="New York Manhattan dusk skyline over East River",
            similarity_score=0.62,
            passed_threshold=True,
        )
    ]
    # Pure Chinese visual description with no verified English landmark/OCR overlap -> 0.0 (triggers Round-2)
    vis_cn = VisualAgentOutput(
        summary="夜晚滨水城市天际线，中央矗立蓝色灯光尖塔，深黑色夜空。",
        entities=["蓝色灯光高塔", "滨水建筑群"],
        scene="城市夜景",
    )
    score_cn, matched_cn = compute_visual_evidence_alignment(vis_cn, ev)
    assert score_cn == 0.0
    assert matched_cn == []

    # Visual output explicitly recognizing Manhattan / Brooklyn -> high alignment
    vis_aligned = VisualAgentOutput(
        summary="Manhattan skyline seen from Brooklyn Bridge Park",
        entities=["Manhattan", "Brooklyn"],
        scene="New York dusk",
    )
    score_ok, matched_ok = compute_visual_evidence_alignment(vis_aligned, ev)
    assert score_ok >= 0.5
    assert "manhattan" in matched_ok


def test_v41_bigmodel_preset_and_vision_guard():
    from app.config import OPENAI_PROVIDER_PRESETS
    from app.llm.client import build_provider_extra_body, resolve_vision_model

    bm = OPENAI_PROVIDER_PRESETS[0]
    assert bm["id"] == "bigmodel"
    assert bm["api_base"] == "https://open.bigmodel.cn/api/paas/v4"
    assert bm["vision_model"] == "glm-4.6v-flash"
    assert bm["text_model"] == "glm-4.7-flash"

    # Text-only glm-4.7-flash in vision slot must safely fall back to glm-4.6v-flash
    assert resolve_vision_model("glm-4.7-flash", bm["api_base"]) == "glm-4.6v-flash"
    assert resolve_vision_model("glm-4.6v-flash", bm["api_base"]) == "glm-4.6v-flash"
    assert resolve_vision_model("deepseek-flash", "https://www.micuapi.ai/v1") == "deepseek-flash"

    # BigModel thinking extra_body enabled/disabled
    assert build_provider_extra_body("glm-4.7-flash", bm["api_base"], enable_thinking=True) == {
        "thinking": {"type": "enabled"}
    }
    assert build_provider_extra_body("glm-4.7-flash", bm["api_base"], enable_thinking=False) == {
        "thinking": {"type": "disabled"}
    }
    assert build_provider_extra_body("deepseek-flash", "https://www.micuapi.ai/v1") is None
