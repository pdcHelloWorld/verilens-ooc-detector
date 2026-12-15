from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_anti_leakage():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["kb_articles"] >= 30
        assert body["faiss_dim"] > 0

        st = client.get("/api/v1/knowledge/stats")
        assert st.status_code == 200
        audit = st.json()
        assert audit["anti_leakage_passed"] is True
        assert audit["article_id_overlap_count"] == 0
        assert audit["image_id_overlap_count"] == 0


def test_demo_samples_and_workflow_paths():
    with TestClient(app) as client:
        samples = client.get("/api/v1/samples").json()
        assert len(samples) == 6

        # Case 1: OOC (2021 Zhengzhou reused as 2026 Shanghai)
        s1 = samples[0]
        r1 = client.post(
            "/api/v1/detect",
            data={"caption": s1["caption"], "sample_image_file": s1["image_file"], "enable_feedback": "true"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["display_status"] == "INCONSISTENT"
        assert d1["binary_label"] == 1
        assert len(d1["arbitration_output"]["cited_evidence_ids"]) >= 1

        # Case 4: Triggers Round-2 Feedback Loop -> detects Geneva UN hall OOC
        s4 = samples[3]
        r4 = client.post(
            "/api/v1/detect",
            data={"caption": s4["caption"], "sample_image_file": s4["image_file"], "enable_feedback": "true"},
        )
        assert r4.status_code == 200
        d4 = r4.json()
        assert d4["re_retrieval_triggered"] is True
        assert d4["retrieval_rounds"] == 2
        assert d4["display_status"] == "INCONSISTENT"
        assert "E004" in d4["arbitration_output"]["cited_evidence_ids"]

        # Case 6: Triggers Conservative Mode (Insufficient Evidence)
        s6 = samples[5]
        r6 = client.post(
            "/api/v1/detect",
            data={"caption": s6["caption"], "sample_image_file": s6["image_file"], "enable_feedback": "true"},
        )
        assert r6.status_code == 200
        d6 = r6.json()
        assert d6["insufficient_evidence"] is True
        assert d6["display_status"] == "INSUFFICIENT_EVIDENCE"
        assert d6["binary_label"] == 0

        # Verify history persistence & cleanup
        hist = client.get("/api/v1/history").json()
        hist_ids = {h["record_id"] for h in hist}
        assert d1["record_id"] in hist_ids
        assert d4["record_id"] in hist_ids
        assert d6["record_id"] in hist_ids

        # Cleanup test records
        for rid in (d1["record_id"], d4["record_id"], d6["record_id"]):
            client.delete(f"/api/v1/history/{rid}")


def test_sse_streaming_endpoint():
    with TestClient(app) as client:
        samples = client.get("/api/v1/samples").json()
        s2 = samples[1]  # Consistent rocket launch
        with client.stream(
            "POST",
            "/api/v1/detect/stream",
            data={"caption": s2["caption"], "sample_image_file": s2["image_file"]},
        ) as resp:
            assert resp.status_code == 200
            raw = "".join(resp.iter_text())
        assert "event: workflow_start" in raw
        assert "event: node_complete" in raw
        assert "event: workflow_complete" in raw
        # Clean up the streamed record
        hist = client.get("/api/v1/history").json()
        if hist and hist[0]["caption"] == s2["caption"]:
            client.delete(f"/api/v1/history/{hist[0]['record_id']}")


def test_custom_openai_compatible_settings_persistence():
    with TestClient(app) as client:
        orig = client.get("/api/v1/settings").json()
        assert len(orig["provider_presets"]) >= 5

        updated = client.put(
            "/api/v1/settings",
            json={
                "llm_mode": "live_mllm",
                "mllm_api_base": "https://my-custom-openai-relay.example.com/v1/chat/completions",
                "mllm_api_key": "sk-test-1234567890",
                "mllm_vision_model": "gpt-4o",
                "mllm_text_model": "gpt-4o-mini",
                "rag_similarity_threshold": 0.25,
            },
        ).json()
        # Base URL auto-stripped /chat/completions cleanly
        assert updated["mllm_api_base"] == "https://my-custom-openai-relay.example.com/v1"
        assert updated["has_api_key"] is True
        assert updated["api_key_masked"] == "sk-t...7890"
        assert updated["mllm_vision_model"] == "gpt-4o"
        assert updated["rag_similarity_threshold"] == 0.25

        # Restore back to local_engine cleanly
        restored = client.put(
            "/api/v1/settings",
            json={
                "llm_mode": "local_engine",
                "mllm_api_base": orig["mllm_api_base"],
                "mllm_api_key": "__CLEAR__",
                "mllm_vision_model": orig["mllm_vision_model"],
                "mllm_text_model": orig["mllm_text_model"],
                "rag_similarity_threshold": 0.22,
            },
        ).json()
        assert restored["llm_mode"] == "local_engine"
        assert restored["has_api_key"] is False


def test_knowledge_crud_and_benchmark():
    with TestClient(app) as client:
        # Reject non-train split for anti-leakage
        bad = client.post(
            "/api/v1/knowledge",
            json={"title": "leak", "content": "leak", "data_split": "test"},
        )
        assert bad.status_code == 400

        # Add valid train entry and verify live FAISS search
        created = client.post(
            "/api/v1/knowledge",
            json={
                "id": "E_TEST_999",
                "title": "2026年某高校举办多智能体系统成果展示",
                "content": "学生在大学城工学一号馆演示图文失实检测系统原型。",
                "publish_date": "2026-12-15",
                "location": "中国广东省广州市",
                "entities": ["广东工业大学", "多智能体系统"],
                "data_split": "train",
            },
        )
        assert created.status_code == 200
        srch = client.post(
            "/api/v1/knowledge/search",
            json={"query": "广东工业大学 多智能体系统 图文失实检测", "top_k": 3, "threshold": 0.2},
        ).json()
        assert any(c["evidence_id"] == "E_TEST_999" for c in srch["candidates"])

        # Delete entry
        d = client.delete("/api/v1/knowledge/E_TEST_999")
        assert d.status_code == 200

        # Benchmark endpoint
        runs = client.get("/api/v1/benchmark/runs").json()
        assert len(runs) >= 1
        assert runs[0]["anti_leakage_verified"] is True
        assert len(runs[0]["metrics"]["schemes"]) == 5
