"""
Integration verification suite for the unified branch (`feat/unified-assistant-core`),
covering:
  1. RunConfig request-scoped isolation (`get_run_settings`, `use_run_config`).
  2. Hybrid provider policy: Zero-Gemini by default, `HYBRID_PROVIDER_PROFILE=gemini_first`
     permitting Gemini ONLY for `planner` while blocking specialist roles.
  3. 2-tier orchestration routing: GENERAL_QA bypass vs Fast-Path vs Hub+DAG.
  4. EvidenceStore, VerificationResult, PublicationGate, and RunTokenLedger budget enforcement.
  5. Unified Web/API endpoints (`/web/`, `/web/log/`, `/demo2` redirect, `/api/auth/status`,
     `/api/logs/recent`, `/api/runs/{id}/checkpoints`).
  6. Kaggle server `/api/embed` and `/api/rerank` token-header contract.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from core.config import RunConfig, get_run_settings, use_run_config
from core.graph import apply_publication_gate, orchestrator_router_node
from core.model_gateway import ProviderPolicyError, model_gateway
from core.provider_router import is_gemini_permitted
from core.token_usage import RunTokenLedger, TokenBudgetStop, capture_token_usage


def test_run_config_isolation_restores_defaults():
    base = get_run_settings()
    orig_profile = base.HYBRID_PROVIDER_PROFILE
    custom = RunConfig.capture(hybrid_provider_profile="gemini_first", supervisor_mode="pipeline")
    with use_run_config(custom):
        active = get_run_settings()
        assert active.HYBRID_PROVIDER_PROFILE == "gemini_first"
        assert active.SUPERVISOR_MODE == "pipeline"
    assert get_run_settings().HYBRID_PROVIDER_PROFILE == orig_profile


def test_hybrid_gemini_first_allows_only_planner_and_blocks_specialists():
    default_cfg = RunConfig.capture(hybrid_provider_profile="auto")
    with use_run_config(default_cfg):
        assert is_gemini_permitted("hybrid", role="planner") is False
        assert model_gateway.is_gemini_allowed("hybrid", role="planner") is False
        assert is_gemini_permitted("hybrid", role="generator") is False

    gemini_planner_cfg = RunConfig.capture(hybrid_provider_profile="gemini_first")
    with use_run_config(gemini_planner_cfg):
        assert is_gemini_permitted("hybrid", role="planner") is True
        assert model_gateway.is_gemini_allowed("hybrid", role="planner") is True
        # Specialist synthesis / verification roles remain strictly Zero-Gemini
        assert is_gemini_permitted("hybrid", role="generator") is False
        assert is_gemini_permitted("hybrid", role="fact_checker") is False
        with pytest.raises(ProviderPolicyError):
            model_gateway.assert_provider_allowed("gemini", "hybrid", caller="test", role="generator")


def test_two_tier_orchestrator_fast_path_vs_hub_dag():
    # 1. GENERAL_QA exits Tier 1 without entering RAG or DAG
    gen_out = orchestrator_router_node({"query": "Transformer là gì?"})
    assert gen_out["primary_intent"] == "GENERAL_QA"
    assert gen_out["needs_retrieval"] is False

    # 2. Simple single-doc DOCUMENT_QA uses Fast-Path
    fast_out = orchestrator_router_node(
        {"query": "Bài báo này có năm xuất bản nào?", "pdf_path": "Vaswani_2017_Attention.pdf"}
    )
    assert fast_out["primary_intent"] == "DOCUMENT_QA"
    assert fast_out["document_schema"]["orchestration_route"] == "fast_path"

    # 3. Comparative multi-doc query triggers Hub + DAG
    hub_out = orchestrator_router_node(
        {
            "query": "So sánh kiến trúc giữa hai bài báo này",
            "pdf_paths": ["Vaswani_2017_Attention.pdf", "Dao_2022_FlashAttention.pdf"],
        }
    )
    assert hub_out["primary_intent"] == "DOCUMENT_QA"
    assert hub_out["document_schema"]["orchestration_route"] == "hub_dag"


def test_publication_gate_and_token_ledger_enforcement():
    state = {
        "verified_claims": [{"id": "c1", "text": "Supported fact", "status": "SUPPORT"}],
        "rejected_claims": [{"id": "c2", "text": "Bad fact", "status": "CONTRADICT"}],
        "claims": [{"id": "c1", "text": "Supported fact"}, {"id": "c3", "text": "Pending fact"}],
        "fact_check_label": "partial",
    }
    gated, audit = apply_publication_gate(state)
    assert [c["id"] for c in gated["verified_claims"]] == ["c1"]
    assert "c3" in audit["blocked_claim_ids"]
    assert audit["verification_incomplete"] is True

    with capture_token_usage(10) as ledger:
        assert isinstance(ledger, RunTokenLedger)
        resp_ok = MagicMock()
        resp_ok.status_code = 200
        resp_ok.headers = {"X-Research-Input-Tokens": "4", "X-Research-Output-Tokens": "4"}
        ledger.post(lambda _url, **_kw: resp_ok, "http://worker/api/embed", provider="kaggle", operation="embed", protocol="worker")
        assert ledger.total_tokens == 8

        resp_over = MagicMock()
        resp_over.status_code = 200
        resp_over.headers = {"X-Research-Input-Tokens": "3", "X-Research-Output-Tokens": "2"}
        with pytest.raises(TokenBudgetStop):
            ledger.post(lambda _url, **_kw: resp_over, "http://worker/api/rerank", provider="kaggle", operation="rerank", protocol="worker")


def test_unified_web_and_api_routes(monkeypatch):
    from api import auth as api_auth
    from api.app import app
    from core.config import settings

    client = TestClient(app)
    assert client.get("/", follow_redirects=False).headers["location"] == "/web/"
    assert client.get("/demo2", follow_redirects=False).headers["location"] == "/web/"
    assert client.get("/web/").status_code == 200
    assert client.get("/web/log/").status_code == 200
    assert client.get("/api/logs/recent").status_code == 200

    auth_res = client.get("/api/auth/status")
    assert auth_res.status_code == 200
    assert auth_res.json()["authenticated"] is True

    # Checkpoints endpoint returns 404 for unknown run (not 401/500)
    assert client.get("/api/runs/nonexistent_run_123/checkpoints").status_code == 404

    # When REQUIRE_WEB_AUTH is enabled, unauthenticated API calls are blocked (401)
    monkeypatch.setattr(settings, "REQUIRE_WEB_AUTH", True)
    monkeypatch.setattr(api_auth, "AUTH_SECRET_PASSWORD", "test-pass")
    assert client.get("/api/logs/recent").status_code == 401


def test_kaggle_server_embed_and_rerank_emit_token_headers():
    import kaggle.kaggle_finetune_server as ks

    client = TestClient(ks.app)
    with patch.object(ks, "load_embedding_model", return_value=(object(), object(), "89f985cb2fe1bfbb76fd16333196e4593a048dbd")), \
         patch.object(ks, "encode_dense_embeddings", return_value=([[0.1, 0.2, 0.3]], 12)):
        emb_res = client.post("/api/embed", json={"texts": ["hello world"]})
        assert emb_res.status_code == 200
        assert emb_res.json()["embeddings"] == [[0.1, 0.2, 0.3]]
        assert emb_res.headers.get("X-Research-Input-Tokens") == "12"

    with patch.object(ks, "load_reranker_model", return_value=(object(), object(), "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")), \
         patch.object(ks, "score_candidate_pairs", return_value=([0.2, 0.9], 24)):
        rr_res = client.post("/api/rerank", json={"query": "attention", "candidates": ["low", "high"]})
        assert rr_res.status_code == 200
        assert rr_res.json()["ranked_indices"] == [1, 0]
        assert rr_res.headers.get("X-Research-Input-Tokens") == "24"
