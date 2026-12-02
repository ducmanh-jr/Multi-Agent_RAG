"""
Unified Hybrid Provider Router & Policy Engine.
Separates:
  - ExecutionMode: cpu_min | cpu_max | gpu_finetune | gpu_max | hybrid | gemini
  - ModelProvider: gemini | kaggle | local
  - AgentRole: planner | retrieval | embedding | reranker | reader | generator | critic | fact_checker | writer | citation_audit

Guarantees:
  1. Single-mode isolation: cpu_min, cpu_max, gpu_finetune, gpu_max NEVER silently call Gemini.
  2. Hybrid policy (confirmed): Zero-Gemini by default (`auto` / `local_only`), with explicit
     opt-in `HYBRID_PROVIDER_PROFILE=gemini_first` permitting Gemini ONLY for `planner`.
  3. Grounding invariants: embedding, reranker, fact_checker, citation_audit, and specialist
     synthesis/writing roles remain strictly local/Kaggle in `hybrid` mode, and verifier must
     be cross-family from generator.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Mapping, Optional

from core.config import get_run_settings
from utils.logger import logger


ExecutionMode = Literal["cpu_min", "cpu_max", "gpu_finetune", "gpu_max", "hybrid", "gemini"]
ModelProvider = Literal["gemini", "kaggle", "local"]
AgentRole = Literal[
    "planner", "retrieval", "embedding", "reranker", "reader",
    "generator", "critic", "fact_checker", "writer", "citation_audit",
]

DEFAULT_HYBRID_PROVIDER_POLICY: dict[str, str] = {
    "planner": "local",
    "retrieval": "local",
    "embedding": "kaggle",
    "reranker": "kaggle",
    "reader": "local",
    "generator": "kaggle",
    "critic": "kaggle",
    "fact_checker": "kaggle",
    "writer": "kaggle",
    "citation_audit": "local",
}

GEMINI_ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset({"gemini", "api", "local_api", "hybrid", "auto", "optimal"})
STRICT_LOCAL_ROLES: frozenset[str] = frozenset(
    {"embedding", "reranker", "fact_checker", "citation_audit", "retrieval", "reader", "generator", "summarizer", "critic", "writer"}
)
VALID_PROVIDERS: frozenset[str] = frozenset({"gemini", "kaggle", "local"})


class ProviderPolicyError(RuntimeError):
    """Raised when a caller attempts to invoke a provider forbidden in the active execution mode."""


def _clean(value: Optional[str]) -> str:
    return (value or "").strip().lower()


def is_provider_allowed(provider: str, execution_mode: Optional[str], *, role: str = "") -> bool:
    """Checks whether `provider` is permitted under `execution_mode` and `role`."""
    prov = _clean(provider)
    mode = _clean(execution_mode) or "cpu_min"
    role_key = _clean(role)
    if prov == "gemini":
        if mode in {"gemini", "api", "local_api"}:
            return True
        if mode in {"hybrid", "auto", "optimal"}:
            profile = _clean(getattr(get_run_settings(), "HYBRID_PROVIDER_PROFILE", "auto")) or "auto"
            return role_key == "planner" and profile == "gemini_first"
        return False
    if prov == "kaggle":
        return mode in {"gpu_finetune", "gpu_max", "kaggle_max", "kaggle", "hybrid", "auto", "optimal"}
    if prov == "local":
        return True
    return False


def assert_provider_allowed(provider: str, execution_mode: Optional[str], *, role: str = "") -> None:
    """Raises ProviderPolicyError if `provider` violates mode isolation."""
    if not is_provider_allowed(provider, execution_mode, role=role):
        raise ProviderPolicyError(
            f"Provider '{provider}' is not permitted under execution mode '{execution_mode}' (role='{role}')."
        )


_EXACT_MODEL_FAMILY_ALIASES: dict[str, str] = {
    "gpu_finetune_dual_qlora": "qwen",
    "gpu_finetune_qwen": "qwen",
    "gpu_max": "qwen",
    "gpu_max_32b": "qwen",
    "gpu_max_32b_cot_judge": "qwen",
    "kaggle_max": "qwen",
    "gpu_finetune_bge_nli_head": "nli",
    "bge_nli": "nli",
    "local_minicheck_nli": "nli",
    "local_cpu_minicheck_nli": "nli",
    "cpu_max_deterministic_nli": "nli",
    "cpu_max_minicheck": "nli",
    "deterministic_guard": "local",
    "deterministic_emergency": "local",
    "gpu_finetune_cpu_fallback": "local",
    "gpu_max_cpu_fallback": "local",
    "cpu_min_extractive": "local",
    "cpu_min_derived_calc": "local",
    "cpu_min_task_engine": "local",
    "cpu_max_academic_engine": "local",
    "cpu_max_local": "local",
    "cpu_max_emergency": "local",
    "gemini_primary": "gemini",
    "gemini_flash": "gemini",
}

_INDEPENDENT_NON_LLM_VERIFIER_BACKENDS: frozenset[str] = frozenset({"gpu_finetune", "cpu_max", "local"})


def normalize_model_family(family: Optional[str]) -> str:
    """Normalize a model/backend identifier into a coarse canonical family token."""
    low = _clean(family)
    if not low or low == "unknown":
        return "unknown"
    exact = _EXACT_MODEL_FAMILY_ALIASES.get(low)
    if exact is not None:
        return exact
    if "gemini" in low or "google" in low:
        return "gemini"
    if "qwen" in low:
        return "qwen"
    if "bge" in low or "nli" in low or "minicheck" in low or "deberta" in low:
        return "nli"
    if "deepseek" in low:
        return "deepseek"
    if "gpt" in low or "openai" in low:
        return "openai"
    if "cpu" in low or "local" in low or "extractive" in low or "ollama" in low:
        return "local"
    return "unknown"


def is_cross_family_verifier(generator_family: Optional[str], verifier_backend: str) -> bool:
    """Ensures the fact-checker does not use the same LLM family that generated the draft."""
    gen_fam = normalize_model_family(generator_family)
    ver_key = _clean(verifier_backend)
    if ver_key in _INDEPENDENT_NON_LLM_VERIFIER_BACKENDS:
        return True
    ver_fam = normalize_model_family(ver_key)
    if ver_fam == "nli":
        return gen_fam != "nli"
    if gen_fam == "unknown" or ver_fam == "unknown":
        return False
    return gen_fam != ver_fam


def is_gemini_permitted(execution_mode: Optional[str], *, role: str = "") -> bool:
    """
    Centralized policy check governing Gemini API calls:
      - `gemini` mode: permitted.
      - `hybrid` mode: permitted ONLY when `role == 'planner'` AND `HYBRID_PROVIDER_PROFILE == 'gemini_first'`.
      - All other modes/roles: strictly blocked (Zero-Gemini).
    """
    return is_provider_allowed("gemini", execution_mode, role=role)


def load_hybrid_provider_policy(overrides: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Loads the effective Hybrid role -> provider policy while protecting non-planner Gemini isolation."""
    policy = dict(DEFAULT_HYBRID_PROVIDER_POLICY)
    settings = get_run_settings()
    profile = _clean(getattr(settings, "HYBRID_PROVIDER_PROFILE", "auto")) or "auto"
    if profile == "gemini_first":
        policy["planner"] = "gemini"

    raw_json = getattr(settings, "HYBRID_PROVIDER_POLICY", "") or ""
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for role, prov in parsed.items():
                    r_key = _clean(role)
                    p_val = _clean(prov)
                    if r_key in policy and p_val in VALID_PROVIDERS:
                        policy[r_key] = p_val
        except (ValueError, TypeError) as exc:
            logger.warning("[ProviderRouter] Ignoring malformed HYBRID_PROVIDER_POLICY JSON: %s", exc)
    if overrides:
        for role, prov in overrides.items():
            r_key = _clean(role)
            p_val = _clean(prov)
            if r_key in policy and p_val in VALID_PROVIDERS:
                policy[r_key] = p_val

    for strict_role in STRICT_LOCAL_ROLES:
        if policy.get(strict_role) == "gemini":
            policy[strict_role] = DEFAULT_HYBRID_PROVIDER_POLICY.get(strict_role, "local")
    if profile != "gemini_first" and policy.get("planner") == "gemini":
        policy["planner"] = "local"
    policy["citation_audit"] = "local"
    return policy


class HybridProviderRouter:
    """Resolves ordered backend execution chains for each AgentRole in Hybrid mode."""

    def resolve_chain(
        self,
        role: str,
        *,
        state: Optional[Mapping[str, Any]] = None,
        caps: Optional[Mapping[str, Any]] = None,
        policy_overrides: Optional[Mapping[str, str]] = None,
    ) -> list[str]:
        role_key = _clean(role)
        state = state or {}
        caps = caps or {}
        settings = get_run_settings()
        profile = _clean(getattr(settings, "HYBRID_PROVIDER_PROFILE", "auto")) or "auto"
        policy = load_hybrid_provider_policy(policy_overrides)

        gemini_online = bool(caps.get("gemini", {}).get("online"))
        gpu_ft_online = bool(caps.get("gpu_finetune", {}).get("online"))
        gpu_max_online = bool(caps.get("kaggle_max", {}).get("online") and caps.get("kaggle_max", {}).get("has_vllm_32b"))

        if role_key == "fact_checker":
            gen_family = str(state.get("generator_model_family") or "unknown")
            chain: list[str] = []
            if gpu_ft_online:
                chain.append("gpu_finetune")
            chain.append("cpu_max")
            if gpu_max_online and is_cross_family_verifier(gen_family, "gpu_max"):
                chain.append("gpu_max")
            return chain

        if role_key in {"embedding", "reranker"}:
            return ["gpu_finetune"] if gpu_ft_online else ["local"]

        if role_key == "citation_audit":
            return ["local"]

        if role_key == "planner":
            preferred = policy.get("planner", "local")
            chain = []
            if profile == "gemini_first" and preferred == "gemini" and gemini_online:
                chain.append("gemini")
            if gpu_ft_online:
                chain.append("gpu_finetune")
            chain.append("local")
            return list(dict.fromkeys(chain))

        if role_key in {"generator", "summarizer", "critic", "writer"}:
            chain = []
            if gpu_ft_online:
                chain.append("gpu_finetune")
            if gpu_max_online:
                chain.append("gpu_max")
            chain.append("cpu_max")
            return list(dict.fromkeys(chain))

        return ["cpu_max"]


provider_router = HybridProviderRouter()
