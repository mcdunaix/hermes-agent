"""Model family registry and resolver for per-variant prompt dispatch.

Replaces the ad-hoc substring-match checks spread across system_prompt.py,
prompt_builder.py, and transports/chat_completions.py with a single
structured enum + resolver function.

Usage::

    from agent.model_family import ModelFamily, resolve_family

    family = resolve_family("gpt-5", "openai")
    # -> ModelFamily.GPT

    family = resolve_family("deepseek-chat", "deepseek")
    # -> ModelFamily.DEEPSEEK
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class ModelFamily(Enum):
    """Recognised model families for variant dispatch.

    Each member maps to a unique ``VariantConfig`` in the ``VARIANT_MAP``
    (defined in :mod:`agent.variant_map`).  A single **GENERIC** fallback
    ensures every model — even unrecognised ones — gets a safe config.
    """

    # ── Fallback ──────────────────────────────────────────────────────────
    GENERIC = "generic"

    # ── Proprietary / API-first models ────────────────────────────────────
    GPT = "gpt"                      # GPT-5+ / OpenAI flagship (gpt-5, gpt-4.1, etc.)
    CLAUDE = "claude"                # Claude 4+ family (claude-sonnet-4, claude-haiku-4, etc.)
    GEMINI = "gemini"                # Gemini 2.5+ family (gemini-2.5-pro, gemini-2.5-flash)
    GROK = "grok"                    # xAI Grok (grok-3, grok-4)

    # ── Reasoning / inference-time scaling models ──────────────────────────
    # OpenAI's o-series (o3, o4, o4-mini) and reasoning-tier models require
    # distinct system-prompt treatment: they read fewer lines of the prompt,
    # have different tool-calling semantics, and may not support the
    # 'developer' role in the same way as GPT-5.
    OPENAI_REASONER = "openai-reasoner"

    # ── Open-weight / self-hostable models ─────────────────────────────────
    DEEPSEEK = "deepseek"            # DeepSeek V4 / R1 family
    QWEN = "qwen"                    # Qwen 3+ family
    GLM = "glm"                      # GLM-5+ / ChatGLM family
    CODEX = "codex"                  # OpenAI Codex CLI (standalone)
    LLAMA = "llama"                  # LLaMA 4+ / Meta Llama family


def resolve_family(model: str, provider: str = "") -> ModelFamily:
    """Resolve a model+provider pair to its :class:`ModelFamily`.

    Strategy (in order of precedence):

    1. **Reasoning-model model-string match** — if the model string
       contains a reasoning-family pattern (``o3``, ``o4``, ``o1``),
       return the reasoning family immediately.  This must run before
       the provider-based match so that ``o4-mini`` via ``openai``
       resolves to ``OPENAI_REASONER`` rather than ``GPT``.
    2. **Provider-based match** — if the provider name unambiguously maps
       to a family, return it immediately.  This catches cases where the
       model string itself is generic (e.g. ``"claude"`` through an
       ``"anthropic"`` provider) or where a model string is empty / unknown.
    3. **Model-name substring match** — scan the lowercased model string
       for well-known family names (``"deepseek"``, ``"claude"``, etc.).
       The longest matching key wins.
    4. **Fallback** — :attr:`ModelFamily.GENERIC`.

    Parameters
    ----------
    model:
        The model identifier (e.g. ``"gpt-5"``, ``"claude-sonnet-4-20250514"``,
        ``"gemini-2.5-pro-exp-03-25"``).  May include a provider prefix
        (``"openrouter:gpt-5"``) which is stripped before matching.
    provider:
        The provider name (e.g. ``"openai"``, ``"anthropic"``, ``"deepseek"``,
        ``"google"``, ``"github-models"``).  Empty string when unknown.
    """
    model_lower = _normalise_model(model)
    provider_lower = provider.strip().lower() if provider else ""

    # ── 1. Reasoning-model model-string match (before provider check) ────
    for pattern in _REASONING_PATTERNS:
        if pattern in model_lower:
            return ModelFamily.OPENAI_REASONER

    # ── 2. Provider-based match ──────────────────────────────────────────
    _family = _PROVIDER_TO_FAMILY.get(provider_lower)
    if _family is not None:
        return _family

    # ── 3. Model-name substring match (longest key wins) ─────────────────
    best: tuple[int, ModelFamily] = (0, ModelFamily.GENERIC)
    for pattern, family in _MODEL_PATTERNS.items():
        if pattern in model_lower:
            score = len(pattern)
            if score > best[0]:
                best = (score, family)

    return best[1]


# ---------------------------------------------------------------------------
# Internal matcher tables
# ---------------------------------------------------------------------------

_PROVIDER_TO_FAMILY: dict[str, ModelFamily] = {
    # Direct provider-to-family mappings
    "openai": ModelFamily.GPT,
    "azure": ModelFamily.GPT,
    "github-copilot": ModelFamily.GPT,
    "github-models": ModelFamily.GPT,
    "copilot": ModelFamily.GPT,
    "copilot-acp": ModelFamily.GPT,
    "xai": ModelFamily.GROK,
    "x-ai": ModelFamily.GROK,
    "x.ai": ModelFamily.GROK,
    "anthropic": ModelFamily.CLAUDE,
    "google": ModelFamily.GEMINI,
    "google-gemini": ModelFamily.GEMINI,
    "google-ai-studio": ModelFamily.GEMINI,
    "deepseek": ModelFamily.DEEPSEEK,
    "deep-seek": ModelFamily.DEEPSEEK,
    "qwen": ModelFamily.QWEN,
    "alibaba": ModelFamily.QWEN,
    "dashscope": ModelFamily.QWEN,
    "aliyun": ModelFamily.QWEN,
    "zhipu": ModelFamily.GLM,
    "glm": ModelFamily.GLM,
    "z-ai": ModelFamily.GLM,
    "z.ai": ModelFamily.GLM,
    "moonshot": ModelFamily.GLM,
    "kimi": ModelFamily.GLM,
    "kimi-cn": ModelFamily.GLM,
    "meta": ModelFamily.LLAMA,
}

_REASONING_PATTERNS: tuple[str, ...] = (
    # OpenAI o-series — checked BEFORE provider-based match so that
    # o4-mini via openai provider resolves to OPENAI_REASONER not GPT.
    "o1-mini", "o3-mini", "o4-mini",
    "o1-pro", "o3-pro", "o4-pro",
    "o1-", "o3-", "o4-",
    " o1", " o3", " o4",
)
# Model-name substrings checked against the lowercased model string.
# Ordered by specificity — longer patterns are preferred in resolve_family
# by the ``best[0]`` scoring mechanism.
_MODEL_PATTERNS: dict[str, ModelFamily] = {
    # DeepSeek (match before "gpt" since "deepseek" can include "gpt")
    "deepseek": ModelFamily.DEEPSEEK,
    "deep-seek": ModelFamily.DEEPSEEK,
    # Claude
    "claude": ModelFamily.CLAUDE,
    # Gemini (match before "gpt" and "gemma")
    "gemini": ModelFamily.GEMINI,
    "gemma": ModelFamily.GEMINI,
    # GPT — reasoning models (o1/o3/o4) are caught by _REASONING_PATTERNS before
    "gpt": ModelFamily.GPT,
    "azure-gpt": ModelFamily.GPT,
    # Codex standalone
    "codex": ModelFamily.CODEX,
    # Grok
    "grok": ModelFamily.GROK,
    # Qwen
    "qwen": ModelFamily.QWEN,
    # GLM / ChatGLM
    "glm": ModelFamily.GLM,
    "chatglm": ModelFamily.GLM,
    # LLaMA
    "llama": ModelFamily.LLAMA,
}


# Known provider prefixes used to strip the ``provider:`` fragment from model
# strings.  Kept in-sync with ``model_metadata._PROVIDER_PREFIXES`` but loaded
# lazily so this module is importable on systems without ``requests``.
_PROVIDER_PREFIXES: frozenset[str] | None = None


def _get_provider_prefixes() -> frozenset[str]:
    global _PROVIDER_PREFIXES
    if _PROVIDER_PREFIXES is not None:
        return _PROVIDER_PREFIXES
    try:
        from agent.model_metadata import _PROVIDER_PREFIXES as _mp  # type: ignore[import-untyped]
        _PROVIDER_PREFIXES = _mp
    except (ImportError, ModuleNotFoundError):
        # Fallback: a minimal set that covers common provider prefixes.
        _PROVIDER_PREFIXES = frozenset({
            "openrouter", "nous", "openai-codex", "copilot", "copilot-acp",
            "gemini", "anthropic", "deepseek", "ollama", "custom", "local",
            "google", "google-gemini", "google-ai-studio",
            "glm", "z-ai", "z.ai", "zhipu", "github", "github-copilot",
            "github-models", "kimi", "moonshot", "xai", "x-ai", "x.ai", "grok",
            "qwen", "alibaba", "dashscope", "aliyun", "novita",
            "meta", "nvidia", "nim", "nvidia-nim", "nemotron",
            "openai", "azure",
        })
    return _PROVIDER_PREFIXES


def _normalise_model(model: str) -> str:
    """Lowercase model string and strip common provider prefixes."""
    raw = model.strip().lower()
    if ":" in raw and not raw.startswith("http"):
        prefix, suffix = raw.split(":", 1)
        # Provider prefixes (openrouter:, anthropic:, etc.) should be stripped.
        # Ollama-style model:tag (qwen3.5:27b) should NOT be stripped.
        if prefix in _get_provider_prefixes():
            return suffix
    return raw
