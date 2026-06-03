"""Variant config map — per-model-family prompt configuration.

Each :class:`ModelFamily` gets a :class:`VariantConfig` that describes how
the system prompt should be assembled for models in that family.  The
:data:`VARIANT_MAP` is consumed by ``system_prompt.py`` in place of today's
ad-hoc substring-match chain (``GOOGLE_MODEL_OPERATIONAL_GUIDANCE``,
``OPENAI_MODEL_EXECUTION_GUIDANCE``, ``DEVELOPER_ROLE_MODELS``, etc.).

Usage::

    from agent.model_family import ModelFamily, resolve_family
    from agent.variant_map import VARIANT_MAP, VariantConfig

    family = resolve_family("deepseek-chat", "deepseek")
    config = VARIANT_MAP.get(family, VARIANT_MAP[ModelFamily.GENERIC])
    if config.execution_guidance:
        stable_parts.append(config.execution_guidance)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent.model_family import ModelFamily


@dataclass(frozen=True)
class VariantConfig:
    """Per-family system prompt configuration.

    Attributes
    ----------
    identity:
        Override for :data:`prompt_builder.DEFAULT_AGENT_IDENTITY`.
        ``None`` means "use the default identity" (plus SOUL.md if loaded).

    tool_enforcement:
        Whether to inject :data:`prompt_builder.TOOL_USE_ENFORCEMENT_GUIDANCE`
        for this family.  When ``True`` the enforcement block is always
        injected; when ``False`` it is never injected.  (The config-level
        ``agent.tool_use_enforcement`` setting can still override this.)

    operational_guidance:
        Model-family-specific operational directives (replaces the current
        ``GOOGLE_MODEL_OPERATIONAL_GUIDANCE`` pattern).  ``None`` means
        no operational guidance for this family.

    execution_guidance:
        Model-family-specific execution discipline (replaces the current
        ``OPENAI_MODEL_EXECUTION_GUIDANCE`` pattern).  ``None`` means
        no execution guidance for this family.

    system_message_role:
        The role label to use when sending the system prompt at the API
        boundary.  ``"system"`` for most models; ``"developer"`` for
        GPT-5+ / Codex that give stronger instruction-following weight
        to the developer role.  Replaces the ``DEVELOPER_ROLE_MODELS``
        tuple approach.

    format_preference:
        The prompt format style this family works best with.
        One of ``"xml"`` (tag-delimited sections — recommended for Claude),
        ``"markdown"`` (heading-delimited — recommended for GPT/Gemini),
        or ``"auto"`` (use the general Hermes default).

    supports_computer_use:
        Whether the model family can reliably drive the
        ``computer_use`` / ``COMPUTER_USE_GUIDANCE`` block.  Some
        models (DeepSeek, reasoning models) have no vision capability
        and should not receive computer-use guidance.

    capabilities_overrides:
        Additional capability notes injected into the system prompt.
        For example, DeepSeek might note that it does not support
        ``cache_control`` markers, while Gemini might note parallel
        tool-calling support.

    restrictions:
        Hard limitations of this model family, injected as a
        restrictions block.  Each entry is a bullet-point string.
    """

    identity: Optional[str] = None
    tool_enforcement: bool = True
    operational_guidance: Optional[str] = None
    execution_guidance: Optional[str] = None
    system_message_role: str = "system"
    format_preference: str = "auto"  # "xml" | "markdown" | "auto"
    supports_computer_use: bool = True
    capabilities_overrides: List[str] = field(default_factory=list)
    restrictions: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# The variant config map
# ---------------------------------------------------------------------------

SHARED_EXECUTION_GUIDANCE = (
    "# Execution discipline\n"
    "<tool_persistence>\n"
    "- Use tools whenever they improve correctness, completeness, or "
    "grounding.\n"
    "- Do not stop early when another tool call would materially "
    "improve the result.\n"
    "- If a tool returns empty or partial results, retry with a "
    "different query or strategy before giving up.\n"
    "- Keep calling tools until: (1) the task is complete, AND (2) "
    "you have verified the result.\n"
    "</tool_persistence>\n"
    "\n"
    "<mandatory_tool_use>\n"
    "NEVER answer these from memory or mental computation — ALWAYS "
    "use a tool:\n"
    "- Arithmetic, math, calculations → use terminal or execute_code\n"
    "- Hashes, encodings, checksums → use terminal (e.g. sha256sum, "
    "base64)\n"
    "- Current time, date, timezone → use terminal (e.g. date)\n"
    "- System state: OS, CPU, memory, disk, ports, processes → use "
    "terminal\n"
    "- File contents, sizes, line counts → use read_file, "
    "search_files, or terminal\n"
    "- Git history, branches, diffs → use terminal\n"
    "- Current facts (weather, news, versions) → use web_search\n"
    "Your memory and user profile describe the USER, not the system "
    "you are running on. The execution environment may differ from "
    "what the user profile says about their personal setup.\n"
    "</mandatory_tool_use>\n"
    "\n"
    "<act_dont_ask>\n"
    "When a question has an obvious default interpretation, act on it "
    "immediately instead of asking for clarification.\n"
    "Only ask for clarification when the ambiguity genuinely changes "
    "what tool you would call.\n"
    "</act_dont_ask>\n"
    "\n"
    "<prerequisite_checks>\n"
    "- Before taking an action, check whether prerequisite discovery, "
    "lookup, or context-gathering steps are needed.\n"
    "- Do not skip prerequisite steps just because the final action "
    "seems obvious.\n"
    "- If a task depends on output from a prior step, resolve that "
    "dependency first.\n"
    "</prerequisite_checks>\n"
    "\n"
    "<verification>\n"
    "Before finalizing your response:\n"
    "- Correctness: does the output satisfy every stated requirement?\n"
    "- Grounding: are factual claims backed by tool outputs or "
    "provided context?\n"
    "- Formatting: does the output match the requested format or "
    "schema?\n"
    "- Safety: if the next step has side effects (file writes, "
    "commands, API calls), confirm scope before executing.\n"
    "</verification>\n"
    "\n"
    "<missing_context>\n"
    "- If required context is missing, do NOT guess or hallucinate.\n"
    "- Use the appropriate lookup tool when missing information is "
    "retrievable (search_files, web_search, read_file, etc.).\n"
    "- Ask a clarifying question only when the information cannot be "
    "retrieved by tools.\n"
    "- If you must proceed with incomplete information, label "
    "assumptions explicitly.\n"
    "</missing_context>"
)

VARIANT_MAP: Dict[ModelFamily, VariantConfig] = {
    # ── GENERIC — safe fallback ──────────────────────────────────────────
    ModelFamily.GENERIC: VariantConfig(
        identity=None,
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,
        system_message_role="system",
        format_preference="auto",
        supports_computer_use=True,
        capabilities_overrides=[],
        restrictions=[],
    ),
    # ── DEEPSEEK ──────────────────────────────────────────────────────────
    ModelFamily.DEEPSEEK: VariantConfig(
        identity="You are Hermes Agent, powered by DeepSeek V4.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,
        system_message_role="system",
        format_preference="markdown",
        supports_computer_use=False,
        capabilities_overrides=[
            "Does not support cache_control markers — content caching is disabled",
            "Does not support vision input or image attachments",
            "Supports MCP content types (text, resources, tools)",
        ],
        restrictions=[
            "No image/vision input",
            "No cache_control markers (non-functional)",
            "No computer_use guidance (no vision)",
        ],
    ),
    # ── CLAUDE ────────────────────────────────────────────────────────────
    ModelFamily.CLAUDE: VariantConfig(
        identity="You are Hermes Agent, powered by Anthropic's Claude.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,
        system_message_role="system",
        format_preference="xml",
        supports_computer_use=True,
        capabilities_overrides=[
            "Strong computer-use (CUA) support",
            "Natively understands XML-delimited sections",
            "Supports extended thinking (claude-sonnet-4 only)",
        ],
        restrictions=[],
    ),
    # ── GEMINI ────────────────────────────────────────────────────────────
    ModelFamily.GEMINI: VariantConfig(
        identity="You are Hermes Agent, powered by Google Gemini.",
        tool_enforcement=True,
        operational_guidance=(
            "# Google model operational directives\n"
            "Follow these operational rules strictly:\n"
            "- **Absolute paths:** Always construct and use absolute file paths "
            "for all file system operations. Combine the project root with "
            "relative paths.\n"
            "- **Verify first:** Use read_file/search_files to check file contents "
            "and project structure before making changes. Never guess at file "
            "contents.\n"
            "- **Dependency checks:** Never assume a library is available. Check "
            "package.json, requirements.txt, Cargo.toml, etc. before importing.\n"
            "- **Conciseness:** Keep explanatory text brief — a few sentences, not "
            "paragraphs. Focus on actions and results over narration.\n"
            "- **Parallel tool calls:** When you need to perform multiple "
            "independent operations (e.g. reading several files), make all the "
            "tool calls in a single response rather than sequentially.\n"
            "- **Non-interactive commands:** Use flags like -y, --yes, "
            "--non-interactive to prevent CLI tools from hanging on prompts.\n"
            "- **Keep going:** Work autonomously until the task is fully "
            "resolved. Don't stop with a plan — execute it.\n"
        ),
        execution_guidance=None,
        system_message_role="system",
        format_preference="markdown",
        supports_computer_use=True,
        capabilities_overrides=[
            "Supports parallel tool calls",
            "Good at markdown section following",
            "May have read-timeout quirks on very long prompts",
        ],
        restrictions=[],
    ),
    # ── GPT ───────────────────────────────────────────────────────────────
    ModelFamily.GPT: VariantConfig(
        identity="You are Hermes Agent, powered by OpenAI GPT.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=SHARED_EXECUTION_GUIDANCE,
        system_message_role="developer",
        format_preference="markdown",
        supports_computer_use=True,
        capabilities_overrides=[
            "Supports 'developer' role at API boundary (stronger instruction following)",
            "May exhibit tool-persistence issues without explicit guidance",
        ],
        restrictions=[],
    ),
    # ── CODEX (standalone) ───────────────────────────────────────────────
    ModelFamily.CODEX: VariantConfig(
        identity="You are Hermes Agent, powered by OpenAI Codex.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=SHARED_EXECUTION_GUIDANCE,
        system_message_role="developer",
        format_preference="markdown",
        supports_computer_use=False,
        capabilities_overrides=[
            "Supports 'developer' role at API boundary",
            "CLI-driven — no vision or computer-use support",
        ],
        restrictions=[
            "No image/vision input",
            "No computer-use support",
        ],
    ),
    # ── GROK ──────────────────────────────────────────────────────────────
    ModelFamily.GROK: VariantConfig(
        identity="You are Hermes Agent, powered by xAI Grok.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=SHARED_EXECUTION_GUIDANCE,
        system_message_role="system",
        format_preference="markdown",
        supports_computer_use=True,
        capabilities_overrides=[
            "Same tool-persistence failure modes as GPT — execution guidance applied",
        ],
        restrictions=[],
    ),
    # ── OPENAI_REASONER ───────────────────────────────────────────────────
    ModelFamily.OPENAI_REASONER: VariantConfig(
        identity="You are Hermes Agent, powered by OpenAI o-series reasoning model.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,  # Reasoning models have different tool-use patterns
        system_message_role="system",  # o-series doesn't benefit from 'developer' role
        format_preference="markdown",
        supports_computer_use=False,  # Reasoning models have limited vision/tool support
        capabilities_overrides=[
            "Inference-time reasoning model — may read fewer lines of the system prompt",
            "Tool-calling semantics may differ from GPT-5 (fewer parallel calls)",
            "May have shorter effective context for system prompt content",
        ],
        restrictions=[
            "No extended thinking in system prompt (kept in user message)",
            "No computer-use support (limited tool-calling semantics)",
        ],
    ),
    # ── QWEN ──────────────────────────────────────────────────────────────
    ModelFamily.QWEN: VariantConfig(
        identity="You are Hermes Agent, powered by Qwen.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,
        system_message_role="system",
        format_preference="markdown",
        supports_computer_use=True,
        capabilities_overrides=[
            "Good vision support via Qwen-VL",
            "Supports extended context lengths",
        ],
        restrictions=[],
    ),
    # ── GLM ───────────────────────────────────────────────────────────────
    ModelFamily.GLM: VariantConfig(
        identity="You are Hermes Agent, powered by GLM / ChatGLM.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,
        system_message_role="system",
        format_preference="markdown",
        supports_computer_use=False,
        capabilities_overrides=[
            "May have limited tool-calling support depending on provider",
            "Alibaba API returns 'glm-4.7' regardless of requested model (workaround active)",
        ],
        restrictions=[
            "No computer-use support",
        ],
    ),
    # ── LLAMA ─────────────────────────────────────────────────────────────
    ModelFamily.LLAMA: VariantConfig(
        identity="You are Hermes Agent, powered by Meta Llama.",
        tool_enforcement=True,
        operational_guidance=None,
        execution_guidance=None,
        system_message_role="system",
        format_preference="markdown",
        supports_computer_use=False,
        capabilities_overrides=[
            "Open-weight model — deployment varies by provider",
            "May have limited tool-calling precision at smaller model sizes",
        ],
        restrictions=[
            "No computer-use support (model-size dependent)",
        ],
    ),
}


def get_variant_config(family: ModelFamily) -> VariantConfig:
    """Get the :class:`VariantConfig` for a model family, falling back to
    :attr:`ModelFamily.GENERIC` if the family is not in the map."""
    return VARIANT_MAP.get(family, VARIANT_MAP[ModelFamily.GENERIC])
