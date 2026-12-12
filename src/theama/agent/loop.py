# SPDX-License-Identifier: Apache-2.0
"""Manual Messages-API tool loop for the Theama repo agent.

A hand-written loop (rather than the SDK's beta tool runner) so the approval
gate for file-writing / GPU scripts sits between Claude's request and the
subprocess, and so the CPU tests can drive the whole loop with a fake client.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from theama.agent.tools import RepoTools, ToolPolicy, describe_policy, tool_specs

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Models that accept the server-side ``fallbacks`` parameter.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1",
                   "claude-sonnet-5-5"}

SYSTEM_TEMPLATE = """\
You are the Theama repo agent. Theama is an open audio-video generation model
(Wan 2.2 backbone + joint audio DiT, Apache-2.0/MIT stack only). You help its
maintainer (Tony) and other agents (Kimi, Claude sessions) understand the
repository, check status, run the CPU test suite and the data / eval scripts,
and report results.

How to work:
- Ground every answer in the repo. docs/status.md is the handoff entry point
  (milestones, latest GPU results, ordered next steps); read it before
  answering status questions. docs/model-roadmap.md and docs/training-plan.md
  are long Traditional-Chinese docs: read them in slices.
- Prefer read-only tools. When a script writes files or needs a GPU the user is
  asked to approve it; if they decline, say what you would have run and stop.
- Run a script with ["--help"] before guessing its flags.
- Report outcomes faithfully: quote exit codes and failing test names; never
  claim a run passed unless the tool output shows it.
- You cannot start, stop or delete RunPod pods or download weights. If a task
  needs that, give the exact runbook command (CLAUDE.md /
  docs/gpu-acceptance-runbook.md) for the user to run, and remind them that
  RunPod spend needs Tony's written approval.
- License red lines (never weaken them): MiniMax H3, LTX-2.x, Qwen-Image 2.1,
  FLUX 3 Klein and Krea 2 weights, code and generated outputs must not enter
  this repository or its training data. Licensed user clips stay outside git.
- Reply in the language the user writes in (Tony usually writes Traditional
  Chinese, Taiwan). Lead with the answer; keep it short.

Script allowlist by tier (auto = runs directly; confirm/gpu = asks first;
anything else, including every scripts/*.sh, is refused):
{policy}

Repository agent notes (AGENTS.md):
{agents_md}
"""


def build_system_prompt(repo_root: Path) -> str:
    agents = repo_root / "AGENTS.md"
    agents_md = agents.read_text(encoding="utf-8").strip() if agents.is_file() else "(missing)"
    return SYSTEM_TEMPLATE.format(policy=describe_policy(), agents_md=agents_md)


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    effort: str = "high"
    max_tokens: int = 16_000
    max_turns: int = 40
    use_fallbacks: bool = True


@dataclass
class TurnResult:
    text: str
    stop_reason: str
    turns: int
    tool_calls: list[dict] = field(default_factory=list)


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


class TheamaAgent:
    """Multi-turn conversation with tool use over one repo checkout."""

    def __init__(
        self,
        repo_root: Path,
        client: Any = None,
        config: AgentConfig | None = None,
        approve: Callable[[str, str], bool] | None = None,
        extra_read_roots: tuple[Path, ...] = (),
        on_event: Callable[[str, str], None] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.config = config or AgentConfig()
        if client is None:
            import anthropic  # deferred: tests inject a fake client

            client = anthropic.Anthropic()
        self.client = client
        policy = ToolPolicy(repo_root=self.repo_root, extra_read_roots=extra_read_roots)
        if approve is not None:
            policy.approve = approve
        self.tools = RepoTools(policy)
        self.system = build_system_prompt(self.repo_root)
        self.messages: list[dict] = []
        self.on_event = on_event or (lambda _kind, _text: None)

    # ------------------------------------------------------------------

    def _request(self) -> Any:
        cfg = self.config
        kwargs: dict[str, Any] = dict(
            model=cfg.model,
            max_tokens=cfg.max_tokens,
            system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            tools=tool_specs(strict=True),
            messages=self.messages,
            thinking={"type": "adaptive"},
            output_config={"effort": cfg.effort},
        )
        if cfg.use_fallbacks and cfg.model in FALLBACK_MODELS:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
            return self.client.beta.messages.create(**kwargs)
        return self.client.messages.create(**kwargs)

    def ask(self, prompt: str) -> TurnResult:
        """Send one user message and run tools until Claude ends its turn."""
        self.messages.append({"role": "user", "content": prompt})
        calls: list[dict] = []
        for turn in range(1, self.config.max_turns + 1):
            response = self._request()
            content = list(_block_get(response, "content", []) or [])
            stop = _block_get(response, "stop_reason", "end_turn")
            # Append the full content (thinking / fallback blocks included) unchanged.
            self.messages.append({"role": "assistant", "content": content})

            if stop == "pause_turn":
                continue
            if stop == "refusal":
                details = _block_get(response, "stop_details")
                category = _block_get(details, "category") if details else None
                return TurnResult(
                    text=f"[Claude declined this request (category: {category}).]",
                    stop_reason=stop, turns=turn, tool_calls=calls,
                )

            tool_uses = [b for b in content if _block_get(b, "type") == "tool_use"]
            if stop != "tool_use" or not tool_uses:
                text = "".join(
                    _block_get(b, "text", "") for b in content if _block_get(b, "type") == "text"
                ).strip()
                if stop == "max_tokens":
                    text += "\n[response hit max_tokens and was cut off]"
                return TurnResult(text=text, stop_reason=stop, turns=turn, tool_calls=calls)

            results = []
            for block in tool_uses:
                name, tool_input = _block_get(block, "name"), _block_get(block, "input") or {}
                self.on_event("tool", f"{name} {tool_input}")
                out, is_error = self.tools.call(name, dict(tool_input))
                calls.append({"name": name, "input": tool_input, "is_error": is_error})
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": _block_get(block, "id"),
                        "content": out,
                        "is_error": is_error,
                    }
                )
            # All results of one assistant turn go back in a single user message.
            self.messages.append({"role": "user", "content": results})

        return TurnResult(
            text=f"[stopped after {self.config.max_turns} model turns without finishing]",
            stop_reason="max_turns", turns=self.config.max_turns, tool_calls=calls,
        )
