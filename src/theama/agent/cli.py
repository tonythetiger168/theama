# SPDX-License-Identifier: Apache-2.0
"""Command-line front end for the Theama repo agent.

    python scripts/theama_agent.py                      # interactive chat
    python scripts/theama_agent.py --ask "M2 現在卡在哪？"  # one question, then exit
    python scripts/theama_agent.py --data-root D:/clips --ask "檢查 data/av_manifest.jsonl"

Credentials: ``ant auth login`` (or set ANTHROPIC_API_KEY). Never paste keys
into chat or commit them.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from theama.agent.loop import DEFAULT_MODEL, AgentConfig, TheamaAgent

REPO_ROOT = Path(__file__).resolve().parents[3]


def make_approver(mode: str, interactive: bool,
                  ask: Callable[[str], str] = input) -> Callable[[str, str], bool]:
    """Return the approval callback for confirm / gpu scripts.

    mode ``none``: always ask (or deny when not interactive); ``confirm``:
    auto-approve CPU file-writing scripts but still ask for GPU jobs;
    ``all``: auto-approve both.
    """

    def approve(_tool: str, summary: str) -> bool:
        is_gpu = summary.startswith("[GPU job]")
        if mode == "all" or (mode == "confirm" and not is_gpu):
            print(f"[auto-approved] {summary}", file=sys.stderr)
            return True
        if not interactive:
            print(f"[declined: non-interactive] {summary}", file=sys.stderr)
            return False
        answer = ask(f"\nAllow?  {summary}\n[y/N] ").strip().lower()
        return answer in {"y", "yes", "是", "好"}

    return approve


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Theama repo agent (Claude API)")
    p.add_argument("--ask", help="ask one question and exit")
    p.add_argument("--repo", type=Path, default=REPO_ROOT, help="repo checkout (default: this one)")
    p.add_argument("--data-root", type=Path, action="append", default=[],
                   help="extra read-only root, e.g. a licensed clip folder (repeatable)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--auto-approve", default="none", choices=["none", "confirm", "all"],
                   help="skip the prompt for file-writing (confirm) or also GPU (all) scripts")
    p.add_argument("--no-fallbacks", action="store_true",
                   help="disable server-side refusal fallbacks")
    return p


def main(argv: list[str] | None = None, client=None) -> int:
    args = build_parser().parse_args(argv)
    interactive = sys.stdin.isatty()
    cfg = AgentConfig(model=args.model, effort=args.effort, max_turns=args.max_turns,
                      use_fallbacks=not args.no_fallbacks)
    agent = TheamaAgent(
        repo_root=args.repo,
        client=client,
        config=cfg,
        approve=make_approver(args.auto_approve, interactive),
        extra_read_roots=tuple(args.data_root),
        on_event=lambda kind, text: print(f"  · {kind}: {text[:200]}", file=sys.stderr),
    )
    if args.ask:
        result = agent.ask(args.ask)
        print(result.text)
        return 0 if result.stop_reason in {"end_turn", "stop_sequence"} else 1

    print("Theama agent — 輸入問題，空白行或 Ctrl-D 結束。", file=sys.stderr)
    while True:
        try:
            line = input("\n你> ").strip()
        except EOFError:
            break
        if not line or line in {"exit", "quit", "離開"}:
            break
        print(agent.ask(line).text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
