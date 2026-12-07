# SPDX-License-Identifier: Apache-2.0
"""Sandboxed tools the Theama agent may call.

Every tool is a plain method on :class:`RepoTools` that takes the JSON input
Claude produced and returns a string. Policy lives here, not in the prompt:

- file reads are confined to the repo (plus explicitly configured extra read
  roots) and never touch credential-looking files;
- ``scripts/*.py`` run only from :data:`SCRIPT_TIERS`, with ``shell=False``;
  ``auto`` scripts are read-only CPU checks/profilers, ``confirm`` scripts write
  files, ``gpu`` scripts need a GPU and real weights -- both ask the approver;
- shell entry points (RunPod bootstrap / smoke, weight downloads) are never
  run by the agent: RunPod costs money and needs Tony's written approval;
- arguments naming a license-excluded model (CLAUDE.md red lines) are refused.
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Policy tables
# --------------------------------------------------------------------------

AUTO, CONFIRM, GPU = "auto", "confirm", "gpu"

#: scripts/<name>.py -> tier. Anything not listed is refused.
SCRIPT_TIERS: dict[str, str] = {
    # Read-only CPU gates and profilers.
    "check_av_manifest": AUTO,
    "check_joint_latents": AUTO,
    "check_pair_latents": AUTO,
    "check_pairs": AUTO,
    "check_scores": AUTO,
    "manifest_stats": AUTO,
    "joint_latents_stats": AUTO,
    "pairs_stats": AUTO,
    "scores_stats": AUTO,
    "compare_m7a_summaries": AUTO,
    # CPU, but writes files.
    "build_av_manifest": CONFIRM,
    "annotate_av_manifest": CONFIRM,
    "make_review_sheet": CONFIRM,
    "calibrate_annotations": CONFIRM,
    "make_pref_pairs": CONFIRM,
    "score_cjk_text": CONFIRM,
    "package_hls": CONFIRM,
    "package_dash": CONFIRM,
    # GPU + real weights.
    "encode_texts": GPU,
    "encode_av_latents": GPU,
    "encode_pairs": GPU,
    "gen_candidates": GPU,
    "gen_eval_set": GPU,
    "gen_cjk_images": GPU,
    "score_eval_set": GPU,
    "run_vbench": GPU,
    "smoke_decode_to_latents": GPU,
    "smoke_m2_real_weights": GPU,
    "train_dpo": GPU,
    "train_joint_av": GPU,
}

#: Models whose weights, code and outputs must never enter Theama (CLAUDE.md).
#: Superset of ``theama.data.dataset.FORBIDDEN_SOURCES`` (the manifest gate).
FORBIDDEN_SOURCES = re.compile(
    r"minimax|hailuo|h3-|ltx|lightricks|qwen[-_ ]?image[-_ ]?2\.1|flux[-_ ]?3[-_ ]?klein"
    r"|krea[-_ ]?2",
    re.IGNORECASE,
)

#: File names the agent must never read, whatever the root.
SECRET_GLOBS = (
    ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "*credentials*",
    "*secret*", ".netrc", "*.token",
)

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "node_modules"}

Approver = Callable[[str, str], bool]


def _deny_all(_tool: str, _summary: str) -> bool:
    return False


@dataclass
class ToolPolicy:
    """Runtime knobs for :class:`RepoTools`."""

    repo_root: Path
    extra_read_roots: tuple[Path, ...] = ()
    approve: Approver = _deny_all
    max_output_chars: int = 30_000
    cpu_timeout_s: int = 1_800
    gpu_timeout_s: int = 6 * 3_600
    python: str = sys.executable
    report_dir: Path | None = None  # default: <repo>/results/agent (gitignored)

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).resolve()
        self.extra_read_roots = tuple(Path(p).resolve() for p in self.extra_read_roots)
        if self.report_dir is None:
            self.report_dir = self.repo_root / "results" / "agent"


class ToolError(Exception):
    """Raised for a refused or failed call; becomes an ``is_error`` result."""


def clip(text: str, limit: int) -> str:
    """Keep head and tail of long output and say how much was cut."""
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - 2 * half
    return f"{text[:half]}\n\n[... {cut} characters omitted ...]\n\n{text[-half:]}"


# --------------------------------------------------------------------------
# Tool schemas (strict: additionalProperties false + required)
# --------------------------------------------------------------------------


def _schema(props: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


TOOL_SPECS: list[dict] = [
    {
        "name": "read_file",
        "description": (
            "Read a UTF-8 text file in the Theama repo (or a configured extra data root). "
            "Paths are relative to the repo root unless absolute. Returns numbered lines. "
            "Use start_line/max_lines for large files such as docs/model-roadmap.md."
        ),
        "input_schema": _schema(
            {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "description": "1-based; 0 means 1"},
                "max_lines": {"type": "integer", "description": "0 means 400"},
            },
            ["path", "start_line", "max_lines"],
        ),
    },
    {
        "name": "list_dir",
        "description": "List a directory (non-recursive) in the repo or an extra data root.",
        "input_schema": _schema({"path": {"type": "string"}}, ["path"]),
    },
    {
        "name": "search_repo",
        "description": (
            "Regex search over text files in the repo. glob filters file paths "
            "(e.g. 'src/**/*.py', 'docs/*.md'); empty string means all files."
        ),
        "input_schema": _schema(
            {"pattern": {"type": "string"}, "glob": {"type": "string"}},
            ["pattern", "glob"],
        ),
    },
    {
        "name": "git_info",
        "description": "Read-only git view: 'status', 'log' (last 20 commits) or 'diff_stat'.",
        "input_schema": _schema(
            {"kind": {"type": "string", "enum": ["status", "log", "diff_stat"]}}, ["kind"]
        ),
    },
    {
        "name": "run_tests",
        "description": (
            "Run the CPU pytest suite (python -m pytest -q). target is a test path or '' for "
            "tests/; keyword is a -k expression or ''."
        ),
        "input_schema": _schema(
            {"target": {"type": "string"}, "keyword": {"type": "string"}},
            ["target", "keyword"],
        ),
    },
    {
        "name": "run_script",
        "description": (
            "Run an allowlisted repo script: python scripts/<script>.py <args...>. "
            "Read-only checks/profilers run directly; scripts that write files or need a GPU "
            "ask the user first and may be declined. Shell scripts (RunPod, weight downloads) "
            "are never allowed. Run with ['--help'] first if unsure of the flags."
        ),
        "input_schema": _schema(
            {
                "script": {"type": "string", "description": "name without .py, e.g. manifest_stats"},
                "args": {"type": "array", "items": {"type": "string"}},
            },
            ["script", "args"],
        ),
    },
    {
        "name": "write_report",
        "description": (
            "Save a Markdown report to results/agent/<name>.md (gitignored, local only). "
            "Use it for run summaries the user asked to keep."
        ),
        "input_schema": _schema(
            {"name": {"type": "string"}, "content": {"type": "string"}}, ["name", "content"]
        ),
    },
]


def tool_specs(strict: bool = True) -> list[dict]:
    """Tool definitions for the Messages API."""
    return [{**spec, "strict": True} if strict else dict(spec) for spec in TOOL_SPECS]


# --------------------------------------------------------------------------
# Implementation
# --------------------------------------------------------------------------


@dataclass
class RepoTools:
    policy: ToolPolicy
    log: list[dict] = field(default_factory=list)

    # ---- dispatch -------------------------------------------------------

    def call(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Run one tool; return (content, is_error). Never raises."""
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None or name not in {s["name"] for s in TOOL_SPECS}:
            return f"unknown tool: {name}", True
        try:
            out = handler(**tool_input)
            ok = True
        except ToolError as exc:
            out, ok = str(exc), False
        except TypeError as exc:  # schema mismatch (missing / extra field)
            out, ok = f"invalid input for {name}: {exc}", False
        self.log.append({"tool": name, "input": tool_input, "ok": ok})
        return clip(out, self.policy.max_output_chars), not ok

    # ---- path helpers ---------------------------------------------------

    @property
    def root(self) -> Path:
        return self.policy.repo_root

    def _resolve(self, path: str) -> Path:
        if not path:
            raise ToolError("empty path")
        p = Path(path).expanduser()
        p = (p if p.is_absolute() else self.root / p).resolve()
        roots = (self.root, *self.policy.extra_read_roots)
        if not any(p == r or r in p.parents for r in roots):
            raise ToolError(f"path outside the allowed roots: {path}")
        if ".git" in p.relative_to(next(r for r in roots if p == r or r in p.parents)).parts:
            raise ToolError("reading inside .git is not allowed; use git_info")
        if any(fnmatch.fnmatch(p.name.lower(), g) for g in SECRET_GLOBS):
            raise ToolError(f"refusing to read a credential-like file: {p.name}")
        return p

    # ---- tools ----------------------------------------------------------

    def _tool_read_file(self, path: str, start_line: int = 0, max_lines: int = 0) -> str:
        p = self._resolve(path)
        if not p.is_file():
            raise ToolError(f"not a file: {path}")
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            raise ToolError(f"not UTF-8 text: {path}") from None
        start = max(start_line, 1)
        count = max_lines if max_lines > 0 else 400
        chunk = lines[start - 1 : start - 1 + count]
        body = "\n".join(f"{start + i:6d}\t{line}" for i, line in enumerate(chunk))
        end = start - 1 + len(chunk)
        return f"{path} lines {start}-{end} of {len(lines)}\n{body}"

    def _tool_list_dir(self, path: str) -> str:
        p = self._resolve(path or ".")
        if not p.is_dir():
            raise ToolError(f"not a directory: {path}")
        rows = []
        for child in sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name)):
            if child.name in SKIP_DIRS:
                continue
            rows.append(f"{child.name}/" if child.is_dir() else f"{child.name}\t{child.stat().st_size}")
        return "\n".join(rows) or "(empty)"

    def _tool_search_repo(self, pattern: str, glob: str = "") -> str:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"bad regex: {exc}") from None
        hits: list[str] = []
        for f in sorted(self.root.rglob("*")):
            rel = f.relative_to(self.root)
            if not f.is_file() or SKIP_DIRS.intersection(rel.parts) or rel.parts[:1] == ("results",):
                continue
            if glob and not fnmatch.fnmatch(rel.as_posix(), glob):
                continue
            if any(fnmatch.fnmatch(f.name.lower(), g) for g in SECRET_GLOBS):
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel.as_posix()}:{n}: {line.strip()[:240]}")
                    if len(hits) >= 200:
                        return "\n".join(hits) + "\n[stopped at 200 matches; narrow the search]"
        return "\n".join(hits) or "no matches"

    def _tool_git_info(self, kind: str) -> str:
        cmd = {
            "status": ["git", "status", "--short", "--branch"],
            "log": ["git", "log", "--oneline", "-20"],
            "diff_stat": ["git", "diff", "--stat", "HEAD"],
        }.get(kind)
        if cmd is None:
            raise ToolError(f"unknown kind: {kind}")
        return self._run(cmd, timeout=60)

    def _tool_run_tests(self, target: str = "", keyword: str = "") -> str:
        target = target or "tests/"
        self._resolve(target)  # confine to repo
        cmd = [self.policy.python, "-m", "pytest", "-q", target]
        if keyword:
            cmd += ["-k", keyword]
        return self._run(cmd, timeout=self.policy.cpu_timeout_s)

    def _tool_run_script(self, script: str, args: list[str]) -> str:
        name = script.removeprefix("scripts/").removesuffix(".py")
        if name.endswith(".sh") or script.endswith(".sh"):
            raise ToolError(
                "shell entry points (RunPod bootstrap/smoke, weight downloads) are not run by "
                "the agent; RunPod costs money and needs Tony's written approval"
            )
        tier = SCRIPT_TIERS.get(name)
        if tier is None:
            raise ToolError(f"script not on the allowlist: {script}")
        joined = " ".join(args)
        if FORBIDDEN_SOURCES.search(joined):
            raise ToolError(
                "refused: arguments name a license-excluded model "
                "(MiniMax H3 / LTX-2.x / Qwen-Image 2.1 / FLUX 3 Klein / Krea 2; see CLAUDE.md)"
            )
        if any(not isinstance(a, str) for a in args):
            raise ToolError("args must be strings")
        summary = f"python scripts/{name}.py {joined}".strip()
        if tier in (CONFIRM, GPU):
            label = "GPU job" if tier == GPU else "writes files"
            if not self.policy.approve("run_script", f"[{label}] {summary}"):
                raise ToolError(f"user declined: {summary}")
        timeout = self.policy.gpu_timeout_s if tier == GPU else self.policy.cpu_timeout_s
        return self._run([self.policy.python, f"scripts/{name}.py", *args], timeout=timeout)

    def _tool_write_report(self, name: str, content: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name) or ".." in name:
            raise ToolError("report name must be a simple file name like m2-manifest-check")
        out_dir = self.policy.report_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / (name if name.endswith(".md") else f"{name}.md")
        path.write_text(content, encoding="utf-8")
        return f"saved {path}"

    # ---- subprocess -----------------------------------------------------

    def _run(self, cmd: list[str], timeout: int) -> str:
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"timed out after {timeout}s: {' '.join(cmd)}") from None
        except FileNotFoundError as exc:
            raise ToolError(str(exc)) from None
        out = proc.stdout + (f"\n[stderr]\n{proc.stderr}" if proc.stderr.strip() else "")
        return f"$ {' '.join(cmd)}\n[exit {proc.returncode}]\n{out}"


def describe_policy() -> str:
    """Human-readable allowlist, embedded in the system prompt and docs."""
    by_tier: dict[str, list[str]] = {}
    for name, tier in SCRIPT_TIERS.items():
        by_tier.setdefault(tier, []).append(name)
    return json.dumps(by_tier, indent=1)
