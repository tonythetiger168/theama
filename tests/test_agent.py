# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the Theama repo agent (no network, fake client)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from theama.agent import cli
from theama.agent.loop import FALLBACK_BETA, AgentConfig, TheamaAgent, build_system_prompt
from theama.agent.tools import (
    AUTO,
    CONFIRM,
    GPU,
    SCRIPT_TIERS,
    RepoTools,
    ToolPolicy,
    clip,
    tool_specs,
)

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def make_tools(tmp_path=None, approve=None, **kw) -> RepoTools:
    policy = ToolPolicy(repo_root=REPO, **kw)
    if approve is not None:
        policy.approve = approve
    if tmp_path is not None:
        policy.report_dir = tmp_path / "reports"
    return RepoTools(policy)


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_, name, inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


def resp(stop, *blocks, stop_details=None):
    return SimpleNamespace(stop_reason=stop, content=list(blocks), stop_details=stop_details)


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        # snapshot messages: the agent mutates the same list afterwards
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)
        self.beta = SimpleNamespace(messages=self.messages)


# --------------------------------------------------------------------------
# policy tables
# --------------------------------------------------------------------------


def test_every_python_script_is_classified():
    scripts = {p.stem for p in (REPO / "scripts").glob("*.py")} - {"theama_agent"}
    assert scripts == set(SCRIPT_TIERS), (
        "new scripts/*.py must be given a tier in theama.agent.tools.SCRIPT_TIERS"
    )
    assert set(SCRIPT_TIERS.values()) <= {AUTO, CONFIRM, GPU}


def test_tool_specs_are_strict_schemas():
    for spec in tool_specs():
        schema = spec["input_schema"]
        assert spec["strict"] is True
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_system_prompt_embeds_agents_md_and_policy():
    prompt = build_system_prompt(REPO)
    assert "docs/status.md" in prompt
    assert "manifest_stats" in prompt and "train_joint_av" in prompt
    assert "Krea 2" in prompt


def test_clip_keeps_head_and_tail():
    out = clip("a" * 50 + "b" * 50, 20)
    assert out.startswith("a" * 10) and out.endswith("b" * 10) and "omitted" in out


# --------------------------------------------------------------------------
# file tools
# --------------------------------------------------------------------------


def test_read_file_numbered_slice():
    out, err = make_tools().call("read_file", {"path": "AGENTS.md", "start_line": 1, "max_lines": 2})
    assert not err
    assert "     1\t# Agent entry point" in out
    assert "lines 1-2 of" in out


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", ".git/config", ".env"])
def test_read_file_refuses_outside_git_and_secrets(path):
    out, err = make_tools().call("read_file", {"path": path, "start_line": 0, "max_lines": 0})
    assert err, out


def test_extra_read_root(tmp_path):
    (tmp_path / "clip_list.txt").write_text("a.mp4\n", encoding="utf-8")
    tools = make_tools(extra_read_roots=(tmp_path,))
    out, err = tools.call(
        "read_file", {"path": str(tmp_path / "clip_list.txt"), "start_line": 0, "max_lines": 0}
    )
    assert not err and "a.mp4" in out
    _out, err = make_tools().call(
        "read_file", {"path": str(tmp_path / "clip_list.txt"), "start_line": 0, "max_lines": 0}
    )
    assert err


def test_list_dir_and_search():
    tools = make_tools()
    out, err = tools.call("list_dir", {"path": "scripts"})
    assert not err and "manifest_stats.py" in out
    out, err = tools.call("search_repo", {"pattern": r"^# Agent entry point", "glob": "*.md"})
    assert not err and "AGENTS.md:1:" in out
    out, err = tools.call("search_repo", {"pattern": "(", "glob": ""})
    assert err


def test_unknown_tool_and_bad_input():
    tools = make_tools()
    assert tools.call("rm_rf", {})[1]
    out, err = tools.call("list_dir", {"path": ".", "bogus": 1})
    assert err and "invalid input" in out


def test_write_report(tmp_path):
    tools = make_tools(tmp_path)
    out, err = tools.call("write_report", {"name": "m2-check", "content": "# ok\n"})
    assert not err
    assert (tmp_path / "reports" / "m2-check.md").read_text(encoding="utf-8") == "# ok\n"
    for bad in ["../x", "a/b", ""]:
        assert tools.call("write_report", {"name": bad, "content": "x"})[1]


# --------------------------------------------------------------------------
# run_script policy
# --------------------------------------------------------------------------


def _record_runs(tools, monkeypatch):
    runs = []
    monkeypatch.setattr(tools, "_run", lambda cmd, timeout: runs.append((cmd, timeout)) or "ran")
    return runs


@pytest.mark.parametrize(
    "script", ["runpod_m2_smoke.sh", "download_weights.sh", "scripts/runpod_bootstrap.sh", "rm"]
)
def test_run_script_refuses_shell_and_unknown(script, monkeypatch):
    tools = make_tools(approve=lambda *_: True)
    runs = _record_runs(tools, monkeypatch)
    _out, err = tools.call("run_script", {"script": script, "args": []})
    assert err and runs == []


@pytest.mark.parametrize(
    "arg", ["MiniMax-H3", "Lightricks/LTX-2.5", "qwen-image-2.1", "FLUX-3-Klein", "krea2"]
)
def test_run_script_refuses_license_excluded_sources(arg, monkeypatch):
    tools = make_tools(approve=lambda *_: True)
    runs = _record_runs(tools, monkeypatch)
    out, err = tools.call("run_script", {"script": "build_av_manifest", "args": ["--src", arg]})
    assert err and "license" in out and runs == []


def test_auto_tier_runs_without_approval(monkeypatch):
    asked = []
    tools = make_tools(approve=lambda *a: asked.append(a) or False)
    runs = _record_runs(tools, monkeypatch)
    _out, err = tools.call("run_script", {"script": "manifest_stats", "args": ["--help"]})
    assert not err and asked == []
    cmd, timeout = runs[0]
    assert cmd[1:] == ["scripts/manifest_stats.py", "--help"]
    assert timeout == tools.policy.cpu_timeout_s


def test_confirm_tier_declined_does_not_run(monkeypatch):
    asked = []
    tools = make_tools(approve=lambda tool, summary: asked.append(summary) or False)
    runs = _record_runs(tools, monkeypatch)
    out, err = tools.call(
        "run_script", {"script": "annotate_av_manifest", "args": ["--manifest", "m.jsonl"]}
    )
    assert err and "declined" in out and runs == []
    assert asked == ["[writes files] python scripts/annotate_av_manifest.py --manifest m.jsonl"]


def test_gpu_tier_approved_uses_gpu_timeout(monkeypatch):
    tools = make_tools(approve=lambda *_: True)
    runs = _record_runs(tools, monkeypatch)
    _out, err = tools.call("run_script", {"script": "scripts/train_joint_av.py", "args": []})
    assert not err
    assert runs[0][1] == tools.policy.gpu_timeout_s


def test_auto_tier_real_subprocess_help():
    out, err = make_tools().call("run_script", {"script": "manifest_stats", "args": ["--help"]})
    assert not err and "[exit 0]" in out and "--manifest" in out


# --------------------------------------------------------------------------
# agent loop
# --------------------------------------------------------------------------


def test_loop_runs_tools_then_answers():
    client = FakeClient(
        [
            resp(
                "tool_use",
                text("先看狀態"),
                tool_use("t1", "list_dir", {"path": "docs"}),
                tool_use("t2", "git_info", {"kind": "bogus"}),
            ),
            resp("end_turn", text("M2 下一步：真實資料 bridge-warmup。")),
        ]
    )
    agent = TheamaAgent(REPO, client=client)
    result = agent.ask("M2 下一步？")
    assert result.text == "M2 下一步：真實資料 bridge-warmup。"
    assert result.turns == 2 and result.stop_reason == "end_turn"
    assert [c["name"] for c in result.tool_calls] == ["list_dir", "git_info"]

    # second request carries both tool results in ONE user message, ids matched
    second = client.messages.calls[1]["messages"]
    assert second[-1]["role"] == "user"
    results = second[-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert results[0]["is_error"] is False and "status.md" in results[0]["content"]
    assert results[1]["is_error"] is True

    first = client.messages.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "high"}
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] for t in first["tools"])


def test_loop_without_fallbacks_uses_plain_endpoint():
    client = FakeClient([resp("end_turn", text("ok"))])
    agent = TheamaAgent(REPO, client=client, config=AgentConfig(use_fallbacks=False))
    agent.ask("hi")
    assert "betas" not in client.messages.calls[0] and "fallbacks" not in client.messages.calls[0]


def test_loop_handles_pause_refusal_and_max_turns():
    client = FakeClient([resp("pause_turn"), resp("end_turn", text("done"))])
    assert TheamaAgent(REPO, client=client).ask("x").text == "done"

    details = SimpleNamespace(category="cyber")
    client = FakeClient([resp("refusal", stop_details=details)])
    r = TheamaAgent(REPO, client=client).ask("x")
    assert r.stop_reason == "refusal" and "cyber" in r.text

    loop_forever = [resp("tool_use", tool_use(f"t{i}", "git_info", {"kind": "log"}))
                    for i in range(3)]
    client = FakeClient(loop_forever)
    r = TheamaAgent(REPO, client=client, config=AgentConfig(max_turns=3)).ask("x")
    assert r.stop_reason == "max_turns" and r.turns == 3


def test_conversation_keeps_history():
    client = FakeClient([resp("end_turn", text("a")), resp("end_turn", text("b"))])
    agent = TheamaAgent(REPO, client=client)
    agent.ask("one")
    agent.ask("two")
    roles = [m["role"] for m in client.messages.calls[1]["messages"]]
    assert roles == ["user", "assistant", "user"]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_approver_modes():
    gpu, cpu = "[GPU job] python scripts/train_dpo.py", "[writes files] python scripts/x.py"
    assert cli.make_approver("all", False)("run_script", gpu)
    confirm = cli.make_approver("confirm", False)
    assert confirm("run_script", cpu) and not confirm("run_script", gpu)
    assert not cli.make_approver("none", False)("run_script", cpu)
    assert cli.make_approver("none", True, ask=lambda _p: "y")("run_script", gpu)
    assert not cli.make_approver("none", True, ask=lambda _p: "")("run_script", gpu)


def test_cli_ask_one_shot(capsys):
    client = FakeClient([resp("end_turn", text("739 passed"))])
    rc = cli.main(["--ask", "測試狀態？", "--effort", "medium"], client=client)
    assert rc == 0
    assert capsys.readouterr().out.strip() == "739 passed"
    assert client.messages.calls[0]["output_config"] == {"effort": "medium"}
