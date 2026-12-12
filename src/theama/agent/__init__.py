# SPDX-License-Identifier: Apache-2.0
"""Theama repo agent: a Claude-powered operator for this repository.

It reads the handoff docs, searches the code, runs the CPU test suite and the
allowlisted ``scripts/*.py`` entry points, and reports results. Anything that
writes files or needs a GPU asks for approval first; RunPod / weight-download
shell scripts and the license red lines are refused outright. See
``docs/agent.md``.
"""

from theama.agent.loop import AgentConfig, TheamaAgent
from theama.agent.tools import RepoTools, ToolPolicy

__all__ = ["AgentConfig", "RepoTools", "TheamaAgent", "ToolPolicy"]
