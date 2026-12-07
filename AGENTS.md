# Agent entry point

Start with [`docs/status.md`](docs/status.md): it has the current milestone
status, the latest GPU results and the ordered next steps. RunPod procedure and
license boundaries are in [`CLAUDE.md`](CLAUDE.md); they apply to every agent.
Run `pytest tests/ -q` (CPU only) before and after changes.

A Claude-powered repo agent (`scripts/theama_agent.py`, see
[`docs/agent.md`](docs/agent.md)) can answer status questions and run the
allowlisted CPU checks; any new `scripts/*.py` must be given a tier in
`theama.agent.tools.SCRIPT_TIERS`.
