# SPDX-License-Identifier: Apache-2.0
"""Theama repo agent: chat with Claude about this repo and let it run checks.

    python scripts/theama_agent.py
    python scripts/theama_agent.py --ask "目前 M2 的下一步是什麼？"

Needs ``pip install -e .[agent]`` and ``ant auth login`` (or ANTHROPIC_API_KEY).
See docs/agent.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from theama.agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
