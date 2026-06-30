"""Wire agent_runtime (framework) + backend/agent_library (agent packages) together."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[3]
_RUNTIME = _BACKEND / "agent_runtime"
_AGENTS_ROOT = _BACKEND / "agent_library"

# Framework package must resolve from agent_runtime first.
_runtime_str = str(_RUNTIME)
if _runtime_str not in sys.path:
    sys.path.insert(0, _runtime_str)

import agent_library  # noqa: E402

# Merge agent implementations into the same namespace (entity_extraction, …).
_agents_str = str(_AGENTS_ROOT)
if _agents_str not in agent_library.__path__:
    agent_library.__path__.append(_agents_str)
