from __future__ import annotations

import textwrap
from pathlib import Path

from agent_library import AgentLoader, AgentRegistry


def test_discover_drops_in_folder(tmp_path: Path):
    """Drop a folder with an agent module and have it auto-register."""
    pkg = tmp_path / "my_agents"
    pkg.mkdir()
    (pkg / "ping_agent.py").write_text(
        textwrap.dedent(
            '''
            from typing import Any
            from agent_library import (
                AgentInput, AgentMetadata, ExecutionContext, RuleBasedAgent,
            )

            class PingAgent(RuleBasedAgent):
                metadata = AgentMetadata(agent_name="ping", category="test",
                                         description="returns pong")

                async def validate_input(self, agent_input: AgentInput):
                    return agent_input

                async def execute(self, payload, context: ExecutionContext) -> dict[str, Any]:
                    return {"pong": True}

                async def validate_output(self, result: Any) -> dict[str, Any]:
                    return dict(result)
            '''
        )
    )

    reg = AgentRegistry()
    loaded = AgentLoader(reg).discover(tmp_path)
    assert "ping" in loaded
    assert "ping" in reg


def test_load_path_single_file(tmp_path: Path):
    f = tmp_path / "solo_agent.py"
    f.write_text(
        textwrap.dedent(
            '''
            from typing import Any
            from agent_library import AgentInput, AgentMetadata, RuleBasedAgent

            class SoloAgent(RuleBasedAgent):
                metadata = AgentMetadata(agent_name="solo", category="test")
                async def validate_input(self, agent_input: AgentInput):
                    return agent_input
                async def execute(self, payload, context) -> dict[str, Any]:
                    return {"ok": 1}
                async def validate_output(self, result: Any) -> dict[str, Any]:
                    return dict(result)
            '''
        )
    )
    reg = AgentRegistry()
    loaded = AgentLoader(reg).load_path(f)
    assert "solo" in loaded
    assert reg.get("solo").metadata.agent_name == "solo"
