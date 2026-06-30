from __future__ import annotations

import pytest

from agent_library import AgentRegistry, RegistryException
from tests.fixtures.example_agents import ReverseAgent, UpperCaseAgent


def test_register_and_get():
    reg = AgentRegistry()
    reg.register(UpperCaseAgent)
    assert "uppercase" in reg
    assert reg.get("uppercase") is UpperCaseAgent
    assert len(reg) == 1


def test_duplicate_registration_requires_replace():
    reg = AgentRegistry()
    reg.register(UpperCaseAgent)
    reg.register(UpperCaseAgent)  # same class is idempotent
    with pytest.raises(RegistryException):

        class Clash(UpperCaseAgent):
            metadata = UpperCaseAgent.metadata  # same agent_name

        reg.register(Clash)


def test_lookup_by_capability_and_category(registry: AgentRegistry):
    transformers = registry.find_by_capability("text_transform")
    names = {c.metadata.agent_name for c in transformers}
    assert {"uppercase", "reverse"} <= names

    text_agents = registry.find_by_category("text")
    assert UpperCaseAgent in text_agents and ReverseAgent in text_agents


def test_lookup_by_keyword(registry: AgentRegistry):
    found = registry.find_by_keyword("reverse")
    assert ReverseAgent in found


def test_unknown_agent_raises(registry: AgentRegistry):
    with pytest.raises(RegistryException):
        registry.get("does_not_exist")


def test_list_and_metadata(registry: AgentRegistry):
    assert "uppercase" in registry.list_agents()
    assert any(m.agent_name == "greeting" for m in registry.all_metadata())
