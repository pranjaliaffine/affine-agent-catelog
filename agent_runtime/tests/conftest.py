"""Shared pytest fixtures: isolated registry, stubbed services, context."""

from __future__ import annotations

import pytest

from agent_library import AgentRegistry, ExecutionContext, Settings, get_logger
from agent_library.shared.container import ServiceContainer
from agent_library.shared.llm.azure_openai import StubLLMClient
from tests.fixtures.example_agents import (
    FlakyAgent,
    GreetingAgent,
    ReverseAgent,
    UpperCaseAgent,
)


@pytest.fixture
def settings() -> Settings:
    return Settings(environment="test")


@pytest.fixture
def stub_llm() -> StubLLMClient:
    return StubLLMClient(default="Hello there!")


@pytest.fixture
def container(settings: Settings, stub_llm: StubLLMClient) -> ServiceContainer:
    return ServiceContainer.for_testing(llm=stub_llm, settings=settings)


@pytest.fixture
def context(settings: Settings, container: ServiceContainer) -> ExecutionContext:
    return ExecutionContext(
        services=container, settings=settings, logger=get_logger("test")
    )


@pytest.fixture
def registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(UpperCaseAgent)
    reg.register(ReverseAgent)
    reg.register(GreetingAgent)
    reg.register(FlakyAgent)
    return reg


@pytest.fixture(autouse=True)
def _reset_flaky() -> None:
    FlakyAgent._calls = 0
    FlakyAgent.fail_times = 1
