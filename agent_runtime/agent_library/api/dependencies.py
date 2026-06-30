"""FastAPI dependency providers.

Wires the singletons (settings, registry, service container, executors) and
exposes them via ``Depends`` so route handlers stay thin and testable. App state
is populated in the lifespan handler in ``app.py``.
"""

from __future__ import annotations

from fastapi import Depends, Request

from agent_library.base.contracts import ExecutionContext
from agent_library.executor.executor import AgentExecutor
from agent_library.executor.workflow import WorkflowExecutor
from agent_library.registry.registry import AgentRegistry
from agent_library.shared.config import Settings
from agent_library.shared.container import ServiceContainer
from agent_library.shared.logging import get_logger


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_registry(request: Request) -> AgentRegistry:
    return request.app.state.registry


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


def get_agent_executor(request: Request) -> AgentExecutor:
    return request.app.state.agent_executor


def get_workflow_executor(request: Request) -> WorkflowExecutor:
    return request.app.state.workflow_executor


def get_execution_context(
    settings: Settings = Depends(get_settings_dep),
    container: ServiceContainer = Depends(get_container),
) -> ExecutionContext:
    return ExecutionContext(
        services=container,
        settings=settings,
        logger=get_logger("agent_library.api"),
    )


__all__ = [
    "get_settings_dep",
    "get_registry",
    "get_container",
    "get_agent_executor",
    "get_workflow_executor",
    "get_execution_context",
]
