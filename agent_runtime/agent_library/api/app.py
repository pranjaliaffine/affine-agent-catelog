"""FastAPI application.

Exposes the framework over HTTP: list/describe agents, run a single agent, and
run a workflow. The lifespan handler builds the singletons and auto-discovers
agents from configured packages so the API reflects whatever is dropped into the
library.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, HTTPException

from agent_library.api.dependencies import (
    get_agent_executor,
    get_execution_context,
    get_registry,
    get_settings_dep,
    get_workflow_executor,
)
from agent_library.base.contracts import AgentInput, AgentOutput, ExecutionContext
from agent_library.base.exceptions import RegistryException, WorkflowException
from agent_library.base.metadata import AgentMetadata
from agent_library.executor.executor import AgentExecutor
from agent_library.executor.workflow import WorkflowExecutor, WorkflowResult
from agent_library.registry.loader import AgentLoader
from agent_library.registry.registry import AgentRegistry, default_registry
from agent_library.schemas.api import (
    AgentListResponse,
    AgentSummary,
    HealthResponse,
    RunAgentRequest,
    RunWorkflowRequest,
)
from agent_library.shared.config import Settings, get_settings
from agent_library.shared.container import ServiceContainer
from agent_library.shared.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    configure_logging(settings.logging.level, settings.logging.json_logs)

    _state_registry = getattr(app.state, "registry", None)
    registry: AgentRegistry = _state_registry if _state_registry is not None else default_registry
    container = ServiceContainer.from_settings(settings)
    loader = AgentLoader(registry)
    for package in settings.agent_packages:
        try:
            loader.load_package(package)
        except RegistryException as exc:
            get_logger("agent_library.api").warning(
                "agent.package.load_failed",
                extra={"package": package, "error": str(exc)},
            )

    app.state.settings = settings
    app.state.registry = registry
    app.state.container = container
    app.state.agent_executor = AgentExecutor()
    app.state.workflow_executor = WorkflowExecutor(registry, app.state.agent_executor)
    try:
        yield
    finally:
        await container.aclose()


def create_app(
    settings: Settings | None = None, registry: AgentRegistry | None = None
) -> FastAPI:
    app = FastAPI(title="Agent Launchpad Runtime", version="1.0.0", lifespan=lifespan)
    if settings is not None:
        app.state.settings = settings
    if registry is not None:
        app.state.registry = registry

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(
        settings: Settings = Depends(get_settings_dep),
        registry: AgentRegistry = Depends(get_registry),
    ) -> HealthResponse:
        return HealthResponse(
            app=settings.app_name,
            environment=settings.environment,
            registered_agents=len(registry),
        )

    @app.get("/agents", response_model=AgentListResponse, tags=["agents"])
    async def list_agents(
        category: str | None = None,
        capability: str | None = None,
        registry: AgentRegistry = Depends(get_registry),
    ) -> AgentListResponse:
        classes = list(registry)
        if category:
            classes = [c for c in classes if c.metadata.category == category]
        if capability:
            classes = [c for c in classes if c.metadata.has_capability(capability)]
        summaries = [AgentSummary.from_metadata(c.metadata) for c in classes]
        return AgentListResponse(count=len(summaries), agents=summaries)

    @app.get("/agents/{name}", response_model=AgentMetadata, tags=["agents"])
    async def get_agent(
        name: str, registry: AgentRegistry = Depends(get_registry)
    ) -> AgentMetadata:
        try:
            return registry.metadata_for(name)
        except RegistryException as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/agents/{name}/run", response_model=AgentOutput, tags=["agents"])
    async def run_agent(
        name: str,
        body: RunAgentRequest,
        registry: AgentRegistry = Depends(get_registry),
        executor: AgentExecutor = Depends(get_agent_executor),
        context: ExecutionContext = Depends(get_execution_context),
    ) -> AgentOutput:
        try:
            agent = registry.create(name, context)
        except RegistryException as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return await executor.run(agent, AgentInput(data=body.data), context)

    @app.post("/workflows/run", response_model=WorkflowResult, tags=["workflows"])
    async def run_workflow(
        body: RunWorkflowRequest,
        workflow_executor: WorkflowExecutor = Depends(get_workflow_executor),
        context: ExecutionContext = Depends(get_execution_context),
    ) -> WorkflowResult:
        try:
            return await workflow_executor.run(
                body.workflow,
                AgentInput(data=body.input),
                context,
                raise_on_error=body.raise_on_error,
            )
        except WorkflowException as exc:
            raise HTTPException(status_code=400, detail=exc.to_dict()) from exc

    return app


app = create_app()

__all__ = ["app", "create_app", "lifespan"]
