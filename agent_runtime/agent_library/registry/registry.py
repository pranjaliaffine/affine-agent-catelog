"""Agent registry.

Stores agent *classes* keyed by ``metadata.agent_name`` and instantiates them
per run with an injected context. Supports discovery by capability, category,
and keyword so a planner can select agents without importing them.
"""

from __future__ import annotations

import inspect
from typing import Callable, Iterator

from agent_library.base.agent import BaseAgent
from agent_library.base.contracts import ExecutionContext
from agent_library.base.exceptions import RegistryException
from agent_library.base.metadata import AgentMetadata


class AgentRegistry:
    """In-memory registry of agent classes."""

    def __init__(self) -> None:
        self._agents: dict[str, type[BaseAgent]] = {}

    # ----- registration ---------------------------------------------------- #

    def register(
        self, agent_cls: type[BaseAgent], *, replace: bool = False
    ) -> type[BaseAgent]:
        if not (inspect.isclass(agent_cls) and issubclass(agent_cls, BaseAgent)):
            raise RegistryException(
                f"{agent_cls!r} is not a BaseAgent subclass and cannot be registered."
            )
        if inspect.isabstract(agent_cls):
            raise RegistryException(
                f"Cannot register abstract agent class '{agent_cls.__name__}'."
            )
        md = getattr(agent_cls, "metadata", None)
        if not isinstance(md, AgentMetadata):
            raise RegistryException(
                f"'{agent_cls.__name__}' has no valid 'metadata' attribute."
            )
        name = md.agent_name
        if name in self._agents and not replace:
            existing = self._agents[name]
            if existing is agent_cls:
                return agent_cls
            raise RegistryException(
                f"Agent '{name}' already registered to {existing.__name__}; "
                f"pass replace=True to override."
            )
        self._agents[name] = agent_cls
        return agent_cls

    def unregister(self, name: str) -> None:
        if name not in self._agents:
            raise RegistryException(f"Agent '{name}' is not registered.")
        del self._agents[name]

    def clear(self) -> None:
        self._agents.clear()

    # ----- lookup ----------------------------------------------------------- #

    def get(self, name: str) -> type[BaseAgent]:
        try:
            return self._agents[name]
        except KeyError as exc:
            raise RegistryException(f"Agent '{name}' is not registered.") from exc

    def create(self, name: str, context: ExecutionContext | None = None) -> BaseAgent:
        """Instantiate an agent. Context is accepted for symmetry/future hooks."""
        agent_cls = self.get(name)
        return agent_cls()

    def metadata_for(self, name: str) -> AgentMetadata:
        return self.get(name).metadata

    def find_by_capability(self, capability: str) -> list[type[BaseAgent]]:
        return [a for a in self._agents.values() if a.metadata.has_capability(capability)]

    def find_by_category(self, category: str) -> list[type[BaseAgent]]:
        return [a for a in self._agents.values() if a.metadata.category == category]

    def find_by_keyword(self, keyword: str) -> list[type[BaseAgent]]:
        kw = keyword.lower()
        return [
            a
            for a in self._agents.values()
            if kw in {k.lower() for k in a.metadata.keywords}
        ]

    def find(self, predicate: Callable[[AgentMetadata], bool]) -> list[type[BaseAgent]]:
        return [a for a in self._agents.values() if predicate(a.metadata)]

    def list_agents(self) -> list[str]:
        return sorted(self._agents)

    def all_metadata(self) -> list[AgentMetadata]:
        return [a.metadata for a in self._agents.values()]

    # ----- dunder ----------------------------------------------------------- #

    def __contains__(self, name: object) -> bool:
        return name in self._agents

    def __len__(self) -> int:
        return len(self._agents)

    def __iter__(self) -> Iterator[type[BaseAgent]]:
        return iter(self._agents.values())


#: Process-wide default registry. Tests and apps may also create isolated ones.
default_registry = AgentRegistry()


def register(
    agent_cls: type[BaseAgent] | None = None,
    *,
    registry: AgentRegistry | None = None,
    replace: bool = False,
) -> type[BaseAgent] | Callable[[type[BaseAgent]], type[BaseAgent]]:
    """Class decorator for registration against a (default) registry."""
    target = registry if registry is not None else default_registry

    def _wrap(cls: type[BaseAgent]) -> type[BaseAgent]:
        target.register(cls, replace=replace)
        return cls

    if agent_cls is not None:
        return _wrap(agent_cls)
    return _wrap


__all__ = ["AgentRegistry", "default_registry", "register"]
