"""Agent Launchpad — reusable agent runtime framework.

A lightweight, domain-agnostic runtime for composing reusable enterprise agents.
Import the public surface from here::

    from agent_library import (
        BaseAgent, LLMAgent, RuleBasedAgent,
        AgentInput, AgentOutput, AgentMetadata,
        AgentRegistry, AgentLoader, register,
        AgentExecutor, WorkflowExecutor, WorkflowStep,
    )
"""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

from agent_library.base import (
    AgentException,
    AgentFrameworkError,
    AgentInput,
    AgentKind,
    AgentMetadata,
    AgentOutput,
    BaseAgent,
    Capability,
    ClarificationQuestion,
    ConfigurationParameter,
    ExecutionContext,
    ExecutionException,
    ExecutionStatus,
    Integration,
    IOField,
    IOFieldType,
    LLMAgent,
    RegistryException,
    RuleBasedAgent,
    TriggerCondition,
    ValidationException,
    WorkflowContext,
    WorkflowException,
    WorkflowPattern,
)
from agent_library.executor import (
    AgentExecutor,
    WorkflowExecutor,
    WorkflowResult,
    WorkflowStatus,
    WorkflowStep,
)
from agent_library.registry import AgentLoader, AgentRegistry, default_registry, register
from agent_library.shared import (
    RetryPolicy,
    ServiceContainer,
    Settings,
    configure_logging,
    get_logger,
    get_settings,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # base
    "BaseAgent",
    "LLMAgent",
    "RuleBasedAgent",
    "AgentInput",
    "AgentOutput",
    "ExecutionContext",
    "ExecutionStatus",
    "WorkflowContext",
    "AgentMetadata",
    "AgentKind",
    "Capability",
    "ClarificationQuestion",
    "ConfigurationParameter",
    "Integration",
    "IOField",
    "IOFieldType",
    "TriggerCondition",
    "WorkflowPattern",
    # exceptions
    "AgentFrameworkError",
    "AgentException",
    "ValidationException",
    "ExecutionException",
    "RegistryException",
    "WorkflowException",
    # registry
    "AgentRegistry",
    "AgentLoader",
    "default_registry",
    "register",
    # executor
    "AgentExecutor",
    "WorkflowExecutor",
    "WorkflowStep",
    "WorkflowResult",
    "WorkflowStatus",
    # shared
    "Settings",
    "get_settings",
    "ServiceContainer",
    "RetryPolicy",
    "configure_logging",
    "get_logger",
]
