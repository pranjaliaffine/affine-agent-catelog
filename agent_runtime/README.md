# Agent Launchpad — Reusable Agent Runtime

A lightweight, domain-agnostic runtime for building and composing reusable
enterprise agents. It is the foundation layer for a platform that will later
generate workflows and scaffold repositories by composing agents — so the
framework itself contains **zero** business logic. The same runtime powers KYC,
healthcare, legal, support, research, HR, finance, or insurance agents without a
single framework change.

Think of it as a smaller, enterprise-shaped cousin of LangGraph / CrewAI /
AutoGen: explicit contracts, a registry, a planner-friendly metadata model, a
retrying executor, and a sequential workflow engine — all async, all typed.

- **Python** 3.12 · **FastAPI** · **Pydantic v2** · **asyncio**
- Clean Architecture, SOLID, dependency injection, full type hints
- No placeholder code, no TODOs

---

## Architecture

```
backend/
├── agent_library/
│   ├── base/                  # The agent abstraction & data contracts
│   │   ├── agent.py           #   BaseAgent (template method) + RuleBased/LLM bases
│   │   ├── contracts.py       #   AgentInput/Output, ExecutionContext, WorkflowContext
│   │   ├── metadata.py        #   AgentMetadata (+ Capability, IOField, ...)
│   │   └── exceptions.py      #   AgentFrameworkError hierarchy
│   ├── registry/
│   │   ├── registry.py        #   AgentRegistry: store + lookup by name/capability/...
│   │   └── loader.py          #   AgentLoader: import packages/dirs/files & auto-register
│   ├── executor/
│   │   ├── executor.py        #   AgentExecutor: single agent + retry/trace
│   │   └── workflow.py        #   WorkflowExecutor: A → B → C chaining
│   ├── shared/
│   │   ├── config.py          #   Settings (pydantic-settings, env-driven)
│   │   ├── logging.py         #   Structured JSON/text logging
│   │   ├── retry.py           #   RetryPolicy + retry_async (backoff + jitter)
│   │   ├── container.py       #   ServiceContainer (DI for llm/storage/db)
│   │   ├── llm/azure_openai.py    #   LLMClient protocol + Azure OpenAI + Stub
│   │   ├── storage/azure_blob.py  #   BlobStorage protocol + Azure + InMemory
│   │   └── db/sql_client.py       #   Repository protocol + SQLAlchemy + InMemory
│   ├── schemas/api.py         # Request/response models for the HTTP layer
│   ├── api/
│   │   ├── app.py             #   create_app(): FastAPI app + lifespan auto-discovery
│   │   └── dependencies.py    #   FastAPI dependency providers
│   └── __init__.py            # Public API surface
└── tests/                     # pytest suite (base, registry, loader, workflow, shared, api)
```

### Layering (dependencies point inward)

```
api  ─▶  executor  ─▶  registry  ─▶  base
 │           │            │
 └───────────┴────────────┴────────▶  shared (config, logging, DI, services)
```

`base` knows nothing about anything else. Services in `shared` are accessed
through **Protocols**, so an agent depends on a `LLMClient` interface, never on
the Azure SDK. The DI container chooses the concrete implementation at runtime;
tests inject stubs.

---

## Agent Lifecycle

Every agent inherits from `BaseAgent`, which is a **template method**. A subclass
implements four async hooks; the framework's `run()` orchestrates them with
timing and uniform error normalisation.

```
AgentInput
   │
   ▼  validate_input()      → typed, trusted payload   (errors → ValidationException, phase="input")
   ▼  execute(payload, ctx) → raw result               (errors → AgentException)
   ▼  validate_output()     → JSON-serialisable dict    (errors → ValidationException, phase="output")
   ▼
AgentOutput(status=SUCCESS, data=..., attempts, timing)
```

| Hook | Async | Purpose |
|------|-------|---------|
| `validate_input(agent_input)` | ✅ | Parse/validate the envelope into a trusted payload |
| `execute(payload, context)` | ✅ | Core logic. Returns a result for output validation |
| `validate_output(result)` | ✅ | Validate and return a JSON-serialisable `dict` |
| `get_metadata()` | ✅ | Returns class-level `metadata` (override only to compute lazily) |

`run()` is a clean **single attempt** and *raises* on failure. Retry, tracing,
and "convert failure into a failed `AgentOutput`" are owned by the executor —
the agent stays simple.

Two convenience bases share the **identical interface**, so a planner never
special-cases them:

- `RuleBasedAgent` — deterministic, no LLM dependency.
- `LLMAgent` — adds `self.complete(...)` / `self.structured(...)` helpers that
  pull a `LLMClient` from `context.services.llm` (dependency inversion).

Concrete agents **must** declare a class-level `metadata: AgentMetadata`. This is
enforced at class-creation time via `__init_subclass__`, so a misconfigured
agent fails immediately on import rather than at execution.

---

## Adding a New Agent

A rule-based agent:

```python
from typing import Any
from agent_library import (
    AgentInput, AgentMetadata, ExecutionContext, RuleBasedAgent, register,
)

@register  # registers against the default registry
class UpperCaseAgent(RuleBasedAgent):
    metadata = AgentMetadata(
        agent_name="uppercase",
        category="text",
        description="Uppercases an input string.",
        keywords=["text", "transform"],
    )

    async def validate_input(self, agent_input: AgentInput) -> str:
        text = agent_input.get("text")
        if not isinstance(text, str):
            raise ValueError("'text' (str) is required")
        return text

    async def execute(self, text: str, context: ExecutionContext) -> str:
        return text.upper()

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return {"text_upper": str(result)}
```

An LLM agent looks the same, but calls the injected client:

```python
from agent_library import LLMAgent, AgentMetadata, AgentInput, ExecutionContext

class GreetingAgent(LLMAgent):
    metadata = AgentMetadata(agent_name="greeting", category="demo", kind="llm")

    async def validate_input(self, agent_input: AgentInput) -> str:
        return str(agent_input.get("name", "world"))

    async def execute(self, name: str, context: ExecutionContext) -> str:
        return await self.complete(
            context, system="You greet people.", prompt=f"Greet {name}."
        )

    async def validate_output(self, result):
        return {"greeting": result}
```

That is the entire contract. No registration boilerplate beyond `@register`
(or dropping the file into a discovered folder — see below).

---

## Agent Registration & Discovery

### Explicit

```python
from agent_library import AgentRegistry

registry = AgentRegistry()
registry.register(UpperCaseAgent)

registry.get("uppercase")                       # → the class
registry.find_by_capability("document_processing")
registry.find_by_category("text")
registry.find_by_keyword("transform")
registry.list_agents()                          # → ["uppercase", ...]
"uppercase" in registry                         # → True
```

The registry stores **classes** (keyed by `metadata.agent_name`) and
instantiates them per run, so agents stay stateless and cheap to look up.

### Dynamic ("drop a folder in")

`AgentLoader` imports code and auto-registers every concrete `BaseAgent`
subclass it finds:

```python
from agent_library import AgentLoader, AgentRegistry

registry = AgentRegistry()
loader = AgentLoader(registry)

loader.load_package("my_company.agents")   # an installed package
loader.load_path("/srv/agents/extractor")  # a directory or single .py file
loader.discover("/srv/agents")             # each sub-folder is its own package
```

The platform's intended UX: drop a folder into the agents root and the next
`discover()` (run automatically on app startup for everything in
`Settings.agent_packages`) picks it up — no edits to the framework.

> **Note:** an empty `AgentRegistry` is falsy (`__len__ == 0`). The loader and
> decorator therefore compare against `None` explicitly when resolving the
> target registry, so a caller-supplied empty registry is never silently
> swapped for the process-wide default.

---

## Workflow Execution

`WorkflowExecutor` chains agents sequentially, forwarding accumulated state into
each next step.

```text
Agent A ──▶ Agent B ──▶ Agent C
   state is forward-merged into the next agent's input
```

```python
from agent_library import WorkflowExecutor, WorkflowStep

workflow = [
    "uppercase",                                  # by name
    WorkflowStep(agent="reverse", optional=True), # tuned step
    {"agent": "summarise", "max_attempts": 3},    # dict form
]

executor = WorkflowExecutor(registry)
result = await executor.run(workflow, AgentInput.of(text="hello"), context)

result.status        # SUCCESS | PARTIAL | FAILED
result.outputs       # {agent_name: AgentOutput}
result.state         # merged state dict after the last step
result.trace         # [StepTrace(...)] per-step timing & status
result.failed_step   # name of the step that failed, if any
```

Behaviour:

- **Async** end to end.
- **Context passing** — each step's validated output is merged into the running
  state and handed to the next step (overridable per step via `input_map`).
- **Validation up front** — all referenced agents must exist or the run raises
  `WorkflowException` before executing anything.
- **Error handling** — a failed *required* step stops the chain (`FAILED`); a
  failed *optional* step is recorded and the chain continues (`PARTIAL`).
- **Retry** — per-step `max_attempts` / `base_delay` drive the executor's
  exponential backoff (retrying only on `AgentException`, so validation errors
  fail fast).
- **Logging & tracing** — structured events per agent and per workflow, plus a
  `StepTrace` list on the result.

A single agent can also be run directly with retry and tracing:

```python
from agent_library import AgentExecutor

output = await AgentExecutor(registry).run("uppercase", AgentInput.of(text="hi"), context)
```

---

## Agent Metadata (planner-ready)

`AgentMetadata` is intentionally rich so a future planner can select and wire
agents **without importing them**:

```
agent_name · version · category · description · kind
capabilities · keywords · business_use_cases
required_inputs · produced_outputs
trigger_conditions · compatible_agents · enables_agents
workflow_patterns · clarification_questions
configuration_parameters · tech_stack · integrations
```

`required_inputs` / `produced_outputs` (typed `IOField`s) let the planner match
one agent's outputs to the next agent's inputs; `clarification_questions` feed
the "answer a few questions" step of the Launchpad UX.

---

## Configuration

Environment-driven via `pydantic-settings`. Prefix `AGENT_`, nested delimiter
`__`:

```bash
AGENT_LOGGING__LEVEL=INFO
AGENT_LOGGING__JSON=true
AGENT_AZURE_OPENAI__ENDPOINT=https://...
AGENT_AGENT_PACKAGES=["my_company.agents"]
```

See `.env.example`. Services are lazy: the container only constructs the Azure
OpenAI / Blob / SQL clients when an agent actually requests them, and raises a
clear error if the corresponding settings are absent.

---

## HTTP API

```python
from agent_library.api.app import app   # uvicorn agent_library.api.app:app
```

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness + agent count |
| GET | `/agents` | List agents (`?category=`, `?capability=`) |
| GET | `/agents/{name}` | Full `AgentMetadata` |
| POST | `/agents/{name}/run` | Run one agent → `AgentOutput` |
| POST | `/workflows/run` | Run a workflow → `WorkflowResult` |

On startup the app auto-discovers everything in `Settings.agent_packages`.

---

## Error Hierarchy

```
AgentFrameworkError            # root; .to_dict() for structured responses
├── AgentException             # execution failure (retryable)
├── ValidationException        # input/output validation (phase=input|output)
├── ExecutionException         # executor-level failure after retries
├── RegistryException          # registration / lookup / misconfiguration
└── WorkflowException          # workflow wiring / unknown agent
```

---

## Development

```bash
pip install -e ".[dev]"        # framework + dev tooling
pytest -q                      # run the suite
uvicorn agent_library.api.app:app --reload
```

Optional extras: `.[azure]` (Azure OpenAI + Blob SDKs), `.[sql]` (SQLAlchemy +
async driver). The core framework has no cloud dependencies — install only what
your agents use.

### Testing

The suite covers the agent lifecycle, registry lookups, dynamic loading /
discovery, workflow chaining (success / partial / failure / retry), shared
services (against in-memory + stub implementations), and the HTTP API via
`TestClient`. Agents are tested against `StubLLMClient` / `InMemoryBlobStorage` /
`InMemoryRepository` — no cloud credentials required.
