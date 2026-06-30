# Affine Agent Catalog

Reusable agent runtime + KYC agent implementations for Agentic LaunchPad.

## Layout
- `runtime/` — agent framework (registry, executor, workflow, FastAPI)
- `agents/` — concrete agents + `catalog_aliases.json`

## Install
cd runtime
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,azure]"

## Tests
pytest -q