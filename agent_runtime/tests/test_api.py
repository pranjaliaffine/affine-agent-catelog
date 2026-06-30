from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent_library import AgentRegistry, Settings
from agent_library.api.app import create_app
from tests.fixtures.example_agents import ReverseAgent, UpperCaseAgent


@pytest.fixture
def client():
    reg = AgentRegistry()
    reg.register(UpperCaseAgent)
    reg.register(ReverseAgent)
    app = create_app(settings=Settings(environment="test"), registry=reg)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["registered_agents"] == 2


def test_list_agents(client):
    r = client.get("/agents")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    names = {a["agent_name"] for a in body["agents"]}
    assert names == {"uppercase", "reverse"}


def test_get_agent_metadata(client):
    r = client.get("/agents/uppercase")
    assert r.status_code == 200
    assert r.json()["agent_name"] == "uppercase"
    r404 = client.get("/agents/missing")
    assert r404.status_code == 404


def test_run_single_agent(client):
    r = client.post("/agents/uppercase/run", json={"data": {"text": "hi"}})
    assert r.status_code == 200
    assert r.json()["data"] == {"text_upper": "HI"}


def test_run_workflow(client):
    r = client.post(
        "/workflows/run",
        json={"workflow": ["uppercase", "reverse"], "input": {"text": "abc"}},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert body["state"]["text_reversed"] == "CBA"


def test_run_workflow_unknown_agent(client):
    r = client.post("/workflows/run", json={"workflow": ["nope"], "input": {}})
    assert r.status_code == 400
