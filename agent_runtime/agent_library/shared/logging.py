"""Centralised, structured logging.

Emits either JSON (production) or human-readable lines (dev). Helper functions
attach agent/workflow/correlation identifiers as structured ``extra`` fields so
execution, workflow, and error logs are queryable downstream.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

_CONFIGURED = False
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    """Idempotently configure the root framework logger."""
    global _CONFIGURED
    root = logging.getLogger("agent_library")
    root.setLevel(level.upper())
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)s :: %(message)s")
        )
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str = "agent_library") -> logging.Logger:
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)


def log_agent_start(logger: logging.Logger, agent: str, **ctx: Any) -> None:
    logger.info("agent.start", extra={"event": "agent.start", "agent": agent, **ctx})


def log_agent_finish(
    logger: logging.Logger, agent: str, *, status: str, duration_ms: float, **ctx: Any
) -> None:
    logger.info(
        "agent.finish",
        extra={
            "event": "agent.finish",
            "agent": agent,
            "status": status,
            "duration_ms": round(duration_ms, 2),
            **ctx,
        },
    )


def log_workflow_event(
    logger: logging.Logger, event: str, workflow_id: str, **ctx: Any
) -> None:
    logger.info(event, extra={"event": event, "workflow_id": workflow_id, **ctx})


def log_error(logger: logging.Logger, message: str, **ctx: Any) -> None:
    logger.error(message, extra={"event": "error", **ctx}, exc_info=True)


__all__ = [
    "JsonFormatter",
    "configure_logging",
    "get_logger",
    "log_agent_start",
    "log_agent_finish",
    "log_workflow_event",
    "log_error",
]
