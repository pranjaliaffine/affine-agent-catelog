"""Framework-facing schema derivation (same pattern as other agents)."""

from __future__ import annotations

import types
import typing
from typing import Any, get_args, get_origin

from pydantic import BaseModel

from agent_library.base.metadata import IOField, IOFieldType

from agent_library.document_ingestion.models import (
    DocumentIngestionRequest,
    DocumentIngestionResponse,
)

_PY_TO_IO: dict[type, IOFieldType] = {
    bool: IOFieldType.BOOLEAN,
    int: IOFieldType.INTEGER,
    float: IOFieldType.NUMBER,
    str: IOFieldType.STRING,
    bytes: IOFieldType.BINARY,
    dict: IOFieldType.OBJECT,
    list: IOFieldType.ARRAY,
}


def _io_type(annotation: Any) -> IOFieldType:
    origin = get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return _io_type(non_none[0])
        return IOFieldType.ANY
    if origin in (list, tuple, set):
        return IOFieldType.ARRAY
    if origin is dict:
        return IOFieldType.OBJECT
    if isinstance(annotation, type):
        if issubclass(annotation, BaseModel):
            return IOFieldType.OBJECT
        # StrEnum subclasses str -> STRING; handled by the loop below.
        for py_type, io_type in _PY_TO_IO.items():
            if issubclass(annotation, py_type):
                return io_type
    return IOFieldType.ANY


def io_fields_from_model(model: type[BaseModel]) -> list[IOField]:
    fields: list[IOField] = []
    for name, info in model.model_fields.items():
        example = info.examples[0] if info.examples else None
        fields.append(
            IOField(
                name=name,
                type=_io_type(info.annotation),
                description=info.description or "",
                required=info.is_required(),
                example=example,
            )
        )
    return fields


REQUIRED_INPUTS: list[IOField] = io_fields_from_model(DocumentIngestionRequest)
PRODUCED_OUTPUTS: list[IOField] = io_fields_from_model(DocumentIngestionResponse)


__all__ = ["io_fields_from_model", "REQUIRED_INPUTS", "PRODUCED_OUTPUTS"]
