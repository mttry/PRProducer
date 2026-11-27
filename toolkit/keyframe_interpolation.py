"""Temporal interpolation names at model boundaries; legacy codes at execution."""
from typing import Any

NAMES = {"0": "linear", "4": "hold", "5": "bezier"}
CODES = {name: code for code, name in NAMES.items()}


def interpolation_name(value: Any) -> Any:
    if isinstance(value, list):
        return [interpolation_name(item) for item in value]
    return NAMES.get(str(value), value)


def interpolation_code(value: Any) -> Any:
    if isinstance(value, list):
        return [interpolation_code(item) for item in value]
    return CODES.get(str(value), value)


def map_interpolation(payload: Any, *, names: bool) -> Any:
    if isinstance(payload, list):
        return [map_interpolation(item, names=names) for item in payload]
    if not isinstance(payload, dict):
        return payload
    convert = interpolation_name if names else interpolation_code
    return {key: convert(value) if key == "interpolation" else map_interpolation(value, names=names)
            for key, value in payload.items()}
