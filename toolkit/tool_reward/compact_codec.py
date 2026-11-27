from __future__ import annotations

from typing import Any

from keyframe_interpolation import map_interpolation


def _is_keyframe_columns(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("timeSeconds"), list)
        and isinstance(value.get("values"), list)
    )


def decode_keyframe_columns(columns: dict[str, Any]) -> list[dict[str, Any]]:
    times = columns.get("timeSeconds")
    values = columns.get("values")
    if not isinstance(times, list) or not isinstance(values, list):
        raise ValueError("columnar keyframes require timeSeconds and values arrays")
    if len(times) != len(values):
        raise ValueError("columnar keyframe timeSeconds/values length mismatch")
    count = len(times)
    rows = [{"timeSeconds": times[index], "value": values[index]} for index in range(count)]
    for key, encoded in columns.items():
        if key in {"timeSeconds", "values"}:
            continue
        if isinstance(encoded, list):
            if len(encoded) != count:
                raise ValueError(
                    f"columnar keyframe field {key!r} has length {len(encoded)}, expected {count}"
                )
            for index, value in enumerate(encoded):
                rows[index][key] = value
        else:
            for row in rows:
                row[key] = encoded
    return map_interpolation(rows, names=False)


def _is_compact_property_map(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    for key in value:
        index_text, separator, display_name = key.partition(":")
        if not separator or not index_text.isdigit() or not display_name:
            return False
    return True


def decode_property_map(properties: dict[str, Any]) -> list[dict[str, Any]]:
    decoded: list[dict[str, Any]] = []
    seen_indexes: set[int] = set()
    for key, encoded in properties.items():
        index_text, separator, display_name = key.partition(":")
        if not separator or not index_text.isdigit() or not display_name:
            raise ValueError(f"invalid compact property key {key!r}")
        index = int(index_text)
        if index in seen_indexes:
            raise ValueError(f"duplicate compact property index {index}")
        seen_indexes.add(index)
        prop: dict[str, Any] = {"index": index, "display_name": display_name}
        if isinstance(encoded, dict):
            if "value" in encoded:
                prop["value"] = encoded["value"]
            for metadata_key, metadata_value in encoded.items():
                if metadata_key == "value":
                    continue
                if metadata_key == "controlType":
                    prop["parameterControlType"] = metadata_value
                else:
                    prop[metadata_key] = metadata_value
        else:
            prop["value"] = encoded
        decoded.append(prop)
    decoded.sort(key=lambda item: item["index"])
    return decoded


def expand_compact_model_payload(payload: Any) -> Any:
    """Expand compact-v1 property and keyframe structures for semantic scoring."""
    if isinstance(payload, list):
        return [expand_compact_model_payload(item) for item in payload]
    if not isinstance(payload, dict):
        return payload

    if "interpolation" in payload:
        payload = {**payload, "interpolation": map_interpolation(
            {"interpolation": payload["interpolation"]}, names=False)["interpolation"]}
    source = payload
    if payload.get("component") == "fast_blur" and isinstance(payload.get("properties"), dict):
        source = {
            **{key: value for key, value in payload.items() if key not in {"component", "properties"}},
            "tool": "apply_fast_blur_effect",
            "args": payload["properties"],
        }
    if source.get("tool") and isinstance(source.get("args"), dict):
        flattened = {
            key: value for key, value in source["args"].items() if _is_keyframe_columns(value)
        }
        if flattened:
            source = dict(source)
            source["args"] = {
                key: value for key, value in source["args"].items() if key not in flattened
            }
            existing = source["args"].get("keyframesByProperty")
            merged = dict(existing) if isinstance(existing, dict) else {}
            merged.update(flattened)
            source["args"]["keyframesByProperty"] = merged
    if payload.get("tool") == "set_clip_effect_param" and isinstance(payload.get("args"), dict):
        args = payload["args"]
        if _is_compact_property_map(args.get("value")):
            source = dict(payload)
            source["args"] = dict(args)
            source["args"]["value"] = decode_property_map(args["value"])

    expanded: dict[str, Any] = {}
    for key, value in source.items():
        if key == "properties" and isinstance(value, dict):
            value = decode_property_map(value)
        elif key == "keyframes" and isinstance(value, dict):
            value = decode_keyframe_columns(value)
        elif key == "keyframesByProperty" and isinstance(value, dict):
            value = {
                property_name: decode_keyframe_columns(columns) if isinstance(columns, dict) else columns
                for property_name, columns in value.items()
            }
        expanded[key] = expand_compact_model_payload(value)
    return expanded
