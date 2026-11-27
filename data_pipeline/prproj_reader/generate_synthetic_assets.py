#!/usr/bin/env python3
"""Generate deterministic media files for synthetic PR project items."""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path
from typing import Any


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate media files for synthetic items such as color mattes from an "
            "exported PRPROJ JSON file."
        )
    )
    parser.add_argument("input", help="Path to the exported JSON file.")
    parser.add_argument(
        "-o",
        "--output-dir",
        help=(
            "Output directory for generated assets. Defaults to "
            "<input stem>.synthetic-assets next to the input JSON."
        ),
    )
    return parser.parse_args()


def synthetic_item_asset_name(item: dict[str, Any], extension: str = ".png") -> str:
    safe_name = "".join(
        char if char.isalnum() or char in {"-", "_"} else "_"
        for char in str(item.get("name") or "synthetic")
    ).strip("_")
    safe_name = safe_name or "synthetic"
    return f"{item.get('node_id') or 'unknown'}-{safe_name}{extension}"


def png_chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    )


def encode_solid_rgba_png(width: int, height: int, rgba: list[int]) -> bytes:
    pixel = bytes(int(max(0, min(255, value))) for value in rgba[:4])
    if len(pixel) < 4:
        pixel = pixel.ljust(4, b"\xff")

    row = b"\x00" + pixel * width
    raw = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=9)
    return b"".join(
        [
            PNG_SIGNATURE,
            png_chunk(b"IHDR", ihdr),
            png_chunk(b"IDAT", idat),
            png_chunk(b"IEND", b""),
        ]
    )


def walk_items(node: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for child in node.get("children") or []:
        if isinstance(child, dict):
            items.append(child)
            items.extend(walk_items(child))
    return items


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_path}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (input_path.parent / f"{input_path.stem}.synthetic-assets").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    root_item = payload["project"]["root_item"]
    items = [root_item, *walk_items(root_item)]

    generated = 0
    for item in items:
        synthetic_spec = item.get("synthetic_spec")
        if not isinstance(synthetic_spec, dict) or synthetic_spec.get("kind") != "color_matte":
            continue

        width = int(synthetic_spec.get("width") or 0)
        height = int(synthetic_spec.get("height") or 0)
        rgba = synthetic_spec.get("rgba") or [0, 0, 0, 255]
        if width <= 0 or height <= 0:
            continue

        asset_path = output_dir / synthetic_item_asset_name(item)
        asset_path.write_bytes(encode_solid_rgba_png(width, height, rgba))
        generated += 1

    print(f"Generated {generated} synthetic assets in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
