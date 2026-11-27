#!/usr/bin/env python3
"""Clone an Adobe Media Encoder H.264 preset and force a lower output size."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


DEFAULT_TEMPLATE = (
    "/Applications/Adobe Media Encoder 2026/Adobe Media Encoder 2026.app/"
    "Contents/MediaIO/systempresets/4E49434B_48323634/00 - Match Source - High bitrate.epr"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a lower-resolution H.264 .epr preset for step-wise Premiere exports."
    )
    parser.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE,
        help="Source .epr preset template.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .epr path.",
    )
    parser.add_argument(
        "--width",
        type=int,
        required=True,
        help="Target output width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        required=True,
        help="Target output height.",
    )
    parser.add_argument(
        "--preset-name",
        default="Qwen Reverse Step Lowres",
        help="Display preset name to embed into the XML.",
    )
    return parser.parse_args()


def set_param_value(root: ET.Element, identifier: str, value: str, *, disabled: str | None = None) -> bool:
    for exporter_param in root.findall(".//ExporterParam"):
      param_identifier = exporter_param.findtext("ParamIdentifier")
      if param_identifier != identifier:
        continue
      value_node = exporter_param.find("ParamValue")
      if value_node is not None:
        value_node.text = value
      if disabled is not None:
        disabled_node = exporter_param.find("IsParamDisabled")
        if disabled_node is None:
          disabled_node = exporter_param.find("ParamIsDisabled")
        if disabled_node is not None:
          disabled_node.text = disabled
      return True
    return False


def update_preset_labels(root: ET.Element, preset_name: str) -> None:
    for tag_name in ("PresetName", "PresetComments"):
        node = root.find(f".//{tag_name}")
        if node is None or not node.text:
            continue
        if tag_name == "PresetName":
            node.text = f"{preset_name}"
        else:
            node.text = f"Generated low-resolution preset: {preset_name}"


def main() -> int:
    args = parse_args()
    template_path = Path(args.template).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not template_path.is_file():
        raise FileNotFoundError(f"Template preset not found: {template_path}")
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive integers.")

    tree = ET.parse(template_path)
    root = tree.getroot()

    set_param_value(root, "ADBEVideoMatchSource", "false")
    set_param_value(root, "ADBEVideoWidth", str(args.width), disabled="false")
    set_param_value(root, "ADBEVideoHeight", str(args.height), disabled="false")
    update_preset_labels(root, args.preset_name)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="UTF-8", xml_declaration=True)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
