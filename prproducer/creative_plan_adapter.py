"""Sidecar adapter: preserve the creative planner's schema and descriptions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def semantic_plan(item: dict) -> dict:
    return {
        "function": item.get("function") or "",
        "temporal_placement": item.get("temporal_placement", item.get("timing")) or "",
        "spatial_layout": item.get("spatial_layout", item.get("layout")) or "",
        "clip_relations": item.get("clip_relations") or "",
        "effect_behavior": item.get("effect_behavior") or "",
    }


def matte_insertion_order(assets: list[dict]) -> list[dict]:
    """asset_order, except a mask is inserted right after the consumer it reveals.

    Premiere resolves a Track Matte by track index, and the Editor references that
    index while the matte track is still empty — the training data does the same.
    Keeping the provider in the step straight after its consumer is what makes the
    referenced track the next one, so the forward reference resolves once inserted.
    Sequences without a mask keep their original order and step numbering.
    """
    ordered = sorted(assets, key=lambda a: int(a["asset_order"]))
    masks = [a for a in ordered if a.get("asset_class") == "mask" and a.get("matte_target") is not None]
    if not masks:
        return ordered
    providers: dict[int, list[dict]] = {}
    for mask in masks:
        providers.setdefault(int(mask["matte_target"]), []).append(mask)
    placed = []
    for item in ordered:
        if item in masks:
            continue
        placed.append(item)
        placed.extend(providers.pop(int(item["asset_order"]), []))
    # A consumer that never appeared would have failed acquisition validation; keep
    # any leftover provider rather than dropping an acquired asset.
    for remaining in providers.values():
        placed.extend(remaining)
    return placed


def adapt(plan: dict) -> list[dict]:
    steps = []
    visited, visiting = set(), set()
    sequences = {s["sequence_id"]: s for s in plan["sequences"]}
    if len(sequences) != len(plan["sequences"]):
        raise ValueError("Duplicate sequence ids")

    def visit(sequence_id):
        if sequence_id in visiting:
            raise ValueError("Cyclic sequence dependencies")
        if sequence_id in visited:
            return
        sequence = sequences[sequence_id]
        visiting.add(sequence_id)
        assets = matte_insertion_order(sequence["assets"])
        for item in assets:
            if item.get("type") == "sequence":
                visit(item["source_sequence_id"])
        for item in assets:
            steps.append({
                "sequence_id": sequence_id, "sequence_name": sequence["sequence_name"],
                "asset_order": item["asset_order"], "source": item,
                "semantic_plan": [semantic_plan(item)],
            })
        visiting.remove(sequence_id)
        visited.add(sequence_id)

    visit(plan["final_sequence_id"])
    if visited != sequences.keys():
        raise ValueError("Unreachable sequences")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    steps = adapt(json.loads(args.plan.read_text()))
    with args.output.open("x") as handle:
        json.dump(steps, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
