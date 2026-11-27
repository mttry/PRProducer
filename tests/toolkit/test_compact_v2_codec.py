from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from compact_v2_codec import (
    LOCAL_ID_DIGIT_TOKENS,
    LocalIdRowCodec,
    compact_project_root,
    decode_local_index,
    encode_local_index,
    expand_project_root,
    omit_component_aliases,
)
from compact_v2_ms_swift_runtime import initialize_reserved_rows, load_manifest
from check_ms_swift_compact_v2 import missing_media_schema_seeds
from migrate_ms_swift_compact_v2 import normalize_media_columns, select_schema_seed_rows


def test_local_id_base64_round_trip() -> None:
    for value in (0, 1, 63, 64, 65, 4095, 4096, 100_000):
        assert decode_local_index(encode_local_index(value)) == value
    assert len(LOCAL_ID_DIGIT_TOKENS) == 64


def test_local_id_text_round_trip_with_prefix_collisions() -> None:
    text = "sequence:000f4240 clip:000f4241 component:clip_000f4241:1"
    codec = LocalIdRowCodec.from_texts(text, *(f" 000f{index:04x}" for index in range(100)))
    encoded = codec.encode(text)
    assert "000f" not in encoded
    assert codec.decode(encoded) == text
    local_index = codec.id_map.index("000f0040")
    assert encode_local_index(local_index) == codec.encode("000f0040")
    assert len(codec.encode("000f0040")) > len(LOCAL_ID_DIGIT_TOKENS[0])


def test_compact_root_round_trip() -> None:
    state = {
        "project": {
            "name": "P",
            "root_item": {
                "name": "P.prproj",
                "node_id": "000f4240",
                "is_sequence": False,
                "children": [
                    {"name": "Bin", "node_id": "000f4241", "is_sequence": False, "children": []},
                    {"name": "Main", "node_id": "000f4242", "is_sequence": True},
                ],
            },
            "sequences": [],
        }
    }
    compact = compact_project_root(state)
    assert isinstance(compact["project"]["root_item"], list)
    assert expand_project_root(compact) == state


def test_media_columns_are_explicit_and_schema_stable() -> None:
    row = {"videos": ["clip.mp4"]}
    normalize_media_columns(row)
    assert row == {"videos": ["clip.mp4"], "images": [], "audios": []}


def test_component_aliases_are_omitted_from_targets_without_mutating_source() -> None:
    calls = [
        {
            "tool": "set_clip_motion",
            "args": {
                "clipAlias": "clip:000f4241",
                "componentAlias": "component:clip_000f4241:1:AE.ADBE_Motion",
                "position": [0.5, 0.5],
            },
        }
    ]
    compact = omit_component_aliases(calls)
    assert "componentAlias" not in compact[0]["args"]
    assert calls[0]["args"]["componentAlias"].endswith("AE.ADBE_Motion")


def test_media_schema_seed_rows_cover_all_types(tmp_path: Path) -> None:
    part = tmp_path / "part.jsonl"
    rows = [
        {"images": [], "videos": ["clip.mp4"], "audios": [], "metadata": {"case_id": "1", "step_index": 1}},
        {"images": ["still.png"], "videos": [], "audios": [], "metadata": {"case_id": "2", "step_index": 2}},
        {"images": [], "videos": [], "audios": ["sound.wav"], "metadata": {"case_id": "3", "step_index": 3}},
    ]
    part.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    seeds = select_schema_seed_rows([{"part": 0, "path": str(part)}])
    seeded = tmp_path / "seeded.jsonl"
    seeded.write_bytes(b"".join(item["rawLine"] for item in seeds))

    assert len(seeds) == 3
    assert missing_media_schema_seeds(seeded) == []


class _Thinker(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(152064, 4)
        self.lm_head = torch.nn.Linear(4, 152064, bias=False)


class _Omni(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.thinker = _Thinker()


def test_reserved_rows_are_initialized_in_both_untied_matrices() -> None:
    manifest = copy.deepcopy(load_manifest("compact_v2_tokenizer_manifest.json"))
    manifest["tokens"] = manifest["tokens"][:2]
    manifest["finalTokenizerLength"] = manifest["tokens"][-1]["tokenId"] + 1
    model = _Omni()
    before_embed = model.thinker.model.embed_tokens.weight[manifest["tokens"][0]["tokenId"]].detach().clone()
    before_head = model.thinker.lm_head.weight[manifest["tokens"][0]["tokenId"]].detach().clone()
    names = initialize_reserved_rows(model, manifest)
    assert names == {
        "thinker.model.embed_tokens": "thinker.model.embed_tokens",
        "thinker.lm_head": "thinker.lm_head",
    }
    first = manifest["tokens"][0]
    sources = torch.tensor(first["initFromTokenIds"])
    expected_embed = model.thinker.model.embed_tokens.weight[sources].float().mean(0)
    expected_head = model.thinker.lm_head.weight[sources].float().mean(0)
    assert torch.allclose(model.thinker.model.embed_tokens.weight[first["tokenId"]].float(), expected_embed)
    assert torch.allclose(model.thinker.lm_head.weight[first["tokenId"]].float(), expected_head)
    assert not torch.equal(before_embed, model.thinker.model.embed_tokens.weight[first["tokenId"]])
    assert not torch.equal(before_head, model.thinker.lm_head.weight[first["tokenId"]])


def test_manifest_uses_reserved_rows_without_resize() -> None:
    manifest = load_manifest("compact_v2_tokenizer_manifest.json")
    assert manifest["addedTokenCount"] == 320
    assert manifest["baseTokenizerLength"] == 151665
    assert manifest["finalTokenizerLength"] == 151985
    assert manifest["finalTokenizerLength"] <= manifest["modelVocabSize"]
    assert manifest["remainingReservedRows"] == 79
    assert len({item["literal"] for item in manifest["tokens"]}) == 320


def test_sitecustomize_installs_runtime_in_fresh_rank_process() -> None:
    training_dir = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(training_dir / "python_overrides")
    env["SWIFT_COMPACT_V2_MANIFEST"] = str(training_dir / "compact_v2_tokenizer_manifest.json")
    code = """
from swift.model.register import ModelLoader
from swift.tuners import LoraConfig

config = LoraConfig(target_modules=["q_proj"])
indices = config.trainable_token_indices
assert getattr(ModelLoader._add_new_special_tokens, "_compact_v2_patched", False)
assert getattr(LoraConfig.__init__, "_compact_v2_patched", False)
assert set(indices) == {"thinker.model.embed_tokens", "thinker.lm_head"}
assert all(len(values) == 320 for values in indices.values())
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=training_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def test_swift_lora_config_trains_input_and_output_token_rows() -> None:
    from compact_v2_ms_swift_runtime import install
    from swift.tuners import LoraConfig

    manifest = install("compact_v2_tokenizer_manifest.json")
    config = LoraConfig(target_modules=["q_proj"])
    expected_ids = [item["tokenId"] for item in manifest["tokens"]]
    assert config.trainable_token_indices == {
        "thinker.model.embed_tokens": expected_ids,
        "thinker.lm_head": expected_ids,
    }
