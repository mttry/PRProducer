#!/usr/bin/env python3
"""Runtime hooks for compact-v2 ordinary tokens and selective token-row LoRA."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import types
from pathlib import Path
from typing import Any

import torch
from transformers import AddedToken


LOGGER = logging.getLogger("compact_v2_runtime")
MANIFEST_ENV = "SWIFT_COMPACT_V2_MANIFEST"
_INSTALLED = False


def _tokenizer(processor):
    return getattr(processor, "tokenizer", processor)


def _tokenizer_fingerprint(tokenizer) -> str:
    digest = hashlib.sha256()
    for token, token_id in sorted(tokenizer.get_vocab().items(), key=lambda item: item[1]):
        digest.update(str(token_id).encode("ascii"))
        digest.update(b"\0")
        digest.update(token.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {
        "baseTokenizerLength",
        "baseTokenizerSha256",
        "modelVocabSize",
        "addedTokenCount",
        "finalTokenizerLength",
        "tokens",
    }
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"compact-v2 manifest is missing fields: {sorted(missing)}")
    if len(manifest["tokens"]) != int(manifest["addedTokenCount"]):
        raise ValueError("compact-v2 manifest token count mismatch")
    return manifest


def add_manifest_tokens(processor, manifest: dict[str, Any]) -> list[int]:
    tokenizer = _tokenizer(processor)
    base_length = int(manifest["baseTokenizerLength"])
    final_length = int(manifest["finalTokenizerLength"])
    if len(tokenizer) == base_length:
        fingerprint = _tokenizer_fingerprint(tokenizer)
        if fingerprint != manifest["baseTokenizerSha256"]:
            raise ValueError(
                "base tokenizer fingerprint does not match compact-v2 manifest: "
                f"{fingerprint} != {manifest['baseTokenizerSha256']}"
            )
        added = tokenizer.add_tokens(
            [AddedToken(item["literal"], normalized=False, special=False) for item in manifest["tokens"]],
            special_tokens=False,
        )
        if added != int(manifest["addedTokenCount"]):
            raise RuntimeError(f"compact-v2 expected {manifest['addedTokenCount']} additions, got {added}")
    elif len(tokenizer) != final_length:
        raise ValueError(
            f"tokenizer length is neither base nor compact-v2: {len(tokenizer)} not in "
            f"{{{base_length}, {final_length}}}"
        )

    token_ids: list[int] = []
    for item in manifest["tokens"]:
        token_id = tokenizer.convert_tokens_to_ids(item["literal"])
        expected = int(item["tokenId"])
        if token_id != expected:
            raise ValueError(f"compact-v2 token ID mismatch for {item['literal']!r}: {token_id} != {expected}")
        decoded = tokenizer.decode([token_id], skip_special_tokens=True)
        if decoded != item["literal"]:
            raise ValueError(f"compact-v2 token was registered as special or decoded incorrectly: {item['literal']!r}")
        token_ids.append(token_id)
    if len(tokenizer) > int(manifest["modelVocabSize"]):
        raise ValueError("compact-v2 tokenizer exceeds the model embedding vocabulary")
    return token_ids


def patch_qwen_omni_embedding_accessors(model) -> None:
    """Expose thinker embeddings through the HF hooks required by PEFT trainable tokens."""
    thinker = getattr(model, "thinker", None)
    thinker_model = getattr(thinker, "model", None)
    if thinker_model is None or not hasattr(thinker_model, "embed_tokens") or not hasattr(thinker, "lm_head"):
        raise ValueError("Qwen2.5-Omni thinker embedding modules were not found")

    def get_input_embeddings(self):
        return self.thinker.model.embed_tokens

    def set_input_embeddings(self, value):
        self.thinker.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.thinker.lm_head

    def set_output_embeddings(self, value):
        self.thinker.lm_head = value

    model.get_input_embeddings = types.MethodType(get_input_embeddings, model)
    model.set_input_embeddings = types.MethodType(set_input_embeddings, model)
    model.get_output_embeddings = types.MethodType(get_output_embeddings, model)
    model.set_output_embeddings = types.MethodType(set_output_embeddings, model)


def _find_module(model, suffix: str):
    matches = [(name, module) for name, module in model.named_modules() if name == suffix or name.endswith("." + suffix)]
    if len(matches) != 1:
        names = [name for name, _ in matches]
        raise ValueError(f"expected exactly one model module ending in {suffix!r}, found {names}")
    return matches[0]


def initialize_reserved_rows(model, manifest: dict[str, Any]) -> dict[str, str]:
    module_names = {}
    for suffix in ("thinker.model.embed_tokens", "thinker.lm_head"):
        name, module = _find_module(model, suffix)
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"compact-v2 target module has no tensor weight: {name}")
        if weight.shape[0] < int(manifest["finalTokenizerLength"]):
            raise ValueError(
                f"compact-v2 target module is too small: {name} rows={weight.shape[0]} "
                f"required={manifest['finalTokenizerLength']}"
            )
        with torch.no_grad():
            for item in manifest["tokens"]:
                token_id = int(item["tokenId"])
                source_ids = torch.tensor(item["initFromTokenIds"], device=weight.device, dtype=torch.long)
                source = weight.index_select(0, source_ids).to(torch.float32).mean(dim=0).to(weight.dtype)
                weight[token_id].copy_(source)
        module_names[suffix] = name
    return module_names


def patch_model_loader(manifest: dict[str, Any]) -> None:
    from swift.model.register import ModelLoader

    original = ModelLoader._add_new_special_tokens
    if getattr(original, "_compact_v2_patched", False):
        return

    def patched(self, model, processor, config):
        original(self, model, processor, config)
        token_ids = add_manifest_tokens(processor, manifest)
        initialized = None
        if model is not None:
            initialized = initialize_reserved_rows(model, manifest)
        LOGGER.warning(
            "compact-v2 tokenizer active: added=%d range=%d..%d modules=%s",
            len(token_ids),
            min(token_ids),
            max(token_ids),
            initialized,
        )

    patched._compact_v2_patched = True
    ModelLoader._add_new_special_tokens = patched


def patch_lora_config(manifest: dict[str, Any]) -> None:
    from swift.tuners import LoraConfig

    original = LoraConfig.__init__
    if getattr(original, "_compact_v2_patched", False):
        return
    token_ids = [int(item["tokenId"]) for item in manifest["tokens"]]

    def patched(self, *args, **kwargs):
        configured = kwargs.get("trainable_token_indices")
        expected = {
            "thinker.model.embed_tokens": token_ids,
            "thinker.lm_head": token_ids,
        }
        if configured is not None and configured != expected:
            raise ValueError("compact-v2 refuses a conflicting trainable_token_indices configuration")
        kwargs["trainable_token_indices"] = expected
        original(self, *args, **kwargs)

    patched._compact_v2_patched = True
    LoraConfig.__init__ = patched


def install(manifest_path: str | Path | None = None) -> dict[str, Any] | None:
    global _INSTALLED
    path = manifest_path or os.environ.get(MANIFEST_ENV)
    if not path:
        return None
    if _INSTALLED:
        return load_manifest(path)
    manifest = load_manifest(path)
    patch_model_loader(manifest)
    patch_lora_config(manifest)
    _INSTALLED = True
    LOGGER.warning(
        "installed compact-v2 ms-swift runtime from %s (%d ordinary tokens)",
        Path(path).expanduser().resolve(),
        manifest["addedTokenCount"],
    )
    return manifest
