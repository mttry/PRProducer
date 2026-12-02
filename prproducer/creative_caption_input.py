"""Live annotation for creative sources, with per-step evidence retained."""
from prp_config import CAPTION_API_KEY, CAPTION_BASE_URL, CAPTION_MODEL
import copy
import hashlib
import json
import urllib.error
from pathlib import Path

from semantic_case_annotation.caption_assets_qwen36 import Qwen36CaptionClient
from semantic_case_annotation.caption_assets_shared import caption_asset
from semantic_case_annotation.pipeline import ASSET_SCHEMA, sample_visual_media, validate_schema
from prproducer.creative_audio_caption_gemini import caption_audio
from prproducer.state_audio_caption_input import enrich_state_audio_clips
from self_forcing_dataset_utils import decode_compact_v2_value


def visual_caption(path, kind, directory):
    frames, metadata = sample_visual_media(Path(path), directory / "frames", kind, 8, 120)
    class EvidenceClient(Qwen36CaptionClient):
        def _post(self, *args, **kwargs):
            response = super()._post(*args, **kwargs)
            with (directory / "visual_responses.jsonl").open("a") as handle:
                handle.write(json.dumps(response, ensure_ascii=False) + "\n")
            # XP sometimes wraps the same schema-valid annotation in {answer: ...}.
            # Retain the raw response above, and unwrap only a validated object.
            for choice in response.get("choices", []):
                message = choice.get("message", {})
                try:
                    value = json.loads(message.get("content", ""))
                except (ValueError, TypeError):
                    continue
                if isinstance(value, dict) and isinstance(value.get("answer"), dict):
                    if not validate_schema(value["answer"], ASSET_SCHEMA):
                        message["content"] = json.dumps(value["answer"], ensure_ascii=False)
            return response
    client = EvidenceClient(model=CAPTION_MODEL, route_api_keys={CAPTION_MODEL: CAPTION_API_KEY},
        base_url=CAPTION_BASE_URL,
        timeout=120, retries=3, max_tokens=4096,
        attempt_usage_log=directory / "visual_attempts.jsonl")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    annotated, usage = caption_asset({"name": Path(path).name,
        "sha256": digest.hexdigest(), "media_type": kind,
        "media_metadata": metadata, "samples": [str(frame) for frame in frames]},
        client=client, run_root=directory, work_dir=directory, language="en",
        caption_contract="qwen38-27b-xp-training-asset-caption", force=True)
    result = annotated["caption"]
    record = {"source": str(path), "annotation": result, "usage": usage,
              "media_metadata": metadata}
    (directory / "visual_caption.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return result["caption"]


def prepare_audio(row, directory, source_paths, prepared_captions=None):
    cache = dict(prepared_captions or {})
    def captioner(path):
        key = str(path)
        if key not in cache:
            try:
                cache[key] = caption_audio(path, cache_dir=directory / "audio_caption")
            except urllib.error.HTTPError as error:
                (directory / "audio_service_error.json").write_text(json.dumps({
                    "status": error.code, "body": error.read().decode("utf-8", "replace")},
                    ensure_ascii=False, indent=2))
                raise
        return cache[key]
    result = copy.deepcopy(row)
    captions = [captioner(path) for path in result.get("audios", [])]
    index = 0
    for message in result["messages"]:
        if message["role"] != "user":
            continue
        pieces = message["content"].split("<audio>")
        content = pieces[0]
        for piece in pieces[1:]:
            content += "Audio caption (timestamps in source-media seconds):\n" + json.dumps(captions[index]["caption"], ensure_ascii=False) + piece
            index += 1
        message["content"] = content
    if index != len(captions):
        raise ValueError("Audio placeholder/binding mismatch")
    result["audios"] = []
    if captions:
        result["audio_caption_evidence"] = captions
    def resolver(clip, metadata):
        node = clip.get("project_item", {}).get("node_id")
        node = decode_compact_v2_value(node, metadata.get("localIdMap"))
        return source_paths[node]
    result = enrich_state_audio_clips(result, captioner, resolver=resolver)
    if any(item["status"] == "unavailable" for item in result.get("state_audio_caption_evidence", [])):
        raise ValueError("Creative state audio source could not be annotated")
    return result, captions
