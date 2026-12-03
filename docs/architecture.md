# Architecture

## Sequence model

A Premiere Pro project is a tree of **sequences**, each holding **tracks**, each holding
**clips**. PRProducer keeps this structure explicitly: a state is
`{"sequence_id", "tracks": [{"kind": "video"|"audio", "clips": [...], "effects": [...]}]}`,
with insertion steps recorded per sequence in leaf-to-root order. Working on the tree — rather
than on a flat timeline — is what lets the planner add a nested scene transition, then a logo
inside it, without losing the surrounding composition.

## Modules and code map

| Paper component | Code | Notes |
|---|---|---|
| AssetCollector — concept extraction, retrieval, generation | `asset_library/plan.py`, `retrieve.py`, `generate.py`, `image_matting.py`, `video_matting.py` | `retrieve.py` queries a local FTS5+vector catalog and optional stock APIs; `generate.py` covers T2I/T2V and Gemini image generation. |
| AssetCollector — captioning | `semantic_case_annotation/pipeline.py`, `prproducer/creative_caption_input.py`, `prproducer/creative_audio_caption_gemini.py` | Visual captions from a VLM, audio captions from Gemini. |
| AssetCollector — organisation | `prproducer/creative_composite.py`, `creative_two_stage.py`, `creative_asset_grounding.py`, `creative_temporal_sources.py` | Builds the nested sequence hierarchy and freezes per-step captions. |
| EditPlanner — film-level decisions | `prproducer/creative_composite.py` (`plan_main_sequence`, `scene_validator`), `creative_scene_locality.py` | Places the scenes on the main timeline, chooses the hand-off overlaps, and keeps each scene plan local to its own clock. |
| EditPlanner — step plan | `creative_two_stage.py` (`plan_selected`), `asset_library/plan.py` (`system_prompt('five-fields')`) | Produces the five-field per-item intent for each step. |
| PREditor | `prproducer/creative_resume_prediction.py`, `qwen35_vllm_eval_client.py`, `schemas/tool_schema_v3/` | Predicts one tool call per step; `creative_api_editor_client.py` runs an API model instead. |
| ToolExecutor | `prproducer/creative_server_orchestrator.py`, `clip_track_state.py`, `creative_v3_l1_execution.py` | Applies calls, validates state invariants, writes per-step evidence. |
| Observation | `toolkit/render_premiere_state_with_ffmpeg.py` + `renderer_*.py` | Renders the current state so the next prediction sees the actual composition. |
| Data construction | `data_pipeline/prproj_reader/*` | `.prproj` → flatbuffer/JSON → reverse replay → forward training steps. |

## Transitions

Scene hand-offs follow the same three-way split as every other asset. **AssetCollector** plans one transition mask per cut as a node of the main sequence (`asset_class: mask`, `matte_target` = the incoming scene) and retrieves it with the mask timing review. **EditPlanner** writes the guidance for the mask and the scenes it reveals (timing, layering, Track Matte relation). **PREditor** predicts the tool calls and keyframes; ToolExecutor only validates their format (`toolkit`-independent checks in `prproducer/creative_model_layout_only.py`) and re-asks the model once if a keyframe column is malformed. No rule rewrites predicted animation.

## Timing

Scene lengths are planned, not budgeted by rule. **AssetCollector** writes `target_seconds` on every scene sequence and **EditPlanner** chooses each hand-off overlap when it places the scenes on the main timeline. `film_timing` in `prproducer/creative_composite.py` only lays those numbers out and checks legality: every scene positive, every overlap shorter than the scenes it joins, and at most 12 s in total. There is no default scene length and no rule-written fallback. **EditPlanner** then writes each clip's temporal placement inside its scene, and **PREditor** predicts the clip start/end and source in/out.

## One episode

1. `collect()` resolves the instruction into sequences and assets, downloads/generates media,
   captions it, and writes `planner_request.json`, `acquisition_plan.json`, `creative_plan.json`,
   `prepared_assets.json`, `ready.json`.
2. The orchestrator walks the plan step by step: it builds the model input from the current
   state + captions + guidance, asks PREditor for one tool call, applies it, checks invariants
   (exclusive inserts, track matte references, text clock bounds), and re-renders.
3. Every step writes `input.json`, `prediction.json`, `state.json` and a render, so a failed run
   can be resumed (`--resume`) or reviewed without re-running the model.

## Approximations

Several Premiere effects are approximated in the FFmpeg renderer (see
`toolkit/renderer_legacy_effects.py`). The project state and the `.prproj` path are exact; the
*rendered observation* is faithful enough for planning but not pixel-identical to Premiere.
