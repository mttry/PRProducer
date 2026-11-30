#!/usr/bin/env python3
"""AssetCollector: benchmark query -> sequence plan -> fulfilled assets.

One LLM pass turns the request into a directed SEQUENCE GRAPH (not flat groups):
each sequence lists its assets in insertion/layer order, and a sequence may
insert the rendered result of another sequence via `source_sequence_id`. Per
asset exactly one acquisition method:

    source_asset_id  -> reuse a user-provided asset
    source_sequence_id -> insert another sequence's render (type=sequence)
    query            -> retrieve   (retrieve.py: local library + Pixabay/Pexels)
    prompt           -> generate   (generate.py: T2I / T2V)
    text_content     -> render later (EditPlanner's job)

Schema: asset_collector_sequence_plan.v2, using the repo's topology-example
prompt (outputs/268445_gpt56_terra_sequence_plan/). The older flat-group
PSD schema is still selectable with --schema groups.

plan()      query -> validated plan
fulfill()   plan  -> the same plan with retrieval hits / generated files
tree()      plan  -> the nested sequence topology as text
"""
from __future__ import annotations
from prp_config import LLM_BASE_URL
import argparse, json, os, re, sys, time
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrieve as R
import generate as G

BASE = LLM_BASE_URL
AGENTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agents")  # legacy schemas only
# v3 rewrites the v2 topology examples so every effect item carries a
# compositing role + duration, and caps audio at one music bed.
_HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_SEQ_V3 = os.path.join(_HERE, "prompts", "sequence_plan_v3_effect_roles.md")
# v4 follows PSDesigner's own approach: NO worked examples at all, only explicit
# rules + quotas, and an up-front ban on template reuse. v3's six topology trees
# appear to act as templates (190/240 plans came out at exactly depth 3).
PROMPT_SEQ_V4 = os.path.join(_HERE, "prompts", "sequence_plan_v4_rules_only.md")
# 0831-simple-intro is a deliberately constrained feasibility experiment: one
# scene, one semantic hero video, logo/text component sequences, 2-4 effects,
# and one global background-music clip.
PROMPT_SIMPLE_INTRO = os.path.join(
    _HERE, "prompts", "sequence_plan_0831_simple_intro.md"
)
PROMPT_SEQ = f"{AGENTS}/outputs/268445_gpt56_terra_sequence_plan/system_prompt_v2_case_examples.md"
PROMPT_GROUPS = f"{AGENTS}/prompts/video_concept_extraction_system_prompt.md"
# PTU capacity is flat-rate; override with FILMEDITING_LLM_MODEL when it is slow at peak.
DEFAULT_MODEL = os.environ.get("FILMEDITING_LLM_MODEL", "deepseek-v4.1-flash")
MEDIA_TYPES = {"image", "video", "audio"}
ASSET_CLASSES = {"semantic", "effect", "mask", "audio"}
COMPOSITION_ROLES = {"foreground", "background", "effect", "text"}
EFFECT_ROLES = {"base_wash", "atmosphere", "accent_hit", "transition",
                "frame_graphic", "grade_finish"}
EXTERNAL_SEQUENCE_REFERENCE = re.compile(
    r"\b(?:parent(?:'s)?|outer sequence|final edit|final timeline|master timeline)\b",
    re.IGNORECASE,
)

# Appended to the upstream system prompt. Without this the planner defaults to
# `prompt` for everything: the sequence prompt never says a library exists, has
# no vocabulary for effect/mask assets, and nothing points out that GENERATED
# video is yuv420p with NO alpha channel — so overlays and mattes literally
# cannot be generated, only retrieved.
LIBRARY_ADDENDUM = """

## Available asset library (retrieval is usually the right choice)

A large indexed library is available through `query`. Approximate usable counts:

- `effect` — 101,800 decorative overlays and motion graphics: light leaks,
  particles, dust, chaff, glows, flares, bokeh, heat haze, grain, textures,
  smoke, sparkles, confetti, light streaks, animated lines/shapes, lower-third
  devices, transitions and wipes. 74% of them carry a real alpha channel.
- `mask` — 12,000 luma/alpha/track mattes and shape wipes for compositing.
- `audio` — 1,950 captioned music, sound-effect and ambience tracks.
- `semantic` — 7,800 subject assets (live action, illustration, 3D render),
  plus web stock providers for real-world footage and photography.

### Choosing `query` vs `prompt`

Prefer `query` (retrieval) for:

- ANY decorative overlay, particle, glow, light leak, haze, texture, grain,
  bokeh, confetti, streak, transition or animated graphic element.
- ANY matte, mask or shape wipe.
- ANY music, ambience or sound effect.
- Real-world footage and photography that plainly exists in stock: places,
  landmarks, cities, weather, nature, animals, food, drink, common products,
  people performing ordinary activities, machinery and workshops.

Use `prompt` (generation) ONLY when the asset cannot be retrieved because it is
bespoke to this request:

- Invented brand marks, logos, emblems, badges, custom typography artwork.
- A specific fictional subject, character or product that does not exist.
- A composition so specific that no stock asset could match it.

Critical technical constraint: generated video is opaque (no alpha channel).
Any asset that must be composited over another layer — an overlay, a matte, a
mask, a transparent element — MUST use `query`, never `prompt`.

### `asset_class`

Every `image`, `video` or `audio` item must also carry `asset_class`, one of
`semantic`, `effect`, `mask`, `audio`. It selects which part of the library is
searched, so it must match the item's function:

- `semantic` — depicts a specific subject the video is about.
- `effect` — decorative or atmospheric, no specific subject.
- `mask` — exists to drive another layer's transparency.
- `audio` — any audio.

Build real productions: a polished edit normally layers `effect` assets
(atmosphere, light, particles, transitions) over its `semantic` content, and
uses `mask` assets for shape reveals. Include them.
"""

SIMPLE_INTRO_OVERRIDE = """

## Final override for prompt version 0831-simple-intro

The fixed clip rules of `0831-simple-intro` override any general production
advice in the asset-library appendix above. Visual clips use `asset_clip` and
`sub_sequence_clip`; add exactly one `audio_clip` as the global background
music in `seq_intro_final`. Asset classes are only `semantic`, `effect`, and
`background`, and apply only to asset clips. The audio clip has null
`asset_class`. Do not add sound effects, masks, transitions, base-wash, or any
deeper sequence nesting. Keep one scene in `seq_intro_final`; `seq_logo` and
`seq_text` are its only component sequences.
"""


def _key():
    k = (os.environ.get("API_KEY") or os.environ.get("PRPRODUCER_API_KEY"))
    if not k:
        raise RuntimeError("Set API_KEY or PRPRODUCER_API_KEY to your model-endpoint key")
    return k.strip()


def system_prompt(schema="sequences", library_aware=True, single_sequence=True):
    if schema == "five-fields":
        base = open(os.path.join(_HERE, "prompts", "sequence_plan_single_sequence.md")
                    if single_sequence else PROMPT_SEQ_V4).read()
        start, end = base.index("## Per-item edit intent"), base.index("## Output")
        rules = open(os.path.join(_HERE, "prompts", "sequence_plan_five_fields.md")).read()
        with open(os.path.join(_HERE, "prompts", "editing_effect_vocabulary.md")) as effect_vocabulary:
            rules += "\n" + effect_vocabulary.read()
        base = base[:start] + rules + "\n" + base[end:]
        base = base.replace('"timing": "<relative placement and all internal changes>",',
                            '"temporal_placement": "<relative timeline placement and source trimming>",')
        base = base.replace('"layout": "<mostly static spatial composition>"',
                            '"spatial_layout": "<spatial placement and its changes over time>",\n'
                            '          "clip_relations": "<overlap, occlusion, layering and matte dependencies or None>",\n'
                            '          "effect_behavior": "<non-spatial effects and changes over time or None>"')
        base = base.replace('semantic | effect | mask | audio, or null for text/sequence items',
                            'semantic | effect | mask, or null for text/sequence items')
        appendix = LIBRARY_ADDENDUM.replace(
            '`semantic`, `effect`, `mask`, `audio`.', '`semantic`, `effect`, `mask`.').replace(
            '- `audio` — any audio.',
            '- Audio uses `type: audio`; its functional `asset_class` is `semantic`.')
        base = base.replace('in the `timing` text', 'in the `clip_relations` text')
        base = base.replace('"asset_class":',
                            '"composition_role": "foreground | background | effect | text, or null for audio/sequence",\n'
                            '          "asset_class":')
        base += """

## Required composition classification
Every item MUST include composition_role, independently of media type and library
asset_class. The only visual composition roles are:
- background: the full-frame backdrop or scene plate; keep its background.
- foreground: a specific subject, logo, tree, product or other primary element
  layered over a backdrop. A luminous or animated subject is still foreground.
- effect: decorative overlays, atmosphere, particles, transitions and masks;
  this is not a specific subject. Preserve the existing mask/effect library class.
- text: separately editable text, always type text, never baked into an image.
Audio and nested sequence references use composition_role null.
Image/video items MUST use foreground, background or effect; text items MUST
use text. asset_class remains a retrieval-library category, not a replacement
for composition_role: subject/background assets use semantic, overlays use
effect, and matte assets use mask. Audio uses semantic in this workflow.
Include composition_role in the output JSON despite earlier 'add no keys' rules.
Classification does not certify that cropping or segmentation has been performed.
"""
        appendix += """

## Acquisition policy for this creative workflow
Semantic and effect assets should primarily be retrieved from the existing library.
Custom logos, marks, and emblems should primarily use image generation.
Video generation is currently disabled: every video asset MUST use query, not prompt.
Collected image/video candidates are visually reviewed for aesthetics and request alignment.
If no retrieved image is acceptable, the reviewer improves the generation prompt and
generates an image, with at most three generation/review rounds. Never replace a
required moving video effect with a still image. Unsuitable video candidates stop the run.

Final preparation boundary (overrides earlier acquisition advice): effect assets
MUST use retrieval. Verified meaningful alpha permits Normal compositing, not merely
an RGBA format label. Opaque effects may be accepted only after the visual reviewer
confirms overlay suitability and explicitly specifies supported Screen, Multiply or
Overlay blending. Put that reviewed requirement in effect_behavior; do not assume
transparency or a blend mode before acquiring and reviewing the actual source.
A mask must supply a usable matte signal: verified alpha, OR the luminance of
high-contrast black-and-white footage that has no alpha. Never generate or segment an
effect, and never accept a coloured or mid-grey candidate as a luma matte.
If neither alpha nor reviewer-approved overlay compositing is available, report failure.
Static image foregrounds, including generated logos,
may be prepared by AssetCollector segmentation; preserve the complete subject
and aspect ratio, reusing meaningful existing alpha. Background/full-frame scenes
are not segmented and are proportionally scaled and center-cropped to the output
aspect ratio before editing. Video foregrounds needing cleanup are processed
by AssetCollector's general-object framewise cutout pipeline, not the Editor.
NEVER delegate background removal to the Editor in any semantic-plan field:
no Ultra Key, Color Key, chroma keying or segmentation for asset cleanup.
Describe preserving prepared source alpha instead. Do not add fields beyond the
defined schema (which includes composition_role), or claim that preparation has
succeeded without actual source evidence.
"""
        return base + (appendix if library_aware else "")
    if schema == "0831-simple-intro":
        return (open(PROMPT_SIMPLE_INTRO).read()
                + (LIBRARY_ADDENDUM + SIMPLE_INTRO_OVERRIDE if library_aware else ""))
    if schema == "v4":
        return open(PROMPT_SEQ_V4).read() + (LIBRARY_ADDENDUM if library_aware else "")
    if schema == "v3":
        # v3 already embeds the effect-role taxonomy and audio discipline
        return open(PROMPT_SEQ_V3).read() + (LIBRARY_ADDENDUM if library_aware else "")
    base = open(PROMPT_SEQ if schema == "sequences" else PROMPT_GROUPS).read()
    return base + LIBRARY_ADDENDUM if library_aware else base


def build_request(query, case_id="adhoc", project=None, asset_inventory=None,
                  required_text=None, duration_seconds=None, aspect_ratio=None,
                  resolution=None):
    proj = dict(project or {"language": "English"})
    if aspect_ratio: proj["aspect_ratio"] = aspect_ratio
    if resolution: proj["resolution"] = resolution
    if duration_seconds is not None:
        proj["target_duration_sec"] = (duration_seconds[0]
                                       if isinstance(duration_seconds, (list, tuple))
                                       else duration_seconds)
    req = {"case_id": case_id, "user_query": query, "project": proj,
           "asset_inventory": asset_inventory or []}
    if required_text:
        req["required_text"] = required_text
    return req


# ----------------------------------------------------------------- sequence plan
def _clips(container):
    """Return clips from the current schema, with legacy `assets` fallback."""
    clips = container.get("clips")
    return clips if isinstance(clips, list) else (container.get("assets") or [])


def _clip_type(clip):
    if clip.get("clip_type"):
        return clip["clip_type"]
    return "sub_sequence_clip" if clip.get("type") == "sequence" else "asset_clip"


def _media_type(clip):
    if "media_type" in clip:
        return clip.get("media_type")
    return None if clip.get("type") == "sequence" else clip.get("type")


def _clip_order(clip):
    return clip.get("clip_order") if "clip_order" in clip else clip.get("asset_order")


def _assets_of(plan_obj):
    """Yield (container, clip) for current and legacy schemas."""
    for s in plan_obj.get("sequences") or []:
        for a in _clips(s):
            yield s, a
    for g in plan_obj.get("video_concepts") or []:
        for a in g.get("assets") or []:
            yield g, a


def repair(plan_obj):
    """Normalise model violations so the pipeline survives output variance."""
    fixes = []
    seq_ids = {s.get("sequence_id") for s in (plan_obj.get("sequences") or [])
               if s.get("sequence_id")}
    for cont, a in _assets_of(plan_obj):
        cid = cont.get("sequence_id") or cont.get("group_name") or "?"
        t = _media_type(a)
        ct = _clip_type(a)
        if t == "text" and ct == "asset_clip":
            for k in ("source_asset_id", "source_sequence_id", "query", "prompt"):
                if a.get(k):
                    a[k] = None
                    fixes.append(f"{cid}: dropped {k} from text asset")
            if a.get("clip_type") is None:
                # Legacy text items are not library assets.
                for k in ("asset_class", "effect_role"):
                    if a.get(k):
                        a[k] = None
                        fixes.append(f"{cid}: dropped {k} from text asset")
            elif a.get("effect_role"):
                a["effect_role"] = None
                fixes.append(f"{cid}: dropped effect_role from text asset clip")
            continue
        if ct == "sub_sequence_clip":
            # Models often put the referenced sequence id in source_asset_id.
            # Migrate it instead of dropping it, otherwise the child sequence is
            # orphaned and the graph loses a whole branch.
            if not a.get("source_sequence_id"):
                for k in ("source_asset_id", "text_content", "query", "prompt"):
                    v = a.get(k)
                    if isinstance(v, str) and v in seq_ids:
                        a["source_sequence_id"] = v
                        a[k] = None
                        fixes.append(f"{cid}: moved sequence ref {v!r} from {k}")
                        break
            for k in ("source_asset_id", "query", "prompt", "text_content",
                      "asset_class", "media_type", "effect_role"):
                if a.get(k):
                    a[k] = None
                    fixes.append(f"{cid}: dropped {k} from sequence asset")
            continue
        # effect_role only applies to effects, and must be a known role
        er = a.get("effect_role")
        if a.get("asset_class") == "effect":
            if er and er not in EFFECT_ROLES:
                a["effect_role"] = None
                fixes.append(f"{cid}: dropped unknown effect_role {er!r}")
        elif er:
            a["effect_role"] = None
            fixes.append(f"{cid}: dropped effect_role from non-effect asset")
        has = [k for k in ("source_asset_id", "query", "prompt") if a.get(k)]
        if len(has) > 1:
            keep = ("source_asset_id" if "source_asset_id" in has
                    else "query" if "query" in has else "prompt")
            for k in has:
                if k == keep:
                    continue
                if k == "prompt":
                    a["prompt_fallback"] = a["prompt"]   # retrieve first, generate if poor
                a[k] = None
            fixes.append(f"{cid}: kept {keep}, demoted {[k for k in has if k != keep]}")
    return fixes


def _validate_simple_intro(plan_obj, request):
    """Validate the 0831 asset-clip/sub-sequence-clip contract."""
    errs = []
    seqs = plan_obj.get("sequences")
    if not isinstance(seqs, list) or not seqs:
        return ["0831-simple-intro: sequences must be a non-empty list"]
    ids = [s.get("sequence_id") for s in seqs]
    expected = {"seq_intro_final", "seq_logo", "seq_text"}
    if len(ids) != len(set(ids)):
        errs.append("0831-simple-intro: sequence ids must be unique")
    if set(ids) != expected or len(ids) != 3:
        errs.append("0831-simple-intro: expected exactly seq_intro_final, seq_logo, seq_text")
    if plan_obj.get("final_sequence_id") != "seq_intro_final":
        errs.append("0831-simple-intro: final_sequence_id must be seq_intro_final")
    seq_by_id = {s.get("sequence_id"): s for s in seqs}
    inv = {a.get("asset_id") for a in request.get("asset_inventory") or []}

    for s in seqs:
        sid = s.get("sequence_id") or "?"
        clips = _clips(s)
        if not clips:
            errs.append(f"{sid}: clips must be non-empty")
            continue
        orders = [_clip_order(c) for c in clips]
        if orders != list(range(1, len(clips) + 1)):
            errs.append(f"{sid}: clip_order must be contiguous 1..N, got {orders}")
        for c in clips:
            ct = _clip_type(c)
            if ct not in {"asset_clip", "sub_sequence_clip", "audio_clip"}:
                errs.append(f"{sid}: bad clip_type {ct!r}")
                continue
            if ct == "sub_sequence_clip":
                tgt = c.get("source_sequence_id")
                if tgt not in expected:
                    errs.append(f"{sid}: bad sub-sequence reference {tgt!r}")
                for key in ("asset_class", "media_type", "effect_role", "source_asset_id",
                            "query", "prompt", "text_content"):
                    if c.get(key) is not None:
                        errs.append(f"{sid}: sub_sequence_clip must have null {key}")
                continue
            if ct == "audio_clip":
                if sid != "seq_intro_final":
                    errs.append(f"{sid}: audio_clip is allowed only in seq_intro_final")
                for key in ("asset_class", "effect_role", "source_sequence_id",
                            "prompt", "text_content"):
                    if c.get(key) is not None:
                        errs.append(f"{sid}: audio_clip must have null {key}")
                if _media_type(c) != "audio":
                    errs.append(f"{sid}: audio_clip must use media_type audio")
                sources = [k for k in ("source_asset_id", "query") if c.get(k)]
                if len(sources) != 1:
                    errs.append(f"{sid}: audio_clip needs exactly one retrieval/reuse source, got {sources}")
                if c.get("source_asset_id") and c["source_asset_id"] not in inv:
                    errs.append(f"{sid}: invented source_asset_id {c['source_asset_id']!r}")
                continue
            ac, mt = c.get("asset_class"), _media_type(c)
            if ac not in {"semantic", "effect", "background"}:
                errs.append(f"{sid}: bad asset_class {ac!r}")
            if mt not in {"video", "image", "text"}:
                errs.append(f"{sid}: bad media_type {mt!r}")
            if c.get("source_sequence_id") is not None:
                errs.append(f"{sid}: asset_clip must have null source_sequence_id")
            sources = [k for k in ("source_asset_id", "query", "prompt", "text_content")
                       if c.get(k)]
            if len(sources) != 1:
                errs.append(f"{sid}: asset_clip needs exactly one materialization, got {sources}")
            if mt == "text" and sources != ["text_content"]:
                errs.append(f"{sid}: text asset clip must use only text_content")
            if mt != "text" and "text_content" in sources:
                errs.append(f"{sid}: non-text asset clip cannot use text_content")
            if c.get("source_asset_id") and c["source_asset_id"] not in inv:
                errs.append(f"{sid}: invented source_asset_id {c['source_asset_id']!r}")
            if ac == "effect" and mt != "video":
                errs.append(f"{sid}: effect asset clips must use media_type video")

    final_clips = _clips(seq_by_id.get("seq_intro_final", {}))
    final_assets = [c for c in final_clips if _clip_type(c) == "asset_clip"]
    final_subs = [c for c in final_clips if _clip_type(c) == "sub_sequence_clip"]
    final_audio = [c for c in final_clips if _clip_type(c) == "audio_clip"]
    semantic_videos = [c for c in final_assets
                       if c.get("asset_class") == "semantic" and _media_type(c) == "video"]
    effects = [c for c in final_assets if c.get("asset_class") == "effect"]
    backgrounds = [c for c in final_assets if c.get("asset_class") == "background"]
    refs = [c.get("source_sequence_id") for c in final_subs]
    roles = [c.get("effect_role") for c in effects]
    if len(semantic_videos) != 1:
        errs.append(f"seq_intro_final: expected one semantic video, got {len(semantic_videos)}")
    if not 2 <= len(effects) <= 4:
        errs.append(f"seq_intro_final: expected 2-4 effects, got {len(effects)}")
    if len(backgrounds) > 1:
        errs.append(f"seq_intro_final: expected at most one background, got {len(backgrounds)}")
    if sorted(refs) != ["seq_logo", "seq_text"]:
        errs.append("seq_intro_final: must reference seq_logo and seq_text exactly once")
    if len(final_audio) != 1:
        errs.append(f"seq_intro_final: expected exactly one audio_clip, got {len(final_audio)}")
    elif _clip_order(final_audio[0]) != len(final_clips):
        errs.append("seq_intro_final: audio_clip must be last in clip_order")
    if len(set(roles)) != len(roles):
        errs.append("seq_intro_final: effect roles must be distinct")
    if roles.count("grade_finish") != 1:
        errs.append("seq_intro_final: expected exactly one grade_finish")
    if not ({"atmosphere", "frame_graphic"} & set(roles)):
        errs.append("seq_intro_final: needs atmosphere or frame_graphic")
    if {"base_wash", "transition"} & set(roles):
        errs.append("seq_intro_final: base_wash and transition are forbidden")

    logo_clips = _clips(seq_by_id.get("seq_logo", {}))
    if not (len(logo_clips) == 1 and _clip_type(logo_clips[0]) == "asset_clip"
            and logo_clips[0].get("asset_class") == "semantic"
            and _media_type(logo_clips[0]) == "image"):
        errs.append("seq_logo: expected one semantic image asset_clip")
    text_clips = _clips(seq_by_id.get("seq_text", {}))
    if not (len(text_clips) == 1 and _clip_type(text_clips[0]) == "asset_clip"
            and text_clips[0].get("asset_class") == "semantic"
            and _media_type(text_clips[0]) == "text"):
        errs.append("seq_text: expected one semantic text asset_clip")
    text_value = text_clips[0].get("text_content", "") if text_clips else ""
    for required in request.get("required_text") or []:
        if required not in text_value:
            errs.append(f"seq_text: required text {required!r} is missing")
    for supplied in request.get("asset_inventory") or []:
        if supplied.get("must_use") and not any(
                c.get("source_asset_id") == supplied.get("asset_id")
                for _, c in _assets_of(plan_obj)):
            errs.append(f"must_use asset {supplied.get('asset_id')} was omitted")
    return errs


def validate(plan_obj, request, schema=None, single_sequence=True):
    if schema == "0831-simple-intro":
        return _validate_simple_intro(plan_obj, request)
    errs = []
    seqs = plan_obj.get("sequences")
    if seqs is None:
        # flat-group schema
        groups = plan_obj.get("video_concepts")
        if not isinstance(groups, list) or not groups:
            return ["neither sequences nor video_concepts present"]
        return errs
    if not isinstance(seqs, list) or not seqs:
        return ["sequences must be a non-empty list"]
    if single_sequence and len(seqs) != 1:
        errs.append("single-sequence creation requires exactly one sequence")
    inv = {a.get("asset_id") for a in request.get("asset_inventory") or []}
    ids = [s.get("sequence_id") for s in seqs]
    if len(set(ids)) != len(ids):
        errs.append("sequence_id values must be unique")
    final = plan_obj.get("final_sequence_id")
    if final not in set(ids):
        errs.append(f"final_sequence_id {final!r} does not identify a sequence")
    refs = {}
    for si, s in enumerate(seqs):
        sid = s.get("sequence_id") or f"[{si}]"
        refs[sid] = []
        assets = s.get("assets")
        if not isinstance(assets, list) or not assets:
            errs.append(f"{sid}: assets must be non-empty"); continue
        orders = [a.get("asset_order") for a in assets]
        if orders != list(range(1, len(assets) + 1)):
            errs.append(f"{sid}: asset_order must be contiguous 1..N, got {orders}")
        for a in assets:
            t = a.get("type")
            if single_sequence and (t == "sequence" or a.get("source_sequence_id")):
                errs.append(f"{sid}: nested sequence items are not allowed in single-sequence creation")
            if schema == "five-fields":
                role = a.get("composition_role")
                allowed_roles = ({"text"} if t == "text" else
                                 {None} if t in {"audio", "sequence"} else
                                 COMPOSITION_ROLES - {"text"})
                if "composition_role" not in a or role not in allowed_roles:
                    errs.append(f"{sid}: invalid composition_role {role!r} for type {t!r}")
                if t in {"image", "video"}:
                    expected_classes = ({"effect", "mask"} if role == "effect" else {"semantic"})
                    if a.get("asset_class") not in expected_classes:
                        errs.append(f"{sid}: composition_role {role!r} conflicts with asset_class {a.get('asset_class')!r}")
                if (sid != final and len(assets) == 1 and t in {"text", "image"}
                        and isinstance(a.get("clip_relations"), str)
                        and a["clip_relations"].strip().rstrip(".").lower() != "none"):
                    errs.append(f"{sid}: single-item {t} sequence has no local clip "
                                "relation; put scene-level relations on its parent sequence item")
                for field in ("function", "temporal_placement", "spatial_layout", "clip_relations", "effect_behavior"):
                    if not isinstance(a.get(field), str) or not a[field].strip():
                        errs.append(f"{sid}: missing semantic field {field}")
                    elif sid != final and EXTERNAL_SEQUENCE_REFERENCE.search(a[field]):
                        errs.append(f"{sid}: {field} refers outside its containing sequence; "
                                    "describe child items only in local sequence terms")
                if t not in {"text", "sequence"} and a.get("asset_class") not in {"semantic", "effect", "mask"}:
                    errs.append(f"{sid}: bad functional asset_class {a.get('asset_class')!r}")
            if t not in MEDIA_TYPES | {"text", "sequence"}:
                errs.append(f"{sid}: bad type {t!r}"); continue
            if t == "sequence":
                tgt = a.get("source_sequence_id")
                if not tgt:
                    errs.append(f"{sid}: sequence asset needs source_sequence_id")
                elif tgt not in set(ids):
                    errs.append(f"{sid}: missing sequence reference {tgt!r}")
                else:
                    refs[sid].append(tgt)
            elif t == "text":
                if not a.get("text_content"):
                    errs.append(f"{sid}: text needs text_content")
            else:
                src = [k for k in ("source_asset_id", "query", "prompt") if a.get(k)]
                if len(src) != 1:
                    errs.append(f"{sid}: need exactly one source, got {src}")
                if a.get("source_asset_id") and a["source_asset_id"] not in inv:
                    errs.append(f"{sid}: invented source_asset_id {a['source_asset_id']!r}")
    # cycle check
    state = {}
    def visit(n):
        if state.get(n) == 1:
            errs.append(f"sequence graph has a cycle at {n}"); return
        if state.get(n) == 2:
            return
        state[n] = 1
        for m in refs.get(n, []):
            visit(m)
        state[n] = 2
    for n in refs:
        visit(n)
    for a in request.get("asset_inventory") or []:
        if a.get("must_use"):
            used = any(x.get("source_asset_id") == a["asset_id"] for _, x in _assets_of(plan_obj))
            if not used:
                errs.append(f"must_use asset {a['asset_id']} was omitted")
    # Reference projects wrap every text line and every logo in its own
    # single-item sequence so it can be animated/reused as a unit; a bare text
    # item sitting directly in a scene is a structural mistake.
    for s in ([] if single_sequence else seqs):
        sid = s.get("sequence_id") or "?"
        assets = s.get("assets") or []
        texts = [a for a in assets if a.get("type") == "text"]
        if texts and len(assets) > len(texts):
            errs.append(f"{sid}: {len(texts)} bare text item(s) mixed into a content "
                        f"sequence; wrap each in its own sequence")
        elif len(texts) > 1:
            errs.append(f"{sid}: {len(texts)} text items share one wrapper sequence; "
                        f"use one wrapper per text line")
    return errs


def mode_of(a):
    if _clip_type(a) == "sub_sequence_clip": return "sequence"
    if _media_type(a) == "text": return "text"
    if a.get("source_asset_id"): return "reuse"
    if a.get("query"): return "retrieve"
    if a.get("prompt"): return "generate"
    return "unresolved"


def tree(plan_obj, max_depth=12):
    """Render the nested sequence topology, PSD-style."""
    seqs = {s.get("sequence_id"): s for s in (plan_obj.get("sequences") or [])}
    if not seqs:
        return "(flat-group plan; no sequence graph)"
    lines = []
    def walk(sid, depth, seen):
        s = seqs.get(sid)
        pad = "  " * depth
        if not s:
            lines.append(f"{pad}[seq] {sid}  (undefined)"); return
        kids = [a for a in _clips(s) if _clip_type(a) == "sub_sequence_clip"]
        leaf = " (LEAF)" if not kids else ""
        lines.append(f"{pad}{sid}{leaf}   — {s.get('sequence_name') or ''}")
        if sid in seen:
            lines.append(f"{pad}  … (already expanded)"); return
        seen = seen | {sid}
        if depth >= max_depth:
            lines.append(f"{pad}  … (max depth)"); return
        for a in sorted(_clips(s), key=lambda x: _clip_order(x) or 0):
            ct, t, m = _clip_type(a), _media_type(a), mode_of(a)
            order = _clip_order(a)
            if ct == "sub_sequence_clip":
                lines.append(f"{pad}  {order}. [sub-sequence clip] {a.get('source_sequence_id')}")
                walk(a.get("source_sequence_id"), depth + 2, seen)
            else:
                val = (a.get("text_content") or a.get("query") or a.get("prompt")
                       or a.get("source_asset_id") or "")
                cls = a.get("asset_class")
                er = a.get("effect_role")
                tag = (f"audio clip/{m}/{t}" if ct == "audio_clip"
                       else f"asset clip/{m}/{cls}/{t}" + (f":{er}" if er else ""))
                lines.append(f"{pad}  {order}. [{tag}] {str(val)}")
    root = plan_obj.get("final_sequence_id") or next(iter(seqs), None)
    walk(root, 0, frozenset())
    # orphans
    reach = {ln.strip().split()[0] for ln in lines}
    for sid in seqs:
        if sid not in "\n".join(lines):
            lines.append(f"(unreferenced) {sid}")
    return "\n".join(lines)


def plan(query, model=DEFAULT_MODEL, schema="0831-simple-intro", think=None, retries=3,
         single_sequence=True, **kw):
    req = build_request(query, **kw)
    body = {"model": model, "max_tokens": 32000,
            "messages": [{"role": "system", "content": system_prompt(schema, single_sequence=single_sequence)},
                         {"role": "user", "content": json.dumps(req, ensure_ascii=False)}]}
    if not model.startswith("gpt-6"):  # gpt-6.x PTU only accepts the default temperature
        body["temperature"] = 0
    if think is False:
        body["thinking"] = {"type": "disabled"}
    s = requests.Session(); s.trust_env = False
    last = None
    for att in range(retries):
        t0 = time.time()
        r = s.post(f"{BASE}/chat/completions", headers={"Authorization": f"Bearer {_key()}"},
                   json=body, timeout=420)
        if r.status_code != 200:
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(2 + 2 * att); continue
        j = r.json()
        txt = j["choices"][0]["message"].get("content") or ""
        i, k = txt.find("{"), txt.rfind("}")
        if i < 0:
            last = f"no JSON in response: {txt[:200]}"; continue
        try:
            p = json.loads(txt[i:k + 1])
        except Exception as e:
            last = f"JSON parse failed: {e}"; continue
        repairs = repair(p)
        errs = validate(p, req, schema=schema, single_sequence=single_sequence)
        u = j.get("usage") or {}
        meta = {"model": model, "schema": schema, "latency_s": round(time.time() - t0, 1),
                "usage": u, "repairs": repairs, "validation_errors": errs, "attempt": att + 1,
                "sequence_count": len(p.get("sequences") or p.get("video_concepts") or [])}
        if single_sequence:
            meta["single_sequence"] = True
        return p, req, meta
    raise RuntimeError(f"planning failed: {last}")


def fulfill(plan_obj, db=R.DEFAULT_DB, top_k=4, do_generate=False, gen_dir=None, stock=True,
            image_model=None):
    for _, a in _assets_of(plan_obj):
        t, m = _media_type(a), mode_of(a)
        if m in ("text", "sequence", "reuse"):
            a["_fulfillment"] = {"mode": m,
                                 "text": a.get("text_content"),
                                 "sequence": a.get("source_sequence_id"),
                                 "asset_id": a.get("source_asset_id")}
            continue
        if m == "retrieve":
            # asset_class routes the search at the right part of the library:
            # an "overlay of dust particles" belongs in `effect`, not `semantic`.
            ac = a.get("asset_class")
            search_class = "audio" if t == "audio" else ("semantic" if ac == "background" else ac)
            if search_class not in ASSET_CLASSES:
                search_class = "audio" if t == "audio" else None
            f = {"mode": "retrieve", "query": a["query"], "asset_class": ac,
                 "local": [], "stock": []}
            try:
                f["local"] = R.search_local(db, a["query"], aclass=search_class,
                                           media_type=t if t in MEDIA_TYPES else None,
                                           top_k=top_k)
                if search_class == "mask":
                    # The library files many real track-matte sources under `effect`:
                    # the ink/liquid/circle transition mattes used by the training GT
                    # all sit there. Searching only `mask` silently hides them, so pull
                    # the effect matches too and let matte validation decide.
                    seen = {r.get("asset_id") or r.get("name") for r in f["local"]}
                    extra = [r for r in R.search_local(
                        db, a["query"], aclass="effect",
                        media_type=t if t in MEDIA_TYPES else None, top_k=top_k)
                        if (r.get("asset_id") or r.get("name")) not in seen]
                    f["local"] = (f["local"] + extra)[:max(top_k, len(f["local"]))]
                    f["mask_effect_fallback"] = len(extra)
            except Exception as e:
                f["local_error"] = f"{type(e).__name__}: {e}"
            # stock only carries real-world footage, so skip it for effects/masks
            if stock and (t == 'audio' or (t in ("video", "image") and ac in (None, "semantic", "background"))):
                try:
                    f["stock"] = R.search_stock(a["query"], media=t, per_page=3)[:top_k]
                except Exception as e:
                    f["stock_error"] = f"{type(e).__name__}: {e}"
            a["_fulfillment"] = f
            continue
        if m == "generate":
            f = {"mode": "generate", "prompt": a["prompt"]}
            if do_generate and t in ("image", "video"):
                try:
                    out = None
                    if gen_dir:
                        os.makedirs(gen_dir, exist_ok=True)
                        ext = ".png" if t == "image" else ".mp4"
                        out = os.path.join(gen_dir, f"gen_{abs(hash(a['prompt']))%10**10}{ext}")
                    model_args = {"model": image_model} if t == "image" and image_model else {}
                    f["result"] = G.generate(a["prompt"], kind=t, out_path=out, **model_args)
                except Exception as e:
                    f["error"] = f"{type(e).__name__}: {e}"
            a["_fulfillment"] = f
            continue
        a["_fulfillment"] = {"mode": "unresolved"}
    return plan_obj


def summarize(plan_obj):
    n = {}
    for _, a in _assets_of(plan_obj):
        m = (a.get("_fulfillment") or {}).get("mode") or mode_of(a)
        n[m] = n.get(m, 0) + 1
    return n


def stats(plan_obj):
    """Measurable shape of the plan: effect roles, audio count, clips/sequence."""
    from collections import Counter
    roles = Counter()
    audio = 0
    per_seq = []
    for s in plan_obj.get("sequences") or []:
        per_seq.append(len(_clips(s)))
    for _, a in _assets_of(plan_obj):
        if a.get("asset_class") == "effect":
            roles[a.get("effect_role") or "unlabelled"] += 1
        if _media_type(a) == "audio":
            audio += 1
    return {"effect_roles": dict(roles), "effect_total": sum(roles.values()),
            "audio_items": audio, "sequences": len(per_seq),
            "assets_per_sequence": per_seq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--case-id")
    ap.add_argument("--manifest", default=f"{AGENTS}/benchmarks/prompt_only_240_v2.json")
    ap.add_argument("--db", default=R.DEFAULT_DB)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--schema",
                    choices=["five-fields", "0831-simple-intro", "v4", "v3", "sequences", "groups"],
                    default="0831-simple-intro")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--generate", action="store_true", help="actually run T2I/T2V (costs credits)")
    ap.add_argument("--gen-dir")
    ap.add_argument("--no-fulfill", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    kw, q = {}, a.query
    if a.case_id:
        c = {x["id"]: x for x in json.load(open(a.manifest))["cases"]}[a.case_id]
        q = c["prompt"]
        kw = {"case_id": c["id"], "required_text": c.get("required_text"),
              "duration_seconds": c.get("duration_seconds"),
              "aspect_ratio": c.get("aspect_ratio"), "resolution": c.get("resolution")}
    if not q:
        ap.error("need a query or --case-id")

    p, req, meta = plan(q, model=a.model, schema=a.schema,
                        think=(False if a.no_think else None), **kw)
    u = meta.get("usage") or {}
    print(f"=== AssetCollector ({meta['model']}, schema={meta['schema']}, {meta['latency_s']}s, "
          f"out={u.get('completion_tokens')} tok) ===")
    print(f"sequences={meta['sequence_count']}  final={p.get('final_sequence_id')}")
    if meta["repairs"]:
        print(f"repairs ({len(meta['repairs'])}): " + " · ".join(meta["repairs"][:4]))
    print("validation:", meta["validation_errors"] or "OK")
    st = stats(p)
    print(f"\nstats: effects={st['effect_total']} {st['effect_roles']}")
    print(f"       audio={st['audio_items']}  sequences={st['sequences']}  "
          f"assets/seq={st['assets_per_sequence']}")

    print("\n=== sequence topology ===")
    print(tree(p))

    if not a.no_fulfill:
        fulfill(p, db=a.db, do_generate=a.generate, gen_dir=a.gen_dir)
        print(f"\n=== fulfillment: {summarize(p)} ===")
        for _, x in _assets_of(p):
            f = x.get("_fulfillment") or {}
            if f.get("mode") == "retrieve":
                print(f"\n  query: {f['query']}")
                for h in (f.get("local") or [])[:3]:
                    print(f"    local {h['score']:.3f} [{h['aclass']}/{h['style']}] {h['name'][:42]}")
                for h in (f.get("stock") or [])[:2]:
                    print(f"    stock [{h['source']}] {h['width']}x{h['height']}")
                for k in ("local_error", "stock_error"):
                    if f.get(k): print(f"    !! {k}: {f[k]}")
            elif f.get("mode") == "generate" and f.get("result"):
                print(f"\n  generated → {f['result'].get('path') or f['result'].get('url','')[:70]}")
    if a.out:
        json.dump({"request": req, "plan": p, "meta": meta}, open(a.out, "w"),
                  ensure_ascii=False, indent=2)
        print(f"\nsaved → {a.out}")


if __name__ == "__main__":
    main()
