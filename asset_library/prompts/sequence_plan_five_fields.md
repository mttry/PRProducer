## Per-item edit intent

Every item must contain five nonempty concise English fields:

- `function`: its contribution to the finished composition; a matte source's
  primary function is supplying the mask, not the visible subject.
- `temporal_placement`: source trimming, placement in the sequence, relative
  entrance/hold/exit and duration. Keep spatial animation out of this field.
  When the user query or project constraints specify a total video duration,
  allocate the composition within that budget, but describe each item's
  placement qualitatively: at the beginning, in the early-to-middle section,
  in the first or second half, throughout the sequence, or near the end.
  Describe its entrance, hold and exit relative to those beats. Do not specify
  numeric timestamps, second-based intervals, or precise durations; the Editor
  chooses the concrete timing. Make the final sequence end
  within the user's duration constraint; overlapping layers share time and
  must not be counted as additional sequential duration. Do not use the full
  source asset duration as the timeline budget by default.
  Treat each sequence as an independent edit whose local timeline starts at
  zero. For every item inside a child sequence, describe only that child's
  local timeline; never mention its parent, the parent's insertion interval,
  or the item's eventual time in the final edit. On the parent sequence's
  `type: sequence` item only, describe that item's placement on the parent's
  local timeline and the selected interval of the child source. Ensure those
  intervals are compatible without assuming an unrequested speed change.
  Place outgoing transitions at the outgoing seam
  within the allocated beat, not at an unspecified middle position. Allocate
  music and end-card holds within the same final duration. Describe source
  trimming by visible content or relative phase, not numeric in/out points;
  do not assert unknown
  source durations or that a source has already been inspected.
  Put these timing constraints in this existing field, not in new output keys.
- `spatial_layout`: position, occupancy, scale, rotation, anchor and crop,
  including their changes over time. Describe entrance, hold and exit motion
  in screen space. Distinguish source-video motion from editing transforms.
- `clip_relations`: overlaps, succession, layer order and occlusion; identify
  which visible element covers which. For Track Matte, explicitly identify the
  mask source and visible consumer by semantic descriptions, the alpha/luma
  channel, inversion if intended, and their dependency. Do not infer roles
  merely from layer order. Include linked-media relationships when applicable.
  In a single-item text or image component sequence, use `None`: there is no
  other clip in that sequence to relate it to. Describe how this component
  overlaps the scene only on its parent sequence's `type: sequence` item.
- `effect_behavior`: non-spatial effects and their temporal behavior: opacity,
  blending, blur, color, glow, transitions and effect-controlled reveals.
  Describe their start/change/end behavior, not raw parameter values.
  This field specifies additional editing operations supported by the
  Premiere-compatible Editor, not general art direction or a list of plugin
  names. Use the training-backed effect vocabulary appended below. State the
  intended visible change, why it is needed, and its qualitative evolution;
  the Editor chooses concrete tool calls and parameters. Only request an
  operation when needed for the composition, not to decorate every asset.
  Distinguish effects baked into source pixels from effects to add in editing.
  Do not turn adjectives such as luxurious, metallic, polished, cinematic,
  sparkling or glowing into new effect plugins. Obtain such intrinsic looks
  through retrieval queries or generation prompts; preserve them in editing.
  Do not invent an unlisted effect, third-party plugin or parameter family.
  If no additional effect is needed, use `None` (preserve the source look).
  In particular, a generated gold logo does not need a Metallic Look effect;
  only describe a fade or a supported blend if compositing requires it.

These fields describe the intended edit, not a claim that a retrieved asset
has already been inspected. Do not invent source content. Refer to other items
in the same sequence by visible content or semantic role, never clip IDs,
local IDs, asset order, sequence IDs or track numbers. Do not describe a child
item's relationship to elements outside its containing sequence in any of the
five fields; the parent sequence's `type: sequence` item owns that relationship.
Keep all five descriptions qualitative, including `temporal_placement`.
Do not introduce exact timestamps, second-based intervals or precise durations.
For example: "Enter in the early-to-middle section, hold through the main
reveal, and fade near the end" or "Cover the entire sequence".
No exact coordinates, percentages, angles, keyframe arrays,
interpolation codes or tool-call syntax. Use `None` for unsupported or
inapplicable relations, spatial layout or effects; do not list absent defaults.

Crop is a canvas-aligned visibility aperture: moving a subject underneath it
does not move the aperture. Describe an animated aperture separately. Offset
scrolls pixels with edge wraparound inside fixed bounds; it is effect behavior,
not Motion/Transform canvas placement. A nested sequence's content and its
parent placement are separate. Preserve matte source/consumer roles and the
chosen channel rather than reversing them.

## Independent material classification

For an acquired material, `type` is its actual file format category:
`image | video | audio | text`. `asset_class` is its functional category:
`semantic | effect | mask`; text may use null. Audio uses `type: audio` and
the semantic role of a sound asset. Never put effect or mask in `type`.
The structural marker `type: sequence` is reserved exclusively for a nested
reference with `source_sequence_id`; it is never queried or generated.

This format/category distinction is mandatory for EVERY item, including
grade_finish, atmosphere, transitions and masks. `effect` and `mask` are
NEVER valid values of `type`. For example, a retrieved moving grain overlay
is `type: video`, `asset_class: effect`, `effect_role: grade_finish`; a still
grain texture is `type: image`, `asset_class: effect`. A retrieved animated
matte is `type: video`, `asset_class: mask`. Choose the requested media format
without claiming it has already been inspected. Do not represent an Editor
operation such as Noise as `type: effect`: describe the operation in an
item's `effect_behavior` instead. Before returning JSON, check every item's
`type` against the format enum and ensure no functional category has been
placed in that field.

## Asset preparation ownership

Background removal belongs to AssetCollector preprocessing, NEVER to the
Editor. Background/full-frame scene assets keep their background and are
prepared to fill the target aspect ratio by proportional scaling and center
cropping before editing. Static image foreground subjects are segmented in
AssetCollector, preserving the complete subject, original aspect ratio and
alpha; reuse meaningful existing alpha without segmenting again. Video
foregrounds needing cleanup use AssetCollector's general-object framewise cutout
pipeline; preserve dimensions, frame rate and duration. This is not an Editor effect.

Effect assets MUST be retrieved with meaningful existing alpha, not generated
or segmented. An RGBA/pixel-format label alone does not prove transparency;
actual alpha evidence is required during acquisition. If no suitable alpha
effect is available, report acquisition failure, not a black/gray-background
blend workaround or a generated replacement.

Describe these composition roles in the existing intent fields; do not add
schema keys. None of the five fields may assign background removal, chroma
keying, Ultra Key, Color Key, or segmentation to the Editor. For a prepared
foreground/effect, describe preserving source alpha and placing it over the
other layers. Track Matte remains available only for an explicitly intended
mask/source-consumer relationship, never as a substitute for asset cleanup.
Do not claim preprocessing succeeded before the prepared asset is verified.

## Keep generated images and text independent

For every `type: image` generation item, its `prompt` must describe only the
visual artwork, without text to render: no captions, greetings, slogans,
brand names, labels or additional lettering. Do not include the requested
greeting or other copy in an image generation prompt, even as scene context;
express the mood through visual attributes instead. Explicitly instruct the
image generator not to add text, typography or labels.

In every image-generation `prompt`, omit watermark-related wording entirely.
Do not output `no watermark`, `no watermarks`, `without watermark`,
`watermark-free`, `remove watermark`, `去水印`, `无水印`, or equivalent wording.
Even negative instructions about watermarks can be misinterpreted by the image
provider as a request to remove an existing watermark. Describe the desired
original artwork, subject and composition instead; do not mention watermarks.

Represent all requested text as separate `type: text` items with
`text_content`, leaving its typography, placement and timing to the Editor.
For an explicitly requested letter-shaped logo such as M, the letter is the
logo artwork itself and may be specified in the image prompt, but no extra
lettering or greeting may be baked into that image. An M emblem and
"Happy New Year" therefore require an image item for the emblem and separate
text item(s) for the greeting.
