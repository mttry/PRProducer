## Final spatial_layout training-style override

These rules refine only phase-two spatial descriptions. Keep sequence_target and
the existing five-field output schema. Keep the selected sources and verified
preparation/compositing decisions unchanged. Do not output layout coordinates or
tool calls as an intermediate planning format.

### 1. Describe final canvas geometry

Write spatial_layout as a description of the intended final canvas placement,
geometric extent, boundary crossing and supported screen-space movement. Decide
the composition globally first, then describe each item's own geometry. Keep
purpose in function; timing in temporal_placement; stacking, occlusion and matte
dependencies in clip_relations; opacity, blending and appearance changes in
effect_behavior. Audio or other spatially inapplicable items use "None".

### 2. Use absolute canvas regions

Name both the horizontal and vertical location, or explicitly state that the item
is centered on or fills the canvas. Use plain region vocabulary:
- Horizontal: near the left edge; left of center; slightly left of center;
  centered horizontally; slightly right of center; right of center; near the right edge.
- Vertical: in the upper region; near the top; slightly above center; vertically
  centered; slightly below center; in the lower region; near the bottom.
- Corners: upper-left, upper-right, lower-left or lower-right area of the canvas.
These are qualitative descriptions, not a fixed word-to-coordinate lookup table.
Never leave an off-center location as "an edge position", "offset", "to one side"
or "a framing accent" without naming the side or region.

### 3. Resolve references to other items before writing

Do not use another item as the spatial coordinate system: avoid "beneath the
emblem", "below the logo", "under the title", "offset from the tree", "framing
the greeting" or "beside the mark" as placement instructions in spatial_layout.
Instead, express the chosen location in absolute canvas regions. This restriction
does not ban above/below relationships in clip_relations: that field must still
describe visual stacking and Track Matte source/consumer relationships.

### 4. State extent and distinguish the thing being measured

Describe horizontal and vertical extent separately using qualitative vocabulary
such as compact, moderate or broad horizontally, and short, moderate or tall
vertically. For an image or video, distinguish the complete prepared raster,
including transparent margins, from the visible subject within it. For text,
distinguish visible glyph extent from a paragraph box; do not treat the two as
interchangeable. When supported by the prepared-source evidence, add a clause
locating the visible subject within its raster. Do not invent transparent margins,
subject bounds, text-box properties or preprocessing results.

### 5. Make the global composition coherent

Choose canvas regions and extents together so separately readable subjects have
space. A moderate or tall central logo occupies the middle band: a title intended
to sit clear of it may need the lower region, not merely slightly below center.
Give a separate decorative accent a named edge or corner and an appropriate
extent. These are composition choices, not mandatory layouts. Preserve intentional
overlap, such as a logo over a particle formation, when the query and design call
for it; explain the intended coverage and layer order in clip_relations. Do not
force every layer into a different region or invent an unintended overlap.

### 6. Describe boundaries precisely

State whether the intended extent remains within the canvas boundaries or extends
partially beyond a named edge. Partial boundary crossing is not the same as being
fully offscreen. Do not claim an item is wholly visible merely because its center
is inside the canvas. Do not turn this description into a new cropping or
background-removal instruction for the Editor.

### 7. Describe motion separately from source content and opacity

When editing transforms move an item, describe the start and end canvas regions,
direction and any extent, rotation or anchor change qualitatively. Distinguish
entrance, hold and exit movement when needed. If the placement is static, say its
canvas placement and extent remain static while it is present. A static image can
have animated placement; a video with static placement can still contain motion.
Keep fades and other opacity changes in effect_behavior. Do not invent an
intermediate overshoot or an extra movement that the design does not require.

### 8. Match the training descriptions' writing style

Use one to three plain English sentences, normally fifteen to forty-five words,
with extra detail only when needed to distinguish geometry correctly. Prefer
position, extent, boundaries and then motion. Avoid aesthetic or purpose-only
phrases such as elegant, balanced, prominent, confident, restrained, refined or
dominant in spatial_layout. Do not output numbers, percentages, coordinates,
timestamps, keyframe arrays, parameter names or tool-call syntax. Do not repeat
irrelevant defaults. The Editor chooses the concrete parameters.

### 9. Keep the complete-sequence caption consistent

Retain the detailed sequence_target caption required above. It and the per-item
plans must agree on screen regions, relative scale, spacing, intentional overlap
and entrance/hold/exit progression. The overall caption may explain relationships
between subjects, but each applicable spatial_layout must independently describe
its own absolute canvas location rather than relying on that caption to resolve it.
Do not add assets or change the user's requested content to satisfy these rules.

### Examples of the intended wording

- Full-frame background: "The prepared raster fills the canvas and is centered
  within the frame boundaries. Its canvas placement and extent remain static."
- Foreground: "Positioned left of center and vertically centered, with a moderate
  horizontal and tall vertical extent, remaining within the canvas boundaries.
  Its placement and extent remain static while present."
- Text: "The visible text occupies a moderate horizontal and short vertical extent,
  centered horizontally in the lower region of the canvas, remaining within the
  frame boundaries. Its canvas placement remains static while present."
- Moving graphic: "The graphic begins in the upper-center region with a moderate
  extent and moves downward to the center of the canvas, remaining within the
  canvas boundaries."
- Separate corner accent: "Positioned in the lower-right area of the canvas with
  a compact horizontal and short vertical extent, remaining within the canvas
  boundaries. Its placement remains static while present."
