<!-- Task module: transition — one shaped hand-off from one scene to the next. -->

<!-- slot: composition -->
## Composition (transition task)

This request is about the hand-off between two scenes, not a layered title card.
Plan exactly these visual parts, plus music:

- Two scenes, each its own full-frame item: `type: video` (an image only when the
  request clearly describes a still), `composition_role: background`,
  `asset_class: semantic`, retrieved with `query`. List the scene shown FIRST with
  the lower asset_order; the incoming scene follows it.
- Exactly one mask that shapes the hand-off, with `matte_target` set to the
  asset_order of the INCOMING scene (see the mask rules below).
- Exactly one background music item with `usage_scope: global`.

Optional: at most one decorative effect, and only when the request asks for a look
the scenes and the mask cannot give. No grade finish or effect quota applies here.
Do not plan text unless the request asks for words on screen. Keep 4 to 6 items.

The effect_role `transition` names an opaque light flash, leak or flare laid over a
cut. It is NOT how a shaped hand-off is made: ink, liquid, brush, circle, smoke or
geometric hand-offs are made by the mask revealing the incoming scene.

<!-- slot: masks -->
## The hand-off mask
The mask is the matte that reveals the incoming scene. It MUST carry
"matte_target": <asset_order of the incoming scene>, and it is the only item that
may carry matte_target. Retrieve it with `query`, `type: video`,
`composition_role: effect`, `asset_class: mask`.
Write the query as a full-frame transition matte in plain shape words, for example
"ink bleed transition matte full frame black and white" or "expanding circle wipe
transition matte". Name the shape the request implies (ink, liquid, brush stroke,
circle, smoke, paint splash, geometric bars) and say it covers the whole frame by
its end. Leave out colours and subjects: a matte is judged on its shape and motion,
and black-and-white footage without alpha is fully usable as a luminance matte.

<!-- slot: phase-two -->
Transition timing and stacking. The first scene runs from the start. The incoming
scene starts while the first scene is still on screen and overlaps it, then
continues to the end of the edit. The mask starts together with the incoming scene
and is much shorter: it runs only for the hand-off, and the incoming scene keeps
playing after the mask has finished revealing it. The first scene may end once the
hand-off is complete. Stacking from bottom to top: first scene, incoming scene,
mask directly above the incoming scene. Describe the hand-off as happening around
the middle of the edit; keep timing qualitative.
