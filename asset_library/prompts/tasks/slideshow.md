<!-- Task module: slideshow — several scenes, each revealed through its own shaped hand-off. -->

<!-- slot: composition -->
## Composition (slideshow task)

This request is a sequence of scenes shown one after another. Plan:

- One full-frame item per scene, in the order the request lists them:
  `composition_role: background`, `asset_class: semantic`, retrieved with `query`
  (`type: image` for photographs or stills, `type: video` for footage). The first
  scene has the lowest asset_order.
- One mask per hand-off: N scenes need exactly N-1 masks. Each mask reveals the
  scene that ENTERS at that hand-off, so every scene except the first is the
  matte_target of exactly one mask. Plan a separate mask item for every hand-off,
  even when the request wants the same style each time.
- Exactly one background music item with `usage_scope: global`.

Optional: one short text line only when the request asks for words on screen, and
at most one decorative effect. No grade finish or effect quota applies here.

The effect_role `transition` names an opaque light flash, leak or flare laid over a
cut. It is NOT how a shaped hand-off is made: ink, liquid, brush, circle, smoke or
geometric hand-offs are made by a mask revealing the entering scene.

<!-- slot: masks -->
## The hand-off masks
Each mask is the matte that reveals the scene entering at its hand-off. Every mask
MUST carry "matte_target": <asset_order of that entering scene>; no two masks share
a target, and the first scene is never a target. Only masks carry matte_target.
Retrieve each with `query`, `type: video`, `composition_role: effect`,
`asset_class: mask`.
Write each query as a full-frame transition matte in plain shape words, for example
"brush stroke wipe transition matte full frame black and white". Name the shape the
request implies (ink, liquid, brush stroke, circle, smoke, watercolor, geometric
bars) and say it covers the whole frame by its end. Leave out colours and subjects;
black-and-white footage without alpha is fully usable as a luminance matte.

<!-- slot: phase-two -->
Slideshow timing and stacking. Scenes appear in inventory order. Each entering
scene starts while the previous scene is still on screen, is stacked above it, and
continues after its hand-off; its mask starts together with it, sits directly above
it, and runs only for that hand-off. A scene may end once the next scene has fully
replaced it. Give every scene a comparable hold time and spread the hand-offs
evenly across the edit; keep timing qualitative.
