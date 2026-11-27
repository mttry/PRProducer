<!-- Task module: intro / logo show. Unlisted slots keep the core defaults:
     the composition and effect-role sections of sequence_plan_single_sequence.md.
     2026-10-23: the opening background reveal and the Linear Wipe text entrance
     follow the commonest training forms: a full-frame consumer under a matte
     (image/video consumers are almost always full frame), and Linear Wipe keyed
     from fully hidden to fully visible. -->

<!-- slot: masks -->
## Opening background reveal
When the inventory has a full-frame background (`composition_role: background`),
plan exactly ONE mask that reveals that background at the opening of the intro.
Its "matte_target" is the asset_order of that background; with several backgrounds,
target the one shown first. Retrieve it with `query`, `type: video`,
`composition_role: effect`, `asset_class: mask`. Write the query as a full-frame
transition matte in plain shape words, for example "ink bleed transition matte full
frame black and white" or "expanding circle wipe transition matte". Pick the shape
that suits the request's mood (ink, smoke, brush stroke, liquid, circle, light
leak burn, geometric bars) and say it covers the whole frame by its end. Leave out
colours and subjects: a matte is judged on its shape and motion, and black-and-white
footage without alpha is fully usable as a luminance matte.
Do not plan masks for logos, titles, emblems or other foreground items: their
entrances are planned during editing. Put matte_target on no other item. Asset
cleanup is never a reason for a mask: cutting a subject from its background is
AssetCollector preprocessing, not a matte. Without a full-frame background, plan
no mask.

<!-- slot: phase-two -->
Intro opening and text entrances.
The full-frame background starts at the beginning and runs to the end. Its mask
starts together with it, sits directly above it and runs only for the opening
reveal; the background stays fully visible after the mask has finished revealing
it. Let the logo and other foreground items enter after the background reveal is
under way, so the reveal is visible rather than covered.
Every text item enters with a Linear Wipe on its own clip, written in the training
plans' words in effect_behavior, for example: "A horizontal linear wipe effect with
a soft feathered edge controls the clip's visibility. The clip begins fully hidden,
then the wipe completion decreases over time to fully reveal the text, which
remains visible until the end of the sequence." Name the wipe axis (horizontal,
vertical or diagonal) and whether the edge is hard or softly feathered; a text
item may add a gentle opacity fade, but the Linear Wipe is its entrance. Keep the
text's other behaviour qualitative and do not add a second reveal mechanism.
