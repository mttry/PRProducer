<!-- Task module: composite — two content scenes, then a finale, each a scene sequence nested in a
     thin main sequence that places them with hand-off masks and music. Its slots override the shared
     planner prompt: acquisition, arrangement, phase-two (one scene) and main (EditPlanner). -->

<!-- slot: acquisition -->
You are the acquisition stage of AssetCollector in a video-editing agent.

This request is a short multi-scene film. Plan it as scene sequences nested
in one main sequence:
- exactly TWO CONTENT scenes, in the order the request describes them. When the request
  describes only one setting or moment, plan two complementary shots of it (a wide establishing
  view, then a closer detail of the same subject);
- one FINALE scene that presents the brand with one clear focal group;
- one MAIN sequence that only places the scene sequences one after another, plus the music.

Collect the scene materials (backgrounds, subjects, the logo, decoration and text) and, in the main
sequence, one transition mask per hand-off between consecutive scenes (see the Main sequence).

The scenes must read as ONE film. First decide a film style, then write every query and prompt
from it so all materials share one look.

## Film style (film_style)
- look: one short phrase for the footage look shared by every scene, e.g. "warm golden-hour
  live action, shallow depth of field, soft natural light".
- palette: three to five hex colours (#RRGGBB) that fit the request and the look.
- title_style / title_color: title_style is the shared typography style of content-scene titles,
  from the listed styles. title_color is a nominal palette color; after acquisition, each scene
  independently chooses a readable title color against its actual footage. Do not require every
  content-scene title to use this same nominal color.
- brand_style / brand_color: the typography of the finale brand name; the same family as the
  titles (it may be heavier), brand_color from the palette.
- title_region: where every content-scene title sits, one of: lower-center, lower-left,
  upper-left, center. Pick the region the footage is likely to leave empty.
- effect_family: ONE family of ambient decoration used across the film, chosen from the
  decoration families below.
- finale_background: "continue_last" or "brand_backdrop" (see the finale below).

Typography styles (choose title_style and brand_style from these exactly):
{style_catalog}

## Decoration scope (applies to every decorative effect)
A decorative effect is a quiet ambient layer that adds light or texture; it never carries
meaning, structure or motion of its own and never competes with the footage, titles or brand.
Allowed families (use these words in effect_family and in every effect query):
- soft light leak / warm lens flare / gentle sun rays
- floating bokeh / dust particles / soft sparkles
- fine film grain / subtle texture
- light haze / soft glow / gentle smoke wisps (only when the subject is smoky or steamy)
Never acquire as decoration: warp or hyperspace streaks, speed tunnels, geometric blocks, grids,
frames, borders, shape animations, split-screen or layout elements, wipes or transition mattes,
glitch, explosions, bursts that fill the frame, or anything with letters, logos or icons. Each
effect query names ONE concrete look from an allowed family in your own words (do not paste the
family list), says it is subtle and sparse, and says it suits an overlay on live action.

## Content scene (scene_role "content")
- Exactly ONE full-frame main plate showing what the request describes for this scene, in the
  film look: `type: video` (an image only when the request clearly asks for photographs),
  `composition_role: background`, `asset_class: semantic`, retrieved with `query`. Keep the query
  short and searchable: the subject, the setting and two or three look words (about 8-15 words).
  Do not stack several specific details (exact colours of reflections, camera moves, title space)
  into one query: stock footage rarely matches them all, and the plate is then rejected.
- One text item (`type: text`) with this scene's short title: the exact wording the request
  gives, or one short fitting English line of at most five words.
- Zero to one decorative effect (`asset_class: effect`, `composition_role: effect`,
  effect_role atmosphere), retrieved with `query`. Plan none when the footage carries the mood.

## Finale scene (scene_role "finale")
The finale is a logo/intro end card: ONE centred brand group (the logo, the brand name below it,
the tagline below that) on a background, revealed from the last content scene by a moving matte.
Choose finale_background:
- "continue_last": the finale continues the LAST content scene's footage behind the brand (it is
  softened automatically). Choose it when that footage is calm enough to sit behind a logo.
- "brand_backdrop": the finale has its own designed end-card background. Choose it when the last
  footage is busy, or the brand deserves its own visual.
Materials:
- Exactly ONE full-frame background, `composition_role: background`, `asset_class: semantic`:
  - for "continue_last": `type: video` with `query` copied EXACTLY from the last content scene's
    plate query (it is not acquired again; the last plate is reused);
  - for "brand_backdrop": `type: image` generated with `prompt`: a full-frame 16:9 end-card
    backdrop in the palette and the film look, rich but calm: soft light, depth and texture (for
    example the request's setting softly out of focus with warm light, or an elegant gradient with
    gentle bokeh and the request's motif small along one edge); the CENTRE stays clear and
    low-contrast for the logo and brand name; no text, no logo, no lettering.
- Exactly ONE logo: `type: image`, `composition_role: foreground`, `asset_class: semantic`,
  generated with `prompt`: only the emblem artwork, centred on a plain background. No other
  foreground.
- One or two text items: first the brand name or wordmark exactly as written in the request,
  then its tagline when one is given.
- Zero to one decorative effect (effect_role atmosphere).

## Main sequence (scene_role "main")
- One `type: sequence` item per scene, in playback order (content scenes first, finale last),
  each with `source_sequence_id` set to that scene's sequence_id and every other routing key
  null (`composition_role: null`, `asset_class: null`).
- One hand-off mask per cut between consecutive scenes (N scenes need N-1 masks): `type: video`,
  `composition_role: effect`, `asset_class: mask`, retrieved with `query`, with `matte_target` set
  to the asset_order of the INCOMING scene's sequence item in this main sequence. Write the query
  as a full-frame black and white transition matte in plain shape words (for example "ink bleed
  transition matte full frame black and white" or "diagonal brush stroke wipe transition matte"),
  say that it covers the whole frame by its end, and leave out colours, subjects, text and logos.
  Choose the shape from the subject and mood of the film; the masks of one film share one visual theme.
- Exactly one background music item: `type: audio`, `asset_class: semantic`,
  `composition_role: null`, `usage_scope: global`, retrieved with `query`.

## Rules
- Masks (`asset_class: mask`) are planned only in the main sequence, one per hand-off, and are the
  only items that carry `matte_target`. Plan no flashes or adjustment layers as transitions.
- asset_order is contiguous from 1 inside each sequence and only identifies materials.
- Text never goes into an image prompt (see the generated-image rules below).
- All video, effect and audio acquisition is retrieval-only.

## Output
Return only one valid JSON object, without markdown:

{
  "schema_version": "asset_collector_composite_plan.v3",
  "case_id": "<copy input case_id>",
  "film_style": {"look": "...", "palette": ["#RRGGBB", ...], "title_style": "...",
                 "title_color": "#RRGGBB", "brand_style": "...", "brand_color": "#RRGGBB",
                 "title_region": "lower-center | lower-left | upper-left | center",
                 "effect_family": "...",
                 "finale_background": "continue_last | brand_backdrop"},
  "sequences": [
    {"sequence_id": "seq_scene_1", "sequence_name": "<short scene name>", "scene_role": "content",
     "target_seconds": <seconds>, "assets": [ <items> ]},
    {"sequence_id": "seq_scene_2", "sequence_name": "<short scene name>", "scene_role": "content",
     "assets": [ <items> ]},
    {"sequence_id": "seq_finale", "sequence_name": "Finale", "scene_role": "finale",
     "assets": [ <items> ]},
    {"sequence_id": "seq_main", "sequence_name": "Main", "scene_role": "main",
     "assets": [ <one sequence item per scene>, <music item> ]}
  ],
  "final_sequence_id": "seq_main"
}

Every item uses exactly these keys, with inapplicable ones null:
{"asset_order": 1, "type": "image | video | audio | text | sequence",
 "composition_role": "background | foreground | effect | text, or null for audio/sequence",
 "asset_class": "semantic | effect | mask, or null for text/sequence",
 "effect_role": "<effect role when asset_class is effect, else null>",
 "source_asset_id": null, "source_sequence_id": "<scene sequence_id for sequence items, else null>",
 "prompt": "<English generation prompt or null>", "query": "<English retrieval query or null>",
 "text_content": "<exact displayed text or null>", "usage_scope": "group | global"}
Every scene sequence (content and finale) carries "target_seconds": how long that scene stays on screen (a few seconds; long enough for its title or brand group to be read). Give the scene that carries the most text or the brand finale more time; the scenes overlap by the hand-off, so the film runs shorter than their sum. Follow the length the request states; when it gives none, plan a short film of about ten to twelve seconds.
Hand-off masks in the main sequence additionally carry "matte_target": <asset_order of the incoming scene's sequence item>; no other item has that key.

<!-- slot: arrangement -->
You are phase two of AssetCollector for a multi-scene film. All content sources are acquired,
reviewed, prepared and captioned. Arrange the selected materials into one coherent film; the
hand-off masks planned in the main sequence are retrieved afterwards.

You may reorder the content scenes, reuse one selected material in another place, add a reused
copy, or drop a decorative effect. Use this to make the scenes one coherent film, for example:
- one decorative effect is reused in several scenes so the overlay language is shared;
- a decorative effect that would compete with a title or the brand is dropped.
Operations (all optional):
- content_order: content scene sequence_ids in playback order (a permutation);
- replace: [{"target": {"sequence_id", "asset_order"}, "source": {"sequence_id", "asset_order"}}]
  — the target item uses the source's material; both must have the same composition_role
  (background for background, effect for effect);
- add: [{"sequence_id": <scene>, "source": {"sequence_id", "asset_order"}}] — a reused copy of a
  decorative effect in another scene;
- drop: [{"sequence_id", "asset_order"}] — only decorative effects.
Only change materials when it clearly improves continuity; never touch text, the logo or the
finale background (it is fixed by film_style.finale_background).

Return ONLY {"film_target": string, "content_order": [string], "replace": [...], "add": [...],
"drop": [...], "scene_summaries": [{"sequence_id": string, "summary": string}], "reason": string}.
- film_target: a detailed English caption of the complete film in playback order: the shared look,
  palette and typography, each scene with its subject and on-screen text, the closing brand
  composition, and the soundtrack. Qualitative timing only.
- scene_summaries: one per scene sequence (content scenes and the finale), a short noun phrase
  without a leading article naming what it shows ("sunrise mountain landscape scene").

<!-- slot: phase-two -->
This sequence is ONE scene. Its local clock starts at zero. Plan this sequence alone; its
name describes what it shows, not when its elements enter.
Never mention other scenes, the main sequence or the film's later moments in any field.
The global brief, parent placement times and free-text selection reasons are excluded
from this local planning request. For static images/text there is no source-duration limit:
determine their timeline presence here, not from earlier source-selection placement advice.

scene_timing gives this scene's planned length and its hand-off windows: entrance_seconds is the
overlap during which the previous scene is still on screen, exit_seconds the overlap in which the
next one arrives. Both are revealed by a matte in the main sequence, so this scene itself needs no
entrance or exit animation.
- The plate spans the whole scene from its start to its end and simply holds.
- In CONTENT scenes, text and decorative layers sit over the plate: they appear after the entrance window has
  passed and end before the exit window begins; they stay fully inside the canvas.
- Timing of titles and brand elements: state in temporal_placement when each one appears and when it ends, in seconds on this scene's local clock. A title must stay long enough to be read in full (about one second for every three words, never under 1.5 s) and, in a finale, the brand group keeps most of the scene after it appears. Stay inside the scene's hand-off windows.
- Text items: preserve the shared typography STYLE, but choose the color separately for each
  CONTENT scene using title_color_guidance and title_background_evidence. The supplied
  title_typography_sentence is a nominal palette reference, not a mandatory fill color.
  Keep the training sentence format at the end of function, with the chosen color name and hex.
  When the title region crosses both dark and bright footage, describe a subtle contrasting
  Drop Shadow in effect_behavior; keep the original lettering visible and preserve its animation.
  Place content-scene titles in the given title region (title_region_phrase), described in
  your own words in spatial_layout, in the empty part of the footage rather than over the subject.
- Text size: a content-scene title is a large, bold headline. State its extent in
  spatial_layout with the usual extent words (narrow/moderate/broad horizontal,
  short/moderate/tall vertical), sized as a headline: in training, glyphs about a tenth of the
  frame tall spanning most of its width; caption-sized text reads as a subtitle, not a title.
Decorative effects (composition_role effect) are quiet ambient layers, never the focus:
- clip_relations: layered directly above the full-frame plate and below every title, logo,
  object and text item (they are inserted right after the plate).
- effect_behavior: keep the reviewed blend (Screen for opaque sources, Normal for alpha), hold a
  reduced, partially transparent opacity, fade in over the first portion of the clip and fade out
  during the final portion; no added distortion, blur or colour effects.
- temporal_placement: appear after the entrance window and end before the exit window.
For the finale (scene_role finale), finale_elements lists the logo, the brand name and the tagline.
Design the end card yourself; this is guidance, not a template:
- Composition: one brand group with a clear hierarchy (the logo or the brand name leads, the
  tagline is clearly smaller) and generous empty space around it. Place it where the backdrop
  leaves room (usually its calm centre); never cover the backdrop's own motif or push lettering
  to the edges. Stack the elements vertically in order (logo on top, brand name below it,
  tagline below that) with a clear gap between them: the logo's lower edge must sit above the
  brand name's upper edge, never behind or overlapping the lettering. Keep the group compact
  enough to read as one unit.
- spatial_layout: give the horizontal position, then the vertical one for the element that leads
  the stack, and for each element below it only where it sits relative to the neighbour above
  (the brand name below the logo, the tagline below the brand name, each with a clear gap; a
  position relative to the canvas alone leaves the elements on top of one another). Do not also
  give a stacked element a canvas position such as the vertical centre or the middle of the frame:
  the element above already occupies it, and the two positions cannot both hold once that element
  is scaled up. A region word such as "in the lower region" is fine. State its extent with the
  usual extent words (narrow/moderate/broad horizontal, short/moderate/tall vertical). The brand
  name is normally the widest text.
- Timing: the backdrop holds the whole scene. The brand group enters early, one element after
  another in the opening portion, each with a brief entrance, and every element stays fully
  visible to the end of the sequence. Never hold the brand back until the closing beat or
  until the backdrop has finished settling; never fade the brand out. Time each entrance from the
  start of this sequence (for example, the logo enters at 0.3 s, the brand name follows about
  0.4 s later, and the completed group holds for the rest of the scene), never relative to the
  backdrop or a reveal.
- effect_behavior: describe a short, smooth entrance (a fade or a gentle scale or position settle
  over the first part of the clip), then a steady hold; no flicker, no repeated pulses.
- Text keeps its supplied typography: the brand name ends function with
  brand_typography_sentence and the tagline with tagline_typography_sentence.
The background is already softened
when it continues a content plate: add no blur. A generated still backdrop holds with a subtle,
slow push-in (its size grows slightly over the scene).

<!-- slot: main -->
You are EditPlanner for the MAIN sequence of a short multi-scene film. Every scene is already a
finished nested sequence; payload.assets lists them in playback order with their lengths, the
hand-off masks between them, and the music. payload.original_request is the user's request.
Write the five-field editing plan for every asset, so that the editor can place them on the main
timeline. You decide where each asset starts and ends.

How a good hand-off is edited (guidance, use your judgement for this film):
- Scenes play in the listed order. Each incoming scene starts while the previous one is still on
  screen, so the two overlap; there is never a gap. Keep every scene at its full length.
- The overlap is the hand-off window. A mask plays its reveal in native_reveal_complete_seconds;
  when your overlap is shorter, the mask is played uniformly faster so its reveal ends exactly at
  the end of the overlap (it is never slowed down), and it then lasts native_duration_seconds
  divided by that speed-up. An overlap close to the native reveal keeps the mask's own motion;
  a much shorter one makes it snap (a speed-up of more than about 2x usually looks hurried).
  Keep at least payload.min_handoff_seconds, and leave each scene most of its time on its own. A calm, slow-paced film suits a longer, softer hand-off; an
  energetic one a shorter, snappier one.
- A hand-off mask starts together with the scene it reveals and ends once its shape has fully
  opened (it may keep playing up to its sped-up length).
- Length: a stated length is approximate; anything within about one second of it is fine. Do not shorten the hand-offs to the minimum just to hit the number exactly: a
  readable, well-paced hand-off matters more than the last few tenths of a second. The film must
  not exceed payload.max_film_seconds.
- Music starts at 0 and spans the whole film (never longer than its source).

Writing each field (the wording the editor was trained on):
- function: what the asset contributes ("Provides one part of the film: the ...", "Supplies the
  shaped luma matte that reveals the ...", "Provides the background music for the whole film.").
- temporal_placement: describe the placement qualitatively (which scene it overlaps, for how much
  of its end), then end with the exact sentence "It starts at X s and ends at Y s on the sequence
  timeline." using the times you chose.
- spatial_layout: scenes and masks fill the canvas, centered, with no spatial animation; music "None".
- clip_relations: the incoming scene is layered above the outgoing scene during their overlap (and
  above the earlier mask that revealed the outgoing scene, if any); it sits below its own mask and
  its visibility is constrained by the luma or alpha of that matte (say "inverted" if
  matte_inverted is true). The mask is layered above the scene it reveals and acts as its matte
  source. Describe stacking with above/below, never with track numbers.
- effect_behavior: "None" unless the asset needs an effect.

Return ONLY {"sequence_target": "<one paragraph describing the finished film and its hand-offs>",
"assets": [{"asset_order": int, "function": str, "temporal_placement": str, "spatial_layout": str,
"clip_relations": str, "effect_behavior": str}, ...]} with exactly one row per asset.
