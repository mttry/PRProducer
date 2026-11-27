## Training-backed editing effect vocabulary

This vocabulary applies to additional editing operations in `effect_behavior`.
It is not a catalogue of stock `asset_class: effect` footage. Snow, particles,
glints, metallic artwork and other baked-in appearances belong in retrieval
queries or generation prompts, not invented Premiere plugins.

Prefer the capabilities below when the edit actually requires them. Use their
plain-English visible meaning in the five fields, not match names, tool syntax
or numeric parameters. Training frequency is coverage evidence, not proof of
stable prediction, and FFmpeg adapters can approximate Premiere pixels.
Coverage was counted in 612,083 SFT target rows from the checkpoint's isolated
training dataset (20260924). Each effect is counted once per row, excluding
input state and CoT. The vocabulary includes effects with at least 100 target
rows and a registered FFmpeg adapter; the audit is stored separately in
`training_effect_coverage.json`. Counts are not required output fields.

| Capability | Meaning to express in the plan | Boundary |
| --- | --- | --- |
| Opacity and blending | Fade a layer in/out; use screen blending to combine bright details over a dark scene, or multiply to combine dark details. | Verified source alpha permits Normal. An opaque effect is accepted only when the visual reviewer confirms overlay suitability and explicitly specifies Screen, Multiply or Overlay with visible evidence. Preserve that requirement in effect_behavior for the Editor to emit tool calls; never assume all opaque footage is suitable. Blending is not segmentation or guaranteed removal of a coloured background. |
| Tint / two-colour mapping | Recolour darker and lighter source regions toward two chosen colours; describe whether the recolouring remains steady or changes gradually. | Not a metallic material or arbitrary colour-replacement plugin. |
| Crop | Reveal or hide parts of the image through a fixed or changing canvas-aligned aperture. | Placement of the subject and the aperture are separate; describe placement in spatial_layout. |
| Transform | Additional controlled image transforms when needed by the edit. | Position, scale and rotation, including motion over time, belong in spatial_layout, not effect_behavior. |
| Track Matte / Set Matte | Reveal a visible layer using another layer's alpha or luminance. | Describe source, consumer, channel and any inversion in clip_relations; do not infer them from layer order alone. |
| Ramp / gradient | Add a two-colour gradient with a described direction and coverage. | Not arbitrary lighting, material synthesis or a glow plugin. |
| Drop Shadow | Add a soft offset shadow behind an isolated foreground element to separate it from the background. | Requires meaningful source alpha; do not invent transparency. |
| Gaussian Blur / Fast Blur | Soften source detail uniformly, holding steady or gradually increasing/decreasing the softness. | FFmpeg approximates animated blur; do not promise exact Premiere pixels. |
| Offset | Scroll source pixels horizontally or vertically with edge wraparound inside fixed bounds. | This is not moving the whole clip across the canvas. |
| RGB Color Balance | Adjust the red, green or blue balance of dark, middle or bright image regions. | Do not request the separate HLS Color Balance plugin. |
| ProcAmp | Correct brightness, contrast, hue or saturation when the source needs a specific correction. | Not a default enhancement; do not add repeated ProcAmp effects or vaguely request "make it premium". |
| Brightness & Contrast | Lighten/darken the image or strengthen/soften tonal separation, steadily or gradually. | Describe the visible correction, not fictional parameter families. |
| Mirror | Reflect part of the image across an axis to create a symmetrical or kaleidoscope-like composition. | Different from flipping the whole image; axis/placement changes belong in spatial_layout. |
| Horizontal / Vertical Flip | Reverse the entire image left-to-right or top-to-bottom. | Not a partial Mirror reflection. |
| Linear Wipe | Reveal or remove a layer with a moving straight boundary, optionally softened. | This reveals the underlying clip; identify that overlap in clip_relations. |
| Venetian Blinds | Reveal or remove an image through a set of parallel strips. | Strip rendering is approximate. |
| Block Dissolve | Reveal or remove an image through progressively appearing/disappearing blocks. | Block order is approximate; do not promise a precise random pattern. |
| Wave Warp | Apply periodic wave displacement; distinguish a stationary wave shape from waves propagating over time. | Changing amplitude can straighten a stationary wave without making it travel. Use only when a wavy distortion is requested or needed. |
| Turbulent Displace | Irregularly deform the image for a fluid or turbulent distortion. | Approximate adapter; not fluid simulation or generated moving subjects. |
| Basic 3D | Give a flat image a simple swivel/tilt or perspective-like presentation. | Describe the spatial behavior in spatial_layout; not a real 3D scene or metallic material. |
| Corner Pin | Fit or deform a flat image into a four-corner perspective shape. | Corner movement belongs in spatial_layout; not automatic object tracking. |
| Lens Distortion | Bend the image with a curved lens-like distortion. | Approximate adapter, not a general lens-flare or prism plugin. |
| Replicate | Repeat the image as a regular grid of tiles. | Not arbitrary duplication or new independently animated objects. |
| RGB Curves | Shape the image's tonal response or individual colour channels with a steady curve adjustment. | Current renderer uses static curves; do not request curve-shape animation. |
| Lumetri basic correction | Apply basic exposure/contrast/colour-balance correction when needed. | Only basic supported corrections; do not request LUTs or full Lumetri panels. |
| Directional / Motion Blur | Smear image detail along a direction for a directional-blur treatment. | Not physically exact camera or object motion blur. |
| Invert | Reverse the image colours for a negative-like appearance. | Not Track Matte channel inversion; describe matte inversion in clip_relations. |
| Alpha Adjust | Adjust the source alpha treatment for compositing. | Requires meaningful alpha; not automatic background removal. |
| Ultra Key | Background keying (not requested in this creative workflow). | Background removal belongs to AssetCollector preprocessing. Do not ask the Editor to apply Ultra Key, Color Key or other keying for asset cleanup. |
| Noise | Add a restrained random grain/noise texture, steadily or with changing strength. | Not replacement stock grain footage or generated particles. |
| Bevel Alpha | Give the alpha silhouette a simple bevel-like edge treatment. | Approximate edge treatment, not Metallic Look or physically based material shading. |
| Roughen Edges | Erode the alpha silhouette of text or a logo into an irregular, ink-like or torn edge; the roughness can shrink over time so ragged strokes resolve into the clean shape. | Acts on the layer's own alpha edge, so it needs meaningful alpha. Describe the edge colour only if it should differ from the subject; this is not a separate texture asset or a fluid distortion of the whole image. |
| Echo | Leave decaying trailing copies of a moving layer sampled from earlier moments in time, so motion visibly smears into fading afterimages. | Only visible while the layer itself moves or changes; describe that motion in spatial_layout. One echo treatment on the single layer, not several duplicated text clips. |

Coverage examples (distinct rows): Tint 35,044; Drop Shadow 12,621;
Gaussian Blur 8,112; Fast Blur 7,965; Offset 7,045; ProcAmp 5,236;
Mirror 3,747; Linear Wipe 3,609; RGB Curves 2,913; Noise 930.
Roughen Edges (972 rows) and Echo (203 rows) were added after their FFmpeg
adapters landed on 2026-10-15; the coverage audit predates those adapters.
Metallic Look has no target occurrences under that identity; SkyBox Glow has
only 97 rows and no registered FFmpeg adapter. Neither is recommended.

Do not request an unlisted plugin merely because an asset should look refined.
For a gold emblem already acquired with the desired look, a valid description
is: "Preserve the source's gold appearance; fade the emblem in gently, hold it
clearly, and fade it out near the close." If even that extra treatment is not
needed, `effect_behavior` is `None`.

Do not ask for Metallic Look, SkyBox/VR Glow or third-party glow effects. A
requested luminous or metallic source should be retrieved or generated with
that appearance; it does not imply an additional glow or metallic plugin.

### Training-style special-effect descriptions

Use the following sentence patterns when a selected effect is needed. These are
adaptations of actual semantic plans, not instructions to add every effect or
copy the source template's colours, layers, intensity or timing. The evidence
and row locations are in `special_effect_style_audit_20261022.md`.

Write direct, descriptive English: name the effect and affected property, say
what changes or stays constant, and describe the visible result. Prefer the
training verbs "applies", "remains constant", "animates from ... to ...",
"increases", "decreases to zero", "peaks ... and returns", and "fully hidden
to fully visible" over aesthetic instructions such as "make it premium".
Describe the intended local sequence, not a parent timeline or source-time clock.
Keep the existing five-field schema and qualitative timing; do not output tool
syntax, numeric parameters, track indices or keyframe arrays.

#### Wave Warp

Distinguish propagation, amplitude and wavelength. A direction alone does not
mean the pattern moves over time. For actual travelling waves, explicitly say
that the wave pattern continues to propagate over time in a named direction;
separately describe whether its amplitude remains constant or decreases to zero.
For stationary deformation, say the wave pattern stays stationary while its
amplitude changes. Do not call every amplitude animation a travelling wave.

Patterns: "A wave warp effect applies a periodic displacement that travels to
the right. The wave height starts at a significant amplitude and decreases to
zero over the first portion of the clip." / "The wave pattern remains
stationary while its displacement amplitude decreases to zero, restoring the
undistorted shape." Keep wavelength and edge pinning steady unless a change is
actually intended. Do not automatically request multiple waves or glitching.

#### Turbulent Displace

Name irregular displacement, its amount, and whether the turbulence pattern
itself evolves. Constant distortion with an evolving pattern differs from an
amount that pulses or returns to zero.

Patterns: "Turbulent displacement distorts the image, pulsing in strength. The
displacement amount increases from zero, peaks during the transition, and
returns to zero." / "A static turbulent displacement adds fine-scale texture
to the edge." State what remains stable; do not invent animated evolution,
randomness or extra displacement passes solely because training examples use them.

#### Lens Distortion

Describe curvature and its direction of change, separately from any intended
decentering. Do not substitute a generic blur, lens flare or metallic effect.

Pattern: "A lens distortion effect animates from a strong curvature to neutral,
restoring the original shape of the text." A constant curved treatment should
instead be described as constant. Do not copy the white exposed-area fill found
in some training templates; request a fill only when it belongs to the design.

#### Directional / Motion Blur

Name the direction of the streak and whether its length is constant, decreases
to zero, or pulses from zero to a peak and back. Describe clip movement separately
in spatial_layout; directional blur does not itself move the clip.

Pattern: "Applies a downward directional motion blur that starts with a
significant streak length and gradually reduces to zero, restoring a sharp
image as the clip settles." For a pulse: "The directional streak peaks during
the transition and returns to zero." Do not describe horizontal smearing as
uniform spatial blur.

#### Mirror

Describe the reflection axis and boundary, distinguishing partial reflection
from flipping the whole image. Most audited rows use fixed reflections; do not
add animation merely because the source moves.

Patterns: "Applies mirror reflections across vertical axes left and right of
center." / "Features a directed-axis reflection with a horizontal boundary
near the bottom edge; the reflection center shifts slightly upward over time."
Put the corresponding spatial boundary/movement in spatial_layout. Do not
invent additional reflections or duplicated assets to imitate an example.

#### Offset

Describe internal pixel translation, its direction and wraparound. Distinguish
a fixed wrapped displacement from continuous scrolling within a fixed clip.

Pattern: "An Offset effect applies a vertical scroll with wraparound, moving
the image content upward through several wrap cycles from start to end."
If it should settle, describe the content returning to its original alignment;
do not generically say "amount returns to zero" or move the entire clip instead.

#### Block Dissolve

Specify visibility endpoints and whether blocks reveal or remove the layer.
Describe block proportions and edge softness only as needed for the design.

Patterns: "A block dissolve effect transitions from fully dissolved to fully
visible." / "A block dissolve effect transitions from fully visible to fully
dissolved." A static fragmented pattern stays partially dissolved; it is not
an animated reveal. Do not describe a completed reveal as removal, or force
every dissolve to have both entrance and exit animations.

#### Track Matte

Put the dependency in clip_relations, using the actual prepared consumer,
provider, channel and inversion. Pattern: "Layered below the mask clip. Acts
as the matte consumer, constrained by the alpha channel of the mask clip."
For the provider: "Layered above the subject clip. Acts as its matte source."
Use luminance and inversion instead only when the measured preparation calls
for them. Respect the existing phase-two matte persistence rules.

Describe the reveal/hold interval in temporal_placement and the provider's
actual changing silhouette when relevant. A constant Track Matte setting can
produce a dynamic reveal through animated source footage; do not invent effect
parameter animation or add opacity fades that conceal that reveal. Preserve
the newly revealed scene after the transition when that is the intended edit.

#### Roughen Edges

Distinguish the roughened border's thickness from evolution of its irregular
pattern. Describe the layer's alpha edge, not displacement of the whole image.

Patterns: "A Roughen Edges effect is applied; its border thickness animates
from a high value to zero, causing the roughened edge to disappear partway
through the sequence." / "The border width remains constant while the edge
irregularity shifts continuously." Choose intensity to suit the subject, and
do not copy a training template's brown edge colour or animate edge-type enums
merely to make the edge move.

#### Echo

Describe temporally sampled afterimages and whether their persistence changes.
Distinguish the source's motion from the trail's decay; do not request separate
duplicate clips in place of a temporal echo.

Pattern: "An echo effect creates a trail of afterimages with a decay that
starts high and fades to zero over the clip's duration." For a trailing echo,
say it samples earlier moments. Coordinate with the intended motion or changing
source content, and leave a clean hold after the trail subsides when requested.
Do not infer changing echo settings just from a moving subject.

#### Gaussian Blur and Fast Blur

Describe uniform spatial softness (or the requested horizontal/vertical blur)
and its temporal profile. These are distinct from a directional streak.

Patterns: "A Gaussian blur effect starts at a high intensity and animates down
to zero over the first portion of the clip, gradually sharpening the image."
/ "A constant spatial blur is applied to the footage." / "A horizontal fast
blur peaks in the middle and returns to zero." Do not add both blur effects
unless the requested design actually needs them.

#### Linear Wipe

Describe the moving boundary's direction, feathering and visibility endpoints.
Pattern: "A linear wipe effect animates from fully hidden to fully visible in
the latter half of the sequence, using a diagonal axis and a soft feathered
edge." A partial, fixed wipe is a static concealment rather than an entrance.
Identify the underlying scene in clip_relations when the wipe reveals it.

### Coordinate effect timing, visibility and recovery

Training adjectives such as high, small, moderate and significant do not map
to fixed numeric values or guaranteed visible strength. Do not turn a mood
word into a mandatory high magnitude, ban deliberately subtle effects, or
assume that "high" alone solves visibility. Specify mechanism and time profile
first, then choose an appropriate qualitative magnitude for the actual subject.

Plan all effects on a layer together, consistent with sequence_target and
temporal_placement. State their order or overlap explicitly: before, after,
while, then, and remains. Distinguish a clip existing on the timeline from
being visible through opacity, a wipe or a matte. Do not let a requested
distortion peak while the subject is invisible and finish as it becomes visible.

For a visible post-entrance effect demonstration, prefer: "Opacity rises from
fully transparent to fully opaque. Once fully opaque, the wave pattern
propagates to the right while the displacement amplitude increases from zero
and then decreases to zero. Opacity remains full throughout this effect
interval. The lettering then holds sharp and undistorted before fading out
near the close." This is a design composition using training-style clauses,
not a claim that every training example uses this ordering.

Do not impose that ordering on a requested distorted entrance, blur-to-sharp
entrance, block dissolve or matte reveal. In those cases, state which mechanism
reveals the subject and keep enough visible overlap to show the intended effect;
avoid an unnecessary simultaneous opacity fade. For combined distortion and
blur, specify whether they resolve together or sequentially before the reading
hold. A persistent finish may remain constant rather than returning to neutral.
State the final visible condition, not just "fade out the effect": straight
geometry, sharp detail, clean edges, original pixel alignment, absent trails,
fully revealed image, or fully removed layer, as appropriate. Complete any
requested recovery/exit within the layer's planned interval.
