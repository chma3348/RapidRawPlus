# Sky Replace

Replacing a sky is not pasting one. Two things have to happen or the result
reads as fake, and both are in `src-tauri/src/sky_replace.rs`:

1. **Un-mix the old sky out of soft edges.** Along a branch, a wire or a
   strand of hair a pixel is part sky: `I = a·B + (1-a)·F`. Solving for `F`
   removes the old sky's colour from those edges. Without it every twig
   keeps a bright halo of the sky you just deleted, which is the classic
   give-away of a pasted sky.
2. **Relight the foreground.** A landscape lit by white overcast does not
   belong under an orange sunset. The foreground is shifted toward the new
   sky's colour, strongest near the horizon, and a little of the new sky is
   mixed in there as atmospheric haze: only on what is far off (nearly the
   old sky's colour, nearly without contrast), and never brighter than the
   old sky was, or a sunset's light would drown a dim sea.

## How it fits together

| part | what it does |
|---|---|
| `scene_masks.rs` `sky_mask_scene`, `sky_refine` | finds the sky. The scene model gets the photo **as it is shown**, the right way up, in one look (stretched to its square input). Its answer is only a rough outline; the edges come from colour: what the sky looks like here, what stands before it, and how much of each a pixel is |
| `sky_light.rs` | what light a colour on screen stands for (`Medium`), so relighting is done in the photo's own light. For a RAW the engine renders a colour chart inside the photo and it is read back, so nothing models the camera profile |
| `sky_replace.rs` | places the plate, un-mixes the edges, relights. Works on the picture as seen |
| `sky_commands.rs` | the panel's session: the photo at three sizes (drag, screen, full), the sky found, the brush strokes |
| `color_engine/patches.rs`, `image_loader.rs` | put the patch on the photo, in either engine |
| `SkyPanel.tsx` | the panel. It follows the edit's own sky: undo, delete or another photo changes what is chosen |

Rules the outline follows, each from a photo that went wrong:

- In a tree, a patch of sky colour is a gap, however far in. But only above
  the horizon round it: below, it is the sea or a hill.
- Before a pale sky, what the model is sure is a person, a vehicle, a seat
  or an animal is left alone: a white hat looks just like the sky.
- Out of focus, leaves have sky in them all through, so their colour is
  learnt from the clearest ones further round.

The patch holds only the sky and its edges (`color`, `mask`), as seen; the
change of light on everything else is a small map (`light`), applied to the
photo itself, so nothing on the ground is ever stored in 8 bits. A RAW's
patch also has `look`, which turns its colours into the photo's light.
Patches made before these render as they always did. The sky is laid on the
photo with its other repairs, which it goes over.

## Three ways to use it

| mode | what it does |
|---|---|
| **As shot** (`SkyReplaceOptions::as_shot()`) | the plate exactly as photographed: nothing matched, nothing graded, foreground untouched |
| **Auto match** (`SkyReplaceOptions::auto_match()`) | one click: sky matched to the photo's light, seam faded, foreground relit to suit |
| **Hand grading** | the five sky controls below, applied on top of whichever mode you started from |

## Controls

| control | what it does |
|---|---|
| `relight` | shifts the foreground toward the new sky's colour, strongest near the horizon |
| `haze` | mixes a little of the new sky into the foreground near the horizon |
| `whiteBalanceMatch` | shifts the **new sky** toward the light in your photo. The scene's light is estimated by grey-world over the brightest quarter of the foreground, not the whole of it: dark vegetation or shadow would otherwise drag the estimate toward its own colour. Gains are normalised so brightness does not change and bounded to 0.72–1.38, so matching tints a sky without recolouring it into a different one. Default 0.4 |
| `edgeShift` | moves the sky/foreground boundary, as a fraction of the long side. Negative pulls the sky back behind the foreground (hides a rim of leftover old sky); positive lets it grow (hides a dark fringe) |
| `edgeFeather` | width of the hand-over from foreground to sky |
| `horizonFade` | fades the new sky back into the original just above the horizon, so the scene keeps its own haze. It fades into the old sky's plain colour, never its clouds or its sun, and less the less alike the two skies are |
| `skyTemperature`, `skyTint` | grade the inserted sky's colour by hand, −100…100. Luminance-preserving channel gains, so the sky's colour moves without changing how bright it sits against the foreground |
| `skyExposure` | brightness of the sky in stops, −4…4, applied in linear light so a stop is a stop |
| `skyContrast`, `skySaturation` | −100…100, also in linear light, with the contrast pivot at mid-grey |
| `scale`, `pan`, `flipHorizontal`, `horizonOffset` | frame the plate |
| `matchGrain` | gives the new sky the photo's own grain |

Order of operations: the plate is placed, matched to the photo's light,
then hand-graded, and only then is the foreground relit toward the finished
sky. So a manual grade moves away from whatever the automatic match decided
rather than fighting it, and relighting always follows the sky you can
actually see.

`relight` and `whiteBalanceMatch` pull in opposite directions by design:
one moves the scene toward the sky, the other the sky toward the scene.
They are applied in that order (sky matched first, then the foreground relit
toward the already-matched sky), so raising both does not double-count.

Plus: the plate's bottom edge is placed on the photo's horizon, at least as
wide as the photo. Its two ends are joined, so it can be slid round and round
without a seam (`pan` is a share of one round: −0.5 and 0.5 are the same
place; the patch's `slide` says how far a drag across the photo goes). Moved
off the frame, it thins out into the colour it ends in; the old sky never
shows. A noisy plate is smoothed, and the photo's own grain put on it.

## Checking it

- `edit_session skies PHOTO LIST.json OUT_DIR` makes skies through the
  app's own commands and renders them; `edit_session skymask PHOTO OUT.png`
  shows what is found.
- `tests/sky-panel.html` (with `npx vite`) runs the real panel on a pretend
  backend through undo, delete, dragging, changing photos and late answers.
- `tests/sky_patch.rs`: both engines show the sky that was made.

## Cost

Measured on 24 MP photos, on the machine it was written on:

| step | time |
|---|---|
| finding the sky, once per photo | 8–11 s, photo and chart included |
| another sky, or a slider let go | 0.15–0.7 s and a render |
| while dragging | under 0.15 s and a render |
| Apply, full size | 0.7–1.8 s |

## The plate library

`~/Library/Application Support/io.github.chma3348.DarkroomIndex/skies/` holds
the plates and `library.json`, which records each plate's title, licence,
author and source page.

144 plates were fetched from Wikimedia Commons (freely licensed only:
CC0, CC BY, CC BY-SA, public domain) and verified with the app's own sky
model — a candidate is kept only when the top of the frame is ≥97% sky for
at least 45% of its height, and that block becomes the plate. They are
classified by look from colour statistics:

| look | plates |
|---|---|
| blue with clouds | 52 |
| sunset | 49 |
| overcast | 20 |
| twilight | 9 |
| stormy | 7 |
| mixed / clear blue | 7 |

Rebuild or extend with:

```
python tools/fetch_sky_plates.py <dir>       # keyword search
python tools/fetch_sky_categories.py <dir>   # Commons cloud/sky categories
python tools/build_sky_plates.py <dir>       # verify, cut and classify
```

Be polite to the API: the category pass hits rate limits (HTTP 429) if run
back to back.

## Known limits

- Water, windows and wet roads still reflect the *old* sky. Fixing
  reflections is a separate problem.
- A sun in the frame leaves its rays and its glare on the buildings round
  it, whatever sky goes behind.
- A night sky does not turn a daytime photo into night: the ground is
  tinted and darkened a little, no more.
- White things right against a blown-out white sky, or an out-of-focus wire
  or rope hardly darker than the sky, may need the Subtract brush.
- A plate whose sun sits in a different place from the original lighting
  will not be caught automatically; pick a plate that matches, or turn the
  relight up so the foreground follows the new sky.
- White-balance matching assumes the foreground's bright surfaces are
  roughly neutral. A scene dominated by one strong colour (a red barn
  filling the frame) will tint the sky toward it; lower the slider there.
- The classifier is colour statistics, not semantics: a dark sunset lands
  in "twilight" and a mackerel sky in "overcast" as often as not.
- One fetched plate carries a photographer's watermark; watermark detection
  is not implemented.

## Matching colour by eye (two-sample white balance)

`match_white_balance` (command) takes two points: one inside the inserted
content, one on the real photo that should be the same colour — a cloud in
the new sky against a cloud in the original, generated skin against the real
skin beside it. It returns the temperature and tint change that lines the
first up with the second, which the caller adds to the sky's own grading
sliders (or the global ones, for a whole-image correction).

- Both points are sampled as a **median** over a square (default 11 px
  across), so noise and JPEG blocking do not decide the answer.
- The comparison happens in **linear light**, and both samples are
  normalised to the same brightness first, so clicking a bright cloud
  against a dark one shifts colour without dragging exposure along.
- Signs follow the renderer: positive temperature is warmer, positive tint
  is magenta. A sample that reads too blue asks for positive temperature; a
  sample that reads too green asks for positive tint.
- It refuses clipped or near-black samples, says so when the two are
  already the same colour, and flags a correction large enough to suggest
  the two samples are not the same material.

While any eyedropper is active the canvas shows a **magnifier** (`PickerLoupe`):
a circle of real pixels at 10x under the cursor, with the crosshair on the
clicked pixel, a square showing the area that will be averaged, and a swatch
plus hex of that average. Picking a white balance off a thin cloud edge at
fit-to-screen zoom is guesswork without it.
