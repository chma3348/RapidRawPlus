# How a RAW opens: its camera's own profile

23 December 2026. A RAW opens through its camera's colour profile, as Lightroom opens it: Adobe Standard for the camera, then the Adobe Color look. The earlier fitted look is still there, as **Classic**, and is described from "Classic" down.

## Why

The classic look matched Lightroom's brightness and average colour, but not its hues. On a tungsten portrait, skin came out 7 degrees too yellow. A low sun's glow went salmon on its way to white, where Lightroom's goes gold. It knew each camera by one daylight matrix, and brightened all three channels by one gain.

## What it does (color_engine/camera_profile.rs)

Once per decode, on the sensor's white-balanced RGB:

1. **Steady the colour** over 3x3 pixels, keeping each pixel's own brightness. The tables and curve bend, so noise pushed through them pixel by pixel does not average out: an ISO 12800 portrait came out 4 degrees redder and 8% paler. Red and blue are only read every other pixel, so no real colour detail is lost.
2. **The camera's matrix**, blended between its tungsten and daylight measurements by the light the photo was taken in.
3. **The profile's tables:** its hue and saturation map, its look table, then the chosen look's table.
4. **The base curve**, on the largest and smallest channel, the middle one keeping its place between them. LightCraft's measurements of Camera Raw found this rule (its docs/default-tone.md). The curve itself is ours, fitted to Lightroom's exports.
5. **Into sRGB:** a channel past the top stops there, so a red light stays red. One below zero is eased to just above it, sooner for blue lights, so stage lasers don't speckle.
6. **Back through the captured input transform**, as a JPEG goes, so the output transform shows this picture instead of laying a second look over it.

## Measured

Against Lightroom's exports of seven unedited RAWs (Oklab x100, through the app's export path):

| | Classic | Profile |
|---|---|---|
| colour difference | 0.72 | 0.55 |
| portrait's hue error | +7.0 degrees | -1.0 |
| sunset's hue error | +4.6 degrees | +1.8 |
| lightness difference | 1.41 | 1.56 |

- **The fit is fair:** left out of the curve's fit in turn, each photo misses by 0.88 in lightness and 0.38 in colour (on averaged pixels). Classic was fitted on these same photos, so its figures flatter it.
- **Deep shadows** open slightly darker than Lightroom's: 3 L below L 10 on the darkest photo.
- **Other cameras:** looked at, not measured, on a Fujifilm X-T100 and X-T30, a Nikon Z 6 and a Sony A7 III.
- **Stage lights:** only simulated so far, from the values measured on 09965.

## Exposure on a RAW

Exposure paled every RAW: at +1, saturation was about 60% of Lightroom's. `EXPOSURE_COLOUR` takes a quarter of the colour away on the first stop. That is right for JPEGs (their best value too, of five tried), but the pooled fit applied it to RAWs. They have `RAW_EXPOSURE_COLOUR` now, which adds colour instead. The mean colour difference at +1 fell from 2.68 to 0.90 on three RAWs. Classic photos keep the old one.

## Highlights near white

The camera's profile rolls bright light to white, and the exposure sliders then had only grey left to bring back. Near white, colour and detail are now read from the same pixel developed 2 stops darker (`camera_profile::with_headroom`, `cube::input_transform`), so pulling a sky down brings back its gold instead of grey.

## Its lighting and Saturation sliders

Exposure, Highlights, Shadows, Whites, Blacks, Saturation and Vibrance have their own tables on a camera profile (`raw_tones_table.rs`, `RAW_SATURATION` in primary.wgsl), fitted by `tools/fit_raw_tones.py` on seven RAWs against Lightroom's exports. Average difference over 217 pairs: lightness 2.4 before, 1.4 now; colour 3.3 before, 2.4 now. JPEGs and classic RAWs keep the shared tables. Lightroom's Saturation and Vibrance exports were made with Tint 0, so score those with each photo's own white balance nudge, or the difference looks like a hue error.

## Which photos get it

- **The edit key is `v3RawProfile`:** `adobe-color` (the default), `adobe-portrait`, `adobe-neutral`, `adobe-standard`, `camera:<name>` for the camera's own looks, or `classic`.
- **Saved edits don't change.** A sidecar with an edit and no key is read as `classic` (`camera_profile::stamp`). Unedited photos open with the default.
- **It falls back to Classic** when the camera has no profile, Lightroom isn't installed, or the file has no camera calibration (merged DNGs, cloud previews made before this).

## Where the profiles come from

They are Adobe's, read from the person's own Lightroom or Camera Raw, and never shipped with the app. The ones a photo uses are copied to the app's data folder (`camera-profiles`), so its edit renders alike after Lightroom is updated or removed.

RawTherapee skips Adobe's base curve for newer profiles (it looks for "Adobe Systems" in the copyright; they say "Adobe, Inc."), so its renders of those come out flat. Keep that in mind when comparing.

# Classic: the fitted look

1 October 2026. A RAW now opens as Lightroom's default rendering shows it (its Adobe
Standard profile, sharpening and noise reduction at 0, as the reference
exports were made), measured on pairs of the same RAWs developed
by both. Rendered photographs (JPEGs and the like) are untouched: they
already opened alike in Darkroom Index, Resolve and Lightroom (median L* 56.4 /
56.3 / 56.4 over the test set).

## Why

Unedited, Darkroom Index's RAWs were darker, flatter and duller than Lightroom's
(and than Resolve's own default, which they were never calibrated against).
Darkroom Index developed a RAW at the camera's metered exposure through Resolve's
gentle rendering; Lightroom adds a baseline exposure, a midtone-lifting
S-curve and a saturation boost (richest in warm browns and oranges). Every
slider then started from that dull picture.

Over the 7 test RAWs (Sony A7C II and A9, ISO 100–12800), in Oklab ×100
(about 2 is just visible), Darkroom Index / Lightroom:

| unedited | before | now | Lightroom |
|---|---|---|---|
| median lightness | 21.3 | 36.0 | 36.2 |
| tonal spread (5–95%) | 46.4 | 68.3 | 69.6 |
| mean chroma | 2.20 | 3.46 | 3.42 |
| colour + tone difference from Lightroom | 16.0 | 1.4 | |

The mapping is consistent: across all seven RAWs and both cameras, a tone
of ours lands within about ±2 L* of the same Lightroom tone, so one curve
serves them all.

## What it does (color_engine/raw_look.rs)

Applied once to a RAW's calibrated scene-linear pixels when it is decoded
(the decoded source is cached), after highlight recovery, so everything
after it — the tone zones' keys, the photo's tones, every control,
thumbnails, export — sees the developed picture:

1. **Tone**: each pixel's tonal key (its brightness in DaVinci
   Intermediate, judged with positive weights like the tone zones) moves
   along a fitted curve, by one gain on all three channels; hues stay put.
   Smooth and never reversing, like the lighting sliders' tables, and it
   rolls the top off toward white rather than clipping, so Highlights can
   bring it back.
2. **Colour**: in Oklab, chroma scaled and hue turned by a table over 16
   hues and 9 bands of the developed tone, smoothed around the hue circle.

## How the table is made (tools/fit_raw_look.py)

1. `examples/adobe_sweep` renders the RAWs unedited without the look
   (`BASE`).
2. `fit_raw_look.py seed BASE` takes the tone curve from where each of our
   tones lands in Lightroom's, pooled over every RAW, pixel by pixel
   (Lightroom's export resized onto ours by area).
3. Render with the look (`CURRENT`); `fit_raw_look.py correct BASE CURRENT`
   moves the tone by what is still missing and the colour by Lightroom's
   chroma over ours and its hue turn, by hue and tone. Repeat.

Six rounds: tone within 0.4 L* rms; chroma per hue-and-tone cell within
about 19% rms (cells pool different photos, so some of that is the photos
disagreeing), hue within 5°. `raw_look_table.rs` is generated; never
hand-edit it.

## Limits

- Learnt on two Sony bodies. Adobe tunes its default per camera, so RAWs
  from other makes get this same look and may sit a little off until
  Lightroom exports from them are added.
- Skin in the portrait is about 9% less rich than Lightroom's at the same
  hue and lightness.
- A Resolve-matched RAW look could replace this later: it is one stage with
  its own table, separate from the lighting sliders' (re-run their check if
  it changes).

## Demosaic: RCD

Since 2 October a 2x2 RGB Bayer RAW is demosaiced with RCD (Ratio
Corrected Demosaicing, color_engine/rcd.rs), the default of darktable and
RawTherapee, instead of the dependency's PPG; X-Trans, four-colour sensors
and the fast thumbnail path keep the dependency's own. The frame, its size
and the sensor's crops are unchanged.

- On a photo-like test scene RCD reconstructs with about a third of PPG's
  error, on all four Bayer layouts (rcd.rs tests).
- At full size against Lightroom's export of the same RAW, real detail is
  level with Lightroom's (0.97-1.11 of its amplitude below 0.4 cycles per
  pixel) while the false grain at the finest scale fell from 1.45-1.68x
  Lightroom's to 1.19-1.36x; the coloured speckle in dark fur is gone.
- The unedited look still matches (colour + tone difference from Lightroom
  1.39, was 1.41), and a 24 MP RAW decodes in 0.40 s, a little faster than
  with PPG.

## Stage lights: clipping and blue lasers

7 December 2026. Blue lasers and LEDs at a concert (Sonic Souls Steamboat) showed dark-navy and lavender speckle, a hard cyan edge and dark rings around bright cores. All of it was there before any edit, and the camera's own JPEG showed none of it. Two causes, two fixes:

- **Clipping, any channel (raw.rs `clip_weights`):**
  - **Before:** only green clipping was made neutral, and per pixel over the last 5% below the ceiling. A blue light whose blue clipped kept climbing in green, so it turned cyan. Noise at the 5% threshold flipped neighbours between the two treatments, which made the speckled edges and rings.
  - **Now:** the highest channel, whichever it is, eases the pixel to neutral over the top tenth of the sensor's range. The weight is smoothed over about 2.5 pixels (two 7x7 box passes), so noise can't flip it. A red light's clipped core now rolls off as a blue one's does.
  - **Provenance:** labelled `neutral_where_any_channel_clips_smoothed_v2`.
- **Blue at the edge of sRGB (raw_look.rs `compress_gamut`):**
  - **The cause:** in a laser's body nothing clipped. Blue was about 0.31 of the white level, with red and green at 0 ± 0.03. The look brightens that about 4x, and the display's steep toe then turns the near-zero noise into red 0-89 of 255 pixel to pixel; negative values all land on 0, as navy.
  - **The fix:** ACES's reference gamut compression (thresholds 0.9, limits 1.2 here), phased in by how far blue leads the other channels. It lifts the quiet channels off zero.
  - **Measured on 09965:** red's swing halved in the probe, and the beam now renders smooth and light blue, as the camera's JPEG does.
  - **Blue only:** on red stage light the camera keeps faces a saturated red, and compressing reds made them pale and pink (09903), so reds are untouched.

**Effect on ordinary photos:** the two test RAWs (DSC03520, DSC03548) render within 54-58 dB PSNR of before, with a slightly softer sun core. They have not been re-measured against the Lightroom pairs.

## Vivid lights through a camera profile (2026-12-27)

Checked on 18 real concert RAWs (blue, green, red and violet LEDs) beside the
camera's own JPEGs, and on the seven RAWs with Lightroom exports:

- Past sRGB's edge a channel now ends at zero along a short curve
  (`ease_into_srgb`), as Lightroom's export does. The longer curve before it
  left blue lights some red: 5 to 7 degrees violet of both the camera and
  Lightroom's clipping. No noisier at full size.
- Colour noise reduction (on by default for RAWs) keeps channels below zero
  (`detail::full_colour`). Cut off, they moved a blue light's brightness and
  drew dark rings round lamps, where the strongest blues are handled apart.
- Classic edits and JPEGs render exactly as before.

- With Highlights at -100 the rim of a blown blue lamp is light blue; held to
  green (`with_headroom`) it was teal. Its core goes grey, as in Lightroom's
  own exports at -100.

### The camera's FL look (camera_look.rs)

Violet haze was 20 degrees purpler here than in the camera's JPEGs. That is
not the profile: those photos were shot in Sony's FL creative look. Six
photos by an A7 III on Standard agree with Adobe Color within a few degrees.
(The two looks were on different bodies; no violet light was shot on Standard
with the A7C II.)

So Adobe Color takes over FL's violets, pinks and magentas when the maker
note says the RAW was shot in FL. The table (hue turn and chroma kept, by hue
and chroma) was fitted to 31 photos, two concerts and a portrait session.
Mean Oklab error x100 in that range 2.89 before; 1.90 on photos left out of
the fit; 1.94 as the app renders. Greens, skies, daylight skin and tone stay
Adobe's. "Adobe Color" without it is in the profile menu for such photos
(`adobe-color-plain`). Photos shot in any other look do not change.
