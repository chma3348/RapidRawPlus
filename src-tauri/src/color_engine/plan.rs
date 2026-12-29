use super::{config::*, cube::CubeLut, spaces};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuParameters {
    pub source_to_work: [[f32; 4]; 3],
    pub work_to_output: [[f32; 4]; 3],
    pub modes: [u32; 4], // transfer, rendering, pixel count, capture stages
    /// Stage switches, so the shader never has to read "is this control
    /// enabled" out of a value that also means something else:
    /// any control active, tone chain active, colour stage active, unused.
    pub flags: [u32; 4],
    pub work_to_lms: [[f32; 4]; 3],
    pub lms_to_work: [[f32; 4]; 3],
    pub white_balance: [[f32; 4]; 3],
    /// [exposure in stops, the exposure gain already in the picture (see
    /// `set_exposed`), exposure gain, 0].
    pub tone: [f32; 4],
    pub color: [f32; 4],
    pub bands: [[f32; 4]; 8],
    pub grading: [[f32; 4]; 4],
    pub curve: [[f32; 4]; 5],
    pub range_center: [[f32; 4]; 8],
    pub range_width: [[f32; 4]; 8],
    pub range_adjustment: [[f32; 4]; 8],
    /// Width, height, the first pixel of the chunk being rendered — the
    /// pass walks the image as a flat list, and effects need to know where a
    /// pixel is — and the first pixel of the bound neighbourhood. Set by the
    /// renderer per chunk.
    pub frame: [u32; 4],
    /// [vignette amount, midpoint, roundness, feather],
    /// [grain amplitude, cell size in full-resolution pixels, roughness,
    ///  render scale],
    /// [centre amount, film saturation, vignette roundness is a shape, the
    ///  photograph's short edge over the picture's (`set_photo_edge`)].
    pub effects: [[f32; 4]; 3],
    /// Red, green, blue curve knots, five each: [value, slope, 0, 0].
    pub channel_curves: [[f32; 4]; 15],
    /// x: channel curves active; y: the curves run on the tones on screen.
    pub curve_flags: [u32; 4],
    /// A creative LUT: [intensity, exposure gain into the film simulation,
    /// 0, 0].
    pub look: [f32; 4],
    /// [lattice size (0 = none), input space: 1 display sRGB, 2 F-Log2 C,
    ///  3 DaVinci Intermediate, 0, 0].
    pub look_flags: [u32; 4],
    /// Working space to the film simulation's F-Gamut C.
    pub work_to_look: [[f32; 4]; 3],
    /// Calibration: [shadows tint, red hue, red sat, green hue],
    /// [green sat, blue hue, blue sat, active].
    pub calibration: [[f32; 4]; 2],
    /// Linear sRGB to the working space, where calibration is defined.
    pub srgb_to_work: [[f32; 4]; 3],
    /// The Basic panel, shared with the previous engine:
    /// [the previous engine's brightness, contrast, pivot, highlights],
    /// [shadows, whites, blacks, brightness as shown].
    pub basic: [[f32; 4]; 2],
    /// [active, scene-referred (the previous engine's RAW path),
    ///  neighbourhood bound, 0].
    pub basic_flags: [u32; 4],
    /// AgX's matrices, linear sRGB to its rendering space and back, as the
    /// previous engine computes them.
    pub agx_to: [[f32; 4]; 3],
    pub agx_from: [[f32; 4]; 3],
    /// [display domain active, input transform size, output transform size,
    ///  0]: for a rendered picture, the previous engine's controls run on
    /// the display values the captured output transform gives back, and
    /// return through the captured input transform.
    pub domain: [u32; 4],
    /// The tone zones' offsets per key knot, [blacks, shadows, highlights,
    /// whites], at slider +100 and at -100, and at +50 and -50 (see
    /// `tone_zones_table`): strength doesn't grow evenly with the slider.
    pub zone_lift: [[f32; 4]; super::tone_zones_table::KNOTS],
    pub zone_cut: [[f32; 4]; super::tone_zones_table::KNOTS],
    pub zone_lift_half: [[f32; 4]; super::tone_zones_table::KNOTS],
    pub zone_cut_half: [[f32; 4]; super::tone_zones_table::KNOTS],
    /// Contrast's offsets per knot of each channel's Intermediate value:
    /// [+50, +100, -50, -100].
    pub contrast: [[f32; 4]; super::tone_zones_table::KNOTS],
    /// Exposure's shaping beyond its gain, per knot of the exposed tonal
    /// key: [+1, +2.5, -1, -2.5] stops.
    pub exposure_shape: [[f32; 4]; super::tone_zones_table::KNOTS],
    /// How the zones adapt to this photo, per zone [blacks, shadows,
    /// highlights, whites]: a shift of where each reads its table, and the
    /// strength of a lift and of a cut (see `PhotoTones`).
    pub zone_adapt: [[f32; 4]; 3],
    /// How each zone moves a pixel (`ZONE_STYLE`).
    pub zone_style: [[f32; 4]; 4],
    /// Exposure's colour (`EXPOSURE_COLOUR`).
    pub exposure_colour: [f32; 4],
    /// Dehaze's tone: offsets per key knot at -50, -100, +50 and +100
    /// (dehaze_table.rs): the veil for negative values, and for positive ones
    /// what Lightroom's does beyond the detail stage's haze removal.
    pub haze_veil: [[f32; 4]; super::dehaze_table::KNOTS],
    /// [haze colour in the source's primaries (any brightness), the slider
    /// in -1..1 (0: off)].
    pub haze: [f32; 4],
    /// [colour kept at -50, at -100, how strongly the veil takes the haze
    /// colour, 0].
    pub haze_style: [f32; 4],
    /// [colour scale at +50, at +100, 0, 0].
    pub haze_up: [f32; 4],
    /// A render of part of the picture: [x, y] of its top-left corner in
    /// the whole picture, and the whole picture's [width, height], so the
    /// vignette and grain fall where they would on the whole. All zero for
    /// a whole picture.
    pub region: [u32; 4],
    /// The tone a grey has on screen (display-encoded), at `SCREEN_STEPS`
    /// even steps of its DaVinci Intermediate value, four to an entry.
    pub screen_tones: [[f32; 4]; SCREEN_STEPS.div_ceil(4)],
    /// x: the Intermediate value from which a grey is white on screen.
    pub screen_white: [f32; 4],
}

const SCREEN_STEPS: usize = 257;

/// How bright the rendering shows each grey (see `screen_tones`), and where
/// it reaches white.
fn screen_tones(rendering: OutputRendering, cube: Option<&CubeLut>) -> (Vec<f32>, f32) {
    let hable =
        |v: f32| (v * (0.15 * v + 0.05) + 0.004) / (v * (0.15 * v + 0.5) + 0.06) - 0.02 / 0.3;
    let shown = |x: f32| {
        if let Some(cube) = cube {
            let [r, g, b] = cube.sample([x; 3]);
            return 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
        let y = spaces::decode(f64::from(x), Transfer::DavinciIntermediate) as f32;
        let shoulder = |knee: f32| {
            let over = (y - knee).max(0.);
            y.min(knee) + over / (1. + over / (1. - knee))
        };
        let light = match rendering {
            OutputRendering::SceneShoulderV1 if y > 0.75 => {
                0.75 + 0.25 * (1. - (-(y - 0.75) / 0.25).exp())
            }
            OutputRendering::SceneLuminanceV1 | OutputRendering::SceneLuminanceV2 => shoulder(0.6),
            OutputRendering::PreviousFilmic => hable(y * 1.6) / hable(4.),
            // Close enough for where the curve's knots sit, as is the plain
            // encoding for a RAW in the previous engine's Basic rendering.
            OutputRendering::PreviousAgx => shoulder(0.3),
            _ => y,
        };
        if light <= 0.0031308 {
            12.92 * light
        } else {
            1.055 * light.powf(1. / 2.4) - 0.055
        }
    };
    let mut last = 0f32;
    let tones: Vec<f32> = (0..SCREEN_STEPS)
        .map(|i| {
            last = last.max(shown(i as f32 / (SCREEN_STEPS - 1) as f32).clamp(0., 1.));
            last
        })
        .collect();
    let top = tones[SCREEN_STEPS - 1] - 0.001;
    let at = tones.partition_point(|&t| t < top).max(1);
    let share = (top - tones[at - 1]) / (tones[at] - tones[at - 1]).max(1e-9);
    let white = ((at - 1) as f32 + share.clamp(0., 1.)) / (SCREEN_STEPS - 1) as f32;
    (tones, white)
}

/// How each tone zone moves a pixel, per zone [blacks, shadows, highlights,
/// whites], chosen by scoring candidates against Lightroom's exports for
/// colour and smoothness (docs/tone-zones.md):
/// - locality: 0 judges a pixel by its region's tone (the edge-aware
///   regional key), 1 by its own;
/// - per-channel when lifting, and when cutting: 0 moves all three channels
///   by one gain (hues kept), 1 moves each channel along the zone's curve on
///   its own (Blacks sinking, Whites lifting: Lightroom keeps deep colours'
///   saturation and doesn't pale lifted ones);
/// - finish: Resolve's colour and texture finishes on Shadows and
///   Highlights, off (they rendered less like Lightroom).
pub const ZONE_STYLE: [[f32; 4]; 4] = [
    [1.0, 0.5, 0.5, 1.0],
    [0.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
];

/// Exposure's colour, measured against Lightroom: the change in saturation
/// (a mix toward luma of the Intermediate log values) for the first stop
/// brightening and darkening, [up, down, 0, 0], held beyond one stop.
pub const EXPOSURE_COLOUR: [f32; 4] = [-0.25, 0.1, 0.0, 0.0];
/// The same for a RAW, whose colour Lightroom holds as it brightens: our gain
/// on scene light alone pales it by a fifth. Measured on three RAWs at +1
/// (docs/raw-look.md); `EXPOSURE_COLOUR`, a JPEG's, left them at 60% of
/// Lightroom's saturation.
pub const RAW_EXPOSURE_COLOUR: [f32; 4] = [0.3, -0.1, 0.0, 0.0];

/// Where a photo's tones sit, on the tonal key, from its unedited picture:
/// its median and its brightest (99th percentile). Lightroom's Highlights
/// works relative to a photo's middle tones, and its Whites lifts a photo
/// whose brightest tones fall short of white more than one already there;
/// these let the zones do the same (fitted by tools/fit_lighting.py).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoTones {
    pub median: f32,
    pub brightest: f32,
    /// The mean, by which a RAW's Highlights adapts (`raw_zone_tables`).
    pub mean: f32,
}

impl PhotoTones {
    pub fn of(keys: &[f32]) -> Self {
        let mut sample: Vec<f32> = keys
            .iter()
            .step_by(3)
            .copied()
            .filter(|k| k.is_finite())
            .collect();
        if sample.is_empty() {
            return Self {
                median: 0.5,
                brightest: 0.9,
                mean: 0.5,
            };
        }
        let mean = sample.iter().map(|k| *k as f64).sum::<f64>() / sample.len() as f64;
        let mut at = |q: f32| {
            let i = ((sample.len() - 1) as f32 * q).round() as usize;
            *sample.select_nth_unstable_by(i, |a, b| a.total_cmp(b)).1
        };
        Self {
            median: at(0.5),
            brightest: at(0.99),
            mean: mean as f32,
        }
    }

    /// A photo the zones don't need to adapt to: their tables as fitted.
    pub fn neutral() -> Self {
        let [a, b, _, _] = super::tone_zones_table::WHITES_LIFT;
        Self {
            median: super::tone_zones_table::HIGHLIGHTS_CENTRE,
            brightest: if b == 0. { 0.9 } else { (1. - a) / b },
            mean: super::tone_zones_table::HIGHLIGHTS_CENTRE,
        }
    }

    /// [shift per zone], [lift strength per zone], [cut strength per zone].
    pub fn zone_adapt(&self) -> [[f32; 4]; 3] {
        use super::tone_zones_table::{HIGHLIGHTS_CENTRE, WHITES_LIFT};
        let shift = (HIGHLIGHTS_CENTRE - self.median).clamp(-0.3, 0.3);
        let [a, b, lo, hi] = WHITES_LIFT;
        let whites = (a + b * self.brightest).clamp(lo, hi);
        [[0., 0., shift, 0.], [1., 1., 1., whites], [1.; 4]]
    }

    /// The zones' tables for a RAW shown through a camera profile, [+100,
    /// -100, +50, -50], this photo's own: Whites and Highlights read between
    /// the kinds of photo they were fitted on (`raw_tones_table`).
    fn raw_zone_tables(&self) -> [[[f32; 4]; super::tone_zones_table::KNOTS]; 4] {
        use super::raw_tones_table::{
            BLACKS, HIGHLIGHTS, HIGHLIGHTS_SPAN, NODES, SHADOWS, WHITES, WHITES_SPAN,
        };
        let between = |span: [f32; 2], at: f32| {
            let x = ((at - span[0]) / (span[1] - span[0])).clamp(0., 1.) * (NODES - 1) as f32;
            let i = (x as usize).min(NODES - 2);
            (i, x - i as f32)
        };
        let (h, hf) = between(HIGHLIGHTS_SPAN, self.mean);
        let (w, wf) = between(WHITES_SPAN, self.brightest);
        let mix = |a: f32, b: f32, f: f32| a + (b - a) * f;
        std::array::from_fn(|slot| {
            std::array::from_fn(|k| {
                [
                    BLACKS[slot][k],
                    SHADOWS[slot][k],
                    mix(HIGHLIGHTS[slot][h][k], HIGHLIGHTS[slot][h + 1][k], hf),
                    mix(WHITES[slot][w][k], WHITES[slot][w + 1][k], wf),
                ]
            })
        })
    }
}

/// What a creative LUT expects to be fed, and therefore where in the
/// pipeline it goes. A LUT is a function from one encoding to another; using
/// one without saying which is how a look ends up rendered twice or not at
/// all, so each is placed where its input actually exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookSpace {
    /// sRGB display code values in and out: after the output rendering, as
    /// the previous engine applied every LUT and most downloadable looks
    /// expect.
    Display,
    /// DaVinci Intermediate in and out: a look made in a Resolve
    /// DaVinci Wide Gamut timeline. It runs on the graded scene data before
    /// the output rendering, as its node would in Resolve.
    Intermediate,
    /// F-Log2 C in, finished BT.709 display out: a Fujifilm film simulation.
    /// It *is* a rendering, so it takes the place of the output rendering.
    FLog2C,
}

impl LookSpace {
    pub fn from_setting(value: Option<&str>) -> Self {
        match value {
            Some("flog2c") => Self::FLog2C,
            Some("intermediate") => Self::Intermediate,
            _ => Self::Display,
        }
    }
}

/// A creative LUT and how to apply it.
#[derive(Clone)]
pub struct Look {
    pub lut: std::sync::Arc<crate::lut_processing::Lut>,
    pub space: LookSpace,
    /// 0..1: mixed with what the pipeline would otherwise have produced.
    pub intensity: f32,
    /// Stops, into a film simulation only: what the camera's exposure would
    /// have been, which such a LUT is very sensitive to.
    pub exposure: f32,
}

pub struct RenderPlan {
    config: PipelineConfig,
    pub(crate) parameters: GpuParameters,
    pub(crate) cube: Option<std::sync::Arc<CubeLut>>,
    /// The creative LUT, when one is set. The renderer pads it to `vec4`
    /// for the GPU only when it changes, not on every pass.
    pub(crate) look: Option<std::sync::Arc<crate::lut_processing::Lut>>,
    /// Per pixel, the previous engine's tonal (3.5 px) and structure (40 px)
    /// blurs of the unedited picture, which its local tone controls read.
    pub(crate) neighbourhood: Option<std::sync::Arc<Vec<[f32; 4]>>>,
    /// The captured input and output transforms, for the display domain.
    pub(crate) domain: Option<(std::sync::Arc<CubeLut>, std::sync::Arc<CubeLut>)>,
    /// A RAW shown through a camera profile (`use_raw_tones`).
    raw_tones: bool,
}

impl RenderPlan {
    pub fn build(config: PipelineConfig) -> Result<Self> {
        config.controls.validate()?;
        ensure!(
            config.process_version == 3,
            "V3 render plan requires process_version 3"
        );
        ensure!(
            config.working_space == Primaries::DavinciWideGamut,
            "This prototype uses linear DaVinci Wide Gamut internally"
        );
        ensure!(
            matches!(
                (config.source.reference, config.output_rendering),
                (ReferenceDomain::Scene, OutputRendering::SceneShoulderV1)
                    | (ReferenceDomain::Scene, OutputRendering::SceneLuminanceV1)
                    | (ReferenceDomain::Scene, OutputRendering::SceneLuminanceV2)
                    | (ReferenceDomain::Display, OutputRendering::DisplayGamutV1)
                    | (ReferenceDomain::Display, OutputRendering::DisplayGamutV2)
                    // A captured transform stands in for the whole rendering
                    // step, so it is the right end for either kind of source:
                    // it is what Resolve itself applies after its own input
                    // transform has brought the source into the timeline.
                    | (ReferenceDomain::Scene, OutputRendering::ResolveCubeV1)
                    | (ReferenceDomain::Display, OutputRendering::ResolveCubeV1)
                    | (
                        ReferenceDomain::Display,
                        OutputRendering::DisplayPassthroughV1
                    )
                    // The previous engine rendered both kinds of source with
                    // these, choosing its RAW or display path itself.
                    | (_, OutputRendering::PreviousBasic)
                    | (_, OutputRendering::PreviousAgx)
                    | (_, OutputRendering::PreviousFilmic)
            ),
            "Output rendering must match the source reference domain; refusing a double/missing display transform"
        );
        let wants_cube = config.output_rendering == OutputRendering::ResolveCubeV1;
        ensure!(
            wants_cube == config.output_lut.is_some(),
            "ResolveCubeV1 needs an output_lut, and the other renderings must not carry one"
        );
        let cube = config
            .output_lut
            .as_ref()
            .map(|path| CubeLut::load(path))
            .transpose()?;
        let packed = |matrix: glam::DMat3| {
            matrix
                .to_cols_array_2d()
                .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 0.0])
        };
        let c = &config.controls;
        // Relative white-balance correction in Bradford cone coordinates.
        // This is not a Kelvin control and does not reapply as-shot camera WB.
        let bradford = glam::DMat3::from_cols_array(&[
            0.8951, -0.7502, 0.0389, 0.2664, 1.7135, -0.0685, -0.1614, 0.0367, 1.0296,
        ]);
        let gains = glam::DVec3::new(
            (c.temperature as f64 * 0.006 + c.tint as f64 * 0.002).exp2(),
            (-c.tint as f64 * 0.004).exp2(),
            (-c.temperature as f64 * 0.006 + c.tint as f64 * 0.002).exp2(),
        );
        let xyz = spaces::rgb_to_xyz(config.working_space);
        let wb = if c.temperature == 0. && c.tint == 0. {
            glam::DMat3::IDENTITY
        } else {
            xyz.inverse() * bradford.inverse() * glam::DMat3::from_diagonal(gains) * bradford * xyz
        };
        // Brightness as shown, or the previous engine's (never both).
        let (brightness, brightness_before) = if c.brightness_shown {
            (c.tone.brightness, 0.)
        } else {
            (0., c.tone.brightness)
        };
        // Only a curve and Brightness read them.
        let bends = c.curve_on_screen && !(c.tone_is_neutral() && c.channel_curves_are_neutral());
        let (tones, white) = if bends || brightness != 0. {
            screen_tones(config.output_rendering, cube.as_deref())
        } else {
            (Vec::new(), 0.)
        };
        let parameters = GpuParameters {
            source_to_work: packed(spaces::conversion(
                config.source.primaries,
                config.working_space,
            )),
            work_to_output: packed(spaces::conversion(config.working_space, Primaries::Srgb)),
            modes: [
                match config.source.transfer {
                    Transfer::Linear => 0,
                    Transfer::Srgb => 1,
                    Transfer::DavinciIntermediate => 2,
                },
                match config.output_rendering {
                    OutputRendering::DisplayPassthroughV1 => 0,
                    OutputRendering::SceneShoulderV1 => 1,
                    OutputRendering::SceneLuminanceV1 => 2,
                    OutputRendering::DisplayGamutV1 => 3,
                    OutputRendering::SceneLuminanceV2 => 4,
                    OutputRendering::DisplayGamutV2 => 5,
                    OutputRendering::ResolveCubeV1 => 6,
                    OutputRendering::PreviousBasic => 7,
                    OutputRendering::PreviousAgx => 8,
                    OutputRendering::PreviousFilmic => 9,
                },
                0,
                0,
            ],
            work_to_lms: packed(spaces::lms_from_rgb(config.working_space)),
            lms_to_work: packed(spaces::rgb_from_lms(config.working_space)),
            white_balance: packed(wb),
            flags: [
                u32::from(!c.is_neutral()),
                u32::from(!c.tone_is_neutral()),
                u32::from(!c.color_is_neutral()),
                cube.as_ref().map_or(0, |c| c.size),
            ],
            tone: [c.tone.exposure, 1., c.tone.exposure.exp2(), 0.],
            basic: [
                [
                    brightness_before,
                    c.tone.contrast,
                    c.tone.pivot,
                    c.tone.highlights,
                ],
                [c.tone.shadows, c.tone.whites, c.tone.blacks, brightness],
            ],
            basic_flags: [
                u32::from(brightness_before != 0.),
                u32::from(config.source.reference == ReferenceDomain::Scene),
                0,
                0,
            ],
            color: [
                1. + c.saturation / 100.,
                c.vibrance / 100.,
                c.hue.to_radians(),
                0.,
            ],
            bands: std::array::from_fn(|i| {
                let b = c.bands[i];
                // Each band as strong as Lightroom's own (measured on its
                // Color Mixer exports of the chart): its colour mixer weighs
                // the bands differently, darkening blue and purple far more
                // than aqua, for instance.
                let saturation = b[1] / 100. * if b[1] > 0. { MIXER_SATURATE[i] } else { 1. };
                let lightness = b[2] / 100.
                    * if b[2] < 0. {
                        MIXER_DARKEN[i]
                    } else {
                        MIXER_LIGHTEN[i]
                    };
                [b[0].to_radians(), saturation, lightness, 0.]
            }),
            grading: c.grading.map(|g| {
                let h = g[0].to_radians();
                [
                    h.cos() * g[1] * 0.001,
                    h.sin() * g[1] * 0.001,
                    g[2] * 0.002,
                    0.,
                ]
            }),
            curve: super::controls::curve_parameters(c.curve),
            range_center: std::array::from_fn(|i| {
                c.ranges.get(i).map_or([0.; 4], |r| {
                    [
                        r.center[0].to_radians(),
                        r.center[1],
                        r.center[2],
                        if r.adjustment == [0.; 3] { 0. } else { 1. },
                    ]
                })
            }),
            range_width: std::array::from_fn(|i| {
                c.ranges.get(i).map_or([1.; 4], |r| {
                    [r.width[0].to_radians(), r.width[1], r.width[2], 0.]
                })
            }),
            frame: [0; 4],
            channel_curves: {
                let mut knots = [[0.0f32; 4]; 15];
                for (c, curve) in c.channel_curves.iter().enumerate() {
                    for (k, knot) in super::controls::curve_parameters(*curve)
                        .into_iter()
                        .enumerate()
                    {
                        knots[c * 5 + k] = knot;
                    }
                }
                knots
            },
            curve_flags: [
                u32::from(!c.channel_curves_are_neutral()),
                u32::from(c.curve_on_screen),
                0,
                0,
            ],
            screen_tones: std::array::from_fn(|i| {
                std::array::from_fn(|j| tones.get(i * 4 + j).copied().unwrap_or(1.))
            }),
            screen_white: [white, 0., 0., 0.],
            calibration: {
                let k = &c.calibration;
                [
                    [
                        k.shadows_tint / 400.,
                        k.red_hue / 400.,
                        k.red_saturation / 120.,
                        k.green_hue / 400.,
                    ],
                    [
                        k.green_saturation / 120.,
                        k.blue_hue / 400.,
                        k.blue_saturation / 120.,
                        if k.is_neutral() { 0. } else { 1. },
                    ],
                ]
            },
            srgb_to_work: packed(spaces::conversion(Primaries::Srgb, config.working_space)),
            agx_to: packed(
                crate::image_processing::calculate_agx_matrices_glam()
                    .0
                    .as_dmat3(),
            ),
            agx_from: packed(
                crate::image_processing::calculate_agx_matrices_glam()
                    .1
                    .as_dmat3(),
            ),
            domain: [0; 4],
            zone_lift: super::tone_zones_table::LIFT,
            zone_cut: super::tone_zones_table::CUT,
            zone_lift_half: super::tone_zones_table::LIFT_HALF,
            zone_cut_half: super::tone_zones_table::CUT_HALF,
            contrast: super::tone_zones_table::CONTRAST,
            exposure_shape: super::tone_zones_table::EXPOSURE,
            zone_adapt: [[0.; 4], [1.; 4], [1.; 4]],
            zone_style: ZONE_STYLE,
            exposure_colour: EXPOSURE_COLOUR,
            haze_veil: super::dehaze_table::VEIL,
            haze: [0., 0., 0., (c.detail.dehaze / 100.).clamp(-1., 1.)],
            haze_style: [
                super::dehaze_table::KEEP[0],
                super::dehaze_table::KEEP[1],
                super::dehaze_table::TINT,
                0.,
            ],
            haze_up: [
                super::dehaze_table::KEEP[2],
                super::dehaze_table::KEEP[3],
                0.,
                0.,
            ],
            region: [0; 4],
            look: [0.; 4],
            look_flags: [0; 4],
            work_to_look: packed(
                glam::DMat3::from_cols_array_2d(
                    &crate::flog2c::SRGB_TO_FGAMUT_C.map(|r| r.map(f64::from)),
                )
                .transpose()
                    * spaces::conversion(config.working_space, Primaries::Srgb),
            ),
            effects: [
                [
                    c.effects.vignette_amount / 100.,
                    c.effects.vignette_midpoint / 100.,
                    c.effects.vignette_roundness / 100.,
                    c.effects.vignette_feather / 100.,
                ],
                [
                    c.effects.grain_amount / 100.,
                    c.effects.grain_size / 25.,
                    c.effects.grain_roughness / 100.,
                    1.0,
                ],
                [
                    c.effects.centre / super::optics::CENTRE_SCALE,
                    c.effects.film_saturation / 100.,
                    if c.effects.vignette_shaped { 1. } else { 0. },
                    1.,
                ],
            ],
            range_adjustment: std::array::from_fn(|i| {
                c.ranges.get(i).map_or([0.; 4], |r| {
                    [
                        r.adjustment[0].to_radians(),
                        r.adjustment[1] / 100.,
                        r.adjustment[2] / 100.,
                        0.,
                    ]
                })
            }),
        };
        Ok(Self {
            config,
            parameters,
            cube,
            look: None,
            neighbourhood: None,
            raw_tones: false,
            domain: None,
        })
    }

    /// Apply a creative LUT on this plan's output. Only the pass that
    /// produces the finished picture should carry one.
    pub fn set_look(&mut self, look: &Look) -> Result<()> {
        let size = look.lut.size;
        ensure!(
            (2..=256).contains(&size) && look.lut.data.len() == (size as usize).pow(3) * 3,
            "The LUT's lattice is malformed"
        );
        ensure!(
            look.lut.data.iter().all(|v| v.is_finite()),
            "The LUT contains non-finite values"
        );
        ensure!(
            look.intensity.is_finite() && look.exposure.is_finite(),
            "Invalid LUT settings"
        );
        self.look = Some(look.lut.clone());
        self.parameters.look = [
            look.intensity.clamp(0., 1.),
            look.exposure.clamp(-3., 3.).exp2(),
            0.,
            0.,
        ];
        self.parameters.look_flags = [
            size,
            match look.space {
                LookSpace::Display => 1,
                LookSpace::FLog2C => 2,
                LookSpace::Intermediate => 3,
            },
            0,
            0,
        ];
        Ok(())
    }

    /// Bind the neighbourhood the Basic tone controls read: two entries per
    /// pixel, tonal blur then structure blur, in the encoding the previous
    /// engine blurred in (see `neighbourhood` in application.rs).
    pub fn set_neighbourhood(&mut self, blurs: std::sync::Arc<Vec<[f32; 4]>>, tones: PhotoTones) {
        self.neighbourhood = Some(blurs);
        self.parameters.basic_flags[2] = 1;
        if self.raw_tones {
            let [lift, cut, lift_half, cut_half] = tones.raw_zone_tables();
            self.parameters.zone_lift = lift;
            self.parameters.zone_cut = cut;
            self.parameters.zone_lift_half = lift_half;
            self.parameters.zone_cut_half = cut_half;
            self.parameters.zone_adapt = [[0.; 4], [1.; 4], [1.; 4]];
        } else {
            self.parameters.zone_adapt = tones.zone_adapt();
        }
    }

    /// Run the shared controls on display values: `input` is the captured
    /// input transform (sRGB code values to DaVinci Intermediate), `output`
    /// the captured output transform (the reverse). For pictures that were
    /// rendered before they reached v3, whose controls the previous engine
    /// always applied to the picture as displayed.
    pub fn set_display_domain(&mut self, input: &CubeLut, output: &CubeLut) {
        self.set_shared_display_domain(
            &std::sync::Arc::new(input.clone()),
            &std::sync::Arc::new(output.clone()),
        );
    }

    /// Lighting sliders for a RAW shown through a camera profile, fitted on
    /// that rendering (tools/fit_raw_tones.py). Set before
    /// `set_neighbourhood`, which brings the photo's own tones.
    pub fn use_raw_tones(&mut self) {
        use super::raw_tones_table::EXPOSURE;
        self.raw_tones = true;
        self.parameters.basic_flags[3] = 1;
        if self.parameters.color[0] != 1. {
            // Its Saturation runs with the selective colour stage.
            self.parameters.flags[2] = 1;
        }
        self.parameters.exposure_colour = RAW_EXPOSURE_COLOUR;
        // The table's slots are [+2.5, -2.5, +1, -1] stops; the engine's
        // [+1, +2.5, -1, -2.5].
        self.parameters.exposure_shape =
            std::array::from_fn(|k| [2, 0, 3, 1].map(|slot: usize| EXPOSURE[slot][k]));
    }

    /// Reuse cached lattices; do not copy millions of entries per slider move.
    pub fn set_shared_display_domain(
        &mut self,
        input: &std::sync::Arc<CubeLut>,
        output: &std::sync::Arc<CubeLut>,
    ) {
        self.parameters.domain = [1, input.size, output.size, 0];
        // Those controls then see a display picture, so they take the
        // previous engine's path for one, not its RAW path.
        self.parameters.basic_flags[1] = 0;
        self.domain = Some((input.clone(), output.clone()));
    }

    /// The transforms a RAW on a camera profile is shown through. Its controls
    /// stay on scene light; what they need of the screen (how near white a
    /// colour is, how much of a blue is left) they read through these, as a
    /// rendered picture's do.
    pub fn set_shown_through(
        &mut self,
        input: &std::sync::Arc<CubeLut>,
        output: &std::sync::Arc<CubeLut>,
    ) {
        self.parameters.domain = [0, input.size, output.size, 0];
        self.domain = Some((input.clone(), output.clone()));
    }

    /// How much smaller than the full-resolution photograph the image being
    /// rendered is, so grain keeps its size relative to the photograph.
    /// The photo's haze colour, for negative Dehaze's veil (in the source's
    /// primaries; its brightness does not matter).
    pub fn set_haze(&mut self, colour: [f32; 3]) {
        self.parameters.haze[..3].copy_from_slice(&colour);
    }

    /// The photograph's short edge as a multiple of the picture's, so a
    /// crop keeps the grain the whole photograph has.
    pub fn set_photo_edge(&mut self, ratio: f32) {
        self.parameters.effects[2][3] = ratio.clamp(0.01, 100.);
    }

    /// The picture this local pass is given has had `gain` of exposure: its
    /// lighting sliders, which come before Exposure in the global pass, act
    /// on the tones it had before.
    pub fn set_exposed(&mut self, gain: f32) {
        self.parameters.tone[1] = gain.clamp(1e-4, 1e4);
    }

    pub fn set_render_scale(&mut self, scale: f32) {
        self.parameters.effects[1][3] = scale.max(1e-4);
    }

    /// This pass renders the part of a `width` x `height` picture whose
    /// top-left corner is at (`x`, `y`).
    pub fn set_region(&mut self, x: u32, y: u32, width: u32, height: u32) {
        self.parameters.region = [x, y, width, height];
    }

    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Caller supplies a content/decoder revision, not merely a filename.
    /// Output is fixed to encoded sRGB in this revision; future destinations
    /// must be added to this key before introducing a render cache.
    pub fn fingerprint(&self, source_revision: &str) -> String {
        let mut hash = blake3::Hasher::new();
        hash.update(b"darkroom-index-color-v3-audit-2026-09-22\0");
        hash.update(&serde_json::to_vec(&self.config).expect("validated finite config"));
        // The cube's contents, not the path it was read from.
        if let Some(cube) = &self.cube {
            hash.update(cube.digest.as_bytes());
        }
        if let Some(look) = &self.look {
            hash.update(bytemuck::cast_slice(&padded_lattice(look)));
            hash.update(bytemuck::bytes_of(&self.parameters.look));
            hash.update(bytemuck::bytes_of(&self.parameters.look_flags));
        }
        hash.update(bytemuck::bytes_of(&self.parameters.effects));
        hash.update(bytemuck::bytes_of(&self.parameters.domain));
        if let Some((input, output)) = &self.domain {
            hash.update(bytemuck::cast_slice(&input.entries));
            hash.update(bytemuck::cast_slice(&output.entries));
        }
        if let Some(neighbourhood) = &self.neighbourhood {
            hash.update(bytemuck::cast_slice(neighbourhood.as_slice()));
        }
        hash.update(source_revision.as_bytes());
        hash.finalize().to_hex().to_string()
    }
}

/// A LUT's lattice as the GPU reads it: each entry padded to `vec4`.
pub(crate) fn padded_lattice(lut: &crate::lut_processing::Lut) -> Vec<[f32; 4]> {
    lut.data
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2], 0.])
        .collect()
}

/// Per band (red, orange, yellow, green, aqua, blue, purple, magenta), how
/// much stronger or weaker than the shader's mixer strength Lightroom's is:
/// raising saturation, darkening and lightening.
const MIXER_SATURATE: [f32; 8] = [1.35, 1.71, 1.81, 2.5, 2.5, 2.0, 1.24, 1.0];
const MIXER_DARKEN: [f32; 8] = [1.02, 0.96, 1.04, 1.0, 0.8, 1.42, 2.07, 0.8];
const MIXER_LIGHTEN: [f32; 8] = [0.88, 1.28, 1.14, 1.18, 0.86, 1.15, 1.38, 0.82];
