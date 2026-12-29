//! Sharpening, texture, clarity, structure and noise reduction for v3.
//!
//! Everything else in v3 is pointwise, which is why its GPU pass can walk the
//! image in one-dimensional chunks: no pixel needs its neighbours. Detail is
//! the opposite — every one of these controls is defined by a neighbourhood —
//! so it runs as its own stage, on the prepared image, before the pointwise
//! pass.
//!
//! **What it acts on.** Luminance, in log2. Working on luminance and scaling
//! RGB by the ratio means sharpening cannot put colour fringes on an edge, and
//! working in stops means a control does the same thing in the shadows as in
//! the highlights instead of being dominated by the bright end. Colour noise
//! reduction is the one exception, and acts on chromaticity — the colour with
//! the luminance divided out — so it cannot change brightness at all.
//!
//! **Radii.** In full-resolution pixels, scaled with the preview so a control
//! keeps its size relative to the photograph. Sharpening at one pixel cannot
//! be shown faithfully in a small preview — no preview can — so it is only
//! exact at 100%.
//!
//! **Sharpening and noise reduction are Lightroom's**, slider for slider
//! (Amount, Radius, Detail and Masking; Color and Luminance noise reduction
//! with their Detail, Smoothness and Contrast), fitted to its exports by
//! tools/fit_sharpen.py (sharpen_table.rs).
//!
//! **The tiling contract.** A large export is processed in horizontal strips,
//! each read with a halo wider than every filter that runs on it, so a strip
//! boundary never changes a pixel: `strips_match_the_whole_image` holds that
//! to within float rounding. Horizontal passes see whole rows either way; the
//! vertical ones accumulate in f64 so starting a running sum at a different
//! row changes nothing a person or an eight-bit file could see.

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Scene light as it reaches the screen, near enough for light to be scattered
/// by it: its own up to a bright midtone, then easing into white at 1. A lamp or
/// a window is stored many times brighter than white (about 80 in a finished
/// picture), and a few percent of that would flood what is around it.
pub(super) fn as_shown(light: f32) -> f32 {
    const KNEE: f32 = 0.5;
    if light <= KNEE {
        return light;
    }
    let over = (light - KNEE) / (1. - KNEE);
    KNEE + (1. - KNEE) * over / (1. + over)
}

/// Colour noise reduction eases off over this light (a pixel's brightest
/// channel), a little under white to a little over.
const NOISE_FREE: [f32; 2] = [0.5, 1.5];

/// Radii, in full-resolution pixels, matching the previous engine's.
const SHARPEN_SIGMA: f32 = 1.0;
const STRUCTURE_SIGMA: f32 = 40.0;
/// Negative Dehaze's scattering blurs, as the texture and structure radii.
const HAZE_FINE_SIGMA: f32 = 3.5;
const HAZE_BROAD_SIGMA: f32 = 120.0;
/// Sharpening's tone weighting judges each pixel's tone from the luminance
/// blurred this much, so the weight is as smooth as the picture.
const TONE_SIGMA: f32 = 2.0;
/// Colour noise is judged against a local mean this wide (full-resolution
/// pixels): high-ISO colour noise comes in blotches several pixels across.
const NOISE_RADIUS: f32 = 4.0;
/// How the colour noise judged at a preview's size follows the scale
/// (measured on an ISO 12800 frame: 1.3x the full-size figure at 0.43).
const PREVIEW_NOISE_POWER: f32 = -0.31;
/// The smallest blur that still does something at preview scale.
const MIN_SIGMA: f32 = 0.6;
/// Offset before the logarithm, so black is a finite number of stops down
/// (about 14 below white) rather than minus infinity.
const LOG_FLOOR: f32 = 1.0 / 16384.0;
/// Mid grey in log2, the centre of clarity's midtone weighting.
const MID_GREY_LOG: f32 = -2.473_931_2;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Detail {
    /// -100..150: Lightroom's Sharpening Amount (40 is its default for a
    /// RAW). Negative softens.
    pub sharpening: f32,
    /// 0.5..3.0: Lightroom's Radius, the size of the detail sharpened.
    pub sharpen_radius: f32,
    /// 0..100: Lightroom's Detail. Low holds back the halos on strong edges;
    /// high sharpens the finest texture harder.
    pub sharpen_detail: f32,
    /// 0..100: Lightroom's Masking. Higher leaves smooth areas unsharpened
    /// and sharpens only edges.
    pub sharpen_masking: f32,
    /// 0..80. Detail smaller than this is left unsharpened, so noise is not.
    pub threshold: f32,
    pub texture: f32,
    pub clarity: f32,
    pub structure: f32,
    /// 0..100: Lightroom's (luminance) Noise Reduction.
    pub luminance_noise: f32,
    /// 0..100: its Detail. Higher keeps more fine detail.
    pub luminance_noise_detail: f32,
    /// 0..100: its Contrast. Higher keeps more local contrast.
    pub luminance_noise_contrast: f32,
    /// 0..100: Lightroom's Color Noise Reduction (25 is its default for a
    /// RAW).
    pub color_noise: f32,
    /// 0..100: its Detail. Higher keeps small colour detail.
    pub color_noise_detail: f32,
    /// 0..100: its Smoothness. Higher also smooths broad colour mottling.
    pub color_noise_smoothness: f32,
    /// -100..100. Positive removes haze, negative adds it.
    pub dehaze: f32,
}

impl Default for Detail {
    fn default() -> Self {
        Self {
            sharpening: 0.,
            sharpen_radius: 1.,
            sharpen_detail: 25.,
            sharpen_masking: 0.,
            threshold: 0.,
            texture: 0.,
            clarity: 0.,
            structure: 0.,
            luminance_noise: 0.,
            luminance_noise_detail: 50.,
            luminance_noise_contrast: 0.,
            color_noise: 0.,
            color_noise_detail: 50.,
            color_noise_smoothness: 50.,
            dehaze: 0.,
        }
    }
}

impl Detail {
    pub fn validate(&self) -> Result<()> {
        let within = |v: f32, a: f32, b: f32| v.is_finite() && (a..=b).contains(&v);
        ensure!(
            within(self.sharpening, -100., 150.),
            "Sharpening must be within -100..150"
        );
        ensure!(
            within(self.sharpen_radius, 0.5, 3.0),
            "Sharpening radius must be within 0.5..3"
        );
        for v in [
            self.sharpen_detail,
            self.sharpen_masking,
            self.luminance_noise_detail,
            self.luminance_noise_contrast,
            self.color_noise_detail,
            self.color_noise_smoothness,
        ] {
            ensure!(
                within(v, 0., 100.),
                "Sharpening and noise reduction settings must be within 0..100"
            );
        }
        for v in [self.texture, self.clarity, self.structure, self.dehaze] {
            ensure!(
                within(v, -100., 100.),
                "Detail controls must be within -100..100"
            );
        }
        ensure!(
            within(self.threshold, 0., 80.),
            "Sharpening threshold must be within 0..80"
        );
        ensure!(
            within(self.luminance_noise, 0., 100.) && within(self.color_noise, 0., 100.),
            "Noise reduction must be within 0..100"
        );
        Ok(())
    }

    /// A RAW opens as in Lightroom, with its default Sharpening (40) and
    /// Color Noise Reduction (25), wherever `given` (the saved `v3.detail`)
    /// leaves them unset. A rendered photograph opens with neither.
    pub fn with_raw_defaults(mut self, given: &serde_json::Value) -> Self {
        let unset = |key: &str| given.get(key).is_none_or(|v| v.is_null());
        if unset("sharpening") {
            self.sharpening = 40.;
        }
        if unset("color_noise") {
            self.color_noise = 25.;
        }
        self
    }

    /// The threshold only means something while there is sharpening to gate.
    pub fn is_neutral(&self) -> bool {
        self.sharpening == 0.
            && self.texture == 0.
            && self.clarity == 0.
            && self.structure == 0.
            && self.luminance_noise == 0.
            && self.color_noise == 0.
            && self.dehaze == 0.
    }
}

/// Filter sizes for one image scale, fixed before any pixel is touched so the
/// halo can be computed from exactly what will run.
struct Plan {
    sharpen: Option<Sharpen>,
    /// Negative sharpening: one-pixel softening.
    soften: Option<Gaussian>,
    /// Texture and Clarity: local contrast at several sizes, each band with
    /// its own amount (detail_table.rs, fitted to Lightroom's).
    texture: Vec<(Gaussian, f32)>,
    clarity: Vec<(Gaussian, f32)>,
    /// Positive Dehaze's local contrast beyond its haze removal (Lightroom's
    /// raises contrast at every scale, the broadest included).
    dehaze_bands: Vec<(Gaussian, f32)>,
    structure: Option<Gaussian>,
    luminance: Option<LuminanceNr>,
    colour: Option<ColourNr>,
    /// Dehaze: the dark channel's minimum-filter radius and the guided
    /// filter's radius that refines the transmission map.
    dehaze: bool,
    /// Negative Dehaze's scattering: the fine and broad blurs light is mixed
    /// toward, and how much of each (its veil curve and colour are the
    /// grading pass's).
    haze: Option<(Gaussian, Gaussian, [f32; 2])>,
}

/// Lightroom's sharpening at one scale: bands (the log luminance less its
/// exact Gaussian blur at `sigma` preview pixels) with their amounts, the
/// soft limit (stops) on their sum, and the edge mask's thresholds (log2
/// per full-resolution pixel).
struct Sharpen {
    bands: Vec<(f32, f32)>,
    limit: f32,
    mask: Option<[f32; 2]>,
    scale: f32,
}

impl Sharpen {
    fn new(detail: &Detail, scale: f32) -> Option<Self> {
        use super::sharpen_table as t;
        if detail.sharpening <= 0. {
            return None;
        }
        // Lightroom was measured at Detail 25 and 75; between and beyond them
        // the kernel's shape and the limit move in proportion.
        let along = ((detail.sharpen_detail - 25.) / 50.).clamp(-0.5, 1.5);
        let strength = (detail.sharpening / 40.).powf(t::POWER);
        // Radius was measured at 0.5, 1 and 2. Lightroom's changes which size
        // of detail is sharpened far more than how hard: by log radius, the
        // kernel and limit move by the difference Radius 0.5 or 2 makes, and
        // on past 2 in proportion.
        let (radius_amounts, radius_limit, toward) = {
            let r = detail.sharpen_radius.max(0.5).log2();
            if r < 0. {
                (t::R05, t::R05_LIMIT, -r)
            } else {
                (t::R2, t::R2_LIMIT, r)
            }
        };
        let full: Vec<(f32, f32)> = (0..3)
            .map(|j| {
                let shape = t::D25[j]
                    + (t::D75[j] - t::D25[j]) * along
                    + (radius_amounts[j] - t::D25[j]) * toward;
                (t::SIGMAS[j] * detail.sharpen_radius, shape * strength)
            })
            .collect();
        let bands = if scale >= 0.999 {
            full
        } else {
            preview_bands(&full, scale)
        };
        let limit = (t::D25_LIMIT.ln()
            + (t::D75_LIMIT.ln() - t::D25_LIMIT.ln()) * along
            + (radius_limit.ln() - t::D25_LIMIT.ln()) * toward)
            .exp();
        let mask = (detail.sharpen_masking > 0.)
            .then(|| t::MASKING_50.map(|v| v * detail.sharpen_masking / 50.));
        Some(Self {
            bands,
            limit,
            mask,
            scale,
        })
    }

    fn reach(&self) -> usize {
        let bands = self
            .bands
            .iter()
            .map(|&(s, _)| exact_radius(s))
            .max()
            .unwrap_or(0);
        let mask = self.mask.map_or(0, |_| exact_radius(self.scale) + 1);
        bands.max(mask).max(exact_radius(TONE_SIGMA * self.scale))
    }
}

/// Sharpening for a preview smaller than the photograph. Its bands shrink
/// below a pixel there, and a blur that small does almost nothing, so the
/// preview would look softer than the full-size result shrunk (measured: at
/// 0.43 of the size, 1.15x on the finest preview detail against Lightroom's
/// 1.41x). Instead: the full-size bands' response at the frequencies the
/// preview can show, `full` at frequency f x scale, matched (least squares)
/// by bands the preview can hold, at the same sizes but none under half a
/// preview pixel.
fn preview_bands(full: &[(f32, f32)], scale: f32) -> Vec<(f32, f32)> {
    let response = |sigma: f32, f: f32| {
        // 1 minus the sampled kernel's response: what a band passes.
        let r = exact_radius(sigma);
        if r == 0 || sigma <= 0.0 {
            return 0.0;
        }
        let (mut sum, mut at) = (0.0f32, 0.0f32);
        for n in -(r as i32)..=(r as i32) {
            let w = (-(n * n) as f32 / (2.0 * sigma * sigma)).exp();
            sum += w;
            at += w * (std::f32::consts::TAU * f * n as f32).cos();
        }
        1.0 - at / sum
    };
    let sigmas: Vec<f32> = full
        .iter()
        .enumerate()
        .map(|(j, &(s, _))| (s * scale).max(0.5 * (j + 1) as f32))
        .collect();
    let freqs: Vec<f32> = (1..=40).map(|i| i as f32 / 80.0).collect();
    let target: Vec<f32> = freqs
        .iter()
        .map(|&f| full.iter().map(|&(s, a)| a * response(s, f * scale)).sum())
        .collect();
    // Normal equations, with a little ridge so near-equal bands stay tame.
    let n = sigmas.len();
    let basis: Vec<Vec<f32>> = sigmas
        .iter()
        .map(|&s| freqs.iter().map(|&f| response(s, f)).collect())
        .collect();
    let mut m = vec![vec![0f64; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = basis[i]
                .iter()
                .zip(&basis[j])
                .map(|(a, b)| f64::from(a * b))
                .sum();
        }
        m[i][i] += 1e-4;
        m[i][n] = basis[i]
            .iter()
            .zip(&target)
            .map(|(a, b)| f64::from(a * b))
            .sum();
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
            .unwrap();
        m.swap(col, pivot);
        for row in 0..n {
            if row != col && m[col][col].abs() > 1e-12 {
                let k = m[row][col] / m[col][col];
                let pivot_row = m[col].clone();
                for (v, p) in m[row].iter_mut().zip(&pivot_row).skip(col) {
                    *v -= k * p;
                }
            }
        }
    }
    sigmas
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let a = if m[i][i].abs() > 1e-12 {
                m[i][n] / m[i][i]
            } else {
                0.0
            };
            (s, a as f32)
        })
        .collect()
}

/// Luminance noise reduction: a guided filter on the log luminance, with
/// some of the local contrast it flattened given back (Contrast).
struct LuminanceNr {
    radius: usize,
    eps: f32,
    /// How much of the smoothed luminance is mixed in.
    mix: f32,
    contrast: Option<(Gaussian, f32)>,
}

/// Colour noise reduction, as Lightroom's. It smooths opponent colour in
/// cube-root light (as Lab's a* and b* see it, so brightness noise cannot
/// leave colour flicker behind) and rebuilds each pixel at its own
/// luminance. A fine stage (a guided filter steered by luminance), then an
/// adaptive one that smooths colour variation within the photo's own colour
/// noise over a wide area while keeping colour edges (a guided filter
/// steered by the colour itself). Measured: on an ISO 12800 photo
/// Lightroom's 25 removes 95% of colour variation out to 8 px; on a clean
/// one, mostly the single-pixel speckle.
struct ColourNr {
    radius: usize,
    eps: f32,
    mix: f32,
    /// The adaptive stage's radius, how many times the noise counts as
    /// noise (growing as (noise / 0.01) ^ power: Lightroom's is
    /// disproportionately stronger on a noisy photo), how much is mixed in.
    adaptive: (usize, f32, f32, f32),
    /// The noise estimate's neighbourhood.
    noise_radius: usize,
    /// Blur of the colour guide: one full-resolution pixel.
    guide_sigma: f32,
}

impl ColourNr {
    fn new(detail: &Detail, scale: f32) -> Option<Self> {
        if detail.color_noise <= 0. {
            return None;
        }
        // Measured at Lightroom's 25, 50 and 100 (Detail and Smoothness 50),
        // and at Detail 100. Above 25 Lightroom removes about the same share
        // of the colour noise and counts more as noise; below, the mixes
        // scale down. Detail is how much is removed: at 100 a fifth as much,
        // so colour detail stays. Smoothness widens the adaptive stage (its
        // export changed too little to fit).
        use super::sharpen_table as t;
        let [radius, eps, mix, radius2, k, mix2, power] = t::COLOUR_25;
        let c = detail.color_noise / 25.;
        // By log amount: 25, 50, 100.
        let (k_amount, mix_amount, mix2_amount) = if c <= 1. {
            (1., mix * c, mix2 * c)
        } else {
            let at = c.log2().min(2.);
            let (from, to, along) = if at <= 1. {
                ([1., mix, mix2], t::COLOUR_A50, at)
            } else {
                (t::COLOUR_A50, t::COLOUR_A100, at - 1.)
            };
            let lerp = |i: usize| from[i] + (to[i] - from[i]) * along;
            (
                (from[0].ln() + (to[0].ln() - from[0].ln()) * along).exp(),
                lerp(1),
                lerp(2),
            )
        };
        let toward_detail = (detail.color_noise_detail - 50.) / 50.;
        let [k_d100, mix_d100, mix2_d100] = t::COLOUR_D100;
        let (k_detail, mix, mix2) = if toward_detail >= 0. {
            (
                k_d100.powf(toward_detail),
                (mix_amount + (mix_d100 - mix) * toward_detail).clamp(0., 1.),
                (mix2_amount + (mix2_d100 - mix2) * toward_detail).clamp(0., 1.),
            )
        } else {
            // Below 50 (not measured): more of it goes, and more counts as
            // noise, toward all of it at Detail 0.
            let more = -toward_detail;
            (
                2f32.powf(more),
                mix_amount + (1. - mix_amount) * more,
                mix2_amount + (1. - mix2_amount) * more,
            )
        };
        let smooth = 0.5 + detail.color_noise_smoothness / 100.;
        Some(Self {
            radius: ((radius * scale).round() as usize).max(1),
            eps,
            mix,
            adaptive: (
                ((radius2 * smooth * scale).round() as usize).max(1),
                k * k_amount * k_detail,
                mix2,
                power,
            ),
            guide_sigma: scale,
            noise_radius: ((NOISE_RADIUS * scale).round() as usize).max(1),
        })
    }
}

impl Plan {
    fn new(detail: &Detail, scale: f32) -> Self {
        let band = |amount: f32, sigma: f32| {
            (amount != 0.).then(|| Gaussian::new((sigma * scale).max(MIN_SIGMA)))
        };
        Self {
            sharpen: Sharpen::new(detail, scale),
            soften: band(detail.sharpening.min(0.), SHARPEN_SIGMA),
            texture: bands(
                detail.texture,
                &super::detail_table::TEXTURE_SIGMAS,
                &super::detail_table::TEXTURE,
                scale,
            ),
            clarity: bands(
                detail.clarity,
                &super::detail_table::CLARITY_SIGMAS,
                &super::detail_table::CLARITY,
                scale,
            ),
            dehaze_bands: bands(
                detail.dehaze.max(0.),
                &super::detail_table::DEHAZE_SIGMAS,
                &super::detail_table::DEHAZE,
                scale,
            ),
            structure: band(detail.structure, STRUCTURE_SIGMA),
            luminance: (detail.luminance_noise > 0.).then(|| {
                // Measured at Lightroom's 50 (Detail 50, Contrast 0): a guided
                // filter by the log luminance itself. What counts as noise
                // grows with the amount (its spread in proportion), and
                // Detail lowers the bar (not yet measured away from 50).
                let [radius, eps, mix] = super::sharpen_table::LUMINANCE_50;
                let s = detail.luminance_noise / 50.;
                LuminanceNr {
                    radius: ((radius * scale).round() as usize).max(1),
                    eps: eps * s * s * 2f32.powf((50. - detail.luminance_noise_detail) / 25.)
                        + 1e-8,
                    mix,
                    contrast: (detail.luminance_noise_contrast > 0.).then(|| {
                        (
                            Gaussian::new((1.5 * scale).max(MIN_SIGMA)),
                            0.5 * detail.luminance_noise_contrast / 100.,
                        )
                    }),
                }
            }),
            colour: ColourNr::new(detail, scale),
            dehaze: detail.dehaze > 0.,
            haze: (detail.dehaze < 0.).then(|| {
                let a = (-detail.dehaze / 100.).min(1.0);
                let [half, full] = super::dehaze_table::SCATTER;
                let mix: [f32; 2] = if a <= 0.5 {
                    std::array::from_fn(|i| half[i] * a * 2.0)
                } else {
                    std::array::from_fn(|i| half[i] + (full[i] - half[i]) * (a * 2.0 - 1.0))
                };
                (
                    Gaussian::new((HAZE_FINE_SIGMA * scale).max(MIN_SIGMA)),
                    Gaussian::new((HAZE_BROAD_SIGMA * scale).max(MIN_SIGMA)),
                    mix,
                )
            }),
        }
    }

    /// How far any output pixel can see, in rows. Stages run in sequence, so
    /// their reaches add: the bands read the denoised luminance, which read
    /// its own neighbourhood first. A guided filter reads twice its radius.
    fn halo(&self) -> usize {
        let bands = [&self.soften, &self.structure]
            .into_iter()
            .flatten()
            .chain(
                self.texture
                    .iter()
                    .chain(&self.clarity)
                    .chain(&self.dehaze_bands)
                    .map(|(g, _)| g),
            )
            .map(|g| g.support())
            .max()
            .unwrap_or(0)
            .max(self.sharpen.as_ref().map_or(0, Sharpen::reach));
        let luminance = self.luminance.as_ref().map_or(0, |n| {
            2 * n.radius + n.contrast.map_or(0, |(g, _)| g.support())
        });
        let color = self.colour.as_ref().map_or(0, |n| {
            2 * n.radius + exact_radius(n.guide_sigma) + 2 * n.adaptive.0
        });
        // Removing haze reads no neighbours: how hazy each part is comes
        // from the whole picture (`HazeMap`).
        let haze = self.haze.map_or(0, |(_, broad, _)| broad.support());
        haze + luminance + color.max(bands)
    }
}

/// A control's bands at slider `value` (-100..100): each band's amount from
/// the table's +50, +100, -50 and -100 columns, straight between them and
/// toward zero (Lightroom's 50 is not half its 100).
fn bands<const N: usize>(
    value: f32,
    sigmas: &[f32; N],
    table: &[[f32; 4]; N],
    scale: f32,
) -> Vec<(Gaussian, f32)> {
    if value == 0. {
        return Vec::new();
    }
    let a = (value.abs() / 100.).min(1.0);
    let (half, full) = if value > 0. { (0, 1) } else { (2, 3) };
    (0..N)
        .map(|b| {
            let amount = if a <= 0.5 {
                table[b][half] * a * 2.0
            } else {
                table[b][half] + (table[b][full] - table[b][half]) * (a * 2.0 - 1.0)
            };
            (Gaussian::new((sigmas[b] * scale).max(MIN_SIGMA)), amount)
        })
        .collect()
}

/// A Gaussian approximated by three box passes, which costs the same at any
/// radius — structure's 40 pixels at full resolution included.
#[derive(Clone, Copy)]
pub(super) struct Gaussian {
    radii: [usize; 3],
}

impl Gaussian {
    pub(super) fn new(sigma: f32) -> Self {
        let n = 3.0f32;
        let ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
        let mut low = ideal.floor() as i32;
        if low % 2 == 0 {
            low -= 1;
        }
        let low = low.max(1);
        let high = low + 2;
        let lowf = low as f32;
        let m = ((12.0 * sigma * sigma - n * lowf * lowf - 4.0 * n * lowf - 3.0 * n)
            / (-4.0 * lowf - 4.0))
            .round() as i32;
        let width = |i: i32| if i < m { low } else { high };
        Self {
            radii: std::array::from_fn(|i| ((width(i as i32) - 1) / 2) as usize),
        }
    }

    pub(super) fn support(&self) -> usize {
        self.radii.iter().sum()
    }
}

/// Apply `detail` to an image in `primaries`, whose longer edge is `scale`
/// times the full-resolution photograph's.
/// What the detail stage needs to know about the whole photograph when it
/// is handed only part of it (a zoomed-in region): its colour noise
/// (`photo_colour_noise`, at full resolution, so every render of it reduces
/// it alike whatever its size), its haze colour (`airlight`) and how hazy
/// each part of it is. Measured on the image itself when not given.
#[derive(Clone, Copy, Default)]
pub struct Whole<'a> {
    pub noise: Option<f32>,
    pub airlight: Option<[f32; 3]>,
    pub haze: Option<Haze<'a>>,
    /// Channels below zero are part of the colour (`full_colour`).
    pub full_colour: bool,
}

/// Whether colour noise reduction keeps channels below zero: in a RAW shown
/// through a camera profile they are how a colour past sRGB's edge is
/// written, and a blue stage light is far below zero in red. The classic
/// look's edits were made with them cut off, and stay so (its red and green
/// lights would turn harsh), and in wide-gamut primaries, whose luminance
/// does not grow with blue, they are only noise.
pub fn full_colour(frame: &super::input::DecodedFrame) -> bool {
    frame.classic_patch_scale.is_some() && frame.color.primaries == super::config::Primaries::Srgb
}

/// How hazy each pixel of an image is (0 none, 1 nothing but haze).
#[derive(Clone, Copy)]
pub enum Haze<'a> {
    /// The picture's map, and where in the picture the image starts.
    Map(&'a HazeMap, (u32, u32)),
    /// Read already, one value a pixel, and how much of it an earlier
    /// Dehaze (0..1) took off: a mask's Dehaze reads the haze of the
    /// photo, and adds to the whole photo's Dehaze. With the haze's colour
    /// in the picture as it now is, and the row of it the image starts at.
    Read(&'a [f32], f32, &'a HazeColour, u32),
}

/// How far, in pixels at `scale`, any output pixel of `detail` can see: a
/// part of a picture processed with this much more around it gives the same
/// pixels as the whole picture would.
pub fn reach(detail: &Detail, scale: f32) -> usize {
    if detail.is_neutral() {
        return 0;
    }
    Plan::new(detail, scale).halo()
}

pub fn apply(
    image: &mut image::Rgba32FImage,
    detail: &Detail,
    luminance_weights: [f32; 3],
    scale: f32,
    whole: Whole,
) {
    if detail.is_neutral() {
        return;
    }
    let (width, height) = image.dimensions();
    // Strips only pay for themselves once a whole-image pass would hold
    // several full-resolution planes at once.
    let strip = if (width as usize) * (height as usize) > 8_000_000 {
        1024
    } else {
        height as usize
    };
    apply_in_strips(image, detail, luminance_weights, scale, strip, whole);
}

/// The photograph's colour noise at full resolution: `chroma_noise` over a
/// grid of samples (a whole frame's statistic, and stable from a few
/// hundred thousand pixels), measured once per photo.
pub fn photo_colour_noise(image: &image::Rgba32FImage, full_colour: bool) -> f32 {
    const SIDE: u32 = 384;
    let (w, h) = image.dimensions();
    if w <= SIDE * 2 || h <= SIDE * 2 {
        return chroma_noise(
            image.as_raw(),
            w as usize,
            h as usize,
            1.0,
            NOISE_RADIUS as usize,
            full_colour,
        );
    }
    let mut samples = Vec::new();
    for gy in 0..3 {
        for gx in 0..3 {
            let x = (w - SIDE) * (2 * gx + 1) / 6;
            let y = (h - SIDE) * (2 * gy + 1) / 6;
            let crop = image::imageops::crop_imm(image, x, y, SIDE, SIDE).to_image();
            samples.push(chroma_noise(
                crop.as_raw(),
                SIDE as usize,
                SIDE as usize,
                1.0,
                NOISE_RADIUS as usize,
                full_colour,
            ));
        }
    }
    samples.sort_by(f32::total_cmp);
    samples[samples.len() / 2]
}

fn apply_in_strips(
    image: &mut image::Rgba32FImage,
    detail: &Detail,
    weights: [f32; 3],
    scale: f32,
    strip_rows: usize,
    whole: Whole,
) {
    let photo_noise = whole.noise;
    let plan = Plan::new(detail, scale);
    let (width, height) = (image.width() as usize, image.height() as usize);
    let halo = plan.halo();
    // The colour of the haze belongs to the whole photograph. Estimated per
    // strip, two strips would disagree about it and the seam would show.
    let airlight = plan
        .dehaze
        .then(|| whole.airlight.unwrap_or_else(|| airlight(image.as_raw())));
    let own_map;
    let haze = match (airlight, whole.haze) {
        (None, _) => None,
        (_, Some(haze)) => Some(haze),
        (Some(a), None) => {
            let raw = image.as_raw();
            own_map = HazeMap::of((image.width(), image.height()), scale, a, weights, |i| {
                [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2]]
            });
            Some(Haze::Map(&own_map, (0, 0)))
        }
    };
    // The haze of the rows from `top`.
    let haze_from = |top: usize| {
        haze.map(|haze| match haze {
            Haze::Map(map, (x, y)) => Haze::Map(map, (x, y + top as u32)),
            Haze::Read(plane, done, colour, row) => {
                Haze::Read(&plane[top * width..], done, colour, row + top as u32)
            }
        })
    };
    // So is its colour noise, which colour noise reduction adapts to. It is
    // judged at this size (`here`) and for the photograph (`photo`), and the
    // two follow from the photograph's own noise by the same rule at every
    // size, so a preview, a zoomed region and an export of one photo never
    // disagree. The rule is what measuring at each size gave (the noise
    // filter's own reach shrinks with the preview), which is also what makes
    // a preview match Lightroom's full-size result shrunk.
    let noise = plan.colour.as_ref().map(|nr| {
        let s = scale.min(1.0);
        let here = match photo_noise {
            Some(photo) => photo * s.powf(PREVIEW_NOISE_POWER),
            None => chroma_noise(
                image.as_raw(),
                width,
                height,
                nr.guide_sigma,
                nr.noise_radius,
                whole.full_colour,
            ),
        };
        (here, here / s)
    });
    let row = width * 4;
    if strip_rows >= height {
        let processed = process(
            image.as_raw(),
            width,
            height,
            detail,
            &plan,
            weights,
            airlight.zip(haze_from(0)),
            noise,
            whole.full_colour,
        );
        image.as_mut().copy_from_slice(&processed);
        return;
    }
    // Each strip is written back as soon as it is done, so the picture is
    // never copied whole. The rows the next strip still has to read as they
    // were (its upper halo) are kept aside before they are overwritten.
    let mut kept: Vec<f32> = Vec::new();
    let mut kept_from = 0;
    let mut start = 0;
    while start < height {
        let end = (start + strip_rows).min(height);
        let top = start.saturating_sub(halo);
        let bottom = (end + halo).min(height);
        let mut region = Vec::with_capacity((bottom - top) * row);
        region.extend_from_slice(&kept[(top - kept_from) * row..]);
        region.extend_from_slice(&image.as_raw()[start * row..bottom * row]);
        let processed = process(
            &region,
            width,
            bottom - top,
            detail,
            &plan,
            weights,
            airlight.zip(haze_from(top)),
            noise,
            whole.full_colour,
        );
        drop(region);
        let next_top = end.saturating_sub(halo);
        let mut next_kept = Vec::with_capacity((end - next_top) * row);
        if next_top < start {
            next_kept.extend_from_slice(&kept[(next_top - kept_from) * row..]);
        }
        next_kept.extend_from_slice(&image.as_raw()[next_top.max(start) * row..end * row]);
        kept = next_kept;
        kept_from = next_top;
        let skip = (start - top) * row;
        image.as_mut()[start * row..end * row]
            .copy_from_slice(&processed[skip..skip + (end - start) * row]);
        start = end;
    }
}

/// One region, whole. Its edges are treated as image edges, which is exactly
/// why a strip is read with a halo.
#[allow(clippy::too_many_arguments)]
fn process(
    rgba: &[f32],
    width: usize,
    height: usize,
    detail: &Detail,
    plan: &Plan,
    weights: [f32; 3],
    haze: Option<([f32; 3], Haze)>,
    noise: Option<(f32, f32)>,
    full_colour: bool,
) -> Vec<f32> {
    let pixels = width * height;
    // Negative Dehaze scatters light: a share mixed toward a fine and a broad
    // blur, in linear light, so bright areas glow into their surroundings and
    // fine detail goes soft first, as Lightroom's does (measured: at -100 it
    // keeps 40% of the finest detail and 55% of the broadest). What scatters is
    // the light as shown (`as_shown`), where a window is only white.
    let scattered;
    let rgba = match plan.haze {
        Some((fine, broad, [f_fine, f_broad])) => {
            let channels: Vec<Vec<f32>> = (0..4)
                .map(|c| (0..pixels).map(|i| as_shown(rgba[i * 4 + c])).collect())
                .collect();
            let blurred_fine: Vec<Vec<f32>> = channels[..3]
                .iter()
                .map(|p| blur(p, width, height, fine))
                .collect();
            let blurred_broad: Vec<Vec<f32>> = channels[..3]
                .iter()
                .map(|p| blur(p, width, height, broad))
                .collect();
            let mut out = rgba.to_vec();
            out.par_chunks_mut(4).enumerate().for_each(|(i, px)| {
                for c in 0..3 {
                    let own = channels[c][i];
                    px[c] +=
                        (blurred_fine[c][i] - own) * f_fine + (blurred_broad[c][i] - own) * f_broad;
                }
            });
            scattered = out;
            &scattered[..]
        }
        None => rgba,
    };
    // Dehaze first: it changes colour as well as brightness, and every later
    // stage should act on the clearer image.
    let dehazed;
    let rgba = match haze {
        Some((a, haze)) => {
            dehazed = dehaze(rgba, width, detail.dehaze / 100., a, haze, weights);
            &dehazed[..]
        }
        None => rgba,
    };
    let luminance: Vec<f32> = (0..pixels)
        .into_par_iter()
        .map(|i| brightness(&rgba[i * 4..i * 4 + 3], weights).0)
        .collect();
    let log: Vec<f32> = luminance
        .par_iter()
        .map(|y| (y.max(0.0) + LOG_FLOOR).log2())
        .collect();

    // Noise first: sharpening afterwards should not be sharpening the noise.
    let denoised = match &plan.luminance {
        Some(nr) => {
            let mut smooth = guided(&log, &log, width, height, nr.radius, nr.eps);
            smooth
                .par_iter_mut()
                .zip(log.par_iter())
                .for_each(|(s, l)| *s = l + (*s - l) * nr.mix);
            // Contrast: give back some of what was flattened, blurred first so
            // the pixel noise does not come back with it.
            if let Some((g, share)) = nr.contrast {
                let lost: Vec<f32> = log.par_iter().zip(&smooth).map(|(l, s)| l - s).collect();
                let lost = blur(&lost, width, height, g);
                smooth
                    .par_iter_mut()
                    .zip(lost.par_iter())
                    .for_each(|(s, d)| *s += share * d);
            }
            smooth
        }
        None => log,
    };

    let mut graded = denoised.clone();
    let mut add_band =
        |gaussian: Option<Gaussian>, amount: f32, limit: f32, midtones: bool, gate: f32| {
            let Some(gaussian) = gaussian else { return };
            let blurred = blur(&denoised, width, height, gaussian);
            graded
                .par_iter_mut()
                .zip(denoised.par_iter())
                .zip(blurred.par_iter())
                .for_each(|((out, l), b)| {
                    let mut d = l - b;
                    if gate > 0.0 {
                        d *= d * d / (d * d + gate * gate);
                    }
                    // A soft limit on how far a band can push a pixel, which is
                    // what keeps a large-radius control from drawing halos.
                    let d = limit * (d / limit).tanh();
                    let weight = if midtones {
                        (-((l - MID_GREY_LOG) / 3.0).powi(2)).exp()
                    } else {
                        1.0
                    };
                    *out += amount * d * weight;
                });
        };
    add_band(plan.soften, detail.sharpening / 100. * 1.5, 0.5, false, 0.0);
    for &(g, amount) in &plan.texture {
        add_band(Some(g), amount, 0.5, false, 0.0);
    }
    for &(g, amount) in &plan.clarity {
        add_band(Some(g), amount, 1.0, true, 0.0);
    }
    for &(g, amount) in &plan.dehaze_bands {
        add_band(Some(g), amount, 1.0, false, 0.0);
    }
    add_band(
        plan.structure,
        detail.structure / 100. * 0.6,
        1.0,
        false,
        0.0,
    );

    // Sharpening, as Lightroom's: the bands' sum soft-limited as a whole (the
    // limit is what holds a strong edge's halo back), gated by the threshold,
    // and masked to the edges.
    if let Some(sharp) = &plan.sharpen {
        let mut total = vec![0f32; pixels];
        // The threshold judges the detail itself (the middle band, before
        // any amplifying), not what sharpening makes of it.
        let mut detail_size = Vec::new();
        for (j, &(sigma, amount)) in sharp.bands.iter().enumerate() {
            let blurred = exact_gaussian(&denoised, width, height, sigma);
            total
                .par_iter_mut()
                .zip(denoised.par_iter())
                .zip(blurred.par_iter())
                .for_each(|((t, l), b)| *t += amount * (l - b));
            if j == 1 && detail.threshold > 0. {
                detail_size = denoised.iter().zip(&blurred).map(|(l, b)| l - b).collect();
            }
        }
        let mask = sharp.mask.map(|[lo, hi]| {
            let edges = edge_strength(&denoised, width, height, sharp.scale);
            edges
                .into_par_iter()
                .map(|e| {
                    // Per full-resolution pixel, so the mask is the same at
                    // every preview size.
                    let t = ((e * sharp.scale - lo) / (hi - lo).max(1e-6)).clamp(0., 1.);
                    t * t * (3. - 2. * t)
                })
                .collect::<Vec<f32>>()
        });
        // Lightroom sharpens the shadows (and a little the highlights) less
        // than the midtones: measured, at Sharpening 40 the finest detail
        // gains 1.1x below L* 12 and 1.7x in the midtones.
        let tone = exact_gaussian(&denoised, width, height, TONE_SIGMA * sharp.scale);
        let weight = |l: f32| {
            use super::sharpen_table::{TONE_KNOTS as K, TONES as W};
            // The tone as the tone zones judge it: the DaVinci Intermediate key.
            let x = super::spaces::encode_intermediate(f64::from((l.exp2() - LOG_FLOOR).max(0.0)))
                as f32;
            if x <= K[0] {
                return W[0];
            }
            for i in 1..K.len() {
                if x <= K[i] {
                    let t = (x - K[i - 1]) / (K[i] - K[i - 1]);
                    return W[i - 1] + (W[i] - W[i - 1]) * t;
                }
            }
            W[K.len() - 1]
        };
        let gate = detail.threshold * 0.004;
        let limit = sharp.limit;
        graded
            .par_iter_mut()
            .zip(total.par_iter())
            .enumerate()
            .for_each(|(i, (out, &t))| {
                let mut d = t;
                if gate > 0.0 {
                    let s = detail_size[i];
                    d *= s * s / (s * s + gate * gate);
                }
                let d = limit * (d / limit).tanh() * weight(tone[i]);
                *out += d * mask.as_ref().map_or(1.0, |m| m[i]);
            });
    }

    // Colour: opponent colour in cube-root light, smoothed, and each pixel
    // rebuilt at its own luminance, so colour noise reduction cannot change
    // brightness at all. Light past white counts as shown (`as_shown`): the
    // core of a lamp, stored many times brighter, spilled its colour over its
    // rim and drew a ring there.
    let lit = |i: usize| luminance[i] > 1e-6;
    let within_white = |px: &[f32]| {
        let most = px[0].max(px[1]).max(px[2]);
        if most > 0. {
            (as_shown(most) / most).cbrt()
        } else {
            1.
        }
    };
    let root = root_for(full_colour);
    let opponent: Option<[Vec<f32>; 2]> = plan.colour.as_ref().map(|nr| {
        let channel = |c: usize| -> Vec<f32> {
            (0..pixels)
                .into_par_iter()
                .map(|i| {
                    let px = &rgba[i * 4..i * 4 + 3];
                    (root(px[c]) - root(px[1])) * within_white(px)
                })
                .collect()
        };
        // The fine stage, steered by luminance (its statistics shared by both
        // channels).
        let steer = Guide1::new(&denoised, width, height, nr.radius, nr.eps);
        let fine = [0, 2].map(|c| {
            let o = channel(c);
            let smooth = steer.filter(&o);
            o.par_iter()
                .zip(smooth.par_iter())
                .map(|(o, s)| o + (s - o) * nr.mix)
                .collect::<Vec<f32>>()
        });
        // The adaptive stage, steered by the colour the fine stage left: it
        // smooths what is within the photo's own noise and keeps colour edges.
        let (radius2, k, mix2, power) = nr.adaptive;
        // What counts as noise is judged by the noise at this size; how
        // strongly, by the photograph's own (Lightroom's strength follows the
        // photograph, however small it is shown).
        let (n, photo) = noise.unwrap_or((0.0, 0.0));
        let eps = (k * n * (photo / 0.01).powf(power)).powi(2) + 1e-10;
        // What is left of the colour noise shrinks as the photo gets noisier.
        let mix2 = 1.0 - (1.0 - mix2) * (0.01 / photo.max(1e-6)).min(1.0);
        let guide = [0, 1].map(|j| exact_gaussian(&fine[j], width, height, nr.guide_sigma));
        let steer = Guide2::new(&guide[0], &guide[1], width, height, radius2, eps);
        fine.map(|o| {
            let smooth = steer.filter(&o);
            o.par_iter()
                .zip(smooth.par_iter())
                .map(|(o, s)| o + (s - o) * mix2)
                .collect()
        })
    });

    let mut out = rgba.to_vec();
    out.par_chunks_mut(4).enumerate().for_each(|(i, px)| {
        if !lit(i) {
            return;
        }
        let y = (graded[i].exp2() - LOG_FLOOR).max(0.0);
        let colour = opponent.as_ref().map(|[o1, o2]| {
            let scale = within_white(px);
            // Near white there is no colour noise to speak of, and the least
            // change of colour shows: a clipped light's rim keeps its own.
            let most = px[0].max(px[1]).max(px[2]);
            let t = ((most - NOISE_FREE[0]) / (NOISE_FREE[1] - NOISE_FREE[0])).clamp(0., 1.);
            let keep = t * t * (3. - 2. * t);
            let green = root(px[1]);
            [(o1[i], px[0]), (o2[i], px[2])].map(|(smooth, own)| {
                let smooth = smooth / scale;
                smooth + (root(own) - green - smooth) * keep
            })
        });
        // Every colour rebuilt the same way, the strongest blues included: to
        // its real luminance, which an eased one only stands in for.
        if full_colour && let Some([o1, o2]) = colour {
            let ratio = y / luminance[i];
            let own = weights[0] * px[0] + weights[1] * px[1] + weights[2] * px[2];
            let start = px[1].cbrt();
            px[..3].copy_from_slice(&rebuild_signed(o1, o2, own * ratio, start, weights));
            return;
        }
        match colour {
            Some([o1, o2]) if !brightness(px, weights).1 => {
                match rebuild(o1, o2, y, weights) {
                    Some(rgb) => px[..3].copy_from_slice(&rgb),
                    // Its own colour at the new luminance instead.
                    None => {
                        let ratio = y / luminance[i];
                        for v in px.iter_mut().take(3) {
                            *v *= ratio;
                        }
                    }
                }
            }
            _ => {
                let ratio = y / luminance[i];
                for v in px.iter_mut().take(3) {
                    *v *= ratio;
                }
            }
        }
    });
    out
}

/// The luminance the detail controls work on, and whether it was eased: the
/// strongest blues in wide-gamut primaries have a luminance near or below
/// zero, which outlined a blue light in black wherever it crossed over. As
/// `work_luminance` in the shader.
fn brightness(p: &[f32], weights: [f32; 3]) -> (f32, bool) {
    const KNEE: f32 = 0.2;
    const FLOOR: f32 = 0.08;
    let y = weights[0] * p[0] + weights[1] * p[1] + weights[2] * p[2];
    let grey = 0.2126 * p[0].max(0.) + 0.7152 * p[1].max(0.) + 0.0722 * p[2].max(0.);
    if grey <= 1e-6 || y >= KNEE * grey {
        return (y, false);
    }
    let eased = FLOOR + (KNEE - FLOOR) * ((y / grey - KNEE) / (KNEE - FLOOR)).exp();
    (grey * eased, true)
}

/// The cube root colour noise reduction compares channels in.
fn root_for(full_colour: bool) -> fn(f32) -> f32 {
    if full_colour {
        f32::cbrt
    } else {
        |v| v.max(0.0).cbrt()
    }
}

/// `rebuild` for `full_colour`: in sRGB primaries luminance only ever grows
/// with the green root, so there is one answer, for any colour and any `y`. Cutting the
/// channels at zero instead moved the brightness of a blue light into its
/// blue, and drew dark rings round it.
fn rebuild_signed(o1: f32, o2: f32, y: f32, start: f32, weights: [f32; 3]) -> [f32; 3] {
    let cube = |v: f32| v * v * v;
    let luminance =
        |g: f32| weights[0] * cube(g + o1) + weights[1] * cube(g) + weights[2] * cube(g + o2);
    let close = 1e-5 * y.abs() + 1e-9;
    let mut g = start;
    let mut miss = luminance(g) - y;
    for _ in 0..12 {
        if miss.abs() <= close {
            break;
        }
        let (r, b) = (g + o1, g + o2);
        let slope = 3.0 * (weights[0] * r * r + weights[1] * g * g + weights[2] * b * b);
        g -= miss / (slope + 1e-9);
        miss = luminance(g) - y;
    }
    // Newton can circle where the curve is nearly level; halving cannot.
    if !miss.is_finite() || miss.abs() > 1e-3 * y.abs() + 1e-6 {
        let r = y.abs().cbrt() + 1e-3;
        let (mut low, mut high) = (
            0f32.min(-o1).min(-o2) - 2.0 * r,
            0f32.max(-o1).max(-o2) + 2.0 * r,
        );
        for _ in 0..40 {
            let mid = 0.5 * (low + high);
            if luminance(mid) < y {
                low = mid;
            } else {
                high = mid;
            }
        }
        g = 0.5 * (low + high);
    }
    [cube(g + o1), cube(g), cube(g + o2)]
}

/// Light with opponent colour (`o1` = red less green, `o2` = blue less
/// green, in cube-root light) and luminance exactly `y`: Newton on the green
/// root, which the luminance grows with wherever the channels are positive.
///
/// None when it does not find one: a source whose luminance weighs blue
/// negatively (wide-gamut primaries) does not always grow with the green
/// root, and on a deep blue Newton then runs away (the chart's blue patches
/// reached 1e19, then infinity in half-float storage).
fn rebuild(o1: f32, o2: f32, y: f32, weights: [f32; 3]) -> Option<[f32; 3]> {
    let mut g = y.max(0.0).cbrt();
    let luminance = |g: f32| {
        let (r, gg, b) = ((g + o1).max(0.0), g.max(0.0), (g + o2).max(0.0));
        weights[0] * r * r * r + weights[1] * gg * gg * gg + weights[2] * b * b * b
    };
    for _ in 0..8 {
        let (r, gg, b) = ((g + o1).max(0.0), g.max(0.0), (g + o2).max(0.0));
        let f = luminance(g) - y;
        let d = 3.0 * (weights[0] * r * r + weights[1] * gg * gg + weights[2] * b * b) + 1e-9;
        g -= f / d;
    }
    let (r, gg, b) = ((g + o1).max(0.0), g.max(0.0), (g + o2).max(0.0));
    let rgb = [r * r * r, gg * gg * gg, b * b * b];
    let found = rgb.iter().all(|v| v.is_finite()) && (luminance(g) - y).abs() <= 1e-3 * y + 1e-6;
    found.then_some(rgb)
}

/// The haze colour: the mean of the pixels whose darkest channel is
/// brightest — the top 0.1% of the dark channel, from He, Sun and Tang.
/// Estimated from a subsample, since it is a statistic of the whole frame.
pub(crate) fn airlight(rgba: &[f32]) -> [f32; 3] {
    airlight_of(rgba.len() / 4, |i| {
        [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]]
    })
}

/// `airlight`, of `pixels` pixels read through `at` (an RGBA picture kept in
/// another form): the same samples, so the same answer.
pub(crate) fn airlight_of(pixels: usize, at: impl Fn(usize) -> [f32; 3]) -> [f32; 3] {
    let stride = (pixels / 1_000_000).max(1);
    let samples: Vec<(f32, usize)> = (0..pixels)
        .step_by(stride)
        .map(|i| {
            let p = at(i);
            (p[0].min(p[1]).min(p[2]).max(0.0), i)
        })
        .collect();
    let take = (samples.len() / 1000).max(1);
    let mut darkest: Vec<f32> = samples.iter().map(|s| s.0).collect();
    let cut = darkest.len() - take;
    let threshold = *darkest.select_nth_unstable_by(cut, |a, b| a.total_cmp(b)).1;
    let mut sum = [0.0f64; 3];
    let mut n = 0.0f64;
    for &(dark, i) in &samples {
        if dark >= threshold {
            let p = at(i);
            for c in 0..3 {
                sum[c] += p[c].max(0.0) as f64;
            }
            n += 1.0;
        }
    }
    sum.map(|v| ((v / n.max(1.0)) as f32).max(0.05))
}

/// The size haze is read at, as a share of the full-size photograph's. The
/// dark channel is a minimum, so at full size it finds the noise and the
/// finest texture instead of the haze, and a Dehaze read there was a third
/// as strong as the same one on a preview. This and the windows below give
/// the strength fitted to Lightroom on 3000-pixel renders.
const HAZE_SCALE: f32 = 0.2;
/// The dark channel's window and the guided filter's, in full-size pixels.
/// The dark channel is grown back by its window (an opening), so the haze of
/// a sky reaches a building's edge: read low beside it, it left the building
/// a glowing outline.
const HAZE_RADII: [f32; 2] = [80., 30.];

/// How hazy each part of a picture is: how bright its darkest channel is
/// locally, against the haze colour (He, Sun and Tang's dark channel), made
/// to follow the picture's edges with a guided filter. Read once from the
/// whole picture made small, and applied through each pixel's own
/// brightness, so a preview, a zoomed part and an export all find the same.
pub struct HazeMap {
    width: usize,
    height: usize,
    /// Haze = `line[0]` x the pixel's brightness + `line[1]`.
    line: Vec<[f32; 2]>,
    /// The map's pixels per pixel of the picture, each way.
    step: [f32; 2],
    weights: [f32; 3],
}

impl HazeMap {
    /// Of a picture `size` big, `scale` times full size, read through `at`.
    pub fn of(
        size: (u32, u32),
        scale: f32,
        airlight: [f32; 3],
        weights: [f32; 3],
        at: impl Fn(usize) -> [f32; 3] + Sync,
    ) -> Self {
        let by = (HAZE_SCALE / scale).min(1.);
        let (width, height) = (size.0 as usize, size.1 as usize);
        let small = |n: usize| ((n as f32 * by).round() as usize).clamp(1, n);
        let (w, h) = (small(width), small(height));
        let picture = shrink((width, height), (w, h), at);
        let dark: Vec<f32> = picture.iter().map(|p| darkest(p, airlight)).collect();
        let guide: Vec<f32> = picture.iter().map(|p| brightness(p, weights).0).collect();
        let [reach, radius] = HAZE_RADII.map(|r| ((r * scale * by).round() as usize).max(1));
        let mut dark = min_filter(&dark, w, h, reach);
        // The most round each point, by way of the least of the negatives.
        dark.iter_mut().for_each(|v| *v = -*v);
        let mut dark = min_filter(&dark, w, h, reach);
        dark.iter_mut().for_each(|v| *v = -*v);
        let (slope, offset) = guided_line(&guide, &dark, w, h, radius, 1e-3);
        Self {
            width: w,
            height: h,
            line: slope.into_iter().zip(offset).map(|(a, b)| [a, b]).collect(),
            step: [w as f32 / width as f32, h as f32 / height as f32],
            weights,
        }
    }

    /// The haze of each pixel of an image starting at `from` in the picture.
    pub fn read(&self, rgba: &[f32], width: usize, from: (u32, u32)) -> Vec<f32> {
        let mut out = vec![0f32; rgba.len() / 4];
        let columns = taps(width, from.0, self.step[0], self.width - 1);
        let rows = taps(out.len() / width, from.1, self.step[1], self.height - 1);
        out.par_chunks_mut(width)
            .zip(rgba.par_chunks(width * 4))
            .zip(rows.par_iter())
            .for_each(|((out, row), &(y0, y1, fy))| {
                let (above, below) = (&self.line[y0 * self.width..], &self.line[y1 * self.width..]);
                for ((out, p), &(x0, x1, fx)) in out.iter_mut().zip(row.chunks(4)).zip(&columns) {
                    let mix = |c: usize| {
                        let top = above[x0][c] + (above[x1][c] - above[x0][c]) * fx;
                        let bottom = below[x0][c] + (below[x1][c] - below[x0][c]) * fx;
                        top + (bottom - top) * fy
                    };
                    let haze = mix(0) * brightness(&p[..3], self.weights).0 + mix(1);
                    *out = haze.clamp(0., 1.);
                }
            });
        out
    }
}

/// Where `n` pixels from `from` fall in a picture made small by `step`: the
/// two of its pixels each lies between, and how far along.
fn taps(n: usize, from: u32, step: f32, last: usize) -> Vec<(usize, usize, f32)> {
    (0..n)
        .map(|i| {
            let at = ((i as f32 + from as f32 + 0.5) * step - 0.5).clamp(0., last as f32);
            let low = at as usize;
            (low, (low + 1).min(last), at - low as f32)
        })
        .collect()
}

/// The haze colour of a picture that has been edited since its haze was
/// read: moved, part by part, as the edit moved the photo there. One colour
/// for all of it went by how the brightest parts moved, which Exposure
/// brings up less than the rest: a mask's Dehaze then turned sand yellow.
pub struct HazeColour {
    width: usize,
    height: usize,
    at: Vec<[f32; 3]>,
    step: [f32; 2],
}

impl HazeColour {
    /// `edited` is what became of `photo` (both RGBA, `width` wide), whose
    /// haze is `haze` in the colour `airlight` and lost `done` of it on the
    /// way.
    pub fn of(
        photo: &[f32],
        edited: &[f32],
        width: usize,
        haze: &[f32],
        airlight: [f32; 3],
        done: f32,
        scale: f32,
    ) -> Self {
        let by = (HAZE_SCALE / scale).min(1.);
        let size = (width, haze.len() / width);
        let small = |n: usize| ((n as f32 * by).round() as usize).clamp(1, n);
        let to = (small(size.0), small(size.1));
        let was = shrink(size, to, |i| {
            clear(
                [photo[i * 4], photo[i * 4 + 1], photo[i * 4 + 2]],
                haze[i],
                airlight,
                0.,
                done,
            )
        });
        let is = shrink(size, to, |i| {
            [edited[i * 4], edited[i * 4 + 1], edited[i * 4 + 2]]
        });
        // Below this, noise decides what moved.
        const LEAST: f32 = 1e-3;
        Self {
            width: to.0,
            height: to.1,
            at: was
                .iter()
                .zip(&is)
                .map(|(was, is)| {
                    std::array::from_fn(|c| airlight[c] * (is[c] + LEAST) / (was[c] + LEAST))
                })
                .collect(),
            step: [to.0 as f32 / size.0 as f32, to.1 as f32 / size.1 as f32],
        }
    }
}

/// Takes from `p`, which has lost `before` of its `haze`, as much more as
/// brings that to `after`. No channel is taken to hold more haze than there
/// is light in it: taking a bright sky's off a dark roof left it black.
fn clear(p: [f32; 3], haze: f32, airlight: [f32; 3], before: f32, after: f32) -> [f32; 3] {
    let left = |amount: f32, haze: f32| (1. - 0.95 * amount.min(1.) * haze).clamp(0.1, 1.);
    let t = left(after, haze) / left(before, haze);
    std::array::from_fn(|c| {
        let (p, a) = (p[c], airlight[c]);
        let most = (p / a).clamp(0., 1.);
        let least = left(after, most) / left(before, most);
        ((p - a) / t + a).max((p - a) / least + a)
    })
}

/// A pixel's darkest channel against the haze colour: the most haze there
/// can be in it.
fn darkest(p: &[f32], airlight: [f32; 3]) -> f32 {
    (0..3)
        .map(|c| p[c].max(0.) / airlight[c])
        .fold(f32::MAX, f32::min)
}

/// A picture made smaller by averaging what each new pixel covers.
fn shrink(
    from: (usize, usize),
    to: (usize, usize),
    at: impl Fn(usize) -> [f32; 3] + Sync,
) -> Vec<[f32; 3]> {
    // Each new pixel's old ones, with the share of it each covers.
    let covers = |from: usize, to: usize| -> Vec<Vec<(usize, f32)>> {
        let step = from as f64 / to as f64;
        (0..to)
            .map(|i| {
                let (a, b) = (i as f64 * step, (i + 1) as f64 * step);
                (a as usize..(b.ceil() as usize).min(from))
                    .map(|j| {
                        let part = b.min((j + 1) as f64) - a.max(j as f64);
                        (j, (part / step) as f32)
                    })
                    .filter(|(_, part)| *part > 1e-6)
                    .collect()
            })
            .collect()
    };
    let (columns, rows) = (covers(from.0, to.0), covers(from.1, to.1));
    rows.par_iter()
        .flat_map_iter(|rows| {
            let mut line = vec![[0f32; 3]; to.0];
            for &(y, share) in rows {
                for (out, columns) in line.iter_mut().zip(&columns) {
                    for &(x, part) in columns {
                        let p = at(y * from.0 + x);
                        for c in 0..3 {
                            out[c] += p[c].max(0.) * part * share;
                        }
                    }
                }
            }
            line
        })
        .collect()
}

/// Dark-channel dehazing (He, Sun and Tang): the haze model is
/// `I = J·t + A·(1 − t)`, so with the airlight `A` known and the transmission
/// `t` from how hazy each part is (`HazeMap`), the clear scene `J` can be
/// solved for. Only removes haze: adding it (negative Dehaze) is the grading
/// pass's veil (`haze_veil` in the shader), as Lightroom's is.
fn dehaze(
    rgba: &[f32],
    width: usize,
    amount: f32,
    a: [f32; 3],
    haze: Haze,
    weights: [f32; 3],
) -> Vec<f32> {
    let mut out = rgba.to_vec();
    match haze {
        Haze::Map(map, from) => {
            debug_assert_eq!(map.weights, weights);
            let haze = map.read(rgba, width, from);
            out.par_chunks_mut(4).zip(&haze).for_each(|(p, haze)| {
                let clear = clear([p[0], p[1], p[2]], *haze, a, 0., amount);
                p[..3].copy_from_slice(&clear);
            });
        }
        Haze::Read(haze, done, colour, row) => {
            let columns = taps(width, 0, colour.step[0], colour.width - 1);
            let rows = taps(
                out.len() / 4 / width,
                row,
                colour.step[1],
                colour.height - 1,
            );
            out.par_chunks_mut(width * 4)
                .zip(haze.par_chunks(width))
                .zip(&rows)
                .for_each(|((out, haze), &(y0, y1, fy))| {
                    let above = &colour.at[y0 * colour.width..];
                    let below = &colour.at[y1 * colour.width..];
                    for ((p, haze), &(x0, x1, fx)) in out.chunks_mut(4).zip(haze).zip(&columns) {
                        let a = std::array::from_fn(|c| {
                            let top = above[x0][c] + (above[x1][c] - above[x0][c]) * fx;
                            let bottom = below[x0][c] + (below[x1][c] - below[x0][c]) * fx;
                            (top + (bottom - top) * fy).max(1e-6)
                        });
                        let clear = clear([p[0], p[1], p[2]], *haze, a, done, done + amount);
                        p[..3].copy_from_slice(&clear);
                    }
                });
        }
    }
    out
}

/// Minimum over a square window, edges repeated: separable, and linear in
/// the image size whatever the radius (van Herk / Gil-Werman).
fn min_filter(plane: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let rows = min_rows(plane, w, h, r);
    let cols = min_rows(&transpose(&rows, w, h), h, w, r);
    transpose(&cols, h, w)
}

fn min_rows(plane: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return plane.to_vec();
    }
    let k = 2 * r + 1;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w)
        .zip(plane.par_chunks(w))
        .take(h)
        .for_each(|(dst, src)| {
            // Pad with the edge values, then prefix/suffix minima per block.
            let padded: Vec<f32> = (0..w + 2 * r)
                .map(|i| src[(i as isize - r as isize).clamp(0, w as isize - 1) as usize])
                .collect();
            let n = padded.len();
            let mut prefix = padded.clone();
            let mut suffix = padded.clone();
            for i in 1..n {
                if i % k != 0 {
                    prefix[i] = prefix[i].min(prefix[i - 1]);
                }
            }
            for i in (0..n.saturating_sub(1)).rev() {
                if (i + 1) % k != 0 {
                    suffix[i] = suffix[i].min(suffix[i + 1]);
                }
            }
            for (x, d) in dst.iter_mut().enumerate() {
                *d = suffix[x].min(prefix[x + 2 * r]);
            }
        });
    out
}

/// He, Sun and Tang's guided filter: smooths `input` while keeping the edges
/// that `guide` has. Reaches twice `radius`.
fn guided(guide: &[f32], input: &[f32], w: usize, h: usize, radius: usize, eps: f32) -> Vec<f32> {
    let (a, b) = guided_line(guide, input, w, h, radius, eps);
    (0..w * h)
        .into_par_iter()
        .map(|k| a[k] * guide[k] + b[k])
        .collect()
}

/// The guided filter before its last step: each pixel's result is the first
/// times the guide, plus the second.
fn guided_line(
    guide: &[f32],
    input: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let product: Vec<f32> = guide
        .par_iter()
        .zip(input.par_iter())
        .map(|(a, b)| a * b)
        .collect();
    let square: Vec<f32> = guide.par_iter().map(|a| a * a).collect();
    let mean_g = box_mean(guide, w, h, radius);
    let mean_i = box_mean(input, w, h, radius);
    let mean_gi = box_mean(&product, w, h, radius);
    let mean_gg = box_mean(&square, w, h, radius);
    let a: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|k| {
            let variance = (mean_gg[k] - mean_g[k] * mean_g[k]).max(0.0);
            (mean_gi[k] - mean_g[k] * mean_i[k]) / (variance + eps)
        })
        .collect();
    let b: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|k| mean_i[k] - a[k] * mean_g[k])
        .collect();
    (box_mean(&a, w, h, radius), box_mean(&b, w, h, radius))
}

/// Opponent colour in cube-root light (roughly as Lab sees it, so shadow
/// noise is not exaggerated), blurred by `sigma`: what colour noise
/// reduction judges colour edges by.
fn chroma_guide(
    rgba: &[f32],
    w: usize,
    h: usize,
    sigma: f32,
    root: fn(f32) -> f32,
) -> [Vec<f32>; 2] {
    let opponent = |c: usize| -> Vec<f32> {
        (0..w * h)
            .into_par_iter()
            .map(|i| root(rgba[i * 4 + c]) - root(rgba[i * 4 + 1]))
            .collect()
    };
    [0, 2].map(|c| exact_gaussian(&opponent(c), w, h, sigma))
}

/// The photo's colour noise: a robust spread (1.4826 x the median absolute
/// residual from a local mean of `radius`) of the colour guide, over the
/// whole frame.
fn chroma_noise(
    rgba: &[f32],
    w: usize,
    h: usize,
    sigma: f32,
    radius: usize,
    full_colour: bool,
) -> f32 {
    let mut residuals = Vec::new();
    for g in chroma_guide(rgba, w, h, sigma, root_for(full_colour)) {
        let mean = box_mean(&g, w, h, radius);
        residuals.extend(
            (0..h)
                .step_by(3)
                .flat_map(|y| (0..w).step_by(3).map(move |x| y * w + x))
                .map(|i| (g[i] - mean[i]).abs()),
        );
    }
    if residuals.is_empty() {
        return 0.0;
    }
    let mid = residuals.len() / 2;
    1.4826
        * *residuals
            .select_nth_unstable_by(mid, |a, b| a.total_cmp(b))
            .1
}

/// `guided`, with the guide's statistics worked out once for several inputs.
struct Guide1<'a> {
    g: &'a [f32],
    w: usize,
    h: usize,
    r: usize,
    mean: Vec<f32>,
    /// One over the guide's regularised local variance.
    inverse: Vec<f32>,
}

impl<'a> Guide1<'a> {
    fn new(g: &'a [f32], w: usize, h: usize, r: usize, eps: f32) -> Self {
        let mean = box_mean(g, w, h, r);
        let square: Vec<f32> = g.par_iter().map(|a| a * a).collect();
        let square = box_mean(&square, w, h, r);
        let inverse = mean
            .par_iter()
            .zip(square.par_iter())
            .map(|(m, s)| 1.0 / ((s - m * m).max(0.0) + eps))
            .collect();
        Self {
            g,
            w,
            h,
            r,
            mean,
            inverse,
        }
    }

    fn filter(&self, x: &[f32]) -> Vec<f32> {
        let (w, h, r) = (self.w, self.h, self.r);
        let mean_x = box_mean(x, w, h, r);
        let product: Vec<f32> = self
            .g
            .par_iter()
            .zip(x.par_iter())
            .map(|(a, b)| a * b)
            .collect();
        let mean_gx = box_mean(&product, w, h, r);
        drop(product);
        let a: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|k| (mean_gx[k] - self.mean[k] * mean_x[k]) * self.inverse[k])
            .collect();
        let b: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|k| mean_x[k] - a[k] * self.mean[k])
            .collect();
        drop((mean_x, mean_gx));
        let (a, b) = (box_mean(&a, w, h, r), box_mean(&b, w, h, r));
        (0..w * h)
            .into_par_iter()
            .map(|k| a[k] * self.g[k] + b[k])
            .collect()
    }
}

/// A guided filter steered by a two-channel guide (He, Sun and Tang). The
/// guide's own statistics are worked out once and shared by everything it
/// filters (both colour channels), which halves the work and the memory.
struct Guide2<'a> {
    g1: &'a [f32],
    g2: &'a [f32],
    w: usize,
    h: usize,
    r: usize,
    m1: Vec<f32>,
    m2: Vec<f32>,
    /// The inverse of the guide's regularised local covariance, [v11, v12, v22].
    inverse: Vec<[f32; 3]>,
}

impl<'a> Guide2<'a> {
    fn new(g1: &'a [f32], g2: &'a [f32], w: usize, h: usize, r: usize, eps: f32) -> Self {
        let product = |a: &[f32], b: &[f32]| -> Vec<f32> {
            a.par_iter().zip(b.par_iter()).map(|(a, b)| a * b).collect()
        };
        let m1 = box_mean(g1, w, h, r);
        let m2 = box_mean(g2, w, h, r);
        let s11 = box_mean(&product(g1, g1), w, h, r);
        let s22 = box_mean(&product(g2, g2), w, h, r);
        let s12 = box_mean(&product(g1, g2), w, h, r);
        let inverse = (0..w * h)
            .into_par_iter()
            .map(|k| {
                // Rounding can leave a flat patch's variance a hair below
                // zero; with a near-noiseless photo's tiny eps that made the
                // determinant zero or negative, and the chart's flat patches
                // came out as NaN. A flat patch keeps its own colour.
                let v11 = (s11[k] - m1[k] * m1[k]).max(0.) + eps;
                let v22 = (s22[k] - m2[k] * m2[k]).max(0.) + eps;
                let v12 = s12[k] - m1[k] * m2[k];
                let det = v11 * v22 - v12 * v12;
                if det > 1e-20 && det.is_finite() {
                    [v22 / det, -v12 / det, v11 / det]
                } else {
                    [0., 0., 0.]
                }
            })
            .collect();
        Self {
            g1,
            g2,
            w,
            h,
            r,
            m1,
            m2,
            inverse,
        }
    }

    fn filter(&self, x: &[f32]) -> Vec<f32> {
        let (w, h, r) = (self.w, self.h, self.r);
        let mx = box_mean(x, w, h, r);
        let s1x: Vec<f32> = self
            .g1
            .par_iter()
            .zip(x.par_iter())
            .map(|(a, b)| a * b)
            .collect();
        let s1x = box_mean(&s1x, w, h, r);
        let s2x: Vec<f32> = self
            .g2
            .par_iter()
            .zip(x.par_iter())
            .map(|(a, b)| a * b)
            .collect();
        let s2x = box_mean(&s2x, w, h, r);
        let n = w * h;
        let mut a1 = vec![0f32; n];
        let mut a2 = vec![0f32; n];
        let mut b = vec![0f32; n];
        a1.par_iter_mut()
            .zip(a2.par_iter_mut())
            .zip(b.par_iter_mut())
            .enumerate()
            .for_each(|(k, ((a1, a2), b))| {
                let c1 = s1x[k] - self.m1[k] * mx[k];
                let c2 = s2x[k] - self.m2[k] * mx[k];
                let [i11, i12, i22] = self.inverse[k];
                *a1 = i11 * c1 + i12 * c2;
                *a2 = i12 * c1 + i22 * c2;
                *b = mx[k] - *a1 * self.m1[k] - *a2 * self.m2[k];
            });
        drop((mx, s1x, s2x));
        let (a1, a2, b) = (
            box_mean(&a1, w, h, r),
            box_mean(&a2, w, h, r),
            box_mean(&b, w, h, r),
        );
        (0..n)
            .into_par_iter()
            .map(|k| a1[k] * self.g1[k] + a2[k] * self.g2[k] + b[k])
            .collect()
    }
}

/// The radius of `exact_gaussian`'s kernel: three sigma, as scipy's.
fn exact_radius(sigma: f32) -> usize {
    (3.0 * sigma + 0.5) as usize
}

/// A true Gaussian, for the small sigmas sharpening works at, where three
/// box passes are too coarse. Edges repeated.
fn exact_gaussian(plane: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = exact_radius(sigma);
    if r == 0 || sigma <= 0.0 {
        return plane.to_vec();
    }
    let mut kernel: Vec<f32> = (0..=2 * r)
        .map(|i| {
            let x = i as f32 - r as f32;
            (-x * x / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|k| *k /= sum);
    let pass = |src: &[f32], w: usize, h: usize| {
        let mut out = vec![0f32; w * h];
        out.par_chunks_mut(w)
            .zip(src.par_chunks(w))
            .take(h)
            .for_each(|(dst, row)| {
                for (x, d) in dst.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    for (k, &weight) in kernel.iter().enumerate() {
                        let at = (x + k).saturating_sub(r).min(w - 1);
                        acc += weight * row[at];
                    }
                    *d = acc;
                }
            });
        out
    };
    let rows = pass(plane, w, h);
    let cols = pass(&transpose(&rows, w, h), h, w);
    transpose(&cols, h, w)
}

/// The local gradient of the log luminance per preview pixel: Sobel of a
/// one-full-resolution-pixel blur, as Masking judges edges.
fn edge_strength(log: &[f32], w: usize, h: usize, scale: f32) -> Vec<f32> {
    let b = exact_gaussian(log, w, h, scale);
    let at = |x: isize, y: isize| {
        b[(y.clamp(0, h as isize - 1) as usize) * w + x.clamp(0, w as isize - 1) as usize]
    };
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let gx = (at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1))
                - (at(x - 1, y - 1) + 2.0 * at(x - 1, y) + at(x - 1, y + 1));
            let gy = (at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1))
                - (at(x - 1, y - 1) + 2.0 * at(x, y - 1) + at(x + 1, y - 1));
            gx.hypot(gy) / 8.0
        })
        .collect()
}

pub(super) fn blur(plane: &[f32], w: usize, h: usize, g: Gaussian) -> Vec<f32> {
    let mut rows = plane.to_vec();
    for r in g.radii {
        rows = box_rows(&rows, w, h, r);
    }
    let mut cols = transpose(&rows, w, h);
    for r in g.radii {
        cols = box_rows(&cols, h, w, r);
    }
    transpose(&cols, h, w)
}

fn box_mean(plane: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let rows = box_rows(plane, w, h, r);
    let cols = box_rows(&transpose(&rows, w, h), h, w, r);
    transpose(&cols, h, w)
}

/// A running-sum box filter along each row, edges repeated. Accumulates in
/// f64 so where the sum starts does not show in the result.
fn box_rows(plane: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return plane.to_vec();
    }
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w)
        .zip(plane.par_chunks(w))
        .take(h)
        .for_each(|(dst, src)| {
            let at = |i: isize| src[i.clamp(0, w as isize - 1) as usize] as f64;
            let r = r as isize;
            let count = (2 * r + 1) as f64;
            let mut sum: f64 = (-r..=r).map(at).sum();
            for (i, d) in dst.iter_mut().enumerate() {
                *d = (sum / count) as f32;
                let i = i as isize;
                sum += at(i + r + 1) - at(i - r);
            }
        });
    out
}

fn transpose(plane: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(h).enumerate().for_each(|(x, column)| {
        for (y, v) in column.iter_mut().enumerate() {
            *v = plane[y * w + x];
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRGB_Y: [f32; 3] = [0.2126, 0.7152, 0.0722];

    fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) -> image::Rgba32FImage {
        image::ImageBuffer::from_fn(w, h, |x, y| {
            let c = f(x, y);
            image::Rgba([c[0], c[1], c[2], 1.0])
        })
    }

    /// Deterministic noise, so tests do not depend on a random seed.
    fn noise(x: u32, y: u32) -> f32 {
        let mut h = x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2545_F491);
        (h >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }

    /// Contrast across the step, `reach` pixels either side of it.
    fn edge_contrast_at(img: &image::Rgba32FImage, y: u32, reach: u32) -> f32 {
        let w = img.width();
        img.get_pixel(w / 2 - 1 + reach, y)[1] - img.get_pixel(w / 2 - reach, y)[1]
    }

    fn edge_contrast(img: &image::Rgba32FImage, y: u32) -> f32 {
        edge_contrast_at(img, y, 3)
    }

    #[test]
    fn a_strong_blue_gets_no_outline() {
        // Wide-gamut primaries weigh blue negatively: across this ramp the
        // plain luminance crosses zero, which drew a dark line there.
        let row =
            super::super::spaces::rgb_to_xyz(super::super::config::Primaries::DavinciWideGamut)
                .row(1)
                .as_vec3()
                .to_array();
        let mut img = image(160, 48, |x, _| {
            let t = x as f32 / 160.0;
            [0.12 + 0.5 * t, 0.19 + 0.5 * t, 2.6 + t]
        });
        let before = img.clone();
        let detail = Detail {
            clarity: 80.0,
            structure: 80.0,
            texture: 80.0,
            sharpening: 100.0,
            ..Detail::default()
        };
        apply(&mut img, &detail, row, 1.0, Whole::default());
        let gain = |x: u32| img.get_pixel(x, 24)[2] / before.get_pixel(x, 24)[2];
        for x in 8..150 {
            assert!(
                (gain(x) / gain(x + 1) - 1.0).abs() < 0.03,
                "a line at {x}: {} then {}",
                gain(x),
                gain(x + 1)
            );
        }
    }

    #[test]
    fn neutral_is_identity() {
        let mut img = image(32, 16, |x, y| [0.1 + noise(x, y).abs(), 0.2, 0.3]);
        let before = img.clone();
        apply(&mut img, &Detail::default(), SRGB_Y, 1.0, Whole::default());
        assert_eq!(img, before);
    }

    #[test]
    fn a_flat_field_stays_flat_under_every_control() {
        let detail = Detail {
            sharpening: 100.,
            texture: 100.,
            clarity: 100.,
            structure: 100.,
            luminance_noise: 100.,
            color_noise: 100.,
            ..Detail::default()
        };
        let mut img = image(48, 24, |_, _| [0.3, 0.2, 0.1]);
        apply(&mut img, &detail, SRGB_Y, 1.0, Whole::default());
        for p in img.pixels() {
            for (c, want) in [0.3f32, 0.2, 0.1].iter().enumerate() {
                assert!((p[c] - want).abs() < 1e-4, "flat field changed: {p:?}");
            }
        }
    }

    #[test]
    fn sharpening_raises_edge_contrast_and_negative_lowers_it() {
        let edge = |x: u32, _: u32| if x < 32 { [0.1f32; 3] } else { [0.4f32; 3] };
        // One-pixel sharpening acts on the pixels right beside the step.
        let base = edge_contrast_at(&image(64, 8, edge), 4, 1);
        for (amount, sharper) in [(80.0, true), (-80.0, false)] {
            let mut img = image(64, 8, edge);
            let detail = Detail {
                sharpening: amount,
                threshold: 0.,
                ..Detail::default()
            };
            apply(&mut img, &detail, SRGB_Y, 1.0, Whole::default());
            let after = edge_contrast_at(&img, 4, 1);
            assert_eq!(after > base, sharper, "{amount}: {base} -> {after}");
        }
    }

    #[test]
    fn detail_changes_brightness_not_colour() {
        let mut img = image(64, 8, |x, _| {
            if x < 32 {
                [0.2, 0.1, 0.05]
            } else {
                [0.4, 0.2, 0.1]
            }
        });
        let detail = Detail {
            sharpening: 100.,
            clarity: 80.,
            threshold: 0.,
            ..Detail::default()
        };
        apply(&mut img, &detail, SRGB_Y, 1.0, Whole::default());
        for p in img.pixels() {
            // Same 4:2:1 ratio as the source: brightness moved, hue did not.
            assert!(
                (p[0] / p[1] - 2.0).abs() < 1e-3 && (p[1] / p[2] - 2.0).abs() < 1e-3,
                "{p:?}"
            );
        }
    }

    #[test]
    fn the_threshold_leaves_small_detail_unsharpened() {
        let grain = |x: u32, y: u32| [0.2 + 0.004 * noise(x, y); 3];
        let spread = |img: &image::Rgba32FImage| {
            let v: Vec<f32> = img.pixels().map(|p| p[1]).collect();
            let m = v.iter().sum::<f32>() / v.len() as f32;
            (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
        };
        let base = spread(&image(64, 64, grain));
        let run = |threshold: f32| {
            let mut img = image(64, 64, grain);
            apply(
                &mut img,
                &Detail {
                    sharpening: 100.,
                    threshold,
                    ..Detail::default()
                },
                SRGB_Y,
                1.0,
                Whole::default(),
            );
            spread(&img)
        };
        let ungated = run(0.);
        let gated = run(80.);
        assert!(
            ungated > base * 1.3,
            "sharpening should amplify fine grain: {base} -> {ungated}"
        );
        assert!(
            gated < base * 1.1,
            "a high threshold should leave grain alone: {base} -> {gated}"
        );
    }

    /// Grain on both sides of a step: flat texture and one strong edge.
    fn grain_and_edge(x: u32, y: u32) -> [f32; 3] {
        let v = if x < 32 { 0.1 } else { 0.4 } * (1.0 + 0.04 * noise(x, y));
        [v, v, v]
    }

    fn grain_spread(img: &image::Rgba32FImage) -> f32 {
        let v: Vec<f32> = (2..24).map(|x| img.get_pixel(x, 8)[1]).collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
    }

    fn sharpened(detail: Detail) -> image::Rgba32FImage {
        let mut img = image(64, 16, grain_and_edge);
        apply(&mut img, &detail, SRGB_Y, 1.0, Whole::default());
        img
    }

    #[test]
    fn masking_spares_flat_texture_but_still_sharpens_the_edge() {
        let before = image(64, 16, grain_and_edge);
        let open = sharpened(Detail {
            sharpening: 40.,
            ..Detail::default()
        });
        let masked = sharpened(Detail {
            sharpening: 40.,
            sharpen_masking: 100.,
            ..Detail::default()
        });
        let grown = |img: &image::Rgba32FImage| grain_spread(img) / grain_spread(&before);
        assert!(grown(&open) > 1.3, "sharpening left the grain alone");
        assert!(
            grown(&masked) < 1.0 + (grown(&open) - 1.0) * 0.5,
            "masking still sharpened the flat area: {} vs {}",
            grown(&masked),
            grown(&open)
        );
        assert!(
            edge_contrast_at(&masked, 8, 1) > edge_contrast_at(&before, 8, 1) * 1.05,
            "masking took the edge's sharpening away too"
        );
    }

    #[test]
    fn more_detail_sharpens_fine_texture_harder() {
        let at = |d: f32| {
            grain_spread(&sharpened(Detail {
                sharpening: 40.,
                sharpen_detail: d,
                ..Detail::default()
            }))
        };
        assert!(at(75.) > at(25.) * 1.1, "{} vs {}", at(75.), at(25.));
    }

    #[test]
    fn a_larger_radius_reaches_further_from_the_edge() {
        let edge = |x: u32, _: u32| if x < 32 { [0.1f32; 3] } else { [0.4f32; 3] };
        // How far the bright side is lifted, summed over the first pixels
        // past the step: Lightroom's larger radius sharpens wider detail, so
        // its lift spreads further from the edge.
        let lift = |radius: f32, from: u32, to: u32| {
            let mut img = image(64, 8, edge);
            apply(
                &mut img,
                &Detail {
                    sharpening: 60.,
                    sharpen_radius: radius,
                    ..Detail::default()
                },
                SRGB_Y,
                1.0,
                Whole::default(),
            );
            (from..to)
                .map(|x| img.get_pixel(x, 4)[1] - 0.4)
                .sum::<f32>()
        };
        assert!(lift(2.0, 33, 36) > lift(0.5, 33, 36) + 1e-3);
    }

    #[test]
    fn a_raw_opens_with_lightroom_defaults_only_where_unset() {
        let given = serde_json::json!({"sharpening": 0, "clarity": 10});
        let d = Detail::default().with_raw_defaults(&given);
        assert_eq!(d.sharpening, 0.0, "an explicit 0 must stay 0");
        assert_eq!(d.color_noise, 25.0);
        let d = Detail::default().with_raw_defaults(&serde_json::Value::Null);
        assert_eq!((d.sharpening, d.color_noise), (40.0, 25.0));
    }

    #[test]
    fn noise_reduction_quiets_noise_and_keeps_the_edge() {
        let noisy = |x: u32, y: u32| {
            let v = if x < 32 { 0.1 } else { 0.4 } * (1.0 + 0.15 * noise(x, y));
            [v, v, v]
        };
        let variance = |img: &image::Rgba32FImage| {
            let v: Vec<f32> = (0..24).map(|x| img.get_pixel(x, 8)[1]).collect();
            let m = v.iter().sum::<f32>() / v.len() as f32;
            v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32
        };
        let before = image(64, 16, noisy);
        let mut after = before.clone();
        apply(
            &mut after,
            &Detail {
                luminance_noise: 100.,
                ..Detail::default()
            },
            SRGB_Y,
            1.0,
            Whole::default(),
        );
        assert!(
            variance(&after) < variance(&before) * 0.5,
            "noise not reduced"
        );
        assert!(
            edge_contrast(&after, 8) > edge_contrast(&before, 8) * 0.8,
            "edge was blurred away"
        );
    }

    #[test]
    fn colour_noise_reduction_keeps_flat_patches_finite() {
        // A chart: flat colour patches and black, no noise at all. The
        // colour-guided filter's covariance is zero there.
        let mut img = image(192, 192, |x, y| match (x / 96, y / 96) {
            (0, 0) => [0.0, 0.0, 0.0],
            (1, 0) => [0.6, 0.1, 0.4],
            (0, _) => [0.2, 0.2, 0.2],
            _ => [0.05, 0.3, 0.7],
        });
        let before = img.clone();
        apply(
            &mut img,
            &Detail {
                color_noise: 25.,
                ..Detail::default()
            },
            SRGB_Y,
            1.0,
            Whole::default(),
        );
        assert!(img.as_raw().iter().all(|v| v.is_finite()));
        // Inside a patch, away from its edges, nothing changes.
        let (a, b) = (before.get_pixel(144, 48), img.get_pixel(144, 48));
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 1e-3, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn colour_noise_reduction_survives_a_negative_blue_weight() {
        // Wide-gamut source primaries weigh blue negatively in luminance; a
        // deep blue (the chart's) once made the rebuild run away.
        let wide = [0.274_118_5, 0.873_631_9, -0.147_750_4];
        let mut img = image(128, 128, |x, _| {
            if x < 64 {
                [0.160_888_7, 0.331_543, 2.087_890_6]
            } else {
                [0.3, 0.3, 0.3]
            }
        });
        apply(
            &mut img,
            &Detail {
                color_noise: 25.,
                ..Detail::default()
            },
            wide,
            1.0,
            Whole {
                noise: Some(0.0),
                ..Whole::default()
            },
        );
        assert!(
            img.pixels()
                .all(|p| p.0.iter().all(|v| v.is_finite() && v.abs() < 4.0)),
            "{:?}",
            img.get_pixel(32, 64)
        );
    }

    #[test]
    fn a_blue_stage_light_gets_no_rings_from_colour_noise_reduction() {
        // A blue light as a camera profile hands it over: red (and at its
        // deepest green) far below zero, luminance easing in partway along.
        // Cut at zero, brightness went into blue and stopped where the easing
        // began: a dark ring round every lamp.
        let mut img = image(200, 48, |x, _| {
            let t = x as f32 / 200.0;
            [-0.14 + 0.22 * t, -0.01 + 0.09 * t, 0.35 + 0.5 * t]
        });
        let before = img.clone();
        let mut crossed = [false; 2];
        for p in before.pixels() {
            crossed[brightness(&p.0, SRGB_Y).1 as usize] = true;
        }
        assert_eq!(crossed, [true; 2], "the ramp must cross into the easing");
        apply(
            &mut img,
            &Detail {
                color_noise: 25.,
                ..Detail::default()
            },
            SRGB_Y,
            1.0,
            Whole {
                noise: Some(0.01),
                full_colour: true,
                ..Whole::default()
            },
        );
        for x in 12..188 {
            let (a, b) = (before.get_pixel(x, 24), img.get_pixel(x, 24));
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 0.02, "at {x}: {a:?} became {b:?}");
            }
        }
    }

    /// A clipped lamp's rim runs from white to its own colour over a few
    /// pixels: smoothed there, its colour swung and drew a ring. Past white it
    /// keeps its own.
    #[test]
    fn colour_noise_reduction_draws_no_ring_round_a_blown_lamp() {
        let lamp = image(200, 200, |x, y| {
            let r = (x as f32 - 99.5).hypot(y as f32 - 99.5);
            let light = 60. * (-r / 14.).exp();
            // Azure, with red filling up toward the core.
            let red = 0.6 * (1. - r / 40.).clamp(0., 1.);
            let speck = 0.02 * noise(x, y);
            [
                light * red + 0.03 + speck,
                light * 0.8 + 0.03,
                light + 0.03 - speck,
            ]
        });
        let mut after = lamp.clone();
        let detail = Detail {
            color_noise: 25.,
            ..Detail::default()
        };
        let its = Whole {
            noise: Some(0.02),
            full_colour: true,
            ..Whole::default()
        };
        apply(&mut after, &detail, SRGB_Y, 1., its);
        let mut rim = 0;
        for (a, b) in lamp.pixels().zip(after.pixels()) {
            if a[2] > 1.5 {
                rim += 1;
                for c in 0..3 {
                    assert!((a[c] - b[c]).abs() < 0.01 * a[2], "{a:?} became {b:?}");
                }
            }
        }
        assert!(rim > 1000);
    }

    #[test]
    fn the_signed_rebuild_finds_every_colour() {
        for r in -4..8 {
            for g in -4..8 {
                for b in -4..8 {
                    let c = [r, g, b].map(|v| v as f32 * 0.11);
                    let y: f32 = (0..3).map(|k| SRGB_Y[k] * c[k]).sum();
                    let root = c.map(f32::cbrt);
                    let (o1, o2) = (root[0] - root[1], root[2] - root[1]);
                    for start in [root[1], 0.0, 0.7] {
                        let back = rebuild_signed(o1, o2, y, start, SRGB_Y);
                        for k in 0..3 {
                            assert!((back[k] - c[k]).abs() < 0.01, "{c:?} became {back:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn colour_noise_reduction_never_moves_luminance() {
        let mut img = image(48, 48, |x, y| {
            let n = noise(x, y) * 0.1;
            [0.2 + n, 0.2 - n * 0.5, 0.2 + n * 0.3]
        });
        let luminance =
            |p: &image::Rgba<f32>| SRGB_Y[0] * p[0] + SRGB_Y[1] * p[1] + SRGB_Y[2] * p[2];
        let before: Vec<f32> = img.pixels().map(luminance).collect();
        apply(
            &mut img,
            &Detail {
                color_noise: 100.,
                ..Detail::default()
            },
            SRGB_Y,
            1.0,
            Whole::default(),
        );
        for (b, p) in before.iter().zip(img.pixels()) {
            assert!(
                (luminance(p) - b).abs() < 2e-5,
                "luminance moved: {b} -> {}",
                luminance(p)
            );
        }
    }

    #[test]
    fn the_minimum_filter_is_exact() {
        let (w, h) = (23, 17);
        let plane: Vec<f32> = (0..w * h)
            .map(|i| noise((i % w) as u32, (i / w) as u32))
            .collect();
        for r in [1, 3, 5] {
            let fast = min_filter(&plane, w, h, r);
            for y in 0..h {
                for x in 0..w {
                    let mut m = f32::MAX;
                    for dy in -(r as isize)..=r as isize {
                        for dx in -(r as isize)..=r as isize {
                            let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                            let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                            m = m.min(plane[yy * w + xx]);
                        }
                    }
                    assert_eq!(fast[y * w + x], m, "r={r} at {x},{y}");
                }
            }
        }
    }

    /// Haze a known scene with the model dehazing inverts, and require the
    /// dehazed result to be much closer to the scene than the hazy one.
    #[test]
    fn dehaze_recovers_a_hazed_scene() {
        let airlight = [0.8f32, 0.82, 0.86];
        let scene = |x: u32, y: u32| {
            let block = (x / 12 + y / 9) % 3;
            let base = [[0.05f32, 0.2, 0.1], [0.3, 0.08, 0.04], [0.06, 0.07, 0.25]][block as usize];
            base.map(|v| v * (1.0 + 0.2 * noise(x, y)))
        };
        // A distant band at the top, almost pure haze — as a real hazy
        // photograph's sky or horizon is. That is where the haze colour is
        // read from; a frame hazed evenly everywhere has no pixel showing it.
        let transmission = |y: u32| if y < 14 { 0.03f32 } else { 0.45 };
        let hazy = image(96, 72, |x, y| {
            let (j, t) = (scene(x, y), transmission(y));
            std::array::from_fn(|c| j[c] * t + airlight[c] * (1.0 - t))
        });
        // Judged on the foreground, away from the transmission edge.
        let error = |img: &image::Rgba32FImage| {
            let mut sum = 0.0f32;
            let mut n = 0.0f32;
            for (x, y, p) in img.enumerate_pixels().filter(|(_, y, _)| *y >= 24) {
                let j = scene(x, y);
                sum += (0..3).map(|c| (p[c] - j[c]).abs()).sum::<f32>();
                n += 3.0;
            }
            sum / n
        };
        let mut clear = hazy.clone();
        apply(
            &mut clear,
            &Detail {
                dehaze: 100.,
                ..Detail::default()
            },
            SRGB_Y,
            1.0,
            Whole::default(),
        );
        assert!(
            error(&clear) < error(&hazy) * 0.5,
            "dehaze did not recover the scene: {} -> {}",
            error(&hazy),
            error(&clear)
        );
        // Negative adds haze: the image moves toward the airlight.
        let mut hazier = hazy.clone();
        apply(
            &mut hazier,
            &Detail {
                dehaze: -60.,
                ..Detail::default()
            },
            SRGB_Y,
            1.0,
            Whole::default(),
        );
        assert!(
            error(&hazier) > error(&hazy),
            "negative dehaze did not add haze"
        );
    }

    /// Haze is read from the picture made small, so noise and the size it is
    /// rendered at do not decide how strong Dehaze is, and a dark roof
    /// against a bright sky is never left black.
    #[test]
    fn dehaze_is_as_strong_at_every_size_and_leaves_no_black_edges() {
        let luminance = |p: &image::Rgba<f32>| (0..3).map(|c| SRGB_Y[c] * p[c]).sum::<f32>();
        let full = image(1200, 900, |x, y| {
            let grain = 1. + 0.5 * noise(x, y);
            // A bright sky, a dark roof, and a hazy wall.
            let v = if y < 300 {
                0.9
            } else if x < 600 {
                0.06
            } else {
                0.35
            };
            [v * grain, v * 0.97 * grain, v * 1.05 * grain]
        });
        let small = image::imageops::resize(&full, 300, 225, image::imageops::FilterType::Triangle);
        let detail = Detail {
            dehaze: 60.,
            ..Detail::default()
        };
        let mean = |img: &image::Rgba32FImage, of: [u32; 4]| {
            let k = img.width() / 300;
            let [x, y, w, h] = of.map(|v| v * k);
            let part = image::imageops::crop_imm(img, x, y, w, h).to_image();
            part.pixels().map(luminance).sum::<f32>() / (w * h) as f32
        };
        let wall = [200, 120, 80, 80];
        let kept = [(full, 1.0), (small, 0.25)].map(|(before, scale)| {
            let mut after = before.clone();
            apply(&mut after, &detail, SRGB_Y, scale, Whole::default());
            for (a, b) in after.pixels().zip(before.pixels()) {
                assert!(luminance(a) > 0.2 * luminance(b), "{b:?} became {a:?}");
            }
            mean(&after, wall) / mean(&before, wall)
        });
        assert!(kept[0] < 0.95, "dehaze did nothing: {kept:?}");
        assert!((kept[0] - kept[1]).abs() < 0.03, "by size: {kept:?}");
    }

    /// A mask's Dehaze on a brightened photo does what the whole photo's
    /// Dehaze before the brightening does, also where the brightening eased
    /// off toward white.
    /// A window in a dark room is stored some eighty times brighter than
    /// white. Haze scattered by that much light was a glowing blob round it.
    #[test]
    fn haze_round_a_window_is_that_of_a_white_wall() {
        let room = |window: f32| {
            let mut picture = image(400, 300, |x, y| {
                let inside = (150..250).contains(&x) && (100..200).contains(&y);
                [if inside { window } else { 0.05 }; 3]
            });
            let detail = Detail {
                dehaze: -50.,
                ..Detail::default()
            };
            apply(&mut picture, &detail, SRGB_Y, 1., Whole::default());
            picture
        };
        let (white, blown) = (room(1.), room(80.));
        let at = |p: &image::Rgba32FImage, x: u32| p.get_pixel(x, 150)[1];
        assert!(at(&white, 147) > 1.05 * 0.05, "no haze at all");
        for x in [20, 80, 120, 140, 147] {
            let (white, blown) = (at(&white, x), at(&blown, x));
            assert!(blown < 1.6 * white, "at {x}: {blown} beside {white}");
        }
        assert!(at(&blown, 200) > 40., "the window itself went dark");
    }

    #[test]
    fn a_masks_dehaze_follows_the_edit_beneath_it() {
        let photo = image(400, 300, |x, y| {
            let v = 0.2 + 0.7 * x as f32 / 400.;
            let v = v * (1. - 0.3 * ((y / 40) % 2) as f32);
            [v, v * 0.95, v * 0.85]
        });
        let brighten = |mut picture: image::Rgba32FImage| {
            for p in picture.pixels_mut() {
                for v in &mut p.0[..3] {
                    *v = 2. * *v / (1. + 0.6 * *v);
                }
            }
            picture
        };
        let detail = Detail {
            dehaze: 50.,
            ..Detail::default()
        };
        let light = airlight(photo.as_raw());
        let map = HazeMap::of((400, 300), 1., light, SRGB_Y, |i| {
            let p = &photo.as_raw()[i * 4..];
            [p[0], p[1], p[2]]
        });
        let mut whole = photo.clone();
        let its = Whole {
            airlight: Some(light),
            haze: Some(Haze::Map(&map, (0, 0))),
            ..Whole::default()
        };
        apply(&mut whole, &detail, SRGB_Y, 1., its);
        let whole = brighten(whole);
        let mut masked = brighten(photo.clone());
        let haze = map.read(photo.as_raw(), 400, (0, 0));
        let edited = masked.clone();
        let colour = HazeColour::of(photo.as_raw(), edited.as_raw(), 400, &haze, light, 0., 1.);
        let its = Whole {
            airlight: Some(light),
            haze: Some(Haze::Read(&haze, 0., &colour, 0)),
            ..Whole::default()
        };
        apply(&mut masked, &detail, SRGB_Y, 1., its);
        let apart = |a: &image::Rgba32FImage, b: &image::Rgba32FImage| {
            let sum: f32 = a
                .as_raw()
                .iter()
                .zip(b.as_raw())
                .map(|(a, b)| (a - b).abs())
                .sum();
            sum / (400. * 300. * 3.)
        };
        let (off, did) = (apart(&whole, &masked), apart(&edited, &masked));
        assert!(off < 0.25 * did, "off by {off}, having done {did}");
    }

    /// The tiling contract: a strip boundary must never change a pixel.
    #[test]
    fn strips_match_the_whole_image() {
        let detail = Detail {
            sharpening: 60.,
            texture: 40.,
            clarity: 50.,
            structure: 70.,
            luminance_noise: 40.,
            color_noise: 60.,
            threshold: 10.,
            dehaze: 50.,
            // Every Lightroom sub-control, so their reach is in the halo too.
            sharpen_radius: 2.5,
            sharpen_detail: 60.,
            sharpen_masking: 40.,
            luminance_noise_detail: 30.,
            luminance_noise_contrast: 50.,
            color_noise_detail: 70.,
            color_noise_smoothness: 80.,
        };
        let make = || {
            image(96, 200, |x, y| {
                let n = noise(x, y) * 0.05;
                let base = if (x / 13 + y / 17) % 2 == 0 {
                    0.15
                } else {
                    0.45
                };
                [base + n, base * 0.8 - n * 0.3, base * 0.6 + n * 0.2]
            })
        };
        let mut whole = make();
        apply_in_strips(&mut whole, &detail, SRGB_Y, 1.0, 200, Whole::default());
        for strip in [7, 32, 61] {
            let mut tiled = make();
            apply_in_strips(&mut tiled, &detail, SRGB_Y, 1.0, strip, Whole::default());
            for (a, b) in whole.as_raw().iter().zip(tiled.as_raw()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "strips of {strip} rows changed a pixel: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn radii_follow_the_preview_scale() {
        let plan = Plan::new(
            &Detail {
                structure: 50.,
                ..Detail::default()
            },
            1.0,
        );
        let small = Plan::new(
            &Detail {
                structure: 50.,
                ..Detail::default()
            },
            0.25,
        );
        let full = plan.structure.unwrap().support() as f32;
        let quarter = small.structure.unwrap().support() as f32;
        assert!((quarter / full - 0.25).abs() < 0.05, "{full} vs {quarter}");
    }

    /// What detail costs on a 33-megapixel export. Ignored by default because
    /// it measures the machine as much as the code:
    /// `cargo test --release --lib full_resolution_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn full_resolution_cost() {
        let make = || image(7008, 4672, |x, y| [0.2 + 0.05 * noise(x, y), 0.2, 0.18]);
        for (name, detail) in [
            (
                "clarity + structure",
                Detail {
                    clarity: 50.,
                    structure: 50.,
                    ..Detail::default()
                },
            ),
            (
                "sharpening",
                Detail {
                    sharpening: 50.,
                    ..Detail::default()
                },
            ),
            (
                "both noise reductions",
                Detail {
                    luminance_noise: 50.,
                    color_noise: 50.,
                    ..Detail::default()
                },
            ),
            (
                "everything",
                Detail {
                    sharpening: 50.,
                    texture: 50.,
                    clarity: 50.,
                    structure: 50.,
                    luminance_noise: 50.,
                    color_noise: 50.,
                    threshold: 15.,
                    dehaze: 50.,
                    sharpen_masking: 50.,
                    ..Detail::default()
                },
            ),
        ] {
            let mut img = make();
            let start = std::time::Instant::now();
            apply(&mut img, &detail, SRGB_Y, 1.0, Whole::default());
            println!(
                "{name:24} {:>7.0} ms",
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
}
