//! Sky replacement: composite a new sky into a photo using the Sky mask.
//!
//! What is made is small: the new sky with the narrow band of edges against
//! it, and *how the light changes* on everything else. The photograph's own
//! pixels are never copied: the engine relights them where they are, at its
//! own precision (`color_engine::patches`), so nothing in front of the sky
//! loses detail, and earlier retouching stays.
//!
//! **The old sky is mixed into the edges.** Along a branch, a wire or a
//! strand of hair, a pixel is part sky and part object: `I = a·B + (1-a)·F`.
//! Pasting leaves `F` carrying the old sky's colour, which reads as a bright
//! halo around every twig once the new sky is darker. Solving that equation
//! for `F` first (un-mixing) is what makes fine edges sit against a
//! different sky.
//!
//! **The light no longer matches.** A landscape lit by white overcast does
//! not belong under an orange sunset. The foreground takes on some of the
//! change in light, most near the horizon, and what is already far off in
//! the old sky's haze takes on a little of the new one's.
//!
//! **Placing the sky.** A plate stands on the photo's horizon, a little
//! wider than the frame, and wraps round without a seam. Past its own top or
//! bottom it goes on in the plain colour it ends in, so moving it never
//! uncovers the old sky. All measures are taken once, at one size
//! (`Scene::read`), so a preview, a drag and the applied sky agree.

use image::imageops::{self, FilterType};
use image::{DynamicImage, GrayImage, RgbImage};
use rayon::prelude::*;

use crate::scene_masks::box_mean_public as box_mean;
use crate::sky_light::{AsShown, Medium, Relight, Rgb3, linear_to_srgb, srgb_to_linear};

/// How the sky plate is positioned and how hard it relights the photo.
#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SkyReplaceOptions {
    /// 0 = leave the foreground alone, 1 = fully adopt the new sky's colour.
    pub relight: f32,
    /// Atmospheric haze mixed into the foreground near the horizon.
    pub haze: f32,
    /// Move the horizon up (negative) or down (positive), as a fraction of
    /// the photo's height.
    pub horizon_offset: f32,
    /// Zoom into the plate; 1 = just cover the frame.
    pub scale: f32,
    /// Slide the plate sideways, as a fraction of how far it goes before it
    /// repeats: -0.5 and 0.5 are the same place.
    pub pan: f32,
    pub flip_horizontal: bool,
    /// Match the photo's grain so the new sky is not suspiciously clean.
    pub match_grain: bool,
    /// Move the sky/foreground boundary, as a fraction of the photo's long
    /// side. Negative pulls the new sky back behind the foreground, which
    /// hides a rim of leftover old sky; positive lets it eat into the
    /// foreground, which hides a dark fringe.
    pub edge_shift: f32,
    /// Width of the hand-over from foreground to sky, as a fraction of the
    /// long side. 0 keeps the matte's own edge.
    pub edge_feather: f32,
    /// Thin the new sky out into the old one's plain colour just above the
    /// horizon, over this fraction of the sky's height, so the scene keeps
    /// its own haze.
    pub horizon_fade: f32,
    /// Shift the new sky's colour cast toward the photo's own light.
    /// 0 leaves the plate as shot, 1 fully adopts the photo's white
    /// balance. Brightness and the plate's own colour variation are kept.
    pub white_balance_match: f32,
    /// Hand grading of the inserted sky, applied after the automatic match
    /// so the two compose: the slider moves away from whatever the match
    /// decided rather than fighting it. All are −100…100, 0 = no change.
    pub sky_temperature: f32,
    pub sky_tint: f32,
    /// Brightness of the sky in stops (−2…2), applied in linear light.
    pub sky_exposure: f32,
    pub sky_contrast: f32,
    pub sky_saturation: f32,
}

impl SkyReplaceOptions {
    /// The plate exactly as it was shot: nothing is matched or graded, and
    /// the foreground is left alone too.
    pub fn as_shot() -> Self {
        Self {
            relight: 0.0,
            haze: 0.0,
            white_balance_match: 0.0,
            ..Default::default()
        }
    }

    /// One click: match the sky to the photo's light, keep its haze at the
    /// horizon, and relight the foreground to suit. The edges are left as
    /// found: pulling the new sky back shows a rim of the old one.
    pub fn auto_match() -> Self {
        Self {
            relight: 0.55,
            haze: 0.10,
            white_balance_match: 0.5,
            horizon_fade: 0.10,
            ..Default::default()
        }
    }
}

impl Default for SkyReplaceOptions {
    fn default() -> Self {
        Self {
            relight: 0.55,
            haze: 0.10,
            horizon_offset: 0.0,
            scale: 1.0,
            pan: 0.0,
            flip_horizontal: false,
            match_grain: true,
            edge_shift: 0.0,
            edge_feather: 0.0,
            horizon_fade: 0.0,
            white_balance_match: 0.4,
            sky_temperature: 0.0,
            sky_tint: 0.0,
            sky_exposure: 0.0,
            sky_contrast: 0.0,
            sky_saturation: 0.0,
        }
    }
}

/// Move the matte's boundary and soften it. `shift` and `feather` are in
/// pixels; a positive shift grows the sky into the foreground.
pub fn adjust_edges(alpha: &GrayImage, shift: f32, feather: f32) -> GrayImage {
    if shift.abs() < 0.5 && feather < 0.5 {
        return alpha.clone();
    }
    let (w, h) = alpha.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    // A blur turns the matte into a ramp from which each pixel's distance
    // to the boundary can be read back. The boundary is moved by that
    // distance plus `shift` and redrawn as the ramp a feather-sized blur
    // would give, so with no shift the result is exactly that blur.
    let hand_over = if feather >= 0.5 {
        (2 * (feather.round() as usize) + 1) as f32
    } else {
        1.0
    };
    // The ramp has to reach past the moved boundary and its hand-over:
    // shorter, and the sky's interior never gets back to full coverage —
    // some of the old sky then stays mixed into all of the new one.
    let radius = ((shift.abs() + hand_over - 1.0) / 2.0).ceil().max(1.0) as usize;
    let reach = (2 * radius + 1) as f32;
    let values: Vec<f32> = alpha.pixels().map(|p| p[0] as f32 / 255.0).collect();
    let blurred = box_mean(&box_mean(&values, wu, hu, radius), wu, hu, radius);
    GrayImage::from_raw(
        w,
        h,
        blurred
            .iter()
            .map(|&v| {
                let t = step_ramp(ramp_distance(v, reach) + shift, hand_over);
                (t * 255.0).round() as u8
            })
            .collect(),
    )
    .expect("edge-adjusted matte")
}

/// A straight edge after two box means of width `reach` (a triangle blur):
/// the coverage at `d` pixels into the sky, 0.5 on the edge and full from
/// `reach` in.
fn step_ramp(d: f32, reach: f32) -> f32 {
    let d = d.clamp(-reach, reach);
    let s = 2.0 * reach * reach;
    if d >= 0.0 {
        1.0 - (reach - d).powi(2) / s
    } else {
        (reach + d).powi(2) / s
    }
}

/// The inverse of `step_ramp`: how far into the sky a coverage puts a pixel.
fn ramp_distance(v: f32, reach: f32) -> f32 {
    if v >= 0.5 {
        reach * (1.0 - (2.0 * (1.0 - v)).max(0.0).sqrt())
    } else {
        reach * ((2.0 * v).max(0.0).sqrt() - 1.0)
    }
}

/// Per-channel gains that move `plate_mean` toward `scene_mean` in colour
/// only: the gains are normalised so overall brightness is unchanged.
pub fn white_balance_gains(plate_mean: [f32; 3], scene_mean: [f32; 3], strength: f32) -> [f32; 3] {
    let lum = |c: [f32; 3]| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(1e-4);
    let (pl, sl) = (lum(plate_mean), lum(scene_mean));
    let mut gains = [1.0f32; 3];
    for c in 0..3 {
        // Compare chromaticities, not raw levels, so a dark scene does not
        // darken the sky and a bright one does not blow it out.
        let ratio = ((scene_mean[c] / sl) + 1e-4) / ((plate_mean[c] / pl) + 1e-4);
        // Bounded: matching should tint the sky toward the photo's light,
        // never recolour it into a different sky.
        gains[c] = ratio
            .clamp(0.25, 4.0)
            .powf(strength.clamp(0.0, 1.0))
            .clamp(0.72, 1.38);
    }
    let g_lum = 0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2];
    for g in gains.iter_mut() {
        *g /= g_lum.max(1e-4);
    }
    gains
}

/// Hand grading of the inserted sky: temperature, tint, exposure,
/// contrast and saturation, in that order.
///
/// Temperature and tint are luminance-preserving channel gains, so they
/// change the sky's colour without changing how bright it sits against the
/// foreground. Exposure and contrast work in linear light, so a stop is a
/// stop and the contrast pivot is mid-grey rather than a gamma-encoded
/// value.
pub fn grade_sky(sky: &mut RgbImage, o: &SkyReplaceOptions) {
    let temp = o.sky_temperature.clamp(-100.0, 100.0) / 100.0;
    let tint = o.sky_tint.clamp(-100.0, 100.0) / 100.0;
    let exposure = o.sky_exposure.clamp(-4.0, 4.0);
    let contrast = o.sky_contrast.clamp(-100.0, 100.0) / 100.0;
    let saturation = o.sky_saturation.clamp(-100.0, 100.0) / 100.0;
    if temp == 0.0 && tint == 0.0 && exposure == 0.0 && contrast == 0.0 && saturation == 0.0 {
        return;
    }
    // Warm raises red and drops blue; tint trades green against magenta.
    let raw = [1.0 + 0.30 * temp, 1.0 - 0.12 * tint, 1.0 - 0.30 * temp];
    let lum = 0.2126 * raw[0] + 0.7152 * raw[1] + 0.0722 * raw[2];
    let gains: [f32; 3] = std::array::from_fn(|c| raw[c] / lum.max(1e-4));
    let gain = 2f32.powf(exposure);
    let slope = 1.0 + contrast;
    const PIVOT: f32 = 0.18;

    sky.par_pixels_mut().for_each(|px| {
        let mut lin = [0.0f32; 3];
        for c in 0..3 {
            let v = srgb_to_linear((px[c] as f32 / 255.0).clamp(0.0, 1.0)) * gains[c] * gain;
            lin[c] = if contrast != 0.0 {
                (PIVOT * (v.max(1e-5) / PIVOT).powf(slope)).clamp(0.0, 4.0)
            } else {
                v
            };
        }
        if saturation != 0.0 {
            let l = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
            for v in lin.iter_mut() {
                *v = (l + (*v - l) * (1.0 + saturation)).max(0.0);
            }
        }
        for c in 0..3 {
            px[c] = (linear_to_srgb(lin[c].clamp(0.0, 1.0)) * 255.0).round() as u8;
        }
    });
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp3(a: Rgb3, b: Rgb3, t: f32) -> Rgb3 {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
}

fn luma(p: Rgb3) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// The lowest row the mask still calls sky, per column, taken as the median
/// so a single tall tree does not drag the horizon down with it.
pub fn horizon_row(alpha: &GrayImage) -> u32 {
    let mut lowest = lowest_sky(alpha);
    if lowest.is_empty() {
        return alpha.height() / 2;
    }
    lowest.sort_unstable();
    lowest[lowest.len() / 2]
}

/// The lowest row where there is still sky anywhere: the 98th percentile of
/// each column's lowest sky row (so a stray speck does not count). A narrow
/// gap of sky between buildings can reach far below the horizon, and the
/// plate has to reach it too.
pub fn sky_bottom_row(alpha: &GrayImage) -> u32 {
    let mut lowest = lowest_sky(alpha);
    if lowest.is_empty() {
        return alpha.height() / 2;
    }
    lowest.sort_unstable();
    lowest[(lowest.len() - 1) * 98 / 100]
}

fn lowest_sky(alpha: &GrayImage) -> Vec<u32> {
    let (w, h) = alpha.dimensions();
    (0..w)
        .filter_map(|x| (0..h).rev().find(|&y| alpha.get_pixel(x, y)[0] > 127))
        .collect()
}

/// A small picture of something that varies slowly over the frame.
struct Field {
    w: usize,
    h: usize,
    at: Vec<Rgb3>,
}

impl Field {
    /// The value at a place given as fractions of the frame.
    fn sample(&self, fx: f32, fy: f32) -> Rgb3 {
        let x = (fx * self.w as f32 - 0.5).clamp(0.0, (self.w - 1) as f32);
        let y = (fy * self.h as f32 - 0.5).clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize| self.at[y * self.w + x];
        lerp3(
            lerp3(at(x0, y0), at(x1, y0), tx),
            lerp3(at(x0, y1), at(x1, y1), tx),
            ty,
        )
    }

    /// Weighted means over growing neighbourhoods, near ones first: a wider
    /// one counts for much less, so it only fills what the nearer ones leave
    /// empty.
    fn spread(sum: &[Rgb3], weight: &[f32], w: usize, h: usize, radii: &[usize]) -> Self {
        let mut num = vec![[0.0f32; 3]; w * h];
        let mut den = vec![0.0f32; w * h];
        let mut k = 1.0f32;
        for &r in radii {
            let blur = |v: Vec<f32>| box_mean(&box_mean(&v, w, h, r), w, h, r);
            let d = blur(weight.to_vec());
            for (a, b) in den.iter_mut().zip(&d) {
                *a += b.max(0.0) * k;
            }
            for c in 0..3 {
                let n = blur(sum.iter().map(|p| p[c]).collect());
                for (a, b) in num.iter_mut().zip(&n) {
                    a[c] += b.max(0.0) * k;
                }
            }
            k *= 0.01;
        }
        let at = num
            .iter()
            .zip(&den)
            .map(|(n, d)| n.map(|v| v / d.max(1e-12)))
            .collect();
        Self { w, h, at }
    }
}

/// What a photograph and its sky mask say about the scene. Read once, from
/// a screen-sized copy, and used at every size.
pub struct Scene {
    /// Rows, as fractions of the height: the horizon, and the lowest sky.
    horizon: f32,
    bottom: f32,
    /// The old sky's colour, close to each place and very smooth.
    old: Field,
    old_smooth: Field,
    /// The colour of what stands before the sky.
    ground: Field,
    /// How far off each place is, by how much of the old sky's haze it is
    /// in: 0 near, 1 as pale as the sky.
    far: Vec<f32>,
    /// The old sky's mean, and the light on the scene (as shown).
    old_mean: Rgb3,
    scene_light: Option<Rgb3>,
    /// Where the open sky is, as fractions of the frame.
    open: Vec<(f32, f32)>,
    /// Standard deviation of the photo's grain, as shown at full size, and
    /// that size's long edge.
    grain: (f32, f32),
}

/// Long edge of the small fields.
const FIELD_EDGE: usize = 320;

impl Scene {
    /// With the photo's grain, measured on it at full size.
    pub fn with_grain(mut self, grain: f32, long_edge: u32) -> Self {
        self.grain = (grain.min(0.04), long_edge.max(1) as f32);
        self
    }

    pub fn read(shown: &RgbImage, alpha: &GrayImage) -> Self {
        let (iw, ih) = shown.dimensions();
        let s = (FIELD_EDGE as f32 / iw.max(ih) as f32).min(1.0);
        let w = ((iw as f32 * s).round() as usize).max(1);
        let h = ((ih as f32 * s).round() as usize).max(1);
        let mut sky = (vec![[0.0f32; 3]; w * h], vec![0.0f32; w * h]);
        let mut land = (vec![[0.0f32; 3]; w * h], vec![0.0f32; w * h]);
        let (mut land_level, mut land_square) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
        let mut land_weight = vec![0.0f32; w * h];
        let mut plain = vec![[0.0f32; 3]; w * h];
        let mut old_sum = ([0.0f64; 3], 0.0f64);
        let mut lights: Vec<(f32, Rgb3)> = Vec::new();
        for (x, y, p) in shown.enumerate_pixels() {
            let a = alpha.get_pixel(x, y)[0];
            let cell = (y as usize * h / ih as usize) * w + x as usize * w / iw as usize;
            let v = p.0.map(|v| v as f32 / 255.0);
            if a > 247 {
                (0..3).for_each(|c| sky.0[cell][c] += v[c]);
                sky.1[cell] += 1.0;
                (0..3).for_each(|c| old_sum.0[c] += v[c] as f64);
                old_sum.1 += 1.0;
            } else if a < 8 {
                (0..3).for_each(|c| plain[cell][c] += v[c]);
                land.1[cell] += 1.0;
                land_level[cell] += luma(v);
                land_square[cell] += luma(v).powi(2);
                if (x + y) % 3 == 0 {
                    lights.push((luma(v), v));
                }
            }
        }
        let n = old_sum.1.max(1.0);
        let old_mean = old_sum.0.map(|v| (v / n) as f32);
        // The light on the scene, from its brightest quarter of lit
        // surfaces: dark leaves or shadow would drag it to their own colour.
        let scene_light = (lights.len() > 200).then(|| {
            let at = lights.len() * 3 / 4;
            lights.select_nth_unstable_by(at, |a, b| a.0.total_cmp(&b.0));
            let lit: Vec<Rgb3> = lights[at..]
                .iter()
                .filter(|(l, _)| *l < 0.98)
                .map(|(_, v)| *v)
                .collect();
            let n = lit.len().max(1) as f32;
            let mean: Rgb3 = std::array::from_fn(|c| lit.iter().map(|v| v[c]).sum::<f32>() / n);
            // Part of that colour is the ground's own, and in the dark
            // nearly all of it is.
            let l = luma(mean);
            lerp3([l; 3], mean, 0.6 * smoothstep(0.12, 0.35, l))
        });
        let old = Field::spread(&sky.0, &sky.1, w, h, &[1, 4, 16, 64]);
        let old_smooth = Field::spread(&sky.0, &sky.1, w, h, &[FIELD_EDGE / 9, FIELD_EDGE / 3]);
        // What stands before the sky, by what is least like it: between
        // blurred leaves there is some sky in everything.
        for i in 0..w * h {
            if land.1[i] > 0.0 {
                let own = plain[i].map(|v| v / land.1[i]);
                let d = (0..3)
                    .map(|c| (own[c] - old_smooth.at[i][c]).powi(2))
                    .sum::<f32>();
                let weight = land.1[i] * (0.02 + (d.sqrt() / 0.35).min(1.0).powi(2));
                land.0[i] = own.map(|v| v * weight);
                land_weight[i] = weight;
            }
        }
        let ground = Field::spread(&land.0, &land_weight, w, h, &[2, 8, 32]);
        // Far off is nearly the sky's colour, and nearly without contrast.
        let far: Vec<f32> = (0..w * h)
            .map(|i| {
                let (g, s) = (ground.at[i], old_smooth.at[i]);
                let (lg, ls) = (luma(g).max(0.02), luma(s).max(0.05));
                let tint = (0..3)
                    .map(|c| (g[c] / lg - s[c] / ls).powi(2))
                    .sum::<f32>()
                    .sqrt();
                let n = land.1[i].max(1.0);
                let rough = (land_square[i] / n - (land_level[i] / n).powi(2))
                    .max(0.0)
                    .sqrt();
                // As bright as a white sky is a white thing, not a far one.
                let white = smoothstep(0.8, 0.95, ls) * smoothstep(0.75, 0.9, lg / ls);
                smoothstep(0.35, 0.85, lg / ls)
                    * (1.0 - white)
                    * (1.0 - smoothstep(0.15, 0.6, tint))
                    * (1.0 - smoothstep(0.03, 0.09, rough))
            })
            .collect();
        let far = box_mean(&box_mean(&far, w, h, 3), w, h, 3);
        let full: Vec<usize> = (0..w * h).filter(|&i| sky.1[i] > 0.0).collect();
        let open = full
            .iter()
            .step_by((full.len() / 2000).max(1))
            .map(|&i| {
                (
                    ((i % w) as f32 + 0.5) / w as f32,
                    ((i / w) as f32 + 0.5) / h as f32,
                )
            })
            .collect();
        Self {
            horizon: horizon_row(alpha) as f32 / ih as f32,
            bottom: ((sky_bottom_row(alpha) + 1) as f32 / ih as f32).clamp(0.02, 1.0),
            old,
            old_smooth,
            ground,
            far,
            old_mean,
            scene_light,
            open,
            grain: (0.0, 1.0),
        }
    }
}

/// How much wider than the frame a plate stands at zoom 1, so there is some
/// to slide before it wraps round.
const MARGIN: f32 = 1.2;
/// The share of a plate's width its two ends are blended over.
const JOIN: f32 = (1.0 - 1.0 / MARGIN) / 2.0;

/// A sky picture ready to be placed: its ends joined, at several sizes.
pub struct Plate {
    /// Full size first, each next one half of it. As wide as the plate less
    /// the join: it repeats.
    levels: Vec<RgbImage>,
    /// Height over width of the whole plate.
    aspect: f32,
    mean: Rgb3,
}

impl Plate {
    pub fn new(image: &DynamicImage) -> Self {
        let image = without_grain(image.to_rgb8());
        let aspect = image.height() as f32 / image.width().max(1) as f32;
        let mut levels = vec![join_ends(&image)];
        while levels.last().is_some_and(|l| l.width() > 700) {
            let l = levels.last().expect("a level");
            levels.push(imageops::resize(
                l,
                l.width() / 2,
                (l.height() / 2).max(1),
                FilterType::Triangle,
            ));
        }
        let small = levels.last().expect("a level");
        let n = (small.width() * small.height()).max(1) as f32;
        let mean = small.pixels().fold([0.0f32; 3], |m, p| {
            std::array::from_fn(|c| m[c] + p[c] as f32 / 255.0 / n)
        });
        Self {
            levels,
            aspect,
            mean,
        }
    }
}

/// A noisy plate, smoothed: enlarged into a photo its grain would be the
/// first thing seen (the photo's own is added instead). Detail finer than a
/// few pixels is kept only as far as it stands out of the grain.
fn without_grain(plate: RgbImage) -> RgbImage {
    let (w, h) = (plate.width() as usize, plate.height() as usize);
    let everywhere = GrayImage::from_pixel(plate.width(), plate.height(), image::Luma([255]));
    let grain = photo_grain(&plate, &everywhere);
    if grain < 0.006 || w < 64 || h < 64 {
        return plate;
    }
    let smooth: Vec<Vec<f32>> = (0..3usize)
        .into_par_iter()
        .map(|c| {
            let mut left: Vec<f32> = plate
                .as_raw()
                .iter()
                .skip(c)
                .step_by(3)
                .map(|v| *v as f32 / 255.0)
                .collect();
            let mut kept = vec![0.0f32; w * h];
            // Grain has been through a JPEG: it is a little clumped, and
            // weaker the coarser the detail.
            for (radius, by) in [(1usize, 3.5f32), (2, 2.6), (4, 1.6), (8, 0.8)] {
                let mean = box_mean(&box_mean(&left, w, h, radius), w, h, radius);
                let floor = grain * by;
                for ((k, l), m) in kept.iter_mut().zip(&left).zip(&mean) {
                    let d = l - m;
                    // All of a detail well out of the grain, none in it.
                    *k += d * (1.0 - (floor / d.abs().max(1e-6)).powi(2)).max(0.0);
                }
                left = mean;
            }
            kept.iter().zip(&left).map(|(k, l)| k + l).collect()
        })
        .collect();
    RgbImage::from_fn(plate.width(), plate.height(), |x, y| {
        let i = y as usize * w + x as usize;
        image::Rgb(std::array::from_fn(|c| {
            (smooth[c][i] * 255.0).round().clamp(0.0, 255.0) as u8
        }))
    })
}

/// The plate cut to `1 - JOIN` of its width so that its right end runs into
/// its left: the slow changes blended all the way across the join, the
/// clouds along the path through it where the two ends differ least.
fn join_ends(plate: &RgbImage) -> RgbImage {
    let (w, h) = plate.dimensions();
    let n = ((w as f32 * JOIN).round() as u32).max(1);
    if w < 32 || h < 8 {
        return plate.clone();
    }
    let out_w = w - n;
    // Column i of the join: the right end's (out_w + i), the left end's (i).
    let px = |x: u32, y: u32| plate.get_pixel(x, y).0.map(|v| v as f32);
    let (nu, hu) = (n as usize, h as usize);
    let radius = (nu / 5).max(2);
    let slow = |from: u32| -> Vec<Vec<f32>> {
        (0..3)
            .map(|c| {
                let v: Vec<f32> = (0..hu * nu)
                    .map(|i| px(from + (i % nu) as u32, (i / nu) as u32)[c])
                    .collect();
                box_mean(&box_mean(&v, nu, hu, radius), nu, hu, radius)
            })
            .collect()
    };
    let (right, left) = (slow(out_w), slow(0));
    let fine = |i: usize| -> (Rgb3, Rgb3) {
        let (x, y) = ((i % nu) as u32, (i / nu) as u32);
        let (r, l) = (px(out_w + x, y), px(x, y));
        (
            std::array::from_fn(|c| r[c] - right[c][i]),
            std::array::from_fn(|c| l[c] - left[c][i]),
        )
    };
    let cost: Vec<f32> = (0..hu * nu)
        .map(|i| {
            let (r, l) = fine(i);
            (0..3).map(|c| (r[c] - l[c]).powi(2)).sum::<f32>() + 1.0
        })
        .collect();
    // The cheapest way down, a step at most one column aside.
    let mut total = cost[..nu].to_vec();
    let mut came = vec![0i8; hu * nu];
    for y in 1..hu {
        let before = total.clone();
        for x in 0..nu {
            let (mut best, mut step) = (before[x], 0i8);
            if x > 0 && before[x - 1] < best {
                (best, step) = (before[x - 1], -1);
            }
            if x + 1 < nu && before[x + 1] < best {
                (best, step) = (before[x + 1], 1);
            }
            total[x] = best + cost[y * nu + x];
            came[y * nu + x] = step;
        }
    }
    let mut seam = vec![0usize; hu];
    seam[hu - 1] = (0..nu)
        .min_by(|a, b| total[*a].total_cmp(&total[*b]))
        .unwrap_or(nu / 2);
    for y in (1..hu).rev() {
        let x = seam[y];
        seam[y - 1] = (x as i64 + came[y * nu + x] as i64) as usize;
    }
    // Every detail follows the path softly, but is all one end's at each
    // end of the join.
    let soft = (nu as f32 / 10.0).max(2.0);
    RgbImage::from_fn(out_w, h, |x, y| {
        // Starts where the join ends: [n, w - n) as shot, then the join.
        let from = x + n;
        if from < out_w {
            return *plate.get_pixel(from, y);
        }
        let k = (from - out_w) as usize;
        let i = y as usize * nu + k;
        let across = (k as f32 + 0.5) / nu as f32;
        let t = smoothstep(0.0, 1.0, across);
        let s = smoothstep(-soft, soft, k as f32 - seam[y as usize] as f32);
        let edge = (across * 12.0).min(1.0);
        let tail = ((1.0 - across) * 12.0).min(1.0);
        let s = 1.0 - (1.0 - s * edge) * tail;
        let (r, l) = fine(i);
        image::Rgb(std::array::from_fn(|c| {
            let slow = right[c][i] + (left[c][i] - right[c][i]) * t;
            (slow + r[c] + (l[c] - r[c]) * s).round().clamp(0.0, 255.0) as u8
        }))
    })
}

/// A plate standing in a frame of a given size.
struct Placed {
    level: RgbImage,
    /// Colours the plate ends in, along its width: top and bottom.
    top: Vec<Rgb3>,
    foot: Vec<Rgb3>,
    /// The whole plate's size, in pixels of the frame.
    width: f32,
    height: f32,
    frame: f32,
    /// The row its foot stands on.
    stands: f32,
    /// Over how much of its height each end fades into its plain colour.
    top_fade: f32,
    foot_fade: f32,
    pan: f32,
    flip: bool,
    /// Drawn larger than the picture it comes from.
    enlarged: bool,
}

impl Placed {
    fn new(plate: &Plate, scene: &Scene, size: (u32, u32), o: &SkyReplaceOptions) -> Self {
        let (w, h) = (size.0 as f32, size.1 as f32);
        let bottom = scene.bottom * h;
        let mut width = w * MARGIN;
        width = width.max(bottom / plate.aspect.max(1e-3));
        width *= o.scale.clamp(0.2, 8.0);
        let height = width * plate.aspect;
        let moved = o.horizon_offset * h;
        let stands = bottom + moved;
        let level = plate
            .levels
            .iter()
            .rev()
            .find(|l| l.width() as f32 >= width * (1.0 - JOIN))
            .unwrap_or(&plate.levels[0]);
        let enlarged = (level.width() as f32) < width * (1.0 - JOIN) * 0.98;
        let mut level = level.clone();
        let gains = match scene.scene_light {
            Some(light) if o.white_balance_match > 0.01 => {
                // Mostly the photo's cast is put on the sky; only a little of
                // the sky's own is taken off, or a sunset would turn green.
                let own = lerp3([luma(plate.mean); 3], plate.mean, 0.25);
                white_balance_gains(own, light, o.white_balance_match)
            }
            _ => [1.0; 3],
        };
        if gains != [1.0; 3] {
            level.par_pixels_mut().for_each(|p| {
                for c in 0..3 {
                    p[c] = (p[c] as f32 * gains[c]).round().clamp(0.0, 255.0) as u8;
                }
            });
        }
        grade_sky(&mut level, o);
        // Uncovered above or below, the plate thins out into the colour it
        // ends in, as a real sky does towards the horizon.
        let uncovered = |by: f32| (2.0 * by.max(0.0) / height).clamp(0.02, 0.3);
        Self {
            top: end_colours(&level, true),
            foot: end_colours(&level, false),
            level,
            width,
            height,
            frame: w,
            stands,
            top_fade: if stands > height {
                uncovered(stands - height)
            } else {
                0.0
            },
            foot_fade: uncovered(-moved),
            pan: o.pan,
            flip: o.flip_horizontal,
            enlarged,
        }
    }

    /// The new sky at a pixel of the frame, as shown, 0…1.
    fn at(&self, x: f32, y: f32) -> Rgb3 {
        let mut u = 0.5 + (x - self.frame / 2.0) / self.width + self.pan * (1.0 - JOIN);
        if self.flip {
            u = 1.0 - u;
        }
        let period = 1.0 - JOIN;
        let u = ((u - JOIN) / period).rem_euclid(1.0);
        let v = 1.0 + (y - self.stands) / self.height;
        let sky = self.level_at(u, v.clamp(0.0, 1.0));
        let foot = smoothstep(1.0 - self.foot_fade, 1.0, v);
        let sky = if foot > 0.0 {
            lerp3(sky, along(&self.foot, u), foot)
        } else {
            sky
        };
        let top = 1.0 - smoothstep(0.0, self.top_fade, v);
        if self.top_fade > 0.0 && top > 0.0 {
            lerp3(sky, along(&self.top, u), top)
        } else {
            sky
        }
    }

    fn level_at(&self, u: f32, v: f32) -> Rgb3 {
        let (w, h) = (self.level.width() as i64, self.level.height() as i64);
        let raw = self.level.as_raw();
        let x = u * w as f32 - 0.5;
        let y = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let px = |x: i64, y: i64| -> Rgb3 {
            let i = ((y.clamp(0, h - 1) * w + x.rem_euclid(w)) * 3) as usize;
            [raw[i] as f32, raw[i + 1] as f32, raw[i + 2] as f32]
        };
        let out = if self.enlarged {
            // Catmull-Rom: a plate enlarged with straight lines goes soft.
            let cubic = |t: f32| {
                let (t2, t3) = (t * t, t * t * t);
                [
                    0.5 * (-t3 + 2.0 * t2 - t),
                    0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
                    0.5 * (-3.0 * t3 + 4.0 * t2 + t),
                    0.5 * (t3 - t2),
                ]
            };
            let (kx, ky) = (cubic(tx), cubic(ty));
            let mut sum = [0.0f32; 3];
            for (j, wy) in ky.iter().enumerate() {
                for (i, wx) in kx.iter().enumerate() {
                    let p = px(x0 + i as i64 - 1, y0 + j as i64 - 1);
                    (0..3).for_each(|c| sum[c] += p[c] * wx * wy);
                }
            }
            sum
        } else {
            lerp3(
                lerp3(px(x0, y0), px(x0 + 1, y0), tx),
                lerp3(px(x0, y0 + 1), px(x0 + 1, y0 + 1), tx),
                ty,
            )
        };
        out.map(|v| (v / 255.0).clamp(0.0, 1.0))
    }
}

/// The colours a (repeating) plate ends in at its top or foot, very smooth
/// along its width.
fn end_colours(level: &RgbImage, top: bool) -> Vec<Rgb3> {
    const N: usize = 48;
    let (w, h) = level.dimensions();
    let rows = (h / 25).max(1);
    let mut sums = vec![([0.0f32; 3], 0.0f32); N];
    for r in 0..rows {
        let y = if top { r } else { h - 1 - r };
        for x in 0..w {
            let (sum, n) = &mut sums[x as usize * N / w as usize];
            let p = level.get_pixel(x, y);
            (0..3).for_each(|c| sum[c] += p[c] as f32 / 255.0);
            *n += 1.0;
        }
    }
    let raw: Vec<Rgb3> = sums
        .iter()
        .map(|(s, n)| s.map(|v| v / n.max(1.0)))
        .collect();
    (0..N)
        .map(|i| {
            let mut sum = [0.0f32; 3];
            let mut total = 0.0;
            for d in -8i32..=8 {
                let k = 9.0 - d.abs() as f32;
                let p = raw[(i as i32 + d).rem_euclid(N as i32) as usize];
                (0..3).for_each(|c| sum[c] += p[c] * k);
                total += k;
            }
            sum.map(|v| v / total)
        })
        .collect()
}

fn along(row: &[Rgb3], u: f32) -> Rgb3 {
    let n = row.len();
    let x = u * n as f32 - 0.5;
    let x0 = x.floor();
    let i = (x0 as i64).rem_euclid(n as i64) as usize;
    lerp3(row[i], row[(i + 1) % n], x - x0)
}

/// A replaced sky, before it is stored: see `sky_commands::encode_patch`.
pub struct Composite {
    /// The new sky and its edges, as seen.
    pub color: RgbImage,
    /// Where `color` belongs.
    pub mask: GrayImage,
    pub relight: Option<Relight>,
    /// How far the plate slides for a hand's move across the whole frame.
    pub slide: f32,
}

/// The light a sky throws on the ground, from its mean colour. A blue sky
/// comes with a sun: what it lights is daylight, not blue. A warm or a dark
/// one is the light.
fn thrown_light(sky: Rgb3) -> (Rgb3, f32) {
    let l = luma(sky).max(1e-4);
    let colour = sky.map(|v| v / l);
    let cool = smoothstep(-0.1, 0.35, (sky[2] - sky[0]) / sky[2].max(1e-4));
    let colour = lerp3(colour, [1.0; 3], 0.75 * cool);
    let brightest = sky[0].max(sky[1]).max(sky[2]);
    (colour, 0.6 * brightest + 0.4 * l)
}

/// `new` over `old`, bounded: a sunset warms a street, it does not dye it,
/// and a bright sky does not make noon of dusk.
fn relight_gain(old: Rgb3, new: Rgb3) -> Rgb3 {
    let ((old_c, old_l), (new_c, new_l)) = (thrown_light(old), thrown_light(new));
    let gain: Rgb3 = std::array::from_fn(|c| (new_c[c] / old_c[c].max(1e-3)).clamp(0.6, 1.6));
    let l = luma(gain).max(1e-3);
    let level = (new_l / old_l.max(1e-3)).powf(0.7).clamp(0.35, 1.25);
    gain.map(|v| v / l * level)
}

/// Composite `plate` into `base` (the photo as it is seen) wherever
/// `alpha` says sky.
pub fn composite(
    base: &RgbImage,
    alpha: &GrayImage,
    scene: &Scene,
    plate: &Plate,
    o: &SkyReplaceOptions,
    medium: &dyn Medium,
) -> anyhow::Result<Composite> {
    let (w, h) = base.dimensions();
    anyhow::ensure!(
        alpha.dimensions() == (w, h),
        "sky mask {:?} does not match the photo {:?}",
        alpha.dimensions(),
        (w, h)
    );
    let long = w.max(h) as f32;
    let moved = adjust_edges(alpha, o.edge_shift * long, o.edge_feather * long);
    let placed = Placed::new(plate, scene, (w, h), o);
    let (fw, fh) = (w as f32, h as f32);

    // Near the lowest sky the new one can thin out into the old one's plain
    // colour, so a hazy horizon keeps its haze. Never the old sky itself:
    // its clouds and its sun would show through.
    let bottom = scene.bottom * fh;
    let band = (o.horizon_fade * bottom).max(1.0);
    // The less, the less alike the two are: a band of blue under a sunset
    // is not haze.
    let foot = placed.foot.iter().fold([0.0f32; 3], |m, p| {
        std::array::from_fn(|c| m[c] + p[c] / placed.foot.len() as f32)
    });
    let was = scene.old_smooth.sample(0.5, scene.bottom);
    let unlike = (0..3)
        .map(|c| (foot[c] - was[c]).powi(2))
        .sum::<f32>()
        .sqrt();
    let most = 0.85 * (1.0 - smoothstep(0.15, 0.5, unlike));
    let fade_at = |y: f32| {
        if o.horizon_fade > 0.001 {
            most * smoothstep(0.0, 1.0, 1.0 - (bottom - y) / band)
        } else {
            0.0
        }
    };
    let sky_at = |x: f32, y: f32| {
        let sky = placed.at(x, y);
        let fade = fade_at(y);
        if fade > 0.0 {
            lerp3(sky, scene.old_smooth.sample(x / fw, y / fh), fade)
        } else {
            sky
        }
    };

    let relight = relight_of(scene, &sky_at, (fw, fh), o, medium);
    let mist = relight.as_ref().map(|r| medium.light(r.haze));
    let lit = |shown: Rgb3, x: f32, y: f32| -> Rgb3 {
        let (Some(r), Some(mist)) = (&relight, mist) else {
            return shown;
        };
        let at = r.at(x / fw, y / fh);
        medium.relit(shown, &|light| r.on(light, mist, at))
    };

    // Where the picture is wanted: all sky and its edges, handed over to the
    // photo's own pixels just past them; and a rim of those beyond that, so
    // nothing rings where it stops.
    let reach = (long * 0.0004).ceil().clamp(1.0, 3.0) as u32;
    let near = grow(&moved, reach);
    let far = grow(&near, reach);
    let mask = soften(&near, &far, reach);
    let rim = grow(&far, 20);
    let grain = if o.match_grain {
        // Grain is finer than a pixel of a smaller picture.
        scene.grain.0 * (long / scene.grain.1).min(1.0)
    } else {
        0.0
    };

    // Beyond the rim nothing is read: one plain grey, which costs nothing.
    let mut color = RgbImage::from_pixel(w, h, image::Rgb([128; 3]));
    color
        .par_chunks_mut((w * 3) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = y as f32 + 0.5;
            for x in 0..w as usize {
                let i = y * w as usize + x;
                if rim.as_raw()[i] == 0 {
                    continue;
                }
                let fx = x as f32 + 0.5;
                let a = moved.as_raw()[i] as f32 / 255.0;
                let own =
                    || -> Rgb3 { std::array::from_fn(|c| base.as_raw()[i * 3 + c] as f32 / 255.0) };
                let value = if a >= 1.0 {
                    let mut sky = sky_at(fx, fy);
                    if grain > 0.0 {
                        let n = grain * noise(x as u32, y as u32);
                        sky = sky.map(|v| (v + n).clamp(0.0, 1.0));
                    }
                    sky
                } else if a <= 0.0 {
                    lit(own(), fx, fy)
                } else {
                    // Un-mix: take the old sky back out of this pixel. Never
                    // brighter than the pixel or what it stands with, or the
                    // old sky's own clouds would leave a rim.
                    let seen = own();
                    let (u, v) = (fx / fw, fy / fh);
                    let (old, ground) = (scene.old.sample(u, v), scene.ground.sample(u, v));
                    // Before a sky far brighter than it, what is bright at the
                    // very edge is that sky's glare.
                    let glare = smoothstep(1.5, 3.0, luma(old) / luma(ground).max(0.02));
                    let front: Rgb3 = std::array::from_fn(|c| {
                        let most = seen[c].max(ground[c]);
                        let most = most + ((1.3 * ground[c]).min(most) - most) * glare;
                        ((seen[c] - a * old[c]) / (1.0 - a)).clamp(0.0, most)
                    });
                    // What is left of the old sky's colour, to the colour of
                    // what stands there.
                    let plain = luma(front) / luma(ground).max(0.02);
                    let plain = ground.map(|g| (g * plain).min(1.0));
                    let front = lerp3(front, plain, 0.85 * smoothstep(0.0, 0.2, a));
                    lerp3(lit(front, fx, fy), sky_at(fx, fy), a)
                };
                for c in 0..3 {
                    // Half a level of noise: a smooth sky in 8 bits bands.
                    let dither = noise(x as u32 + 7919 * (c as u32 + 1), y as u32) * 0.4;
                    row[x * 3 + c] = (value[c] * 255.0 + dither).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    Ok(Composite {
        color,
        mask,
        relight,
        slide: fw / (placed.width * (1.0 - JOIN)),
    })
}

/// Full over `near`, falling away to nothing at the end of `far`.
fn soften(near: &GrayImage, far: &GrayImage, reach: u32) -> GrayImage {
    let (w, h) = near.dimensions();
    let smooth = box_blur_edge(far, reach);
    GrayImage::from_fn(w, h, |x, y| {
        let full = near.get_pixel(x, y)[0];
        if full == 255 {
            return image::Luma([255]);
        }
        image::Luma([smooth.get_pixel(x, y)[0].saturating_sub(128) * 2])
    })
}

fn box_blur_edge(mask: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let values: Vec<f32> = mask.as_raw().iter().map(|&v| v as f32).collect();
    let mean = box_mean(&values, w, h, radius as usize);
    GrayImage::from_raw(
        w as u32,
        h as u32,
        mean.into_iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect(),
    )
    .expect("a mask of the same size")
}

fn relight_of(
    scene: &Scene,
    sky_at: &(dyn Fn(f32, f32) -> Rgb3 + Sync),
    (fw, fh): (f32, f32),
    o: &SkyReplaceOptions,
    medium: &dyn Medium,
) -> Option<Relight> {
    if o.relight <= 0.001 && o.haze <= 0.001 || scene.open.is_empty() {
        return None;
    }
    let mut new_mean = [0.0f32; 3];
    let mut low = ([0.0f32; 3], 0.0f32);
    for &(u, v) in &scene.open {
        let sky = sky_at(u * fw, v * fh);
        (0..3).for_each(|c| new_mean[c] += sky[c] / scene.open.len() as f32);
        // The haze is the new sky's colour near the horizon.
        let k = smoothstep(scene.horizon - 0.25, scene.horizon, v) + 1e-3;
        (0..3).for_each(|c| low.0[c] += sky[c] * k);
        low.1 += k;
    }
    let gain = relight_gain(medium.light(scene.old_mean), medium.light(new_mean));
    let haze = low.0.map(|v| v / low.1);
    // As bright as the old sky was there and no more: it is what the photo
    // was exposed for, and a bright sunset's own light would drown a dim sea.
    let was = medium.light(
        scene
            .old_smooth
            .sample(0.5, scene.bottom.min(scene.horizon)),
    );
    let by = (luma(was) / luma(medium.light(haze)).max(1e-6)).min(1.0);
    let haze = medium.relit(haze, &|light| light.map(|v| v * by));
    let (mw, mh) = (scene.ground.w as u32, scene.ground.h as u32);
    let map = RgbImage::from_fn(mw, mh, |x, y| {
        let v = (y as f32 + 0.5) / mh as f32;
        let ramp = (1.0 - (v - scene.horizon) / 0.45).clamp(0.0, 1.0);
        let by = o.relight * (0.5 + 0.5 * ramp);
        let far = scene.far[(y * mw + x) as usize];
        image::Rgb(
            [by, (2.0 * o.haze * ramp * far).min(0.6), 0.0].map(|v| (v * 255.0).round() as u8),
        )
    });
    Some(Relight { gain, haze, map })
}

/// A composite put back on the photo it was made from, as the engine does
/// it: for the panel's own small preview, and tests.
pub fn flatten(base: &RgbImage, made: &Composite, medium: &dyn Medium) -> RgbImage {
    let (w, h) = base.dimensions();
    let mist = made.relight.as_ref().map(|r| medium.light(r.haze));
    let mut out = base.clone();
    out.par_chunks_mut((w * 3) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, p) in row.chunks_exact_mut(3).enumerate() {
                let m = made.mask.get_pixel(x as u32, y as u32)[0] as f32 / 255.0;
                let mut own: Rgb3 = std::array::from_fn(|c| p[c] as f32 / 255.0);
                if m < 1.0
                    && let (Some(r), Some(mist)) = (&made.relight, mist)
                {
                    let at = r.at((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                    own = medium.relit(own, &|light| r.on(light, mist, at));
                }
                let new = made.color.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    let v = own[c] * 255.0 * (1.0 - m) + new[c] as f32 * m;
                    p[c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

/// Any coverage within `radius` pixels becomes full coverage.
fn grow(alpha: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = (alpha.width() as usize, alpha.height() as usize);
    let r = radius as usize;
    let any = |line: &[u8], out: &mut [u8]| {
        let mut last: Option<usize> = None;
        for i in 0..line.len() + r {
            if line.get(i).is_some_and(|v| *v > 0) {
                last = Some(i);
            }
            if i >= r && last.is_some_and(|l| l + 2 * r >= i) {
                out[i - r] = 255;
            }
        }
    };
    let mut across = vec![0u8; w * h];
    across
        .par_chunks_mut(w)
        .zip(alpha.as_raw().par_chunks(w))
        .for_each(|(out, row)| any(row, out));
    // Down the columns, in rows: for each row, any of the rows near it.
    let mut both = vec![0u8; w * h];
    both.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        for near in y.saturating_sub(r)..=(y + r).min(h - 1) {
            for (o, v) in out.iter_mut().zip(&across[near * w..(near + 1) * w]) {
                *o |= v;
            }
        }
    });
    GrayImage::from_raw(w as u32, h as u32, both).expect("grown mask")
}

/// The photo's grain in its sky, at the size given: the standard deviation
/// of its finest detail where the sky is smoothest, so that clouds do not
/// count as grain.
pub fn photo_grain(base: &RgbImage, alpha: &GrayImage) -> f32 {
    const SQUARE: u32 = 12;
    let (w, h) = base.dimensions();
    let step = (w.max(h) / 160).max(SQUARE);
    let l = |x: u32, y: u32| luma(base.get_pixel(x, y).0.map(|v| v as f32 / 255.0));
    let mut found: Vec<f32> = Vec::new();
    for y0 in (1..h.saturating_sub(SQUARE + 1)).step_by(step as usize) {
        for x0 in (1..w.saturating_sub(SQUARE + 1)).step_by(step as usize) {
            let corners = [(0, 0), (SQUARE, 0), (0, SQUARE), (SQUARE, SQUARE)];
            let sky = corners
                .iter()
                .all(|(dx, dy)| alpha.get_pixel(x0 + dx, y0 + dy)[0] == 255);
            // A blown-out sky says nothing about the grain.
            let level = l(x0 + SQUARE / 2, y0 + SQUARE / 2);
            if !sky || level > 0.96 {
                continue;
            }
            let mut sum = 0.0;
            for y in y0..y0 + SQUARE {
                for x in x0..x0 + SQUARE {
                    // Second differences: a slope is not grain. Their
                    // variance is 20 times a pixel's own.
                    let d = 4.0 * l(x, y) - l(x - 1, y) - l(x + 1, y) - l(x, y - 1) - l(x, y + 1);
                    sum += d * d;
                }
            }
            found.push((sum / (SQUARE * SQUARE) as f32 / 20.0).sqrt());
        }
    }
    if found.len() < 12 {
        return 0.0;
    }
    let at = found.len() * 3 / 10;
    *found.select_nth_unstable_by(at, f32::total_cmp).1
}

/// Deterministic noise of deviation 1, near enough bell-shaped, so a
/// re-render looks the same.
fn noise(x: u32, y: u32) -> f32 {
    let hash = |k: u32| {
        let mut v = x
            .wrapping_mul(374_761_393)
            .wrapping_add(y.wrapping_mul(668_265_263))
            .wrapping_add(k.wrapping_mul(2_246_822_519));
        v ^= v >> 13;
        v = v.wrapping_mul(1_274_126_177);
        v ^= v >> 16;
        v as f32 / u32::MAX as f32 - 0.5
    };
    (hash(1) + hash(2) + hash(3)) * 2.0
}

/// The whole replacement on an ordinary picture: read the scene, place the
/// plate, and put the result back on the photo.
pub fn replace_sky(
    photo: &DynamicImage,
    alpha: &GrayImage,
    plate: &DynamicImage,
    o: &SkyReplaceOptions,
) -> anyhow::Result<DynamicImage> {
    let shown = photo.to_rgb8();
    anyhow::ensure!(
        alpha.dimensions() == shown.dimensions(),
        "the sky mask does not match the photo"
    );
    let scene = Scene::read(&shown, alpha).with_grain(
        photo_grain(&shown, alpha),
        shown.width().max(shown.height()),
    );
    let made = composite(&shown, alpha, &scene, &Plate::new(plate), o, &AsShown)?;
    Ok(DynamicImage::ImageRgb8(flatten(&shown, &made, &AsShown)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    fn photo(sky: [u8; 3], ground: [u8; 3], horizon: u32, size: (u32, u32)) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(size.0, size.1, |_, y| {
            Rgb(if y < horizon { sky } else { ground })
        }))
    }

    fn matte(horizon: u32, size: (u32, u32)) -> GrayImage {
        GrayImage::from_fn(size.0, size.1, |_, y| {
            Luma([if y < horizon { 255 } else { 0 }])
        })
    }

    fn plain_plate(colour: [u8; 3]) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_pixel(256, 256, Rgb(colour)))
    }

    #[test]
    fn horizon_is_the_median_of_the_lowest_sky_per_column() {
        let (w, h) = (200u32, 100u32);
        // Sky down to row 40, plus one tall gap (a tree's branch) to row 80.
        let alpha = GrayImage::from_fn(w, h, |x, y| {
            Luma([if y < 40 || (x == 7 && y < 80) { 255 } else { 0 }])
        });
        assert_eq!(horizon_row(&alpha), 39);
    }

    #[test]
    fn sky_is_replaced_and_ground_is_kept() {
        let size = (120, 90);
        let opts = SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            ..Default::default()
        };
        let out = replace_sky(
            &photo([200, 210, 240], [60, 90, 50], 45, size),
            &matte(45, size),
            &plain_plate([250, 120, 40]),
            &opts,
        )
        .unwrap()
        .to_rgb8();
        assert_eq!(out.get_pixel(60, 10).0, [250, 120, 40], "sky not replaced");
        assert_eq!(
            out.get_pixel(60, 80).0,
            [60, 90, 50],
            "ground changed with relight off"
        );
    }

    /// The point of un-mixing: a half-transparent edge pixel carries the old
    /// sky's colour, and after compositing it must carry the new sky's
    /// instead — not a blend of the object with the *old* sky.
    #[test]
    fn soft_edges_lose_the_old_sky_colour() {
        let size = (120u32, 90u32);
        let old_sky = [200.0f32, 210.0, 240.0];
        let object = [40.0f32, 40.0, 40.0];
        let mut rgb = RgbImage::from_fn(size.0, size.1, |_, y| {
            Rgb(if y < 45 {
                [old_sky[0] as u8, old_sky[1] as u8, old_sky[2] as u8]
            } else {
                [object[0] as u8, object[1] as u8, object[2] as u8]
            })
        });
        // One row of half-covered edge pixels.
        let mixed: [u8; 3] = std::array::from_fn(|c| (0.5 * old_sky[c] + 0.5 * object[c]) as u8);
        for x in 0..size.0 {
            rgb.put_pixel(x, 45, Rgb(mixed));
        }
        let alpha = GrayImage::from_fn(size.0, size.1, |_, y| {
            Luma([match y {
                y if y < 45 => 255,
                45 => 128,
                _ => 0,
            }])
        });
        let opts = SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            ..Default::default()
        };
        let out = replace_sky(
            &DynamicImage::ImageRgb8(rgb),
            &alpha,
            &plain_plate([250, 120, 40]),
            &opts,
        )
        .unwrap()
        .to_rgb8();
        let edge = out.get_pixel(60, 45).0;
        // Expected: half the new sky, half the object.
        let want: [f32; 3] =
            std::array::from_fn(|c| 0.5 * [250.0, 120.0, 40.0][c] + 0.5 * object[c]);
        for c in 0..3 {
            assert!(
                (edge[c] as f32 - want[c]).abs() <= 6.0,
                "edge channel {c}: got {} want {:.0} (old sky not un-mixed)",
                edge[c],
                want[c]
            );
        }
    }

    #[test]
    fn relight_shifts_the_ground_toward_the_new_sky() {
        let size = (120, 90);
        let base = photo([200, 210, 240], [80, 80, 80], 45, size);
        let warm = plain_plate([250, 140, 40]);
        let neutral = SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            ..Default::default()
        };
        let lit = SkyReplaceOptions {
            relight: 1.0,
            ..neutral
        };
        let a = replace_sky(&base, &matte(45, size), &warm, &neutral)
            .unwrap()
            .to_rgb8();
        let b = replace_sky(&base, &matte(45, size), &warm, &lit)
            .unwrap()
            .to_rgb8();
        let (pa, pb) = (a.get_pixel(60, 70).0, b.get_pixel(60, 70).0);
        assert!(pb[0] > pa[0] + 5, "red not lifted: {pa:?} -> {pb:?}");
        assert!(pb[2] < pa[2], "blue not reduced: {pa:?} -> {pb:?}");
    }

    #[test]
    fn edge_feather_turns_a_hard_matte_into_a_ramp() {
        let size = (120u32, 90u32);
        let hard = matte(45, size);
        let soft = adjust_edges(&hard, 0.0, 6.0);
        let column: Vec<u8> = (38..52).map(|y| soft.get_pixel(60, y)[0]).collect();
        let midtones = column.iter().filter(|&&v| v > 20 && v < 235).count();
        assert!(midtones >= 4, "no hand-over band: {column:?}");
        assert!(
            soft.get_pixel(60, 10)[0] > 250 && soft.get_pixel(60, 85)[0] < 5,
            "interiors moved"
        );
    }

    #[test]
    fn edge_shift_moves_the_boundary_both_ways() {
        let size = (120u32, 90u32);
        let hard = matte(45, size);
        let sky = |m: &GrayImage| m.pixels().filter(|p| p[0] > 127).count();
        let base = sky(&hard);
        let grown = sky(&adjust_edges(&hard, 4.0, 2.0));
        let shrunk = sky(&adjust_edges(&hard, -4.0, 2.0));
        assert!(grown > base + 200, "sky did not grow: {base} -> {grown}");
        assert!(
            shrunk + 200 < base,
            "sky did not shrink: {base} -> {shrunk}"
        );
    }

    /// Pulling the edge back must not pull the sky's interior down with it:
    /// auto-match's −0.0008 shift and 0.0015 feather on a 6048-px frame
    /// left all of the sky at 186 of 255.
    #[test]
    fn shifting_the_edge_keeps_the_sky_interior_full() {
        let size = (600u32, 400u32);
        let hard = matte(200, size);
        for (shift, feather) in [(-4.8, 9.1), (4.8, 9.1), (-4.8, 0.0), (-12.0, 2.0)] {
            let moved = adjust_edges(&hard, shift, feather);
            assert_eq!(
                moved.get_pixel(300, 100)[0],
                255,
                "sky interior not full (shift {shift}, feather {feather})"
            );
            assert_eq!(
                moved.get_pixel(300, 300)[0],
                0,
                "ground interior not clear (shift {shift}, feather {feather})"
            );
            // The boundary (the last row still over half) moved by the shift.
            let edge = (0..400)
                .rfind(|&y| moved.get_pixel(300, y)[0] > 127)
                .unwrap() as f32;
            assert!(
                (edge + 1.0 - (200.0 + shift)).abs() <= 1.0,
                "boundary at {edge}, wanted {} (shift {shift}, feather {feather})",
                200.0 + shift - 1.0
            );
        }
        // With no shift, the feather is the plain blur it always was.
        let soft = adjust_edges(&hard, 0.0, 6.0);
        let values: Vec<f32> = hard.pixels().map(|p| p[0] as f32 / 255.0).collect();
        let (w, h) = (size.0 as usize, size.1 as usize);
        let blur = box_mean(&box_mean(&values, w, h, 6), w, h, 6);
        for y in 180..220 {
            let want = blur[y * w + 300] * 255.0;
            let got = soft.get_pixel(300, y as u32)[0] as f32;
            assert!((got - want).abs() <= 1.0, "row {y}: {got} vs {want:.1}");
        }
    }

    /// A RAW's sky can sit far above the render's white point, so a plate
    /// brought into its light is much darker than the sky it replaces. Any
    /// coverage short of full then shows the old sky's clouds through the
    /// new one, as on Canyonlands (_DSC6705): the same dark wedge and
    /// clouds whichever plate was chosen.
    #[test]
    fn a_bright_old_sky_does_not_show_through_a_darker_plate() {
        let size = (600u32, 400u32);
        let mut rgb = photo([250, 250, 250], [40, 30, 25], 200, size).to_rgb8();
        // A darker patch of the old sky, like the photo's blue wedge.
        for y in 0..60 {
            for x in 0..120 {
                rgb.put_pixel(x, y, Rgb([90, 120, 160]));
            }
        }
        let opts = SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            horizon_fade: 0.0,
            // Auto-match's edge settings, scaled to this frame.
            edge_shift: -0.008,
            edge_feather: 0.015,
            ..Default::default()
        };
        let plate = [20, 30, 60];
        let out = replace_sky(
            &DynamicImage::ImageRgb8(rgb),
            &matte(200, size),
            &plain_plate(plate),
            &opts,
        )
        .unwrap()
        .to_rgb8();
        for (x, y) in [(30, 20), (300, 100), (500, 150)] {
            let got = out.get_pixel(x, y).0;
            assert!(
                (0..3).all(|c| got[c].abs_diff(plate[c]) <= 1),
                "old sky shows through at ({x}, {y}): {got:?}"
            );
        }
    }

    #[test]
    fn white_balance_gains_tint_without_changing_brightness() {
        // A warm scene and a cold plate: matching must warm the plate.
        let gains = white_balance_gains([0.35, 0.45, 0.75], [0.60, 0.50, 0.40], 1.0);
        assert!(gains[0] > 1.0 && gains[2] < 1.0, "not warmed: {gains:?}");
        let lum = 0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2];
        assert!((lum - 1.0).abs() < 1e-3, "brightness changed: {lum}");
        // Strength 0 is a no-op.
        let none = white_balance_gains([0.35, 0.45, 0.75], [0.60, 0.50, 0.40], 0.0);
        assert!(none.iter().all(|g| (g - 1.0).abs() < 1e-3), "{none:?}");
    }

    #[test]
    fn white_balance_match_moves_the_sky_toward_the_photos_light() {
        let size = (160, 120);
        // Warm sunlit ground under a neutral sky; the plate is cold blue.
        let base = photo([220, 220, 220], [210, 170, 120], 60, size);
        let plate = plain_plate([90, 130, 220]);
        let off = SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            ..Default::default()
        };
        let on = SkyReplaceOptions {
            white_balance_match: 1.0,
            ..off
        };
        let a = replace_sky(&base, &matte(60, size), &plate, &off)
            .unwrap()
            .to_rgb8();
        let b = replace_sky(&base, &matte(60, size), &plate, &on)
            .unwrap()
            .to_rgb8();
        let (pa, pb) = (a.get_pixel(80, 20).0, b.get_pixel(80, 20).0);
        assert!(
            pb[0] > pa[0] && pb[2] < pa[2],
            "sky not warmed toward the scene: {pa:?} -> {pb:?}"
        );
        let lum = |p: [u8; 3]| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32;
        assert!(
            (lum(pb) - lum(pa)).abs() < 18.0,
            "brightness swung: {pa:?} -> {pb:?}"
        );
    }

    fn graded(plate: [u8; 3], edit: impl Fn(&mut SkyReplaceOptions)) -> [u8; 3] {
        let size = (120, 90);
        let mut o = SkyReplaceOptions::as_shot();
        edit(&mut o);
        o.match_grain = false;
        replace_sky(
            &photo([200, 205, 215], [90, 95, 90], 45, size),
            &matte(45, size),
            &plain_plate(plate),
            &o,
        )
        .unwrap()
        .to_rgb8()
        .get_pixel(60, 12)
        .0
    }

    fn luma(p: [u8; 3]) -> f32 {
        0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32
    }

    #[test]
    fn as_shot_leaves_the_plate_exactly_as_it_is() {
        assert_eq!(graded([120, 150, 205], |_| {}), [120, 150, 205]);
    }

    #[test]
    fn sky_temperature_and_tint_shift_colour_not_brightness() {
        let base = graded([120, 150, 205], |_| {});
        let warm = graded([120, 150, 205], |o| o.sky_temperature = 60.0);
        let cool = graded([120, 150, 205], |o| o.sky_temperature = -60.0);
        assert!(
            warm[0] > base[0] && warm[2] < base[2],
            "not warmed: {base:?} -> {warm:?}"
        );
        assert!(
            cool[0] < base[0] && cool[2] > base[2],
            "not cooled: {base:?} -> {cool:?}"
        );
        assert!(
            (luma(warm) - luma(base)).abs() < 12.0,
            "brightness moved: {base:?} -> {warm:?}"
        );
        let green = graded([120, 150, 205], |o| o.sky_tint = -80.0);
        assert!(
            green[1] > base[1],
            "tint did not move green: {base:?} -> {green:?}"
        );
    }

    #[test]
    fn sky_exposure_is_in_stops_and_only_touches_the_sky() {
        let size = (120, 90);
        let mut o = SkyReplaceOptions::as_shot();
        o.sky_exposure = 1.0;
        o.match_grain = false;
        let out = replace_sky(
            &photo([200, 205, 215], [90, 95, 90], 45, size),
            &matte(45, size),
            &plain_plate([100, 100, 100]),
            &o,
        )
        .unwrap()
        .to_rgb8();
        // +1 stop doubles linear light: 100/255 sRGB = 0.1275 linear → 0.2550 → 138.
        let sky = out.get_pixel(60, 12).0;
        assert!(
            (sky[0] as i32 - 138).abs() <= 3,
            "one stop is not one stop: {sky:?}"
        );
        assert_eq!(out.get_pixel(60, 80).0, [90, 95, 90], "foreground changed");
    }

    #[test]
    fn sky_saturation_and_contrast_behave() {
        let grey = graded([120, 150, 205], |o| o.sky_saturation = -100.0);
        let spread = (grey[2] as i32 - grey[0] as i32).abs();
        assert!(spread < 12, "not desaturated: {grey:?}");
        // Contrast pivots on mid-grey: a dark sky gets darker, a bright one brighter.
        let dark_base = graded([60, 60, 60], |_| {});
        let dark_more = graded([60, 60, 60], |o| o.sky_contrast = 60.0);
        let bright_base = graded([220, 220, 220], |_| {});
        let bright_more = graded([220, 220, 220], |o| o.sky_contrast = 60.0);
        assert!(
            dark_more[0] < dark_base[0],
            "dark not deepened: {dark_base:?} -> {dark_more:?}"
        );
        assert!(
            bright_more[0] > bright_base[0],
            "bright not lifted: {bright_base:?} -> {bright_more:?}"
        );
    }

    #[test]
    fn auto_match_differs_from_as_shot_on_a_mismatched_scene() {
        let size = (160, 120);
        // Warm sunlit ground, cold blue plate: one click should visibly change it.
        let base = photo([215, 215, 215], [205, 165, 115], 60, size);
        let plate = plain_plate([90, 130, 220]);
        let a = replace_sky(
            &base,
            &matte(60, size),
            &plate,
            &SkyReplaceOptions::as_shot(),
        )
        .unwrap()
        .to_rgb8();
        let b = replace_sky(
            &base,
            &matte(60, size),
            &plate,
            &SkyReplaceOptions::auto_match(),
        )
        .unwrap()
        .to_rgb8();
        // as-shot still matches grain, which moves a level or two.
        let kept = a.get_pixel(80, 20).0;
        for (c, want) in [90, 130, 220].iter().enumerate() {
            assert!(
                (kept[c] as i32 - want).abs() <= 3,
                "as-shot altered the plate: {kept:?}"
            );
        }
        let m = b.get_pixel(80, 20).0;
        assert!(
            m[0] > 95 && m[2] < 205,
            "auto match did not warm the sky: {m:?}"
        );
        assert_ne!(
            a.get_pixel(80, 100).0,
            b.get_pixel(80, 100).0,
            "auto match did not relight the ground"
        );
    }

    #[test]
    fn horizon_fade_keeps_the_photos_own_sky_at_the_seam() {
        let size = (120, 200);
        let base = photo([200, 205, 215], [60, 90, 50], 150, size);
        let plate = plain_plate([235, 190, 170]);
        let opts = SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            horizon_fade: 0.2,
            ..Default::default()
        };
        let out = replace_sky(&base, &matte(150, size), &plate, &opts)
            .unwrap()
            .to_rgb8();
        let at_seam = out.get_pixel(60, 148).0;
        let high = out.get_pixel(60, 40).0;
        assert!(
            (0..3).all(|c| high[c].abs_diff([235, 190, 170][c]) <= 1),
            "sky above the fade should be the plate: {high:?}"
        );
        assert!(
            at_seam[2] > 195,
            "seam kept none of the original sky: {at_seam:?}"
        );
        assert!(
            at_seam[0] > 195 && at_seam[0] < 233,
            "seam is not a blend: {at_seam:?}"
        );
    }

    /// Nothing but the plate and the photo as they are.
    fn plain_options() -> SkyReplaceOptions {
        SkyReplaceOptions {
            relight: 0.0,
            haze: 0.0,
            match_grain: false,
            white_balance_match: 0.0,
            horizon_fade: 0.0,
            ..Default::default()
        }
    }

    /// A plate that is different everywhere, its two ends included.
    fn varied_plate() -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(300, 200, |x, y| {
            Rgb([
                (40 + x * 2 / 3) as u8,
                (60 + y / 2) as u8,
                (120.0 + 60.0 * (x as f32 / 23.0).sin()) as u8,
            ])
        }))
    }

    #[test]
    fn a_sunset_does_not_fade_into_the_blue_it_replaced() {
        let size = (120, 200);
        let base = photo([70, 130, 230], [60, 90, 50], 150, size);
        let opts = SkyReplaceOptions {
            horizon_fade: 0.3,
            ..plain_options()
        };
        let plate = plain_plate([250, 120, 40]);
        let out = replace_sky(&base, &matte(150, size), &plate, &opts)
            .unwrap()
            .to_rgb8();
        let foot = out.get_pixel(60, 147).0;
        assert!(foot[0] > 235 && foot[2] < 60, "old sky below: {foot:?}");
    }

    #[test]
    fn sliding_wraps_without_a_seam() {
        let size = (300, 200);
        let base = photo([200, 210, 240], [60, 90, 50], 150, size);
        let at = |pan: f32| {
            let opts = SkyReplaceOptions {
                pan,
                ..plain_options()
            };
            replace_sky(&base, &matte(150, size), &varied_plate(), &opts)
                .unwrap()
                .to_rgb8()
        };
        let (left, right) = (at(-0.5), at(0.5));
        for (a, b) in left.pixels().zip(right.pixels()) {
            assert!((0..3).all(|c| a[c].abs_diff(b[c]) <= 1), "{a:?} {b:?}");
        }
        for pan in [-0.4, -0.2, 0.0, 0.1, 0.3, 0.5] {
            let out = at(pan);
            for x in 1..size.0 {
                let (a, b) = (out.get_pixel(x - 1, 60), out.get_pixel(x, 60));
                let step = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
                assert!(step <= 22, "a seam at {x} with pan {pan}: {a:?} {b:?}");
            }
        }
    }

    /// What the editor relies on to keep the sky under the pointer.
    #[test]
    fn a_drag_moves_the_sky_as_far_as_the_hand() {
        let size = (300u32, 200u32);
        let base = photo([200, 210, 240], [60, 90, 50], 150, size).to_rgb8();
        let alpha = matte(150, size);
        let (scene, plate) = (Scene::read(&base, &alpha), Plate::new(&varied_plate()));
        for flip_horizontal in [false, true] {
            let at = |pan: f32| {
                let opts = SkyReplaceOptions {
                    pan,
                    flip_horizontal,
                    scale: 1.4,
                    ..plain_options()
                };
                composite(&base, &alpha, &scene, &plate, &opts, &AsShown).unwrap()
            };
            let before = at(0.0);
            // Thirty pixels to the right.
            let after = at(-(30.0 / size.0 as f32) * before.slide);
            for x in 60..240 {
                let (a, b) = (
                    before.color.get_pixel(x, 50),
                    after.color.get_pixel(x + 30, 50),
                );
                assert!(
                    (0..3).all(|c| a[c].abs_diff(b[c]) <= 3),
                    "flip {flip_horizontal}, at {x}: {a:?} went to {b:?}"
                );
            }
        }
    }

    #[test]
    fn the_old_sky_never_shows_however_the_new_one_is_moved() {
        let size = (300, 200);
        let base = photo([255, 0, 255], [60, 90, 50], 150, size);
        for (horizon_offset, scale) in [(-0.3, 1.0), (0.3, 1.0), (-0.3, 3.0), (0.0, 0.5)] {
            let opts = SkyReplaceOptions {
                horizon_offset,
                scale,
                horizon_fade: 0.3,
                ..plain_options()
            };
            let out = replace_sky(&base, &matte(150, size), &varied_plate(), &opts)
                .unwrap()
                .to_rgb8();
            for y in 0..150 {
                let p = out.get_pixel(150, y);
                assert!(p[1] > 45, "old sky at {y}, moved {horizon_offset}: {p:?}");
            }
        }
    }

    #[test]
    fn a_grainy_plate_is_smoothed_and_a_clean_one_left_alone() {
        let grainy = RgbImage::from_fn(400, 300, |x, y| {
            let cloud = if x > 200 { 180.0 } else { 90.0 };
            Rgb([(cloud + 14.0 * noise(x, y)).clamp(0.0, 255.0) as u8; 3])
        });
        let rough = |i: &RgbImage| {
            let v: Vec<f32> = (0..150)
                .map(|x| i.get_pixel(x + 20, 150)[0] as f32)
                .collect();
            let m = v.iter().sum::<f32>() / v.len() as f32;
            (v.iter().map(|v| (v - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
        };
        let clean = without_grain(grainy.clone());
        assert!(rough(&clean) < 0.35 * rough(&grainy), "still grainy");
        // The edge of the cloud is where it was, and as strong.
        let (a, b) = (clean.get_pixel(190, 150)[0], clean.get_pixel(211, 150)[0]);
        assert!(b as i32 - a as i32 > 70, "the cloud went soft: {a} {b}");
        let plain = varied_plate().to_rgb8();
        assert_eq!(without_grain(plain.clone()), plain);
    }

    #[test]
    fn the_plate_reaches_a_narrow_gap_of_sky_below_the_horizon() {
        // Sky across the top 30 rows, and one narrow gap reaching row 90.
        let alpha = GrayImage::from_fn(100, 100, |x, y| {
            Luma([if y < 30 || ((48..52).contains(&x) && y < 90) {
                255
            } else {
                0
            }])
        });
        assert_eq!(horizon_row(&alpha), 29);
        assert_eq!(sky_bottom_row(&alpha), 89);
    }

    #[test]
    fn a_short_plate_is_enlarged_to_cover_the_sky_not_repeated() {
        // A wide plate with a gradient from top (0) to bottom (248), and a
        // tall portrait sky: the plate must be enlarged to reach the top,
        // keeping its proportions, never run backwards (mirrored) or flat.
        let plate = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 32, |_, y| {
            Rgb([(y * 8) as u8, 100, 200])
        }));
        let base = photo([200, 210, 240], [60, 90, 50], 380, (64, 400));
        let placed = replace_sky(&base, &matte(380, (64, 400)), &plate, &plain_options())
            .unwrap()
            .to_rgb8();
        let column: Vec<i32> = (0..380)
            .map(|y| placed.get_pixel(10, y)[0] as i32)
            .collect();
        // Bottom of the plate on the horizon, top of the plate near the top.
        assert!(
            column[379] >= 240,
            "bottom of the plate is not on the horizon"
        );
        assert!(
            column[0] <= 8,
            "the plate does not reach the top: {}",
            column[0]
        );
        // Top to bottom it only ever brightens (bar rounding): no mirrored
        // repeat.
        assert!(
            column.windows(2).all(|p| p[1] >= p[0] - 1),
            "the plate repeats"
        );
        let distinct: std::collections::HashSet<i32> = column.iter().copied().collect();
        assert!(
            distinct.len() >= 30,
            "plate looks smeared: {} levels",
            distinct.len()
        );
    }
}
