//! One-click scene masks: Sky, Foreground and (automatic) Subject.
//!
//! All three share the same shape: a small semantic model produces a coarse
//! probability map, and a guided filter against the full-resolution photo
//! places the edges. What differs is the semantic source:
//!
//! - **Sky**: the sky-segmentation U²-Net's probabilities, used as-is. The
//!   model is a sigmoid classifier, so its output is *not* re-normalised:
//!   a photo without sky yields probabilities near zero everywhere and the
//!   tool reports that no sky was found instead of stretching noise to 100%.
//! - **Foreground**: the near side of Depth Anything's relative depth, split
//!   with Otsu's threshold and softened over a narrow band. This follows the
//!   scene's own depth structure (water in front of a skyline, a diver in
//!   front of a reef) rather than a saliency guess.
//! - **Subject**: saliency (U²-Net) proposes where the subject is; SAM is
//!   then prompted with a box around each salient component and produces
//!   the object-quality edges. If SAM's answer disagrees badly with the
//!   proposal, the refined saliency map is used instead.
//!
//! Models with an "up" prior (sky especially) see the photo the way the user
//! does: the current 90° orientation and flips are applied before inference
//! and undone on the probability map, which stays in the stored, unoriented
//! image space like every other mask.

use anyhow::{Result, ensure};
use image::imageops::{self, FilterType};
use image::{DynamicImage, GenericImageView, GrayImage, ImageBuffer, Luma, RgbImage};
use ort::session::Session;
use rayon::prelude::*;
use std::sync::Mutex;

use crate::ai_processing::{self, ImageEmbeddings};
use crate::subject_selection::{self, SubjectPoint, box_mean};

/// Below this share of the frame a Sky or Foreground result is reported as
/// "nothing found" rather than applied.
pub const MIN_COVERAGE: f32 = 0.005;
/// A sky probability map whose maximum stays under this is not sky.
const SKY_MIN_PEAK: f32 = 0.6;
/// A saliency map whose maximum stays under this has no clear subject.
const SUBJECT_MIN_PEAK: f32 = 0.5;
/// Foreground is what lies nearer the camera than the subject. The cut sits
/// this far (in normalised disparity) in front of the subject's median
/// depth, or at its 75th percentile if the subject is itself deep, so the
/// ground the subject stands on and things beside it stay out.
const FOREGROUND_SUBJECT_MARGIN: f32 = 0.03;
/// Half-width of the soft transition around that cut.
const FOREGROUND_SOFT_BAND: f32 = 0.03;
/// Fewer subject samples than this at depth resolution is no subject.
const FOREGROUND_MIN_SUBJECT_SAMPLES: usize = 16;
/// The photo and its mirror must agree on what is in front (IoU) once the
/// region is large enough for the comparison to mean something.
pub const FOREGROUND_MIN_MIRROR_AGREEMENT: f32 = 0.5;
const FOREGROUND_AGREEMENT_MIN_SHARE: f32 = 0.02;
/// Salient components smaller than this share of the largest one are noise.
const SUBJECT_COMPONENT_MIN_RATIO: f32 = 0.25;
/// Salient components smaller than this share of the frame are ignored.
const SUBJECT_COMPONENT_MIN_FRAME: f32 = 0.002;
/// Padding added around a salient component's box before prompting SAM.
const SUBJECT_BOX_PAD: f64 = 0.04;
/// SAM's answer must overlap the saliency proposal at least this much.
const SUBJECT_MIN_AGREEMENT: f32 = 0.4;
/// A "subject" covering more of the frame than this is a scene, not a
/// subject (a valley floor, a chart), and is declined.
const SUBJECT_MAX_COVERAGE: f32 = 0.5;
/// BiRefNet does not mistake ground or water for a subject the way
/// saliency did, and close portraits legitimately fill 60–70% of the frame
/// and touch three edges. It is only declined when it takes nearly the
/// whole frame or runs along all four edges (an interior wall).
const BIREFNET_MAX_COVERAGE: f32 = 0.85;
/// Components smaller than this share of the largest are specks.
const BIREFNET_COMPONENT_MIN_RATIO: f32 = 0.05;
/// A subject touching this many frame borders, each along at least
/// `SUBJECT_BORDER_SHARE` of its length, is background that saliency
/// mistook for an object (open water, a plain).
const SUBJECT_MAX_BORDERS: usize = 3;
const SUBJECT_BORDER_SHARE: f32 = 0.25;
/// A large region running along the whole bottom edge is the ground (sea
/// floor, valley, road), not a subject.
const SUBJECT_GROUND_BOTTOM_SHARE: f32 = 0.9;
const SUBJECT_GROUND_MIN_COVERAGE: f32 = 0.25;
/// The single-pass and mirrored-pass sky maps must agree at least this
/// much (IoU of their >50% regions); below it the model is guessing.
pub const SKY_MIN_MIRROR_AGREEMENT: f32 = 0.55;

/// The user's current 90° orientation and flips, applied before inference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Orientation {
    pub steps: u8,
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
}

#[derive(Debug, Clone)]
pub struct SceneMask {
    /// Full-resolution soft mask in the stored (unoriented) image space.
    pub mask: GrayImage,
    /// Share of pixels above 50%.
    pub coverage: f32,
}

pub type ProbabilityMap = ImageBuffer<Luma<f32>, Vec<f32>>;

/// Apply the orientation the way `apply_all_transformations` does: coarse
/// rotation first, then flips.
pub fn orient(image: &DynamicImage, o: Orientation) -> DynamicImage {
    let mut out = match o.steps % 4 {
        1 => image.rotate90(),
        2 => image.rotate180(),
        3 => image.rotate270(),
        _ => image.clone(),
    };
    if o.flip_horizontal {
        out = out.fliph();
    }
    if o.flip_vertical {
        out = out.flipv();
    }
    out
}

/// Undo [`orient`] on a map produced from the oriented image.
pub fn unorient_map(map: &ProbabilityMap, o: Orientation) -> ProbabilityMap {
    let mut out = map.clone();
    if o.flip_vertical {
        out = imageops::flip_vertical(&out);
    }
    if o.flip_horizontal {
        out = imageops::flip_horizontal(&out);
    }
    match o.steps % 4 {
        1 => imageops::rotate270(&out),
        2 => imageops::rotate180(&out),
        3 => imageops::rotate90(&out),
        _ => out,
    }
}

/// Apply [`orient`] to a map (the forward direction of [`unorient_map`]).
pub fn orient_map(map: &ProbabilityMap, o: Orientation) -> ProbabilityMap {
    let mut out = match o.steps % 4 {
        1 => imageops::rotate90(map),
        2 => imageops::rotate180(map),
        3 => imageops::rotate270(map),
        _ => map.clone(),
    };
    if o.flip_horizontal {
        out = imageops::flip_horizontal(&out);
    }
    if o.flip_vertical {
        out = imageops::flip_vertical(&out);
    }
    out
}

fn map_from(probs: Vec<f32>, w: u32, h: u32) -> ProbabilityMap {
    ProbabilityMap::from_raw(w, h, probs).expect("probability map dimensions")
}

/// Run a U²-Net-family model on the oriented photo and return its
/// probability map in unoriented layout. With `mirror_average` the model
/// also sees the horizontally mirrored photo and the two maps are averaged,
/// which damps the model's left/right asymmetries at the cost of a second
/// pass.
pub fn probabilities_oriented(
    image: &DynamicImage,
    session: &Mutex<Session>,
    input_size: u32,
    o: Orientation,
    mirror_average: bool,
) -> Result<ProbabilityMap> {
    let oriented = orient(image, o);
    let (p, w, h) = ai_processing::run_u2net_probabilities(&oriented, session, input_size)?;
    let mut map = map_from(p, w, h);
    if mirror_average {
        let (q, qw, qh) =
            ai_processing::run_u2net_probabilities(&oriented.fliph(), session, input_size)?;
        ensure!((qw, qh) == (w, h), "mirrored pass changed size");
        let mirrored = imageops::flip_horizontal(&map_from(q, qw, qh));
        for (a, b) in map.pixels_mut().zip(mirrored.pixels()) {
            a.0[0] = 0.5 * (a.0[0] + b.0[0]);
        }
    }
    Ok(unorient_map(&map, o))
}

/// Relative depth (near = 1) from Depth Anything on the oriented photo, in
/// unoriented layout.
pub fn depth_oriented(
    image: &DynamicImage,
    session: &Mutex<Session>,
    o: Orientation,
) -> Result<ProbabilityMap> {
    let oriented = orient(image, o);
    let depth = ai_processing::run_depth_anything_model(&oriented, session)?;
    let (w, h) = depth.dimensions();
    let map = map_from(depth.pixels().map(|p| p[0] as f32 / 255.0).collect(), w, h);
    Ok(unorient_map(&map, o))
}

/// Box mean, re-exported for the sky-replace compositor.
pub fn box_mean_public(values: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    box_mean(values, w, h, radius)
}

/// Bilinear resample of an f32 grid.
fn resample(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for (x, out) in row.iter_mut().enumerate() {
            let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let top = src[y0 * sw + x0] * (1.0 - fx) + src[y0 * sw + x1] * fx;
            let bottom = src[y1 * sw + x0] * (1.0 - fx) + src[y1 * sw + x1] * fx;
            *out = top * (1.0 - fy) + bottom * fy;
        }
    });
    out
}

/// Place the edges of a coarse probability map with a guided filter against
/// the photo (He et al.), then render `a·RGB + b` at full resolution.
///
/// Statistics are gathered at ≤1024 px. `band` bounds how far the guided
/// value may move a coarse probability: confident interiors (0 or 1) are
/// never touched, and uncertain pixels move by at most ±band. Edges can
/// therefore only be *placed* within the coarse map's own uncertainty, not
/// invented in confident regions.
pub fn guided_upsample(coarse: &ProbabilityMap, guide: &RgbImage, band: f32) -> GrayImage {
    use nalgebra::{Matrix3, Vector3};
    let (width, height) = guide.dimensions();
    let (pw, ph) = (coarse.width() as usize, coarse.height() as usize);
    let scale = (1024.0 / width.max(height) as f64).min(1.0);
    let w = (width as f64 * scale).round().max(1.0) as usize;
    let h = (height as f64 * scale).round().max(1.0) as usize;
    let small = imageops::resize(guide, w as u32, h as u32, FilterType::Triangle);
    let p = resample(coarse.as_raw(), pw, ph, w, h);
    let rgb: [Vec<f32>; 3] =
        std::array::from_fn(|c| small.pixels().map(|p| p[c] as f32 / 255.0).collect());
    // The coarse model's own footprint: one model pixel, twice over, at
    // statistics resolution. That is the distance an edge may be moved.
    let radius = ((w.max(h) as f32 / pw.max(ph) as f32) * 2.0)
        .ceil()
        .max(1.0) as usize;
    let mean = |v: &[f32]| box_mean(v, w, h, radius);
    let mp = mean(&p);
    let mc: [Vec<f32>; 3] = std::array::from_fn(|c| mean(&rgb[c]));
    let cross = |a: &[f32], b: &[f32], ma: &[f32], mb: &[f32]| -> Vec<f32> {
        let product: Vec<_> = a.iter().zip(b).map(|(a, b)| a * b).collect();
        mean(&product)
            .iter()
            .zip(ma.iter().zip(mb))
            .map(|(v, (a, b))| v - a * b)
            .collect()
    };
    let cp: [Vec<f32>; 3] = std::array::from_fn(|c| cross(&rgb[c], &p, &mc[c], &mp));
    let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let covariance: Vec<_> = pairs
        .iter()
        .map(|&(a, b)| cross(&rgb[a], &rgb[b], &mc[a], &mc[b]))
        .collect();
    let mut coefficients = vec![[0.0; 4]; w * h];
    coefficients
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, out)| {
            let cov = Matrix3::new(
                covariance[0][i] + 0.0025,
                covariance[1][i],
                covariance[2][i],
                covariance[1][i],
                covariance[3][i] + 0.0025,
                covariance[4][i],
                covariance[2][i],
                covariance[4][i],
                covariance[5][i] + 0.0025,
            );
            let a = cov
                .cholesky()
                .map(|m| m.solve(&Vector3::new(cp[0][i], cp[1][i], cp[2][i])))
                .unwrap_or_else(Vector3::zeros);
            *out = [
                a[0],
                a[1],
                a[2],
                mp[i] - (0..3).map(|c| a[c] * mc[c][i]).sum::<f32>(),
            ];
        });
    let averaged: [Vec<f32>; 4] =
        std::array::from_fn(|c| mean(&coefficients.iter().map(|v| v[c]).collect::<Vec<_>>()));
    let mut result = vec![0u8; width as usize * height as usize];
    result
        .par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = ((y as f32 + 0.5) * h as f32 / height as f32 - 0.5).clamp(0.0, (h - 1) as f32);
            let y0 = sy.floor() as usize;
            let fy = sy - y0 as f32;
            for (x, out) in row.iter_mut().enumerate() {
                let sx =
                    ((x as f32 + 0.5) * w as f32 / width as f32 - 0.5).clamp(0.0, (w - 1) as f32);
                let x0 = sx.floor() as usize;
                let fx = sx - x0 as f32;
                let ids = [
                    y0 * w + x0,
                    y0 * w + (x0 + 1).min(w - 1),
                    (y0 + 1).min(h - 1) * w + x0,
                    (y0 + 1).min(h - 1) * w + (x0 + 1).min(w - 1),
                ];
                let weights = [
                    (1.0 - fx) * (1.0 - fy),
                    fx * (1.0 - fy),
                    (1.0 - fx) * fy,
                    fx * fy,
                ];
                let sample =
                    |v: &[f32]| ids.iter().zip(weights).map(|(&i, a)| v[i] * a).sum::<f32>();
                let original = sample(&p);
                let color = guide.get_pixel(x as u32, y as u32);
                let guided = sample(&averaged[3])
                    + (0..3)
                        .map(|c| sample(&averaged[c]) * color[c] as f32 / 255.0)
                        .sum::<f32>();
                let alpha = if original <= 0.0 || original >= 1.0 {
                    original
                } else {
                    guided.clamp(original - band, original + band)
                };
                *out = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        });
    GrayImage::from_raw(width, height, result).expect("mask dimensions")
}

/// Otsu's threshold on values in 0..1, plus its separability
/// (between-class variance over total variance, 0..1).
pub fn otsu(values: &[f32]) -> (f32, f32) {
    let mut hist = [0usize; 256];
    for &v in values {
        hist[((v.clamp(0.0, 1.0) * 255.0) as usize).min(255)] += 1;
    }
    let total = values.len() as f64;
    if total == 0.0 {
        return (0.5, 0.0);
    }
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let mean_all = sum_all / total;
    let var_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| c as f64 * (i as f64 - mean_all).powi(2))
        .sum::<f64>()
        / total;
    // Between-class variance is flat across any empty stretch of the
    // histogram, so the threshold is the middle of the maximal plateau
    // rather than its first bin.
    let (mut best_lo, mut best_hi, mut best_var) = (127usize, 127usize, 0.0f64);
    let (mut w0, mut sum0) = (0.0f64, 0.0f64);
    for (t, &count) in hist.iter().enumerate().take(255) {
        w0 += count as f64;
        sum0 += t as f64 * count as f64;
        if w0 == 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 == 0.0 {
            break;
        }
        let m0 = sum0 / w0;
        let m1 = (sum_all - sum0) / w1;
        let var = w0 * w1 * (m0 - m1) * (m0 - m1) / (total * total);
        if var > best_var * (1.0 + 1e-9) {
            best_var = var;
            best_lo = t;
            best_hi = t;
        } else if var >= best_var * (1.0 - 1e-9) && best_var > 0.0 {
            best_hi = t;
        }
    }
    let separability = if var_all > 0.0 {
        (best_var / var_all) as f32
    } else {
        0.0
    };
    (
        ((best_lo + best_hi) as f32 / 2.0 + 0.5) / 255.0,
        separability,
    )
}

fn coverage(mask: &GrayImage) -> f32 {
    mask.pixels().filter(|p| p[0] > 127).count() as f32 / (mask.width() * mask.height()) as f32
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// ADE20K class indices for sky and trees in the scene-labelling model.
pub const ADE_SKY: usize = 2;
const ADE_TREE: usize = 4;
/// Things that are never looked through: people, seats, cars, signs, flowers,
/// buses, trucks, vans, boats and animals.
const ADE_SOLID: [usize; 11] = [12, 31, 20, 43, 66, 76, 80, 83, 102, 103, 126];

/// What else the scene model saw, that helps to tell sky from what looks
/// like it.
pub struct Besides {
    pub trees: ProbabilityMap,
    pub solid: ProbabilityMap,
}
/// Long side the scene-labelling model analyses (fixed export size).
pub const SCENE_LABEL_SIZE: u32 = 768;

/// Gaussian-ish blur (three box passes) of a masked field.
fn blur3(values: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let a = box_mean(values, w, h, radius);
    let b = box_mean(&a, w, h, radius);
    box_mean(&b, w, h, radius)
}

/// Sky edges placed by colour, everywhere the sky and what stands before it
/// differ in colour, and by the guided filter where they do not.
///
/// The model says roughly where the sky is; it cannot follow twigs, wires
/// or a skyline. Each pixel's sky share is instead its place on the line
/// between the sky's colour there and the colour of what stands before it,
/// both averaged from nearby pixels that are clearly one or the other. All
/// of it varies smoothly over the frame: nothing switches from one rule to
/// another at a threshold, which used to leave grey ribbons round trees —
/// and, in a replaced sky, a glow of the old one along them.
///
/// Sky is only looked for where it can be reached from the sky the model
/// found, through pixels of the sky's own colour (or thin things in front
/// of it, or anywhere in a tree): the gaps in a tree's crown,
/// but not a pale wall.
pub fn sky_refine(
    probs: &ProbabilityMap,
    besides: Option<&Besides>,
    guide: &RgbImage,
) -> GrayImage {
    /// How far (as a share of the frame) sky may reach from the model's.
    const REACH: f32 = 0.12;
    let guided = guided_upsample(probs, guide, 0.35);
    let (width, height) = guide.dimensions();
    let scale = (1024.0 / width.max(height) as f64).min(1.0);
    let w = (width as f64 * scale).round().max(1.0) as usize;
    let h = (height as f64 * scale).round().max(1.0) as usize;
    let small = imageops::resize(guide, w as u32, h as u32, FilterType::Triangle);
    let (pw, ph) = (probs.width() as usize, probs.height() as usize);
    let p = resample(probs.as_raw(), pw, ph, w, h);
    let colour: Vec<[f32; 3]> = small
        .pixels()
        .map(|c| c.0.map(|v| v as f32 / 255.0))
        .collect();
    let apart =
        |a: [f32; 3], b: [f32; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt();

    // The average colour of the weighted pixels, near ones first: each wider
    // ring counts for much less, so it only speaks where nothing nearer does.
    let long = w.max(h);
    let rings = [
        (long / 128, 1.0f32),
        (long / 42, 0.03),
        (long / 14, 0.001),
        (long / 5, 0.00003),
    ];
    let around = |weight: &[f32], value: &(dyn Fn(usize) -> f32 + Sync)| -> Vec<f32> {
        let weighted: Vec<f32> = (0..w * h).map(|i| weight[i] * value(i)).collect();
        let parts: Vec<(Vec<f32>, Vec<f32>)> = rings
            .par_iter()
            .map(|(r, k)| {
                let r = (*r).max(2);
                let mut n = blur3(&weighted, w, h, r);
                let mut d = blur3(weight, w, h, r);
                n.iter_mut().chain(d.iter_mut()).for_each(|v| *v *= k);
                (n, d)
            })
            .collect();
        (0..w * h)
            .map(|i| {
                let (n, d) = parts
                    .iter()
                    .fold((0.0, 0.0), |(n, d), (a, b)| (n + a[i], d + b[i]));
                n / (d + 1e-9)
            })
            .collect()
    };
    let colour_of = |weight: &[f32]| -> Vec<[f32; 3]> {
        let c: Vec<Vec<f32>> = (0..3).map(|c| around(weight, &|i| colour[i][c])).collect();
        (0..w * h).map(|i| [c[0][i], c[1][i], c[2][i]]).collect()
    };
    // How much the sky's colour varies nearby: clouds make it more.
    let spread_of = |weight: &[f32], mean: &[[f32; 3]]| -> Vec<f32> {
        around(weight, &|i| apart(colour[i], mean[i]).powi(2))
            .into_iter()
            .map(|v| v.max(0.0).sqrt().clamp(0.025, 0.12))
            .collect()
    };
    // The share of sky by colour alone, and how far it can be believed.
    // `model`: how much the model thinks it is sky.
    let by_colour = |i: [f32; 3], s: [f32; 3], f: [f32; 3], spread: f32, model: f32| {
        let gap = apart(s, f);
        let sure = smoothstep(1.8, 3.6, gap / spread) * smoothstep(0.05, 0.12, gap);
        let t = (0..3).map(|c| (i[c] - f[c]) * (s[c] - f[c])).sum::<f32>() / (gap * gap).max(1e-6);
        // Off the line altogether (a white sign before a blue sky) is
        // neither, and only sky if the model says so (a cloud's shadow).
        let on_line: [f32; 3] = std::array::from_fn(|c| f[c] + (s[c] - f[c]) * t.clamp(0.0, 1.0));
        let other = smoothstep(2.0 * spread + 0.05, 3.5 * spread + 0.15, apart(i, on_line))
            * (1.0 - smoothstep(0.5, 0.9, model));
        let slack = (1.6 * spread / gap.max(1e-6)).min(0.5);
        // Where the model is sure of sky it takes a branch or a wire to
        // overrule it, not the blue between two white clouds.
        let full = 0.92 - slack;
        let full = full + (0.42f32.min(full) - full) * smoothstep(0.6, 0.95, model);
        // Nearer the sky's colour than what stands before it, whichever way
        // it lies off the line.
        let (to_land, to_sky) = (apart(i, f), apart(i, s));
        let t = t.max(to_land / (to_land + to_sky).max(1e-6) * smoothstep(0.6, 0.95, model));
        let share = ((t - 0.08) / full.max(0.1)).clamp(0.0, 1.0);
        (share * (1.0 - other), sure)
    };
    let there = |map: Option<&ProbabilityMap>| match map {
        Some(t) => {
            let (tw, th) = (t.width() as usize, t.height() as usize);
            resample(t.as_raw(), tw, th, w, h)
        }
        None => vec![0.0; w * h],
    };
    let mut tree = there(besides.map(|b| &b.trees));
    // Through a tree there is sky only above the horizon round it: below,
    // it is the sea or a hill, whatever its colour.
    let lowest: Vec<usize> = (0..w)
        .map(|x| (0..h).rev().find(|y| p[y * w + x] > 0.5).unwrap_or(0))
        .collect();
    let beside = (w / 3).max(1);
    let line: Vec<f32> = (0..w)
        .map(|x| {
            let near = &lowest[x.saturating_sub(beside)..(x + beside + 1).min(w)];
            *near.iter().max().unwrap_or(&0) as f32
        })
        .collect();
    let line = box_mean(&line, w, 1, w / 16);
    let soft = h as f32 * 0.01;
    let above: Vec<f32> = (0..w * h)
        .map(|i| 1.0 - smoothstep(-soft, soft, (i / w) as f32 - line[i % w]))
        .collect();
    tree.iter_mut().zip(&above).for_each(|(t, a)| *t *= a);
    let solid = there(besides.map(|b| &b.solid));
    // The sky's colour, what stands before it, and how much the sky varies.
    // Learnt from the model's surest sky first, then from what that made
    // sky of as well: the clouds right beside a building, where the model
    // is less sure, and not the branches it takes for sky.
    let mut seeds: Vec<f32> = p.iter().map(|&v| smoothstep(0.7, 0.95, v)).collect();
    if seeds.iter().sum::<f32>() < 8.0 {
        return guided;
    }
    // Close to the model's edge a strip of land may be among it, and would
    // be taken for the sky's own colour there: deeper in counts for more.
    let r = (long / 26).max(2);
    let inside = box_mean(&seeds, w, h, r);
    seeds
        .iter_mut()
        .zip(&inside)
        .for_each(|(s, i)| *s *= 0.003 + smoothstep(0.9, 1.0, *i));
    let mut sky = colour_of(&seeds);
    let mut spread = spread_of(&seeds, &sky);
    let mut land = Vec::new();
    let mut unlike = vec![0.0f32; w * h];
    for pass in 0..3 {
        for i in 0..w * h {
            unlike[i] = smoothstep(2.0, 4.0, apart(colour[i], sky[i]) / spread[i]);
        }
        // In a tree nearly every pixel has some sky in it: go by the ones
        // least like it, or the leaves are taken to be that colour.
        let before: Vec<f32> = (0..w * h)
            .map(|i| {
                let clear = (apart(colour[i], sky[i]) / 0.35).min(1.0).powi(3);
                let clear = 1.0 + (clear - 1.0) * smoothstep(0.2, 0.6, tree[i]);
                unlike[i] * clear * (1.0 - smoothstep(0.1, 0.5, p[i]))
            })
            .collect();
        land = colour_of(&before);
        // Out of focus, a tree's leaves have sky in them all the way through,
        // and what is nearest says little: go by its clearest leaves, from
        // further round.
        if tree.iter().any(|t| *t > 0.2) {
            let clearest: Vec<f32> = (0..w * h)
                .map(|i| {
                    let clear = (apart(colour[i], sky[i]) / 0.35).min(1.3).powi(8);
                    clear * tree[i] * (1.0 - smoothstep(0.1, 0.5, p[i])) + 1e-9
                })
                .collect();
            let r = (long / 36).max(4);
            let total = blur3(&clearest, w, h, r);
            for c in 0..3 {
                let sum: Vec<f32> = (0..w * h).map(|i| clearest[i] * colour[i][c]).collect();
                let sum = blur3(&sum, w, h, r);
                for i in 0..w * h {
                    let by = smoothstep(0.2, 0.6, tree[i]) * smoothstep(1e-4, 1e-2, total[i]);
                    land[i][c] += (sum[i] / total[i].max(1e-12) - land[i][c]) * by;
                }
            }
        }
        if pass == 2 {
            break;
        }
        for i in 0..w * h {
            let (share, sure) = by_colour(colour[i], sky[i], land[i], spread[i], p[i]);
            let kept = smoothstep(0.5, 0.75, share) * sure + (1.0 - unlike[i]) * (1.0 - sure);
            seeds[i] = smoothstep(0.35, 0.65, p[i]) * kept + 1e-6 * p[i];
        }
        sky = colour_of(&seeds);
        spread = spread_of(&seeds, &sky);
    }
    let near_land = blur3(&unlike, w, h, (long / 100).max(3));

    // Where sky can be: spread out from the model's, through sky-coloured
    // pixels (or past thin things: the brightest of a small neighbourhood).
    let open: Vec<f32> = (0..w * h)
        .map(|i| by_colour(colour[i], sky[i], land[i], spread[i], p[i]).0)
        .collect();
    let around3 = |v: &[f32], pick: fn(f32, f32) -> f32| -> Vec<f32> {
        let r = 2i32;
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                let mut m = v[i];
                for yy in (y - r).max(0)..=(y + r).min(h as i32 - 1) {
                    for xx in (x - r).max(0)..=(x + r).min(w as i32 - 1) {
                        m = pick(m, v[yy as usize * w + xx as usize]);
                    }
                }
                m
            })
            .collect()
    };
    let passable = around3(&open, f32::max);
    // In what the model is sure is land, only finely broken places: a smooth
    // patch of the sky's colour there is a wall or a window.
    let level: Vec<f32> = colour
        .iter()
        .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
        .collect();
    let mean = box_mean(&level, w, h, 4);
    let square = box_mean(&level.iter().map(|v| v * v).collect::<Vec<_>>(), w, h, 4);
    // Before a blank white sky, light on leaves looks like gaps between
    // them: keep close to what the model found.
    let blank: Vec<f32> = sky
        .iter()
        .map(|s| smoothstep(0.85, 0.96, s[0].min(s[1]).min(s[2])))
        .collect();
    let ok: Vec<f32> = (0..w * h)
        .map(|i| {
            let broken = (square[i] - mean[i] * mean[i]).max(0.0).sqrt();
            // And a white hat or a lamp is not a hole in things.
            let seen = smoothstep(0.02, 0.2, p[i]).max(smoothstep(0.3, 0.6, tree[i]));
            let here = passable[i]
                * (1.0 - blank[i] * (1.0 - seen))
                * smoothstep(0.02, 0.06, broken).max(smoothstep(0.03, 0.15, p[i]));
            let here = here.max(smoothstep(0.3, 0.6, tree[i]) * (1.0 - blank[i]));
            here * above[i].max(smoothstep(0.25, 0.5, p[i]))
        })
        .collect();
    let mut reach: Vec<f32> = p.iter().map(|&v| smoothstep(0.4, 0.6, v)).collect();
    let pale = |i: usize| smoothstep(0.55, 0.8, sky[i][0].min(sky[i][1]).min(sky[i][2]));
    // Each step costs some of it: less in a tree, more before a blank sky.
    let step: Vec<f32> = (0..w * h)
        .map(|i| {
            let far = REACH * (1.0 + 2.0 * tree[i]) * (1.0 - blank[i]) + 0.03 * blank[i];
            // A white hat before a white sky: only as far in as the model may
            // be out about its edge.
            let into = pale(i) * smoothstep(0.35, 0.7, solid[i]);
            let far = far + (0.003 - far) * into;
            1.0 / (far * long as f32)
        })
        .collect();
    for _ in 0..3 {
        let go = |i: usize, from: &[(bool, usize, f32)], reach: &mut Vec<f32>| {
            let best = from
                .iter()
                .filter(|(there, _, _)| *there)
                .map(|(_, j, d)| reach[*j] - d * step[i])
                .fold(0.0f32, f32::max);
            let v = best * smoothstep(0.35, 0.65, ok[i]);
            if v > reach[i] {
                reach[i] = v;
            }
        };
        const DIAGONAL: f32 = std::f32::consts::SQRT_2;
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            let from = [
                (x > 0, i.wrapping_sub(1), 1.0),
                (y > 0, i.wrapping_sub(w), 1.0),
                (x > 0 && y > 0, i.wrapping_sub(w + 1), DIAGONAL),
                (y > 0 && x + 1 < w, i.wrapping_sub(w - 1), DIAGONAL),
            ];
            go(i, &from, &mut reach);
        }
        for i in (0..w * h).rev() {
            let (x, y) = (i % w, i / w);
            let from = [
                (x + 1 < w, i + 1, 1.0),
                (y + 1 < h, i + w, 1.0),
                (x + 1 < w && y + 1 < h, i + w + 1, DIAGONAL),
                (y + 1 < h && x > 0, i + w - 1, DIAGONAL),
            ];
            go(i, &from, &mut reach);
        }
    }
    let mut reach = box_mean(&around3(&reach, f32::max), w, h, 2);
    for i in 0..w * h {
        reach[i] *= 1.0 - pale(i) * smoothstep(0.75, 0.95, solid[i]);
    }

    let mut out = guided.clone();
    out.as_mut()
        .par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let at = |v: u32, from: u32, to: usize| {
                let s =
                    ((v as f32 + 0.5) * to as f32 / from as f32 - 0.5).clamp(0.0, (to - 1) as f32);
                let low = s.floor() as usize;
                (low, (low + 1).min(to - 1), s - low as f32)
            };
            let (y0, y1, fy) = at(y as u32, height, h);
            let (q0, q1, qy) = at(y as u32, height, ph);
            for (x, o) in row.iter_mut().enumerate() {
                let (x0, x1, fx) = at(x as u32, width, w);
                let mix = |f: &dyn Fn(usize) -> f32| {
                    let t = f(y0 * w + x0) * (1.0 - fx) + f(y0 * w + x1) * fx;
                    let b = f(y1 * w + x0) * (1.0 - fx) + f(y1 * w + x1) * fx;
                    t * (1.0 - fy) + b * fy
                };
                let (r0, r1, qx) = at(x as u32, width, pw);
                let raw = probs.as_raw();
                let model = {
                    let t = raw[q0 * pw + r0] * (1.0 - qx) + raw[q0 * pw + r1] * qx;
                    let b = raw[q1 * pw + r0] * (1.0 - qx) + raw[q1 * pw + r1] * qx;
                    t * (1.0 - qy) + b * qy
                };
                let can = mix(&|i| reach[i]);
                if can < 0.01 && model < 0.05 {
                    *o = 0;
                    continue;
                }
                let land_near = smoothstep(0.004, 0.03, mix(&|i| near_land[i]));
                // Open sky, nothing standing near: all of it, whatever its
                // clouds look like.
                let open_sky = smoothstep(0.9, 0.98, model) * (1.0 - land_near);
                let px = guide
                    .get_pixel(x as u32, y as u32)
                    .0
                    .map(|v| v as f32 / 255.0);
                let three =
                    |v: &[[f32; 3]]| -> [f32; 3] { std::array::from_fn(|c| mix(&|i| v[i][c])) };
                let (share, sure) =
                    by_colour(px, three(&sky), three(&land), mix(&|i| spread[i]), model);
                let share = share * smoothstep(0.02, 0.25, can);
                // Where colour cannot tell, the model's own edge, firmed up.
                let edge = smoothstep(0.15, 0.85, *o as f32 / 255.0);
                let a = share * sure + edge * (1.0 - sure);
                let a = open_sky + (1.0 - open_sky) * a;
                *o = (smoothstep_ends(a) * 255.0).round() as u8;
            }
        });
    out
}

/// Nearly nothing is nothing, and nearly all is all: a few percent of the
/// old sky left all over a new one shows.
fn smoothstep_ends(a: f32) -> f32 {
    ((a - 0.03) / 0.94).clamp(0.0, 1.0)
}

/// Sky (and tree) probability for the photo as the user sees it, in one look.
///
/// The photo is stretched to fill the model's square rather than fitted into
/// it: half as many pixels again to see gaps between branches with, for the
/// same time. (More looks, at overlapping parts of it, were no better and
/// took three times as long: a part without the rest around it takes a pale
/// wall for sky.)
pub fn scene_sky_detailed(
    image: &DynamicImage,
    session: &Mutex<Session>,
    o: Orientation,
) -> Result<(ProbabilityMap, Besides)> {
    let square = orient(
        &image.resize_exact(SCENE_LABEL_SIZE, SCENE_LABEL_SIZE, FilterType::Triangle),
        o,
    );
    let (probs, classes, w, h) =
        ai_processing::run_scene_labels(&square, session, SCENE_LABEL_SIZE)?;
    ensure!(classes > ADE_TREE, "scene-label model has too few classes");
    let n = (w * h) as usize;
    let class = |c: usize| unorient_map(&map_from(probs[c * n..(c + 1) * n].to_vec(), w, h), o);
    let solid = (0..n)
        .map(|i| {
            ADE_SOLID
                .iter()
                .filter(|c| **c < classes)
                .map(|c| probs[c * n + i])
                .sum()
        })
        .collect();
    let besides = Besides {
        trees: class(ADE_TREE),
        solid: unorient_map(&map_from(solid, w, h), o),
    };
    Ok((class(ADE_SKY), besides))
}

/// Sky probability (stored layout) from the scene-labelling model run on
/// the photo as the user sees it.
pub fn scene_sky_probabilities(
    image: &DynamicImage,
    session: &Mutex<Session>,
    o: Orientation,
) -> Result<ProbabilityMap> {
    let oriented = orient(image, o);
    let (probs, classes, rw, rh) =
        ai_processing::run_scene_labels(&oriented, session, SCENE_LABEL_SIZE)?;
    ensure!(classes > ADE_TREE, "scene-label model has too few classes");
    let n = (rw * rh) as usize;
    let sky = map_from(probs[ADE_SKY * n..(ADE_SKY + 1) * n].to_vec(), rw, rh);
    Ok(unorient_map(&sky, o))
}

/// Sky from a probability map: gate, then refine. Returns `None` when the
/// photo holds no confident sky.
pub fn sky_from_probabilities(probs: &ProbabilityMap, guide: &RgbImage) -> Option<SceneMask> {
    let peak = probs.pixels().map(|p| p.0[0]).fold(0.0f32, f32::max);
    if peak < SKY_MIN_PEAK {
        return None;
    }
    let mask = guided_upsample(probs, guide, 0.35);
    let coverage = coverage(&mask);
    (coverage >= MIN_COVERAGE).then_some(SceneMask { mask, coverage })
}

/// IoU of the >50% regions of two maps of equal size.
pub fn map_agreement(a: &ProbabilityMap, b: &ProbabilityMap) -> f32 {
    let (mut inter, mut union) = (0usize, 0usize);
    for (p, q) in a.pixels().zip(b.pixels()) {
        let (x, y) = (p.0[0] > 0.5, q.0[0] > 0.5);
        inter += (x && y) as usize;
        union += (x || y) as usize;
    }
    if union == 0 {
        1.0
    } else {
        inter as f32 / union as f32
    }
}

/// Is the >50% region's centroid in the upper half of the frame as the
/// user sees it? Sky that is not up is not sky.
pub fn sky_is_up(probs: &ProbabilityMap, o: Orientation) -> bool {
    let oriented = orient_map(probs, o);
    let (mut sum_y, mut n) = (0.0f64, 0usize);
    for (_, y, p) in oriented.enumerate_pixels() {
        if p.0[0] > 0.5 {
            sum_y += y as f64;
            n += 1;
        }
    }
    n > 0 && (sum_y / n as f64) < 0.5 * oriented.height() as f64
}

/// Sky mask from the scene-labelling model: tiled detail gated by the
/// whole-photo pass, then edges placed by colour where sky and land differ.
pub fn sky_mask_scene(
    image: &DynamicImage,
    session: &Mutex<Session>,
    o: Orientation,
) -> Result<Option<SceneMask>> {
    let started = std::time::Instant::now();
    let (probs, besides) = scene_sky_detailed(image, session, o)?;
    let sure = {
        let sky: Vec<f32> = probs
            .pixels()
            .map(|p| p.0[0])
            .filter(|v| *v > 0.5)
            .collect();
        sky.iter().sum::<f32>() / sky.len().max(1) as f32
    };
    log::info!("sky: looked in {:.1?}, sure {sure:.2}", started.elapsed());
    let peak = probs.pixels().map(|p| p.0[0]).fold(0.0f32, f32::max);
    if peak < SKY_MIN_PEAK {
        log::info!("sky: peak probability {peak:.2}; declining");
        return Ok(None);
    }
    if !sky_is_up(&probs, o) {
        log::info!("sky: region is not in the upper half as displayed; declining");
        return Ok(None);
    }
    let mask = sky_refine(&probs, Some(&besides), &image.to_rgb8());
    let coverage = coverage(&mask);
    log::info!(
        "sky: edges in {:.1?}, peak {peak:.2}, covers {coverage:.4}, model {:.4}",
        started.elapsed(),
        probs.pixels().filter(|p| p.0[0] > 0.5).count() as f32
            / (probs.width() * probs.height()) as f32
    );
    Ok((coverage >= MIN_COVERAGE).then_some(SceneMask { mask, coverage }))
}

/// Sky mask for `image` (stored space) as seen with orientation `o`.
///
/// Two passes (photo and its mirror) are always run: their disagreement
/// is the confidence gate, and their average is the map that gets refined.
pub fn sky_mask(
    image: &DynamicImage,
    session: &Mutex<Session>,
    o: Orientation,
) -> Result<Option<SceneMask>> {
    let oriented = orient(image, o);
    let (p, w, h) = ai_processing::run_u2net_probabilities(&oriented, session, 320)?;
    let (q, qw, qh) = ai_processing::run_u2net_probabilities(&oriented.fliph(), session, 320)?;
    ensure!((qw, qh) == (w, h), "mirrored pass changed size");
    let a = map_from(p, w, h);
    let b = imageops::flip_horizontal(&map_from(q, qw, qh));
    let agreement = map_agreement(&a, &b);
    if agreement < SKY_MIN_MIRROR_AGREEMENT {
        log::info!("sky: passes agree only {agreement:.2}; declining");
        return Ok(None);
    }
    let mut avg = a;
    for (x, y) in avg.pixels_mut().zip(b.pixels()) {
        x.0[0] = 0.5 * (x.0[0] + y.0[0]);
    }
    // Position check happens in oriented layout, before unorienting.
    if !sky_is_up(&avg, Orientation::default()) {
        log::info!("sky: region is not in the upper half; declining");
        return Ok(None);
    }
    let probs = unorient_map(&avg, o);
    Ok(sky_from_probabilities(&probs, &image.to_rgb8()))
}

/// Why no foreground was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForegroundDecline {
    /// There is no subject to measure the foreground against.
    NoSubject,
    /// Nothing in the photo is nearer the camera than the subject.
    NothingInFront,
    /// The depth ordering in front of the subject is not stable.
    Unstable,
}

impl ForegroundDecline {
    pub fn message(self) -> &'static str {
        match self {
            Self::NoSubject => {
                "No subject to measure the foreground against. Add a Subject mask first, then Foreground."
            }
            Self::NothingInFront => "Nothing in this photo is in front of the subject.",
            Self::Unstable => {
                "The depth in front of the subject is too ambiguous to select reliably."
            }
        }
    }
}

/// Depth-map-sized copy of a full-resolution mask, as 0..1.
fn mask_to_map(mask: &GrayImage, w: u32, h: u32) -> ProbabilityMap {
    let small = imageops::resize(mask, w, h, FilterType::Triangle);
    map_from(small.pixels().map(|p| p[0] as f32 / 255.0).collect(), w, h)
}

/// Disparity (near = 1) beyond which a pixel is in front of the subject.
pub fn subject_depth_cut(depth: &ProbabilityMap, subject: &ProbabilityMap) -> Option<f32> {
    // Interior samples only: at depth resolution the subject's outline
    // mixes in whatever is behind it.
    let mut samples: Vec<f32> = depth
        .pixels()
        .zip(subject.pixels())
        .filter(|(_, s)| s.0[0] > 0.8)
        .map(|(d, _)| d.0[0])
        .collect();
    if samples.len() < FOREGROUND_MIN_SUBJECT_SAMPLES {
        return None;
    }
    samples.sort_by(f32::total_cmp);
    let q = |f: f32| samples[((samples.len() - 1) as f32 * f).round() as usize];
    Some(q(0.75).max(q(0.5) + FOREGROUND_SUBJECT_MARGIN))
}

fn in_front(depth: &ProbabilityMap, subject: &ProbabilityMap, cut: f32) -> ProbabilityMap {
    ProbabilityMap::from_fn(depth.width(), depth.height(), |x, y| {
        let d = depth.get_pixel(x, y).0[0];
        let s = subject.get_pixel(x, y).0[0];
        Luma([smoothstep(cut - FOREGROUND_SOFT_BAND, cut + FOREGROUND_SOFT_BAND, d) * (1.0 - s)])
    })
}

/// Foreground relative to a subject: everything nearer the camera than the
/// subject, refined against the photo, never overlapping the subject.
/// `depth` is relative disparity (near = 1) in stored layout; `subject` is a
/// full-resolution mask the size of `guide`.
pub fn foreground_from_subject(
    depth: &ProbabilityMap,
    subject: &GrayImage,
    guide: &RgbImage,
) -> std::result::Result<SceneMask, ForegroundDecline> {
    if subject.dimensions() != guide.dimensions() {
        return Err(ForegroundDecline::NoSubject);
    }
    let subject_small = mask_to_map(subject, depth.width(), depth.height());
    let cut = subject_depth_cut(depth, &subject_small).ok_or(ForegroundDecline::NoSubject)?;
    let soft = in_front(depth, &subject_small, cut);
    let mut mask = guided_upsample(&soft, guide, 0.35);
    // The guided filter can bleed a little across the subject's outline;
    // the subject itself is never foreground.
    for (m, s) in mask.pixels_mut().zip(subject.pixels()) {
        m[0] = m[0].min(255 - s[0]);
    }
    let coverage = coverage(&mask);
    if coverage < MIN_COVERAGE {
        return Err(ForegroundDecline::NothingInFront);
    }
    Ok(SceneMask { mask, coverage })
}

/// Foreground mask for `image` (stored space) relative to `subject`
/// (full-resolution, stored space), seen with orientation `o`.
///
/// Depth is estimated on the photo and on its mirror. When the region in
/// front of the subject is large enough to compare, both passes must agree
/// on it; their averaged depth is what gets cut.
pub fn foreground_mask(
    image: &DynamicImage,
    depth_session: &Mutex<Session>,
    subject: &GrayImage,
    o: Orientation,
) -> Result<std::result::Result<SceneMask, ForegroundDecline>> {
    let oriented = orient(image, o);
    let a = ai_processing::run_depth_anything_model(&oriented, depth_session)?;
    let b = ai_processing::run_depth_anything_model(&oriented.fliph(), depth_session)?;
    ensure!(
        a.dimensions() == b.dimensions(),
        "mirrored depth pass changed size"
    );
    let (w, h) = a.dimensions();
    let a = map_from(a.pixels().map(|p| p[0] as f32 / 255.0).collect(), w, h);
    let b = imageops::flip_horizontal(&map_from(
        b.pixels().map(|p| p[0] as f32 / 255.0).collect(),
        w,
        h,
    ));
    let (a, b) = (unorient_map(&a, o), unorient_map(&b, o));

    let subject_small = mask_to_map(subject, a.width(), a.height());
    if let (Some(cut_a), Some(cut_b)) = (
        subject_depth_cut(&a, &subject_small),
        subject_depth_cut(&b, &subject_small),
    ) {
        let (fa, fb) = (
            in_front(&a, &subject_small, cut_a),
            in_front(&b, &subject_small, cut_b),
        );
        let n = (fa.width() * fa.height()) as f32;
        let share = |m: &ProbabilityMap| m.pixels().filter(|p| p.0[0] > 0.5).count() as f32 / n;
        if share(&fa).max(share(&fb)) >= FOREGROUND_AGREEMENT_MIN_SHARE {
            let agreement = map_agreement(&fa, &fb);
            if agreement < FOREGROUND_MIN_MIRROR_AGREEMENT {
                log::info!("foreground: passes agree only {agreement:.2}; declining");
                return Ok(Err(ForegroundDecline::Unstable));
            }
        }
    }
    let mut avg = a;
    for (x, y) in avg.pixels_mut().zip(b.pixels()) {
        x.0[0] = 0.5 * (x.0[0] + y.0[0]);
    }
    Ok(foreground_from_subject(&avg, subject, &image.to_rgb8()))
}

/// A salient component's footprint, in map coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Component {
    pub area: usize,
    pub min: (usize, usize),
    pub max: (usize, usize),
    pub centroid: (f64, f64),
}

/// 4-connected components of `probs > 0.5`, largest first, keeping only
/// those that matter next to the largest one.
pub fn salient_components(probs: &ProbabilityMap) -> Vec<Component> {
    salient_components_with(probs, SUBJECT_COMPONENT_MIN_RATIO)
}

pub fn salient_components_with(probs: &ProbabilityMap, min_ratio: f32) -> Vec<Component> {
    let (w, h) = (probs.width() as usize, probs.height() as usize);
    let on: Vec<bool> = probs.pixels().map(|p| p.0[0] > 0.5).collect();
    let mut seen = vec![false; w * h];
    let mut comps = Vec::new();
    for start in 0..w * h {
        if !on[start] || seen[start] {
            continue;
        }
        let mut stack = vec![start];
        seen[start] = true;
        let mut c = Component {
            area: 0,
            min: (usize::MAX, usize::MAX),
            max: (0, 0),
            centroid: (0.0, 0.0),
        };
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            c.area += 1;
            c.min = (c.min.0.min(x), c.min.1.min(y));
            c.max = (c.max.0.max(x), c.max.1.max(y));
            c.centroid.0 += x as f64;
            c.centroid.1 += y as f64;
            let mut push = |j: usize| {
                if on[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < w {
                push(i + 1);
            }
            if y > 0 {
                push(i - w);
            }
            if y + 1 < h {
                push(i + w);
            }
        }
        c.centroid.0 /= c.area as f64;
        c.centroid.1 /= c.area as f64;
        comps.push(c);
    }
    comps.sort_by_key(|c| std::cmp::Reverse(c.area));
    let Some(largest) = comps.first().map(|c| c.area) else {
        return comps;
    };
    let frame = (w * h) as f32;
    comps.retain(|c| {
        c.area as f32 >= min_ratio * largest as f32
            && c.area as f32 >= SUBJECT_COMPONENT_MIN_FRAME * frame
    });
    comps
}

/// Box prompt (image pixels) around a component, padded by a share of the
/// frame and clipped to it.
pub fn component_box(c: &Component, map: (u32, u32), image: (u32, u32)) -> Vec<SubjectPoint> {
    let sx = image.0 as f64 / map.0 as f64;
    let sy = image.1 as f64 / map.1 as f64;
    let pad_x = SUBJECT_BOX_PAD * image.0 as f64;
    let pad_y = SUBJECT_BOX_PAD * image.1 as f64;
    let x0 = (c.min.0 as f64 * sx - pad_x).clamp(0.0, image.0 as f64 - 1.0);
    let y0 = (c.min.1 as f64 * sy - pad_y).clamp(0.0, image.1 as f64 - 1.0);
    let x1 = ((c.max.0 + 1) as f64 * sx + pad_x).clamp(0.0, image.0 as f64 - 1.0);
    let y1 = ((c.max.1 + 1) as f64 * sy + pad_y).clamp(0.0, image.1 as f64 - 1.0);
    subject_selection::box_or_point((x0, y0), (x1, y1))
}

fn iou(a: &GrayImage, b: &GrayImage) -> f32 {
    let (mut inter, mut union) = (0usize, 0usize);
    for (p, q) in a.pixels().zip(b.pixels()) {
        let (x, y) = (p[0] > 127, q[0] > 127);
        inter += (x && y) as usize;
        union += (x || y) as usize;
    }
    if union == 0 {
        1.0
    } else {
        inter as f32 / union as f32
    }
}

/// Result of an automatic subject selection.
#[derive(Debug, Clone)]
pub struct AutoSubject {
    pub scene: SceneMask,
    /// Prompts (image space) that reproduce this selection, so that later
    /// clicks refine rather than restart it: a single box for one salient
    /// component, one positive point per component otherwise.
    pub points: Vec<SubjectPoint>,
    /// True when SAM's answer was used; false when refined saliency stood in.
    pub from_sam: bool,
}

/// Automatic subject: saliency proposes, SAM delineates.
pub fn auto_subject(
    image: &DynamicImage,
    saliency_session: &Mutex<Session>,
    decoder: &Mutex<Session>,
    embeddings: &ImageEmbeddings,
    o: Orientation,
) -> Result<Option<AutoSubject>> {
    let probs = probabilities_oriented(image, saliency_session, 320, o, false)?;
    let (iw, ih) = image.dimensions();
    ensure!(
        embeddings.original_size == (iw, ih),
        "subject embeddings do not match the photo"
    );
    auto_subject_from_saliency(&probs, image, decoder, embeddings)
}

pub fn auto_subject_from_saliency(
    probs: &ProbabilityMap,
    image: &DynamicImage,
    decoder: &Mutex<Session>,
    embeddings: &ImageEmbeddings,
) -> Result<Option<AutoSubject>> {
    let peak = probs.pixels().map(|p| p.0[0]).fold(0.0f32, f32::max);
    if peak < SUBJECT_MIN_PEAK {
        return Ok(None);
    }
    let comps = salient_components(probs);
    if comps.is_empty() {
        return Ok(None);
    }
    let (iw, ih) = image.dimensions();
    let map_size = probs.dimensions();
    let guide = image.to_rgb8();
    let proposal = guided_upsample(probs, &guide, 0.35);

    let mut union: Option<GrayImage> = None;
    let mut points = Vec::new();
    for c in &comps {
        let prompt = component_box(c, map_size, (iw, ih));
        let mask = subject_selection::select(decoder, embeddings, &prompt, None, true)?;
        union = Some(match union {
            None => mask,
            Some(mut u) => {
                for (a, b) in u.pixels_mut().zip(mask.pixels()) {
                    a[0] = a[0].max(b[0]);
                }
                u
            }
        });
        if comps.len() == 1 {
            points = prompt;
        } else {
            let sx = iw as f64 / map_size.0 as f64;
            let sy = ih as f64 / map_size.1 as f64;
            points.push(SubjectPoint {
                x: c.centroid.0 * sx,
                y: c.centroid.1 * sy,
                label: 1,
            });
        }
    }
    let sam = union.expect("at least one component");
    let agreement = iou(&sam, &proposal);
    let (mask, from_sam) = if agreement >= SUBJECT_MIN_AGREEMENT {
        (sam, true)
    } else {
        log::warn!(
            "auto subject: SAM agreed with saliency only {agreement:.2}; using refined saliency"
        );
        (proposal, false)
    };
    let coverage = coverage(&mask);
    if !(MIN_COVERAGE..=SUBJECT_MAX_COVERAGE).contains(&coverage) {
        log::info!("auto subject: coverage {coverage:.2} outside the subject range; declining");
        return Ok(None);
    }
    let borders = border_shares(&mask);
    let touched = borders
        .iter()
        .filter(|&&s| s >= SUBJECT_BORDER_SHARE)
        .count();
    if touched >= SUBJECT_MAX_BORDERS {
        log::info!("auto subject: touches {touched} borders; declining");
        return Ok(None);
    }
    if borders[1] >= SUBJECT_GROUND_BOTTOM_SHARE && coverage >= SUBJECT_GROUND_MIN_COVERAGE {
        log::info!(
            "auto subject: spans the whole bottom edge at {coverage:.2} coverage; declining as ground"
        );
        return Ok(None);
    }
    Ok(Some(AutoSubject {
        scene: SceneMask { mask, coverage },
        points,
        from_sam,
    }))
}

/// Automatic subject from BiRefNet: the model's own cutout, cleaned of
/// specks, with edges placed against the full-resolution photo.
pub fn auto_subject_birefnet(
    image: &DynamicImage,
    session: &Mutex<Session>,
    o: Orientation,
) -> Result<Option<AutoSubject>> {
    let oriented = orient(image, o);
    let (p, w, h) = ai_processing::run_birefnet(&oriented, session)?;
    let probs = unorient_map(&map_from(p, w, h), o);
    Ok(auto_subject_from_birefnet(&probs, image))
}

/// Shared by the app and the tests: gate and refine a BiRefNet map (stored
/// layout, any aspect: it is stretched back to the photo).
pub fn auto_subject_from_birefnet(
    probs: &ProbabilityMap,
    image: &DynamicImage,
) -> Option<AutoSubject> {
    let peak = probs.pixels().map(|p| p.0[0]).fold(0.0f32, f32::max);
    if peak < SUBJECT_MIN_PEAK {
        return None;
    }
    let mut comps = salient_components_with(probs, BIREFNET_COMPONENT_MIN_RATIO);
    if comps.is_empty() {
        return None;
    }
    // Zero everything outside the kept components (and their soft rims) so
    // specks the component filter dropped cannot reappear after refinement.
    let (mw, mh) = (probs.width() as usize, probs.height() as usize);
    let mut keep = vec![false; mw * mh];
    for c in &comps {
        let pad = 3;
        for y in c.min.1.saturating_sub(pad)..=(c.max.1 + pad).min(mh - 1) {
            for x in c.min.0.saturating_sub(pad)..=(c.max.0 + pad).min(mw - 1) {
                keep[y * mw + x] = true;
            }
        }
    }
    let cleaned = ProbabilityMap::from_fn(probs.width(), probs.height(), |x, y| {
        let v = probs.get_pixel(x, y).0[0];
        Luma([if keep[y as usize * mw + x as usize] {
            v
        } else {
            0.0
        }])
    });
    let mask = guided_upsample(&cleaned, &image.to_rgb8(), 0.25);
    let coverage = coverage(&mask);
    if !(MIN_COVERAGE..=BIREFNET_MAX_COVERAGE).contains(&coverage) || borders_touched(&mask) >= 4 {
        log::info!("auto subject: coverage {coverage:.2}, declining");
        return None;
    }
    let (iw, ih) = image.dimensions();
    let map_size = probs.dimensions();
    comps.truncate(8);
    let points = if comps.len() == 1 {
        component_box(&comps[0], map_size, (iw, ih))
    } else {
        let (sx, sy) = (iw as f64 / map_size.0 as f64, ih as f64 / map_size.1 as f64);
        comps
            .iter()
            .map(|c| SubjectPoint {
                x: c.centroid.0 * sx,
                y: c.centroid.1 * sy,
                label: 1,
            })
            .collect()
    };
    Some(AutoSubject {
        scene: SceneMask { mask, coverage },
        points,
        from_sam: false,
    })
}

/// Number of frame borders along which the mask runs for at least
/// `SUBJECT_BORDER_SHARE` of the border's length.
pub fn borders_touched(mask: &GrayImage) -> usize {
    border_shares(mask)
        .iter()
        .filter(|&&s| s >= SUBJECT_BORDER_SHARE)
        .count()
}

/// Share of each frame border (top, bottom, left, right) covered by the mask.
pub fn border_shares(mask: &GrayImage) -> [f32; 4] {
    let (w, h) = mask.dimensions();
    // Mattes often fade to zero on the very last pixel row; sample a
    // little inside the frame instead.
    let inset_x = (w / 100).max(2).min(w.saturating_sub(1));
    let inset_y = (h / 100).max(2).min(h.saturating_sub(1));
    let on = |x: u32, y: u32| mask.get_pixel(x, y)[0] > 127;
    let top = (0..w).filter(|&x| on(x, inset_y)).count() as f32 / w as f32;
    let bottom = (0..w).filter(|&x| on(x, h - 1 - inset_y)).count() as f32 / w as f32;
    let left = (0..h).filter(|&y| on(inset_x, y)).count() as f32 / h as f32;
    let right = (0..h).filter(|&y| on(w - 1 - inset_x, y)).count() as f32 / h as f32;
    [top, bottom, left, right]
}

/// Map an image-space point to the display space the frontend prompts in
/// (coarse rotation, then flips, then fine rotation about the centre). This
/// is the inverse of the transform `generate_ai_subject_mask` applies to
/// incoming clicks.
pub fn to_display_space(
    p: (f64, f64),
    image: (u32, u32),
    o: Orientation,
    rotation_deg: f32,
) -> (f64, f64) {
    let (w, h) = (image.0 as f64, image.1 as f64);
    let (mut x, mut y) = match o.steps % 4 {
        1 => (h - p.1, p.0),
        2 => (w - p.0, h - p.1),
        3 => (p.1, w - p.0),
        _ => p,
    };
    let (cw, ch) = if o.steps % 2 == 1 { (h, w) } else { (w, h) };
    if o.flip_horizontal {
        x = cw - x;
    }
    if o.flip_vertical {
        y = ch - y;
    }
    let (cx, cy) = (cw / 2.0, ch / 2.0);
    let a = (rotation_deg as f64).to_radians();
    let (px, py) = (x - cx, y - cy);
    (
        px * a.cos() - py * a.sin() + cx,
        px * a.sin() + py * a.cos() + cy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn map(w: u32, h: u32, f: impl Fn(u32, u32) -> f32) -> ProbabilityMap {
        ProbabilityMap::from_fn(w, h, |x, y| Luma([f(x, y)]))
    }

    #[test]
    fn orientation_round_trips_for_all_eight_cases() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(7, 5, |x, y| {
            Rgb([(x * 30) as u8, (y * 50) as u8, (x * y) as u8])
        }));
        let m = map(7, 5, |x, y| (x * 5 + y) as f32);
        for steps in 0..4u8 {
            for flips in 0..4u8 {
                let o = Orientation {
                    steps,
                    flip_horizontal: flips & 1 == 1,
                    flip_vertical: flips & 2 == 2,
                };
                // A map made from the oriented image, unoriented, must line
                // up with the stored image pixel for pixel.
                let oriented = orient(&img, o);
                let from_oriented = map(oriented.width(), oriented.height(), |x, y| {
                    let px = oriented.get_pixel(x, y);
                    // encode the stored coordinates through the colour
                    (px[0] as u32 / 30 * 5 + px[1] as u32 / 50) as f32
                });
                let back = unorient_map(&from_oriented, o);
                assert_eq!(back.dimensions(), m.dimensions(), "{o:?}");
                assert!(
                    back.pixels().zip(m.pixels()).all(|(a, b)| a == b),
                    "unorient(orient(x)) != x for {o:?}"
                );
            }
        }
    }

    #[test]
    fn orient_map_is_the_inverse_of_unorient_map() {
        let m = map(7, 5, |x, y| (x * 5 + y) as f32);
        for steps in 0..4u8 {
            for flips in 0..4u8 {
                let o = Orientation {
                    steps,
                    flip_horizontal: flips & 1 == 1,
                    flip_vertical: flips & 2 == 2,
                };
                let back = unorient_map(&orient_map(&m, o), o);
                assert!(back.pixels().zip(m.pixels()).all(|(a, b)| a == b), "{o:?}");
            }
        }
    }

    #[test]
    fn sky_must_be_in_the_upper_half_as_displayed() {
        // Sky at the top of the stored image...
        let top = map(20, 10, |_, y| if y < 4 { 0.9 } else { 0.1 });
        assert!(sky_is_up(&top, Orientation::default()));
        // ...is at the bottom once the user rotates the photo 180°.
        assert!(!sky_is_up(
            &top,
            Orientation {
                steps: 2,
                ..Default::default()
            }
        ));
        // A vertical flip alone also puts it at the bottom.
        assert!(!sky_is_up(
            &top,
            Orientation {
                flip_vertical: true,
                ..Default::default()
            }
        ));
        // Stored sideways (sky on the left), displayed rotated 90° clockwise:
        // the left edge becomes the top.
        let left = map(10, 20, |x, _| if x < 4 { 0.9 } else { 0.1 });
        assert!(sky_is_up(
            &left,
            Orientation {
                steps: 1,
                ..Default::default()
            }
        ));
        assert!(!sky_is_up(
            &left,
            Orientation {
                steps: 3,
                ..Default::default()
            }
        ));
    }

    #[test]
    fn border_count_separates_objects_from_backgrounds() {
        let object = GrayImage::from_fn(100, 100, |x, y| {
            Luma([if (30..70).contains(&x) && y >= 30 {
                255
            } else {
                0
            }])
        });
        assert_eq!(borders_touched(&object), 1);
        let water = GrayImage::from_fn(100, 100, |_, y| Luma([if y < 60 { 255 } else { 0 }]));
        assert_eq!(borders_touched(&water), 3);
        let ground = GrayImage::from_fn(100, 100, |x, y| {
            Luma([if y > 60 && (x > 10 || y > 80) { 255 } else { 0 }])
        });
        let shares = border_shares(&ground);
        assert!(shares[1] > 0.95 && shares[0] == 0.0, "{shares:?}");
        assert_eq!(
            map_agreement(&map(4, 4, |_, _| 0.9), &map(4, 4, |_, _| 0.9)),
            1.0
        );
        assert_eq!(
            map_agreement(&map(4, 4, |_, _| 0.9), &map(4, 4, |_, _| 0.1)),
            0.0
        );
    }

    #[test]
    fn display_space_transform_inverts_the_click_transform() {
        // Mirror of the un-transform in generate_ai_subject_mask.
        let (iw, ih) = (400u32, 300u32);
        for steps in 0..4u8 {
            for flips in 0..4u8 {
                for rot in [0.0f32, 7.5, -12.0] {
                    let o = Orientation {
                        steps,
                        flip_horizontal: flips & 1 == 1,
                        flip_vertical: flips & 2 == 2,
                    };
                    let p = (123.0, 77.0);
                    let d = to_display_space(p, (iw, ih), o, rot);
                    // apply the click transform from ai_commands
                    let (crw, crh) = if steps % 2 == 1 {
                        (ih as f64, iw as f64)
                    } else {
                        (iw as f64, ih as f64)
                    };
                    let c = (crw / 2.0, crh / 2.0);
                    let a = (rot as f64).to_radians();
                    let (px, py) = (d.0 - c.0, d.1 - c.1);
                    let (ux, uy) = (
                        px * a.cos() + py * a.sin() + c.0,
                        -px * a.sin() + py * a.cos() + c.1,
                    );
                    let (fx, fy) = (
                        if o.flip_horizontal { crw - ux } else { ux },
                        if o.flip_vertical { crh - uy } else { uy },
                    );
                    let back = match steps {
                        1 => (fy, ih as f64 - fx),
                        2 => (iw as f64 - fx, ih as f64 - fy),
                        3 => (iw as f64 - fy, fx),
                        _ => (fx, fy),
                    };
                    assert!(
                        (back.0 - p.0).abs() < 1e-6 && (back.1 - p.1).abs() < 1e-6,
                        "{o:?} rot {rot}: {back:?}"
                    );
                }
            }
        }
    }

    /// A white sky over dark land, with a coarse mask whose edge is 20 px
    /// too low: colour must pull it onto the real boundary.
    #[test]
    fn sky_refine_snaps_the_edge_to_the_colour_boundary() {
        let (w, h) = (256u32, 160u32);
        let guide = RgbImage::from_fn(w, h, |_, y| {
            if y < 80 {
                Rgb([245, 245, 250])
            } else {
                Rgb([40, 45, 40])
            }
        });
        let coarse = map(32, 20, |_, y| {
            let fy = (y as f32 + 0.5) * 8.0;
            1.0 - smoothstep(80.0, 120.0, fy)
        });
        let out = sky_refine(&coarse, None, &guide);
        let col = |y: u32| out.get_pixel(128, y)[0] as f32 / 255.0;
        let p = resample(coarse.as_raw(), 32, 20, 256, 160);
        let coarse_at = |y: usize| p[y * 256 + 128];
        assert!(col(10) > 0.94, "sky interior lost: {}", col(10));
        assert!(col(150) < 0.06, "land interior selected: {}", col(150));
        // Below the true boundary the model still claimed sky, and was sure
        // of it at first: colour must overrule it.
        for y in [84, 90, 95, 105] {
            assert!(
                col(y) < 0.06,
                "edge not pulled up at {y}: {} where the model says {}",
                col(y),
                coarse_at(y as usize)
            );
        }
        assert!(col(70) > 0.9, "sky above the boundary lost: {}", col(70));
    }

    /// Branches against a bright sky: the model paints the whole crown as
    /// one object, so the sky showing between the branches is labelled
    /// not-sky. Colour has to recover those gaps without selecting the
    /// branches themselves.
    #[test]
    fn sky_refine_recovers_gaps_between_branches() {
        let (w, h) = (256u32, 256u32);
        // The crown fills the middle; there is open sky on both sides.
        let crown = |x: u32, y: u32| y >= 96 && (48..208).contains(&x);
        let branch = |x: u32, y: u32| crown(x, y) && (x / 4).is_multiple_of(3);
        let guide = RgbImage::from_fn(w, h, |x, y| {
            if branch(x, y) {
                Rgb([25, 30, 25])
            } else {
                Rgb([150, 185, 230])
            }
        });
        // The model: sky above the crown, nothing inside it.
        let inside = |x: u32, y: u32| y >= 12 && (6..26).contains(&x);
        let coarse = map(32, 32, |x, y| if inside(x, y) { 0.0 } else { 0.99 });
        let trees = map(32, 32, |x, y| if inside(x, y) { 0.95 } else { 0.0 });
        let solid = map(32, 32, |_, _| 0.0);
        let out = sky_refine(&coarse, Some(&Besides { trees, solid }), &guide);
        let at = |x: u32, y: u32| out.get_pixel(x, y)[0];
        // A gap between branches, well inside the crown.
        assert!(
            at(102, 160) > 180,
            "gap between branches not recovered: {}",
            at(102, 160)
        );
        // A branch itself stays out.
        assert!(at(97, 160) < 60, "branch selected as sky: {}", at(97, 160));
        assert!(at(128, 20) > 240, "open sky lost: {}", at(128, 20));
    }

    /// Haze: sky and land are nearly the same colour, so colour cannot
    /// decide. The result must stay close to the model's own map rather
    /// than invent an edge.
    #[test]
    fn sky_refine_defers_to_the_model_when_colours_match() {
        let (w, h) = (256u32, 160u32);
        let guide = RgbImage::from_fn(w, h, |_, y| {
            if y < 80 {
                Rgb([200, 200, 200])
            } else {
                Rgb([197, 198, 197])
            }
        });
        let coarse = map(32, 20, |_, y| {
            let fy = (y as f32 + 0.5) * 8.0;
            1.0 - smoothstep(60.0, 100.0, fy)
        });
        let out = sky_refine(&coarse, None, &guide);
        let p = resample(coarse.as_raw(), 32, 20, w as usize, h as usize);
        // The model's edge, made firmer but not moved.
        for (i, px) in out.pixels().enumerate() {
            let got = px[0] as f32 / 255.0;
            if p[i] > 0.8 {
                assert!(got > 0.8, "sky lost: {got:.2} for {:.2}", p[i]);
            } else if p[i] < 0.2 {
                assert!(got < 0.2, "land taken: {got:.2} for {:.2}", p[i]);
            }
        }
    }

    #[test]
    fn birefnet_subject_keeps_portraits_and_declines_whole_frames() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(200, 200, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        }));
        // A close portrait: 60% of the frame, touching left, right, bottom.
        let portrait = map(100, 100, |x, y| {
            if (15..85).contains(&x) && y > 20 {
                0.99
            } else {
                0.01
            }
        });
        let got = auto_subject_from_birefnet(&portrait, &image).expect("portrait kept");
        assert!(got.scene.coverage > 0.5, "{}", got.scene.coverage);
        assert_eq!(
            got.points.len(),
            2,
            "one component should give a box prompt"
        );
        // A wall: every border, nearly the whole frame.
        let wall = map(100, 100, |x, y| {
            if (1..99).contains(&x) && (1..99).contains(&y) {
                0.99
            } else {
                0.4
            }
        });
        assert!(auto_subject_from_birefnet(&wall, &image).is_none());
        // Nothing salient.
        assert!(auto_subject_from_birefnet(&map(100, 100, |_, _| 0.05), &image).is_none());
    }

    #[test]
    fn birefnet_subject_drops_specks_and_keeps_peers() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(400, 400, Rgb([90, 90, 90])));
        let probs = map(100, 100, |x, y| {
            let a = (10..40).contains(&x) && (10..40).contains(&y);
            let b = (60..85).contains(&x) && (60..85).contains(&y);
            let speck = x == 95 && y == 5;
            if a || b || speck { 0.95 } else { 0.02 }
        });
        let got = auto_subject_from_birefnet(&probs, &image).expect("two subjects");
        assert_eq!(got.points.len(), 2, "two components give one point each");
        assert!(got.points.iter().all(|p| p.label == 1));
        // The speck must not survive into the mask.
        assert_eq!(got.scene.mask.get_pixel(382, 22)[0], 0);
    }

    #[test]
    fn otsu_splits_a_bimodal_depth_and_flags_a_flat_one() {
        let bimodal: Vec<f32> = (0..1000)
            .map(|i| if i % 3 == 0 { 0.2 } else { 0.8 })
            .collect();
        let (t, sep) = otsu(&bimodal);
        assert!(t > 0.2 && t < 0.8, "threshold {t}");
        assert!(sep > 0.95, "separability {sep}");
        let ramp: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
        let (_, sep_ramp) = otsu(&ramp);
        assert!(
            sep_ramp < 0.8,
            "a uniform ramp is not a clean split: {sep_ramp}"
        );
        let flat = vec![0.4f32; 500];
        assert_eq!(otsu(&flat).1, 0.0);
    }

    /// A coarse, blurry mask edge that lies a few pixels off the true colour
    /// edge must be pulled onto it by the guide.
    #[test]
    fn guided_upsample_snaps_to_the_guide_edge() {
        let (w, h) = (256u32, 128u32);
        let guide = RgbImage::from_fn(w, h, |x, _| {
            if x < 140 {
                Rgb([200, 200, 200])
            } else {
                Rgb([30, 30, 30])
            }
        });
        // Coarse map: 32×16, soft transition centred at x≈120 in full-res
        // terms (i.e. 20 px left of the true edge).
        let coarse = map(32, 16, |x, _| {
            let fx = (x as f32 + 0.5) * 8.0;
            1.0 - smoothstep(100.0, 140.0, fx)
        });
        let mask = guided_upsample(&coarse, &guide, 0.35);
        let row = |x: u32| mask.get_pixel(x, 64)[0];
        assert!(
            row(20) > 240 && row(240) < 15,
            "interiors preserved: {} {}",
            row(20),
            row(240)
        );
        // Inside the coarse transition band the guide must decide: bright
        // side high, dark side low, with the steep change at the true edge.
        assert!(
            row(130) > row(150) + 60,
            "edge not snapped: {} vs {}",
            row(130),
            row(150)
        );
    }

    #[test]
    fn sky_gate_rejects_confident_nothing() {
        let guide = RgbImage::from_pixel(64, 64, Rgb([100, 100, 100]));
        let none = map(32, 32, |_, _| 0.05);
        assert!(sky_from_probabilities(&none, &guide).is_none());
        let half = map(32, 32, |_, y| if y < 16 { 0.98 } else { 0.02 });
        let sky = sky_from_probabilities(&half, &guide).expect("sky");
        assert!((sky.coverage - 0.5).abs() < 0.05, "{}", sky.coverage);
    }

    /// Three depth layers: background (far), subject layer, near ground.
    fn layered_scene() -> (ProbabilityMap, GrayImage, RgbImage) {
        let depth = map(32, 32, |_, y| match y {
            0..=9 => 0.1,
            10..=19 => 0.5,
            _ => 0.9,
        });
        // Subject: a block in the middle layer, full resolution 128x128.
        let subject = GrayImage::from_fn(128, 128, |x, y| {
            Luma([if (48..80).contains(&x) && (40..80).contains(&y) {
                255
            } else {
                0
            }])
        });
        (
            depth,
            subject,
            RgbImage::from_pixel(128, 128, Rgb([100, 100, 100])),
        )
    }

    #[test]
    fn foreground_is_what_lies_in_front_of_the_subject() {
        let (depth, subject, guide) = layered_scene();
        let fg = foreground_from_subject(&depth, &subject, &guide).expect("foreground");
        // Only the near layer (rows 20..32 of 32) counts; background and the
        // subject's own layer do not.
        assert!((fg.coverage - 12.0 / 32.0).abs() < 0.05, "{}", fg.coverage);
        assert!(fg.mask.get_pixel(10, 10)[0] < 10, "background selected");
        assert!(
            fg.mask.get_pixel(10, 60)[0] < 10,
            "subject's depth layer selected"
        );
        assert!(fg.mask.get_pixel(10, 120)[0] > 245, "near ground missed");
    }

    #[test]
    fn foreground_never_overlaps_the_subject() {
        let (depth, _, guide) = layered_scene();
        // A subject whose legs reach down into the near layer.
        let subject = GrayImage::from_fn(128, 128, |x, y| {
            Luma([if (48..80).contains(&x) && (40..110).contains(&y) {
                255
            } else {
                0
            }])
        });
        let fg = foreground_from_subject(&depth, &subject, &guide).expect("foreground");
        for (m, s) in fg.mask.pixels().zip(subject.pixels()) {
            assert!(m[0] as u16 + s[0] as u16 <= 255);
        }
        assert_eq!(fg.mask.get_pixel(64, 100)[0], 0);
    }

    #[test]
    fn foreground_declines_without_a_subject_or_anything_in_front() {
        let (depth, _, guide) = layered_scene();
        let none = GrayImage::new(128, 128);
        assert_eq!(
            foreground_from_subject(&depth, &none, &guide).err(),
            Some(ForegroundDecline::NoSubject)
        );
        // Subject on the nearest layer: nothing can be in front of it.
        let nearest = GrayImage::from_fn(128, 128, |x, y| {
            Luma([if (48..80).contains(&x) && y >= 90 {
                255
            } else {
                0
            }])
        });
        assert_eq!(
            foreground_from_subject(&depth, &nearest, &guide).err(),
            Some(ForegroundDecline::NothingInFront)
        );
    }

    #[test]
    fn components_drop_noise_and_keep_peers() {
        let m = map(100, 100, |x, y| {
            let big = (10..50).contains(&x) && (10..50).contains(&y);
            let peer = (60..90).contains(&x) && (60..90).contains(&y);
            let speck = x == 95 && y == 5;
            if big || peer || speck { 0.9 } else { 0.1 }
        });
        let comps = salient_components(&m);
        assert_eq!(comps.len(), 2, "{comps:?}");
        assert_eq!(comps[0].area, 1600);
        assert_eq!(comps[1].area, 900);
        let b = component_box(&comps[0], (100, 100), (1000, 1000));
        assert_eq!(b.len(), 2);
        assert!(b[0].x < 100.0 && b[1].x > 500.0 && b[0].label == 2 && b[1].label == 3);
    }
}
