use crate::ai_processing::{
    AiDepthMaskParameters, AiForegroundMaskParameters, AiSkyMaskParameters, AiSubjectMaskParameters,
};
use base64::{Engine as _, engine::general_purpose};
use image::{DynamicImage, GenericImageView, GrayImage, ImageFormat, Luma, Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::f32::consts::PI;
use std::io::Cursor;
use std::sync::Arc; // Required for parallel rasterization

use crate::app_state::AppState;
use crate::get_cached_full_warped_image;

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(crate = "serde")]
#[serde(rename_all = "camelCase")]
pub enum SubMaskMode {
    Additive,
    Subtractive,
    Intersect,
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
#[serde(crate = "serde")]
#[serde(rename_all = "camelCase")]
pub struct SubMask {
    pub id: String,
    #[serde(rename = "type")]
    pub mask_type: String,
    pub visible: bool,
    #[serde(default)]
    pub invert: bool,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    pub mode: SubMaskMode,
    pub parameters: Value,
}

fn default_content_scale() -> f32 {
    1.0
}

fn default_match_photo() -> f32 {
    0.8
}

fn default_opacity() -> f32 {
    100.0
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
#[serde(crate = "serde")]
#[serde(rename_all = "camelCase")]
pub struct MaskDefinition {
    pub id: String,
    pub name: String,
    pub visible: bool,
    pub invert: bool,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    // Whole-mask shape honing, applied AFTER component composition.
    #[serde(default)]
    pub grow: f32,
    #[serde(default)]
    pub feather: f32,
    pub adjustments: Value,
    pub sub_masks: Vec<SubMask>,
}

impl MaskDefinition {
    /// Made since masks were steadied, so free of what older ones must keep
    /// to look as they were saved.
    pub fn is_steady(&self) -> bool {
        self.sub_masks.iter().any(|sm| is_steady(&sm.parameters))
    }

    pub fn requires_warped_image(&self) -> bool {
        self.sub_masks.iter().any(|sm| {
            sm.mask_type == "color" || sm.mask_type == "luminance" || sm.mask_type == "clipped"
        })
    }
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
#[serde(crate = "serde")]
#[serde(rename_all = "camelCase")]
pub struct PatchData {
    pub color: String,
    pub mask: String,
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
#[serde(crate = "serde")]
#[serde(rename_all = "camelCase")]
pub struct AiPatchDefinition {
    pub id: String,
    pub name: String,
    pub visible: bool,
    pub invert: bool,
    pub prompt: String,
    #[serde(default)]
    pub reconstruct_single_path: bool,
    /// Replace the selection in one image-conditioned generation, including
    /// with an empty prompt. False plus empty text retains texture repair.
    #[serde(default)]
    pub generate_mode: bool,
    /// Legacy free-generation setting retained for sidecar compatibility.
    #[serde(default = "default_content_scale")]
    pub content_scale: f32,
    /// Legacy tone-matching setting retained for sidecar compatibility.
    #[serde(default = "default_match_photo")]
    pub match_photo: f32,
    /// LoRAs to apply, in order. Flux only — these are Flux-architecture
    /// adapters and will not load onto the SDXL graphs.
    #[serde(default)]
    pub loras: Vec<crate::comfy_engine::LoraSpec>,
    #[serde(default)]
    pub patch_data: Option<PatchData>,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    pub sub_masks: Vec<SubMask>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
struct GrowFeatherParameters {
    #[serde(default)]
    grow: f32,
    #[serde(default)]
    feather: f32,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
struct RadialMaskParameters {
    center_x: f64,
    center_y: f64,
    radius_x: f64,
    radius_y: f64,
    rotation: f32,
    feather: f32,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct LinearMaskParameters {
    start_x: f64,
    start_y: f64,
    end_x: f64,
    end_y: f64,
    #[serde(default = "default_range")]
    range: f32,
}

fn default_range() -> f32 {
    50.0
}

impl Default for LinearMaskParameters {
    fn default() -> Self {
        Self {
            start_x: 0.0,
            start_y: 0.0,
            end_x: 0.0,
            end_y: 0.0,
            range: default_range(),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct Point {
    x: f64,
    y: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct BrushLine {
    tool: String,
    brush_size: f32,
    points: Vec<Point>,
    #[serde(default = "default_brush_feather")]
    feather: f32,
}

fn default_brush_feather() -> f32 {
    0.5
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
struct BrushMaskParameters {
    #[serde(default)]
    lines: Vec<BrushLine>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct FlowLine {
    tool: String,
    brush_size: f32,
    points: Vec<Point>,
    #[serde(default = "default_brush_feather")]
    feather: f32,
    #[serde(default = "default_line_flow")]
    flow: f32,
}

fn default_line_flow() -> f32 {
    10.0
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
struct FlowMaskParameters {
    #[serde(default)]
    lines: Vec<FlowLine>,
}

#[derive(serde::Deserialize, Clone, Copy, Debug)]
struct ColorSamplePoint {
    x: f64,
    y: f64,
    /// Option-clicked: takes this colour (or, contiguous, this region) away
    /// from the selection. Missing in sidecars older than the Magic Wand.
    #[serde(default)]
    subtract: bool,
}

#[derive(serde::Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
struct ParametricExtras {
    #[serde(default)]
    samples: Vec<ColorSamplePoint>,
    #[serde(default)]
    swatch_hue: Option<f32>,
    #[serde(default)]
    swatch_width: Option<f32>,
    /// Magic Wand: only pixels connected to a clicked sample through
    /// pixels within tolerance. Missing (older sidecars) is the global
    /// colour range, as before.
    #[serde(default)]
    contiguous: bool,
}

#[derive(serde::Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
struct ClippedExtras {
    #[serde(default)]
    white_threshold: Option<f32>,
    #[serde(default)]
    black_threshold: Option<f32>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct ParametricMaskParameters {
    // Off-screen default: parametric masks that never receive a click
    // (clipped, swatch color) must still deserialize.
    #[serde(default = "default_offscreen")]
    target_x: f64,
    #[serde(default = "default_offscreen")]
    target_y: f64,
    #[serde(default = "default_tolerance")]
    tolerance: f32,
    #[serde(default)]
    solidify: f32,
    #[serde(default)]
    grow: f32,
    #[serde(default)]
    feather: f32,
    #[serde(default)]
    clean: f32,
    #[serde(default)]
    rotation: f32,
    #[serde(default)]
    flip_horizontal: bool,
    #[serde(default)]
    flip_vertical: bool,
    #[serde(default)]
    orientation_steps: u8,
}

fn default_offscreen() -> f64 {
    -10000.0
}

fn default_tolerance() -> f32 {
    20.0
}

impl Default for ParametricMaskParameters {
    fn default() -> Self {
        Self {
            target_x: 0.0,
            target_y: 0.0,
            tolerance: default_tolerance(),
            solidify: 0.0,
            grow: 0.0,
            feather: 35.0,
            clean: 0.0,
            rotation: 0.0,
            flip_horizontal: false,
            flip_vertical: false,
            orientation_steps: 0,
        }
    }
}

/// `filter` run over the mask on every core: in bands, each read with the
/// `reach` rows the filter looks past its own, so the result is exactly what
/// it gives for the whole.
fn in_bands(
    mask: &GrayImage,
    reach: u32,
    filter: impl Fn(&GrayImage) -> GrayImage + Sync,
) -> GrayImage {
    let (width, height) = mask.dimensions();
    let rows = height
        .div_ceil(rayon::current_num_threads() as u32)
        .max(reach)
        .max(64);
    if width == 0 || rows >= height {
        return filter(mask);
    }
    let stride = width as usize;
    let mut out = GrayImage::new(width, height);
    out.par_chunks_mut(rows as usize * stride)
        .enumerate()
        .for_each(|(i, band)| {
            let start = i as u32 * rows;
            let top = start.saturating_sub(reach);
            let bottom = (start + rows + reach).min(height);
            let part = image::imageops::crop_imm(mask, 0, top, width, bottom - top).to_image();
            let skip = (start - top) as usize * stride;
            band.copy_from_slice(&filter(&part).as_raw()[skip..skip + band.len()]);
        });
    out
}

/// The brightest value within `r` along each row, whatever `r` costs the
/// same (van Herk: the maximum over any `2r + 1` run is that of a prefix and
/// a suffix of two neighbouring blocks).
fn brightest_along_rows(src: &[u8], w: usize, r: usize) -> Vec<u8> {
    let span = 2 * r + 1;
    let padded = w + 2 * r;
    let mut out = vec![0u8; src.len()];
    out.par_chunks_mut(w).zip(src.par_chunks(w)).for_each_init(
        || (vec![0u8; padded], vec![0u8; padded], vec![0u8; padded]),
        |(line, ahead, behind), (out, row)| {
            line[r..r + w].copy_from_slice(row);
            for i in 0..padded {
                ahead[i] = if i % span == 0 {
                    line[i]
                } else {
                    ahead[i - 1].max(line[i])
                };
            }
            for i in (0..padded).rev() {
                behind[i] = if i + 1 == padded || (i + 1) % span == 0 {
                    line[i]
                } else {
                    behind[i + 1].max(line[i])
                };
            }
            for (x, o) in out.iter_mut().enumerate() {
                *o = behind[x].max(ahead[x + 2 * r]);
            }
        },
    );
    out
}

fn turned(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    out.par_chunks_mut(h).enumerate().for_each(|(x, column)| {
        for (y, o) in column.iter_mut().enumerate() {
            *o = src[y * w + x];
        }
    });
    out
}

fn grayscale_dilate(image: &GrayImage, k: u8) -> GrayImage {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 || k == 0 {
        return image.clone();
    }
    let (w, h, r) = (width as usize, height as usize, k as usize);
    let across = turned(&brightest_along_rows(image.as_raw(), w, r), w, h);
    let both = turned(&brightest_along_rows(&across, h, r), h, w);
    GrayImage::from_raw(width, height, both).expect("a filter keeps the size")
}

/// The darkest value around: the brightest of the negative.
fn grayscale_erode(image: &GrayImage, k: u8) -> GrayImage {
    let mut negative = image.clone();
    negative.par_iter_mut().for_each(|v| *v = 255 - *v);
    let mut out = grayscale_dilate(&negative, k);
    out.par_iter_mut().for_each(|v| *v = 255 - *v);
    out
}

/// Resolve-style "clean": suppresses key speckle by blurring the matte and
/// re-thresholding with smoothstep — small isolated islands melt away while
/// solid regions keep firm edges.
/// Morphological close: merges nearby speckle into solid regions and
/// fills small holes. This is what turns a color key's lace (scattered
/// partial matches across a washed-out area) into the coherent regions a
/// reconstruct-grade fill needs — diffusion on lace reads as blotches,
/// diffusion on solid regions reads as detail.
/// Public wrapper for the fill pipeline's consolidation guard.
pub(crate) fn apply_solidify_public(mask: &mut GrayImage, solidify: f32, scale: f32) {
    apply_solidify(mask, solidify, scale);
}

fn apply_solidify(mask: &mut GrayImage, solidify: f32, scale: f32) {
    if solidify <= 0.5 {
        return;
    }
    let r = ((solidify / 100.0) * 18.0 * scale).round().clamp(1.0, 40.0) as u8;
    // Close = dilate then erode.
    *mask = grayscale_erode(&grayscale_dilate(mask, r), r);
}

/// Settings key of masks made since they were judged on the photo rather
/// than on what the crop leaves of it: their Feather, Grow and Clean keep
/// their size whatever the crop, and colour and luminance are read from a
/// smoothed copy of the photo, so noise does not speckle the selection.
/// Masks saved without it stay as they were.
const STEADY: &str = "steady";

fn is_steady(params: &Value) -> bool {
    params[STEADY].as_bool().unwrap_or(false)
}

/// Where in each output pixel a mask reads the photo, added to its crop
/// offset: the centre, or for an earlier mask the corner, which moved the
/// mask across the picture by a pixel when the photo was flipped.
fn read_from(params: &Value, crop_offset: (f32, f32)) -> (f32, f32) {
    let centre = if is_steady(params) { 0.5 } else { 0.0 };
    (crop_offset.0 + centre, crop_offset.1 + centre)
}

/// The frame a mask's edge filters are sized by: the whole photo's, at this
/// scale, or for an earlier mask the cropped one's. `source` is the photo.
fn edge_frame(params: &Value, source: (u32, u32), scale: f32, cropped: (u32, u32)) -> (u32, u32) {
    if !is_steady(params) {
        return cropped;
    }
    let at = |v: u32| ((v as f32 * scale).round() as u32).max(1);
    (at(source.0), at(source.1))
}

/// The long edge, in pixels, at which the matte filters' pixel radii were
/// tuned: the editor's default preview size.
const MATTE_TUNED_AT: f32 = 1920.0;

/// How much larger a matte filter's radius is for a mask of this size than
/// at the size it was tuned at, so it does the same to the picture in a
/// preview of any size, a zoomed-in view and the full-size export. Relative
/// to the cropped frame, as grow and feather are.
fn matte_reach(width: u32, height: u32) -> f32 {
    (width.max(height) as f32 / MATTE_TUNED_AT).max(f32::EPSILON)
}

fn apply_matte_clean(mask: &mut GrayImage, clean: f32, (width, height): (u32, u32)) {
    if clean <= 0.5 {
        return;
    }
    let radius = (1.0 + (clean / 100.0) * 5.0) * matte_reach(width, height);
    let blurred = in_bands(mask, (radius * 4.0).ceil() as u32 + 2, |m| {
        image::imageops::blur(m, radius)
    });
    let lo = 0.20 + (clean / 100.0) * 0.15;
    let hi = 1.0 - lo;
    let table: [u8; 256] = std::array::from_fn(|i| {
        let v = i as f32 / 255.0;
        let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        (smooth * 255.0) as u8
    });
    mask.par_iter_mut()
        .zip(blurred.par_iter())
        .for_each(|(dst, src)| *dst = table[*src as usize]);
}

fn apply_grow_and_feather(mask: &mut GrayImage, grow: f32, feather: f32, width: u32, height: u32) {
    let base_dimension = width.min(height) as f32;

    if grow.abs() > 0.01 {
        const MAX_GROW_PERCENTAGE: f32 = 0.01;
        let grow_pixels = (grow / 100.0) * base_dimension * MAX_GROW_PERCENTAGE;

        let amount = grow_pixels.abs().round() as u8;

        if amount > 0 {
            if grow_pixels > 0.0 {
                *mask = grayscale_dilate(mask, amount);
            } else {
                *mask = grayscale_erode(mask, amount);
            }
        }
    }

    if feather > 0.0 {
        const MAX_FEATHER_SIGMA_PERCENTAGE: f32 = 0.005;
        let sigma = (feather / 100.0) * base_dimension * MAX_FEATHER_SIGMA_PERCENTAGE;

        if sigma > 0.01 {
            *mask = in_bands(mask, (sigma * 2.0).ceil() as u32 + 1, |m| {
                imageproc::filter::gaussian_blur_f32(m, sigma)
            });
        }
    }
}

fn stroke_bounds(
    points: &[Point],
    width: u32,
    height: u32,
    radius: f32,
    scale: f32,
    crop_offset: (f32, f32),
) -> Option<(u32, u32, u32, u32)> {
    if width == 0 || height == 0 || points.is_empty() {
        return None;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let r_pad = radius.ceil() + 2.0;

    for p in points {
        let px = p.x as f32 * scale - crop_offset.0;
        let py = p.y as f32 * scale - crop_offset.1;

        min_x = min_x.min(px - r_pad);
        min_y = min_y.min(py - r_pad);
        max_x = max_x.max(px + r_pad);
        max_y = max_y.max(py + r_pad);
    }

    if max_x < 0.0 || max_y < 0.0 || min_x > (width - 1) as f32 || min_y > (height - 1) as f32 {
        return None;
    }

    let min_x = min_x.floor().max(0.0).min((width - 1) as f32) as u32;
    let min_y = min_y.floor().max(0.0).min((height - 1) as f32) as u32;
    let max_x = max_x.ceil().max(0.0).min((width - 1) as f32) as u32;
    let max_y = max_y.ceil().max(0.0).min((height - 1) as f32) as u32;

    if min_x > max_x || min_y > max_y {
        None
    } else {
        Some((min_x, min_y, max_x, max_y))
    }
}

#[allow(clippy::too_many_arguments)]
fn render_stroke_layer_parallel(
    points: &[Point],
    radius: f32,
    feather: f32,
    scale: f32,
    crop_offset: (f32, f32),
    layer_offset: (f32, f32),
    bb_w: u32,
    bb_h: u32,
) -> GrayImage {
    let mut out_pixels = vec![0u8; (bb_w * bb_h) as usize];
    if points.is_empty() || radius <= 0.0 {
        return GrayImage::from_raw(bb_w, bb_h, out_pixels).unwrap();
    }

    struct Segment {
        x1: f32,
        y1: f32,
        dx: f32,
        dy: f32,
        len_sq: f32,
        bounds_left: i32,
        bounds_right: i32,
        bounds_top: i32,
        bounds_bottom: i32,
    }

    let mut segments = Vec::with_capacity(points.len().saturating_sub(1));
    for pair in points.windows(2) {
        let x1 = pair[0].x as f32 * scale - crop_offset.0 - layer_offset.0;
        let y1 = pair[0].y as f32 * scale - crop_offset.1 - layer_offset.1;
        let x2 = pair[1].x as f32 * scale - crop_offset.0 - layer_offset.0;
        let y2 = pair[1].y as f32 * scale - crop_offset.1 - layer_offset.1;

        let left = ((x1.min(x2) - radius).floor() as i32).max(0);
        let right = ((x1.max(x2) + radius).ceil() as i32).min(bb_w as i32 - 1);
        let top = ((y1.min(y2) - radius).floor() as i32).max(0);
        let bottom = ((y1.max(y2) + radius).ceil() as i32).min(bb_h as i32 - 1);

        if left > right || top > bottom {
            continue;
        }

        let dx = x2 - x1;
        let dy = y2 - y1;
        let len_sq = dx * dx + dy * dy;

        segments.push(Segment {
            x1,
            y1,
            dx,
            dy,
            len_sq,
            bounds_left: left,
            bounds_right: right,
            bounds_top: top,
            bounds_bottom: bottom,
        });
    }

    let mut single_point = None;
    if segments.is_empty() && !points.is_empty() {
        let x1 = points[0].x as f32 * scale - crop_offset.0 - layer_offset.0;
        let y1 = points[0].y as f32 * scale - crop_offset.1 - layer_offset.1;
        let left = ((x1 - radius).floor() as i32).max(0);
        let right = ((x1 + radius).ceil() as i32).min(bb_w as i32 - 1);
        let top = ((y1 - radius).floor() as i32).max(0);
        let bottom = ((y1 + radius).ceil() as i32).min(bb_h as i32 - 1);
        if left <= right && top <= bottom {
            single_point = Some((x1, y1, left, right, top, bottom));
        }
    }

    let feather_amount = feather.clamp(0.0, 1.0);
    let inner_radius = radius * (1.0 - feather_amount);
    let feather_range = (radius - inner_radius).max(0.01);
    let radius_sq = radius * radius;
    let inner_radius_sq = inner_radius * inner_radius;

    out_pixels
        .par_chunks_mut(bb_w as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let py = y as f32;
            let y_i32 = y as i32;

            let mut active_segments = Vec::new();
            for seg in &segments {
                if y_i32 >= seg.bounds_top && y_i32 <= seg.bounds_bottom {
                    active_segments.push(seg);
                }
            }

            let is_point_active = if let Some(pt) = &single_point {
                y_i32 >= pt.4 && y_i32 <= pt.5
            } else {
                false
            };

            if active_segments.is_empty() && !is_point_active {
                return;
            }

            for (x, pixel) in row.iter_mut().enumerate() {
                let px = x as f32;
                let x_i32 = x as i32;

                let mut min_dist_sq = radius_sq + 1.0;

                for seg in &active_segments {
                    if x_i32 >= seg.bounds_left && x_i32 <= seg.bounds_right {
                        let dist_sq = if seg.len_sq < 0.0001 {
                            (px - seg.x1) * (px - seg.x1) + (py - seg.y1) * (py - seg.y1)
                        } else {
                            let t = (((px - seg.x1) * seg.dx + (py - seg.y1) * seg.dy)
                                / seg.len_sq)
                                .clamp(0.0, 1.0);
                            let proj_x = seg.x1 + t * seg.dx;
                            let proj_y = seg.y1 + t * seg.dy;
                            (px - proj_x) * (px - proj_x) + (py - proj_y) * (py - proj_y)
                        };
                        if dist_sq < min_dist_sq {
                            min_dist_sq = dist_sq;
                        }
                    }
                }

                if is_point_active {
                    let pt = single_point.as_ref().unwrap();
                    if x_i32 >= pt.2 && x_i32 <= pt.3 {
                        let dist_sq = (px - pt.0) * (px - pt.0) + (py - pt.1) * (py - pt.1);
                        if dist_sq < min_dist_sq {
                            min_dist_sq = dist_sq;
                        }
                    }
                }

                if min_dist_sq <= radius_sq {
                    let intensity = if min_dist_sq <= inner_radius_sq {
                        1.0
                    } else {
                        let dist = min_dist_sq.sqrt();
                        let t = ((dist - inner_radius) / feather_range).clamp(0.0, 1.0);
                        1.0 - (t * t * (3.0 - 2.0 * t))
                    };
                    *pixel = (intensity * 255.0).round() as u8;
                }
            }
        });

    GrayImage::from_raw(bb_w, bb_h, out_pixels).unwrap()
}

/// Fill the mask with `value(x, y)`, on every core.
fn each_pixel(mask: &mut GrayImage, value: impl Fn(u32, u32) -> u8 + Sync) {
    let width = mask.width().max(1) as usize;
    mask.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            *out = value(x as u32, y as u32);
        }
    });
}

fn generate_radial_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
) -> GrayImage {
    let params: RadialMaskParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let mut mask = GrayImage::new(width, height);

    let center_x = (params.center_x as f32 * scale - crop_offset.0) as i32;
    let center_y = (params.center_y as f32 * scale - crop_offset.1) as i32;
    let radius_x = params.radius_x as f32 * scale;
    let radius_y = params.radius_y as f32 * scale;
    let rotation_rad = params.rotation * PI / 180.0;

    each_pixel(&mut mask, |x, y| {
        let dx = x as f32 - center_x as f32;
        let dy = y as f32 - center_y as f32;

        let cos_rot = rotation_rad.cos();
        let sin_rot = rotation_rad.sin();

        let rot_dx = dx * cos_rot + dy * sin_rot;
        let rot_dy = -dx * sin_rot + dy * cos_rot;

        let norm_x = rot_dx / radius_x.max(0.01);
        let norm_y = rot_dy / radius_y.max(0.01);

        let dist = (norm_x.powi(2) + norm_y.powi(2)).sqrt();

        let inner_bound = 1.0 - params.feather.clamp(0.0, 1.0);
        let intensity = 1.0 - (dist - inner_bound) / (1.0 - inner_bound).max(0.01);
        let clamped_intensity = intensity.clamp(0.0, 1.0);

        (clamped_intensity * 255.0) as u8
    });

    mask
}

fn generate_linear_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
) -> GrayImage {
    let params: LinearMaskParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let mut mask = GrayImage::new(width, height);

    let start_x = params.start_x as f32 * scale - crop_offset.0;
    let start_y = params.start_y as f32 * scale - crop_offset.1;
    let end_x = params.end_x as f32 * scale - crop_offset.0;
    let end_y = params.end_y as f32 * scale - crop_offset.1;
    let range = params.range * scale;

    let line_vec_x = end_x - start_x;
    let line_vec_y = end_y - start_y;

    let len_sq = line_vec_x.powi(2) + line_vec_y.powi(2);

    if len_sq < 0.01 {
        return mask;
    }

    let perp_vec_x = -line_vec_y / len_sq.sqrt();
    let perp_vec_y = line_vec_x / len_sq.sqrt();

    let half_width = range.max(0.01);

    each_pixel(&mut mask, |x_u, y_u| {
        let x = x_u as f32;
        let y = y_u as f32;

        let pixel_vec_x = x - start_x;
        let pixel_vec_y = y - start_y;

        let dist_perp = pixel_vec_x * perp_vec_x + pixel_vec_y * perp_vec_y;

        let t = dist_perp / half_width;

        let intensity = 0.5 - t * 0.5;

        let clamped_intensity = intensity.clamp(0.0, 1.0);

        (clamped_intensity * 255.0) as u8
    });

    mask
}

fn generate_brush_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
) -> GrayImage {
    let params: BrushMaskParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let mut final_mask = GrayImage::new(width, height);
    apply_brush_lines(&mut final_mask, &params.lines, scale, crop_offset);
    final_mask
}

/// Blends brush strokes into an existing mask in place: brush strokes add
/// (screen blend), eraser strokes subtract. Starting from a non-empty mask
/// makes this the refine step for parametric selections (e.g. clipped).
fn apply_brush_lines(
    final_mask: &mut GrayImage,
    lines: &[BrushLine],
    scale: f32,
    crop_offset: (f32, f32),
) {
    let (width, height) = final_mask.dimensions();

    for line in lines {
        if line.points.is_empty() {
            continue;
        }

        let is_eraser = line.tool == "eraser";
        let radius = (line.brush_size * scale / 2.0).max(0.0);
        let feather = line.feather.clamp(0.0, 1.0);

        let Some((min_x, min_y, max_x, max_y)) =
            stroke_bounds(&line.points, width, height, radius, scale, crop_offset)
        else {
            continue;
        };

        let bb_w = max_x - min_x + 1;
        let bb_h = max_y - min_y + 1;
        let layer_offset = (min_x as f32, min_y as f32);

        let line_mask = render_stroke_layer_parallel(
            &line.points,
            radius,
            feather,
            scale,
            crop_offset,
            layer_offset,
            bb_w,
            bb_h,
        );

        for y in 0..bb_h {
            for x in 0..bb_w {
                let src_val = line_mask.get_pixel(x, y)[0] as f32 / 255.0;
                if src_val <= 0.0 {
                    continue;
                }

                let abs_x = min_x + x;
                let abs_y = min_y + y;
                let dst_pixel = final_mask.get_pixel_mut(abs_x, abs_y);
                let dst_val = dst_pixel[0] as f32 / 255.0;

                let blended = if is_eraser {
                    dst_val * (1.0 - src_val)
                } else {
                    dst_val + src_val - dst_val * src_val
                };

                dst_pixel[0] = (blended.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

fn generate_flow_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
) -> GrayImage {
    let params: FlowMaskParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let mut final_mask = GrayImage::new(width, height);

    for line in &params.lines {
        if line.points.is_empty() {
            continue;
        }

        let is_eraser = line.tool == "eraser";
        let flow_per_stroke = (line.flow.clamp(0.0, 100.0) / 100.0) * 255.0;
        let radius = (line.brush_size * scale / 2.0).max(0.0);
        let feather = line.feather.clamp(0.0, 1.0);

        let Some((min_x, min_y, max_x, max_y)) =
            stroke_bounds(&line.points, width, height, radius, scale, crop_offset)
        else {
            continue;
        };

        let bb_w = max_x - min_x + 1;
        let bb_h = max_y - min_y + 1;
        let layer_offset = (min_x as f32, min_y as f32);

        let line_mask = render_stroke_layer_parallel(
            &line.points,
            radius,
            feather,
            scale,
            crop_offset,
            layer_offset,
            bb_w,
            bb_h,
        );

        for y in 0..bb_h {
            for x in 0..bb_w {
                let stroke_pixel = line_mask.get_pixel(x, y)[0] as f32;
                if stroke_pixel <= 0.0 {
                    continue;
                }

                let abs_x = min_x + x;
                let abs_y = min_y + y;
                let pixel = final_mask.get_pixel_mut(abs_x, abs_y);

                let c_norm = pixel[0] as f32 / 255.0;
                let delta = ((stroke_pixel / 255.0) * flow_per_stroke).round();
                let d_norm = (delta / 255.0).clamp(0.0, 1.0);

                let next = if is_eraser {
                    c_norm * (1.0 - d_norm)
                } else {
                    c_norm + d_norm - c_norm * d_norm
                };

                pixel[0] = (next.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }

    final_mask
}

/// How the photo's geometry turns the warped source into the frame the
/// editor shows and takes clicks in: quarter turns, then flips, then the
/// fine rotation about the centre, in `apply_all_transformations`' order.
/// That frame is before the crop, so the crop is not part of this.
///
/// Masks drawn from the source (AI mattes) and masks that sample it
/// (colour, luminance, clipped) are mapped with the photo's orientation as
/// it is now, so they follow it when it is straightened, turned or flipped
/// after they were made. The orientation a mask carries in its parameters is
/// the photo's when it was made — when its points were clicked — and is now
/// used only to find what those points are in the source.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Orientation {
    pub rotation: f32,
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
    pub orientation_steps: u8,
}

impl Orientation {
    /// The photo's orientation, from its adjustments.
    pub fn of_photo(adjustments: &Value) -> Self {
        Self::read(adjustments)
    }

    /// The photo's orientation when a mask was made, from its parameters.
    fn recorded(parameters: &Value) -> Self {
        Self::read(parameters)
    }

    fn read(v: &Value) -> Self {
        Self {
            rotation: v["rotation"].as_f64().unwrap_or(0.0) as f32,
            flip_horizontal: v["flipHorizontal"].as_bool().unwrap_or(false),
            flip_vertical: v["flipVertical"].as_bool().unwrap_or(false),
            // apply_coarse_rotation turns nothing for any other value.
            orientation_steps: v["orientationSteps"]
                .as_u64()
                .filter(|s| *s <= 3)
                .unwrap_or(0) as u8,
        }
    }

    /// For cache keys.
    pub fn key(&self) -> (u32, bool, bool, u8) {
        (
            self.rotation.to_bits(),
            self.flip_horizontal,
            self.flip_vertical,
            self.orientation_steps,
        )
    }

    /// Maps points of the uncropped full-resolution frame back to a source
    /// of `source` size.
    fn to_source(self, source: (u32, u32)) -> SourceMap {
        let (w, h) = if self.orientation_steps % 2 == 1 {
            (source.1, source.0)
        } else {
            source
        };
        let angle = self.rotation * PI / 180.0;
        SourceMap {
            cos: angle.cos(),
            sin: angle.sin(),
            width: w as f32,
            height: h as f32,
            orientation: self,
        }
    }
}

struct SourceMap {
    cos: f32,
    sin: f32,
    /// The source's size after its quarter turns.
    width: f32,
    height: f32,
    orientation: Orientation,
}

impl SourceMap {
    #[inline]
    fn map(&self, x: f32, y: f32) -> (f32, f32) {
        let (w, h) = (self.width, self.height);
        let (cx, cy) = (w / 2.0, h / 2.0);
        let (xc, yc) = (x - cx, y - cy);
        let xr = xc * self.cos + yc * self.sin + cx;
        let yr = -xc * self.sin + yc * self.cos + cy;
        let xf = if self.orientation.flip_horizontal {
            w - xr
        } else {
            xr
        };
        let yf = if self.orientation.flip_vertical {
            h - yr
        } else {
            yr
        };
        match self.orientation.orientation_steps {
            1 => (yf, w - xf),
            2 => (w - xf, h - yf),
            3 => (h - yf, xf),
            _ => (xf, yf),
        }
    }

    /// The source pixel under a clicked point, if it is on the photo.
    fn pixel(&self, x: f64, y: f64, source: (u32, u32)) -> Option<(u32, u32)> {
        let (sx, sy) = self.map(x as f32, y as f32);
        let (sx, sy) = (sx.round(), sy.round());
        (sx >= 0.0 && sy >= 0.0 && sx < source.0 as f32 && sy < source.1 as f32)
            .then_some((sx as u32, sy as u32))
    }
}

/// For masks made in the source's own frame (fills, spot fixes): moves a
/// colour or luminance mask's clicked points from the frame they were clicked
/// in to the source's, and records no orientation, so the mask selects the
/// same pixels there that it selects on the photo as shown. `source` is the
/// size of the picture the mask will sample.
pub fn clicks_to_source(params: &mut Value, source: (u32, u32)) {
    let map = Orientation::recorded(params).to_source(source);
    let move_point = |x: &mut Value, y: &mut Value| {
        let (Some(px), Some(py)) = (x.as_f64(), y.as_f64()) else {
            return;
        };
        // The off-screen placeholder of a selection not clicked yet.
        if px <= -1000.0 || py <= -1000.0 {
            return;
        }
        let (sx, sy) = map.map(px as f32, py as f32);
        *x = serde_json::json!(sx as f64);
        *y = serde_json::json!(sy as f64);
    };
    if let Some(obj) = params.as_object_mut() {
        if let (Some(mut x), Some(mut y)) = (obj.remove("targetX"), obj.remove("targetY")) {
            move_point(&mut x, &mut y);
            obj.insert("targetX".into(), x);
            obj.insert("targetY".into(), y);
        }
        if let Some(samples) = obj.get_mut("samples").and_then(|v| v.as_array_mut()) {
            for sample in samples.iter_mut() {
                if let Some(s) = sample.as_object_mut()
                    && let (Some(mut x), Some(mut y)) = (s.remove("x"), s.remove("y"))
                {
                    move_point(&mut x, &mut y);
                    s.insert("x".into(), x);
                    s.insert("y".into(), y);
                }
            }
        }
        obj.insert("rotation".into(), serde_json::json!(0.0));
        obj.insert("flipHorizontal".into(), serde_json::json!(false));
        obj.insert("flipVertical".into(), serde_json::json!(false));
        obj.insert("orientationSteps".into(), serde_json::json!(0));
    }
}

struct TransformParams {
    orientation: Orientation,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
}

impl TransformParams {
    fn new(
        params: &Value,
        photo: Option<Orientation>,
        width: u32,
        height: u32,
        scale: f32,
        crop_offset: (f32, f32),
    ) -> Self {
        Self {
            orientation: photo.unwrap_or_else(|| Orientation::recorded(params)),
            width,
            height,
            scale,
            crop_offset: read_from(params, crop_offset),
        }
    }
}

/// A mask made in the source's own frame (a fill's), placed on the photo as
/// shown — the way the editor places AI mattes, which are made there too.
pub fn place_source_mask(
    source_mask: &GrayImage,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    photo: Orientation,
) -> GrayImage {
    let tf = TransformParams::new(&Value::Null, Some(photo), width, height, scale, crop_offset);
    generate_ai_bitmap_from_full_mask(source_mask, &tf)
}

fn generate_ai_bitmap_from_full_mask(
    full_mask_image: &GrayImage,
    tf: &TransformParams,
) -> GrayImage {
    let (full_mask_w, full_mask_h) = full_mask_image.dimensions();
    let mut final_mask = GrayImage::new(tf.width, tf.height);
    let map = tf.orientation.to_source((full_mask_w, full_mask_h));
    let inv_scale = 1.0 / tf.scale;

    for y_out in 0..tf.height {
        for x_out in 0..tf.width {
            let (x_src, y_src) = map.map(
                (x_out as f32 + tf.crop_offset.0) * inv_scale,
                (y_out as f32 + tf.crop_offset.1) * inv_scale,
            );

            if x_src >= 0.0
                && x_src < full_mask_w as f32
                && y_src >= 0.0
                && y_src < full_mask_h as f32
            {
                // Bilinear, pixel-centre convention. The saved matte is a
                // full-resolution soft edge; point-sampling it onto a preview
                // a third the size picked one source pixel per output pixel
                // and turned every smooth boundary into a jagged one, which
                // read as a bad selection when the mask itself was fine.
                let sx = (x_src - 0.5).max(0.0);
                let sy = (y_src - 0.5).max(0.0);
                let x0 = (sx.floor() as u32).min(full_mask_w - 1);
                let y0 = (sy.floor() as u32).min(full_mask_h - 1);
                let x1 = (x0 + 1).min(full_mask_w - 1);
                let y1 = (y0 + 1).min(full_mask_h - 1);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let p = |x: u32, y: u32| full_mask_image.get_pixel(x, y)[0] as f32;
                let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
                let bottom = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
                let value = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
                final_mask.put_pixel(x_out, y_out, image::Luma([value]));
            }
        }
    }

    final_mask
}

/// The matte placed on the picture, and the photo's own size.
fn generate_ai_bitmap_from_base64(
    data_url: &str,
    tf: &TransformParams,
) -> Option<(GrayImage, (u32, u32))> {
    let b64_data = if let Some(idx) = data_url.find(',') {
        &data_url[idx + 1..]
    } else {
        data_url
    };

    let decoded_bytes = general_purpose::STANDARD.decode(b64_data).ok()?;
    let full_mask_image = image::load_from_memory(&decoded_bytes).ok()?.to_luma8();

    Some((
        generate_ai_bitmap_from_full_mask(&full_mask_image, tf),
        full_mask_image.dimensions(),
    ))
}

fn generate_ai_sky_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: AiSkyMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let grow_feather: GrowFeatherParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let data_url = params.mask_data_base64?;

    let tf = TransformParams::new(params_value, photo, width, height, scale, crop_offset);
    let (mut mask, source) = generate_ai_bitmap_from_base64(&data_url, &tf)?;
    let (width, height) = edge_frame(params_value, source, scale, (width, height));

    apply_grow_and_feather(
        &mut mask,
        grow_feather.grow,
        grow_feather.feather,
        width,
        height,
    );

    Some(mask)
}

fn generate_ai_depth_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: AiDepthMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let grow_feather: GrowFeatherParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let data_url = params.mask_data_base64?;

    let tf = TransformParams::new(params_value, photo, width, height, scale, crop_offset);

    let (depth_map, source) = generate_ai_bitmap_from_base64(&data_url, &tf)?;
    let (width, height) = edge_frame(params_value, source, scale, (width, height));

    let (w, h) = depth_map.dimensions();
    let mut mask = GrayImage::new(w, h);

    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0).max(0.0001)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    let min_fade = params.min_fade;
    let max_fade = params.max_fade;

    for (x, y, p) in depth_map.enumerate_pixels() {
        let val_pct = (p[0] as f32 / 255.0) * 100.0;

        let lower_bound = smoothstep(params.min_depth - min_fade, params.min_depth, val_pct);
        let upper_bound = 1.0 - smoothstep(params.max_depth, params.max_depth + max_fade, val_pct);
        let bandpass_weight = lower_bound * upper_bound;

        let depth_intensity = val_pct / 100.0;
        let final_intensity = bandpass_weight * depth_intensity;

        mask.put_pixel(x, y, Luma([(final_intensity * 255.0) as u8]));
    }

    if params.feather > 0.0 {
        mask = image::imageops::blur(&mask, params.feather * 0.1 * matte_reach(width, height));
    }

    apply_grow_and_feather(
        &mut mask,
        grow_feather.grow,
        grow_feather.feather,
        width,
        height,
    );

    Some(mask)
}

fn generate_ai_foreground_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: AiForegroundMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let grow_feather: GrowFeatherParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let data_url = params.mask_data_base64?;

    let tf = TransformParams::new(params_value, photo, width, height, scale, crop_offset);
    let (mut mask, source) = generate_ai_bitmap_from_base64(&data_url, &tf)?;
    let (width, height) = edge_frame(params_value, source, scale, (width, height));

    apply_grow_and_feather(
        &mut mask,
        grow_feather.grow,
        grow_feather.feather,
        width,
        height,
    );

    Some(mask)
}

fn generate_ai_subject_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: AiSubjectMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let grow_feather: GrowFeatherParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    let data_url = params.mask_data_base64?;

    let tf = TransformParams::new(params_value, photo, width, height, scale, crop_offset);
    let (mut mask, source) = generate_ai_bitmap_from_base64(&data_url, &tf)?;
    let (width, height) = edge_frame(params_value, source, scale, (width, height));

    // Shift uncertain coverage without moving confident foreground/background.
    // Work from the saved soft matte so this slider never re-runs inference.
    let balance = params_value
        .get("edgeBalance")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    if balance.is_finite() && balance.abs() > 0.01 {
        let odds = (balance.clamp(-100.0, 100.0) as f32 * 0.03).exp();
        for p in mask.pixels_mut() {
            let v = p[0] as f32 / 255.0;
            p[0] = (255.0 * v * odds / (1.0 - v + v * odds)).round() as u8;
        }
    }

    apply_grow_and_feather(
        &mut mask,
        grow_feather.grow,
        grow_feather.feather,
        width,
        height,
    );

    Some(mask)
}

pub(crate) fn rgb_to_hsv_f(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let v = max;
    let s = if max > 0.0 { d / max } else { 0.0 };
    let h = if d < 1e-6 {
        0.0
    } else if (max - r).abs() < 1e-6 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (max - g).abs() < 1e-6 {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    (h, s, v)
}

fn hue_dist_deg(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    d.min(360.0 - d)
}

/// Perceptual color-key distance: hue dominates (gated by saturation so
/// near-neutrals don't get phantom hues), saturation matters, luminance is
/// deliberately de-weighted so one object stays selectable across its
/// shading — the property that makes Lightroom's color range feel right.
fn color_key_distance(px: (f32, f32, f32), r: (f32, f32, f32)) -> f32 {
    // Near-neutral references carry no meaningful hue (the hue of an
    // almost-white pixel is noise), so matching flips to brightness +
    // saturation as the reference desaturates — that's what "select this
    // light tone" actually means. Saturated references keep the original
    // hue-dominant weighting.
    let neutrality = 1.0 - (r.1 / 0.15).min(1.0);
    let sat_gate = px.1.min(r.1).min(0.6) / 0.6;
    let dh = (hue_dist_deg(px.0, r.0) / 180.0) * (0.35 + 1.35 * sat_gate) * (1.0 - neutrality);
    let ds = (px.1 - r.1).abs() * (0.55 + 0.65 * neutrality);
    let dv = (px.2 - r.2).abs() * (0.22 + 1.0 * neutrality);
    (dh * dh + ds * ds + dv * dv).sqrt()
}

/// Visits each output pixel whose point of the photo lies on the source,
/// with that source pixel: `visit(x_out, y_out, x_src, y_src)`.
#[cfg(test)]
fn for_each_source_pixel(
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    map: &SourceMap,
    source: (u32, u32),
    mut visit: impl FnMut(u32, u32, u32, u32),
) {
    let inv_scale = 1.0 / scale;
    for y_out in 0..height {
        let y = (y_out as f32 + crop_offset.1) * inv_scale;
        for x_out in 0..width {
            let (sx, sy) = map.map((x_out as f32 + crop_offset.0) * inv_scale, y);
            if sx >= 0.0 && sy >= 0.0 {
                let (x_src, y_src) = (sx as u32, sy as u32);
                if x_src < source.0 && y_src < source.1 {
                    visit(x_out, y_out, x_src, y_src);
                }
            }
        }
    }
}

/// A mask made pixel by pixel from the photo: `value(x, y)` for each output
/// pixel whose point of the source, there, lies on it; nothing elsewhere.
fn mask_from_source(
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    map: &SourceMap,
    source: (u32, u32),
    value: impl Fn(f32, f32) -> u8 + Sync,
) -> GrayImage {
    let mut mask = GrayImage::new(width, height);
    if width == 0 || height == 0 {
        return mask;
    }
    let inv_scale = 1.0 / scale;
    mask.par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y_out, row)| {
            let y = (y_out as f32 + crop_offset.1) * inv_scale;
            for (x_out, out) in row.iter_mut().enumerate() {
                let (sx, sy) = map.map((x_out as f32 + crop_offset.0) * inv_scale, y);
                if sx >= 0.0 && sy >= 0.0 && sx < source.0 as f32 && sy < source.1 as f32 {
                    *out = value(sx, sy);
                }
            }
        });
    mask
}

/// The photo that colour and luminance masks read, smoothed over a few
/// pixels: halved when it is large (most of the smoothing, and a quarter of
/// the memory), then blurred by one of the pixels left.
struct Calm {
    w: usize,
    h: usize,
    cell: u32,
    data: Vec<[u8; 3]>,
}

impl Calm {
    fn of(image: &DynamicImage) -> Self {
        let (sw, sh) = image.dimensions();
        let cell = if sw.max(sh) > 3000 { 2 } else { 1 };
        let (w, h) = (sw.div_ceil(cell) as usize, sh.div_ceil(cell) as usize);
        let flat = image.as_rgba8();
        let pixel = |x: u32, y: u32| match flat {
            Some(rgba) => rgba.get_pixel(x, y).0,
            None => image.get_pixel(x, y).0,
        };
        // Sixteenths of a level, so blurring does not round twice.
        let mut cells = vec![[0u16; 3]; w * h];
        cells.par_chunks_mut(w).enumerate().for_each(|(cy, row)| {
            for (cx, out) in row.iter_mut().enumerate() {
                let (mut sum, mut n) = ([0u32; 3], 0u32);
                for y in cy as u32 * cell..((cy as u32 + 1) * cell).min(sh) {
                    for x in cx as u32 * cell..((cx as u32 + 1) * cell).min(sw) {
                        let p = pixel(x, y);
                        for c in 0..3 {
                            sum[c] += p[c] as u32;
                        }
                        n += 1;
                    }
                }
                *out = sum.map(|v| (v * 16 / n.max(1)) as u16);
            }
        });
        const KERNEL: [u32; 5] = [1, 4, 6, 4, 1];
        let near = |i: usize, k: usize, n: usize| (i + k).saturating_sub(2).min(n - 1);
        let mut across = vec![[0u16; 3]; w * h];
        across
            .par_chunks_mut(w)
            .zip(cells.par_chunks(w))
            .for_each(|(out, row)| {
                for (x, o) in out.iter_mut().enumerate() {
                    *o = std::array::from_fn(|c| {
                        let sum: u32 = (0..5)
                            .map(|k| KERNEL[k] * row[near(x, k, w)][c] as u32)
                            .sum();
                        (sum / 16) as u16
                    });
                }
            });
        let mut data = vec![[0u8; 3]; w * h];
        data.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            for (x, o) in out.iter_mut().enumerate() {
                *o = std::array::from_fn(|c| {
                    let sum: u32 = (0..5)
                        .map(|k| KERNEL[k] * across[near(y, k, h) * w + x][c] as u32)
                        .sum();
                    ((sum + 128) / 256) as u8
                });
            }
        });
        Self { w, h, cell, data }
    }

    /// The colour at a point of the source, between the cells around it.
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let place = |v: f32, n: usize| {
            let v = (v / self.cell as f32 - 0.5).clamp(0.0, (n - 1) as f32);
            let i = v as usize;
            (i, (i + 1).min(n - 1), v - i as f32)
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (place(x, self.w), place(y, self.h));
        let [a, b, c, d] =
            [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| self.data[y * self.w + x]);
        std::array::from_fn(|i| {
            let top = a[i] as f32 * (1.0 - fx) + b[i] as f32 * fx;
            let bottom = c[i] as f32 * (1.0 - fx) + d[i] as f32 * fx;
            top * (1.0 - fy) + bottom * fy
        })
    }
}

impl Calm {
    /// The colour of a click: the mean of a few pixels around it, so it is
    /// the surface's, not one grain's of its noise.
    fn around(&self, x: f32, y: f32) -> [f32; 3] {
        let reach = (self.w.max(self.h) / 1200).max(1) as i32;
        let (mut sum, mut n) = ([0f32; 3], 0f32);
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let step = |v: f32, d: i32| v + d as f32 * self.cell as f32;
                let p = self.at(step(x, dx), step(y, dy));
                (0..3).for_each(|c| sum[c] += p[c]);
                n += 1.0;
            }
        }
        sum.map(|v| v / n)
    }
}

/// What a colour or luminance mask reads the photo from.
enum Reading<'a> {
    Pixels(&'a DynamicImage),
    Calm(Calm),
}

impl<'a> Reading<'a> {
    fn of(params: &Value, image: &'a DynamicImage) -> Self {
        if is_steady(params) {
            Self::Calm(Calm::of(image))
        } else {
            Self::Pixels(image)
        }
    }

    /// The colour picked by a click there.
    fn picked(&self, x: u32, y: u32) -> [f32; 3] {
        match self {
            Self::Pixels(_) => self.at(x as f32, y as f32),
            Self::Calm(calm) => calm.around(x as f32 + 0.5, y as f32 + 0.5),
        }
    }

    /// Red, green and blue, 0..255, at a point of the source.
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        match self {
            Self::Pixels(image) => {
                let p = image.get_pixel(x as u32, y as u32);
                [p[0] as f32, p[1] as f32, p[2] as f32]
            }
            Self::Calm(calm) => calm.at(x, y),
        }
    }
}

/// How strongly a pixel `d` away (`color_key_distance`) from a sample is
/// selected at `tolerance`: fully up to half the reach, fading to none at it.
#[inline]
fn key_alpha(d: f32, tolerance: f32) -> f32 {
    let t = 0.05 + (tolerance / 100.0) * 0.85;
    1.0 - ((d - t * 0.5) / (t * 0.5)).clamp(0.0, 1.0)
}

#[inline]
fn hsv_of(p: [u8; 3]) -> (f32, f32, f32) {
    hsv_at(p.map(|v| v as f32))
}

/// `hsv_of`, of a colour between levels.
#[inline]
fn hsv_at(p: [f32; 3]) -> (f32, f32, f32) {
    rgb_to_hsv_f(p[0] / 255.0, p[1] / 255.0, p[2] / 255.0)
}

/// A clicked sample: its colour, and where it is on the source.
#[derive(Clone, Copy, Debug)]
struct ColorRef {
    hsv: (f32, f32, f32),
    at: (u32, u32),
    subtract: bool,
}

#[allow(clippy::too_many_arguments)]
fn generate_color_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&image::DynamicImage>,
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: ParametricMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let warped = warped_image?;
    let source = warped.dimensions();
    // The points were clicked on the photo as it was oriented then.
    let clicked = Orientation::recorded(params_value).to_source(source);

    let extras: ParametricExtras = serde_json::from_value(params_value.clone()).unwrap_or_default();

    // Reference set: swatch band, multi-sample chips, or the classic
    // single click point.
    let swatch = extras
        .swatch_hue
        .map(|h| (h, extras.swatch_width.unwrap_or(45.0)));
    // The wand reads cells of its own.
    let wand = extras.contiguous && swatch.is_none();
    let reading = if wand {
        Reading::Pixels(warped)
    } else {
        Reading::of(params_value, warped)
    };
    let mut refs: Vec<ColorRef> = Vec::new();
    if swatch.is_none() {
        let mut pts: Vec<(f64, f64, bool)> = extras
            .samples
            .iter()
            .map(|p| (p.x, p.y, p.subtract))
            .collect();
        if pts.is_empty() {
            // Classic single-click mode requires a valid click point.
            pts.push((params.target_x, params.target_y, false));
        }
        for (x, y, subtract) in pts {
            if let Some((sx, sy)) = clicked.pixel(x, y, source) {
                refs.push(ColorRef {
                    hsv: hsv_at(reading.picked(sx, sy)),
                    at: (sx, sy),
                    subtract,
                });
            }
        }
        // Subtracting from nothing selects nothing.
        if !refs.iter().any(|r| !r.subtract) {
            return None;
        }
    }

    let map = photo
        .unwrap_or_else(|| Orientation::recorded(params_value))
        .to_source(source);
    let mut mask = if wand {
        wand_bitmap(
            &refs,
            params.tolerance,
            (width, height),
            scale,
            read_from(params_value, crop_offset),
            &map,
            warped,
            wand_options(),
        )
    } else {
        let adds: Vec<(f32, f32, f32)> =
            refs.iter().filter(|r| !r.subtract).map(|r| r.hsv).collect();
        let subs: Vec<(f32, f32, f32)> =
            refs.iter().filter(|r| r.subtract).map(|r| r.hsv).collect();
        mask_from_source(
            width,
            height,
            scale,
            read_from(params_value, crop_offset),
            &map,
            source,
            |x, y| {
                let px = hsv_at(reading.at(x, y));
                let alpha = if let Some((hue, width_deg)) = swatch {
                    // Generic hue-band selection: membership by hue
                    // distance, gated so near-neutrals and near-black
                    // stay out.
                    let band = width_deg * (0.5 + params.tolerance / 60.0);
                    let norm = hue_dist_deg(px.0, hue) / band.max(1.0);
                    let hue_w = 1.0 - ((norm - 0.7) / 0.3).clamp(0.0, 1.0);
                    let sat_w = ((px.1 - 0.10) / 0.20).clamp(0.0, 1.0);
                    let val_w = ((px.2 - 0.04) / 0.06).clamp(0.0, 1.0);
                    hue_w * sat_w * val_w
                } else {
                    let d = adds
                        .iter()
                        .map(|r| color_key_distance(px, *r))
                        .fold(f32::MAX, f32::min);
                    let mut alpha = key_alpha(d, params.tolerance);
                    if alpha > 0.0 && !subs.is_empty() {
                        let d_sub = subs
                            .iter()
                            .map(|r| color_key_distance(px, *r))
                            .fold(f32::MAX, f32::min);
                        // A subtracted colour takes the pixels at least as
                        // near to it as to any added one, so it does not
                        // also thin the colours the selection was made of.
                        let t = 0.05 + (params.tolerance / 100.0) * 0.85;
                        let nearer = (1.0 + (d - d_sub) / (0.5 * t)).clamp(0.0, 1.0);
                        alpha *= 1.0 - key_alpha(d_sub, params.tolerance) * nearer;
                    }
                    alpha
                };
                if alpha > 0.003 {
                    (alpha * 255.0) as u8
                } else {
                    0
                }
            },
        )
    };

    apply_solidify(&mut mask, params.solidify, scale);
    let frame = edge_frame(params_value, source, scale, (width, height));
    apply_matte_clean(&mut mask, params.clean, frame);
    apply_grow_and_feather(&mut mask, params.grow, params.feather, frame.0, frame.1);
    // Hand refinement, as for the clipped selection, has the final say.
    let refine: BrushMaskParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    if !refine.lines.is_empty() {
        apply_brush_lines(&mut mask, &refine.lines, scale, crop_offset);
    }
    Some(mask)
}

// ---------------------------------------------------------------------------
// Magic Wand: the colour selection kept to what is connected to the clicks.
//
// The flood runs on the warped source — the frame the clicks are mapped into
// and every pixel is sampled from — not on the picture being made, so the
// region is the same in a preview of any size, a zoomed-in view, the export
// and a fill (which makes its mask in the source's own frame), and it follows
// the photo through later crops, turns and flips. For speed it runs on a grid
// of small cells of the source (a few source pixels each; cached per picture,
// so moving the tolerance only re-floods). The cells only decide what is
// connected: how much each pixel is selected, and so where the edge falls,
// is the colour key at full resolution, as the colour range draws it.
// ---------------------------------------------------------------------------

/// How the wand floods. The defaults are what the app uses; the harness
/// changes them to measure against a full-resolution flood.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WandOptions {
    /// The flood grid's long edge, in cells (the source's, if smaller).
    pub grid_long: u32,
    /// Channels up to about twice this many cells wide are closed before
    /// flooding, so the wand does not leak through pinholes in an edge.
    pub gap_close: u32,
    /// Antialias the edge with 2x2 samples per pixel when the picture is
    /// smaller than the source.
    pub supersample: bool,
    /// How selected (0..1, by the colour key) a cell must be for the flood
    /// to cross it.
    pub core: f32,
    /// How many cells the selection may then spread into the key's fading
    /// edge.
    pub rim: u32,
    /// The edge stop: cells across which the picture steps by more than
    /// this times (8 + tolerance) levels are not crossed. 0 is off.
    pub edge_k: f32,
}

impl Default for WandOptions {
    fn default() -> Self {
        Self {
            grid_long: 2048,
            gap_close: 1,
            supersample: true,
            core: 0.5,
            rim: 3,
            edge_k: 1.5,
        }
    }
}

static WAND_OVERRIDE: std::sync::Mutex<Option<WandOptions>> = std::sync::Mutex::new(None);

/// For the measuring harness only: flood with other options than the app's.
#[doc(hidden)]
pub fn override_wand_options(options: Option<WandOptions>) {
    *WAND_OVERRIDE.lock().unwrap() = options;
}

fn wand_options() -> WandOptions {
    WAND_OVERRIDE.lock().unwrap().unwrap_or_default()
}

/// The source reduced to cells: each cell's mean colour and its darkest and
/// brightest pixel. The extremes let a hairline that is out of tolerance
/// (a wire, a roof edge) stop the flood although it barely moves the mean.
struct WandGrid {
    w: usize,
    h: usize,
    cell: u32,
    mean: Vec<[u8; 3]>,
    lo: Vec<[u8; 3]>,
    hi: Vec<[u8; 3]>,
    /// How sharply the picture changes across the cell: the largest
    /// channel difference between the means of opposite neighbours.
    edge: Vec<u8>,
}

type GridRow = (Vec<[u8; 3]>, Vec<[u8; 3]>, Vec<[u8; 3]>);

impl WandGrid {
    fn build(image: &DynamicImage, grid_long: u32) -> Self {
        let (sw, sh) = image.dimensions();
        let cell = sw.max(sh).div_ceil(grid_long.max(1)).max(1);
        let (w, h) = (sw.div_ceil(cell) as usize, sh.div_ceil(cell) as usize);
        let rows: Vec<GridRow> = (0..h)
            .into_par_iter()
            .map(|gy| {
                let mut mean = Vec::with_capacity(w);
                let mut lo = Vec::with_capacity(w);
                let mut hi = Vec::with_capacity(w);
                let y0 = gy as u32 * cell;
                let y1 = (y0 + cell).min(sh);
                for gx in 0..w {
                    let x0 = gx as u32 * cell;
                    let x1 = (x0 + cell).min(sw);
                    let mut sum = [0u32; 3];
                    let (mut lo_l, mut hi_l) = (u32::MAX, 0u32);
                    let (mut lo_p, mut hi_p) = ([0u8; 3], [0u8; 3]);
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let p = image.get_pixel(x, y);
                            let rgb = [p[0], p[1], p[2]];
                            sum[0] += rgb[0] as u32;
                            sum[1] += rgb[1] as u32;
                            sum[2] += rgb[2] as u32;
                            let l = 299 * rgb[0] as u32 + 587 * rgb[1] as u32 + 114 * rgb[2] as u32;
                            if l < lo_l {
                                lo_l = l;
                                lo_p = rgb;
                            }
                            if l >= hi_l {
                                hi_l = l;
                                hi_p = rgb;
                            }
                        }
                    }
                    let n = ((x1 - x0) * (y1 - y0)).max(1);
                    mean.push([
                        ((sum[0] + n / 2) / n) as u8,
                        ((sum[1] + n / 2) / n) as u8,
                        ((sum[2] + n / 2) / n) as u8,
                    ]);
                    lo.push(lo_p);
                    hi.push(hi_p);
                }
                (mean, lo, hi)
            })
            .collect();
        let mut grid = Self {
            w,
            h,
            cell,
            mean: Vec::with_capacity(w * h),
            lo: Vec::with_capacity(w * h),
            hi: Vec::with_capacity(w * h),
            edge: Vec::new(),
        };
        for (mean, lo, hi) in rows {
            grid.mean.extend(mean);
            grid.lo.extend(lo);
            grid.hi.extend(hi);
        }
        let mut edge = vec![0u8; w * h];
        edge.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let at = |dx: isize, dy: isize| {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    grid.mean[yy * w + xx]
                };
                let mut most = 0u8;
                for (dx, dy) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                    let (a, b) = (at(dx, dy), at(-dx, -dy));
                    for c in 0..3 {
                        most = most.max(a[c].abs_diff(b[c]));
                    }
                }
                *out = most;
            }
        });
        grid.edge = edge;
        grid
    }

    /// The cell a source pixel is in.
    fn cell_of(&self, at: (u32, u32)) -> (usize, usize) {
        (
            ((at.0 / self.cell) as usize).min(self.w - 1),
            ((at.1 / self.cell) as usize).min(self.h - 1),
        )
    }

    /// Cells the flood may cross for this sample (first): the mean selected
    /// at least `core`, and no pixel of the cell beyond the tolerance;
    /// (second) the cells the key selects at all, off edges, which the rim
    /// may spread into; and (third) the cells whose mean is selected as
    /// much as the flood needs, edge or not.
    fn passable(
        &self,
        r: (f32, f32, f32),
        tolerance: f32,
        options: &WandOptions,
    ) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
        let n = self.w * self.h;
        // The edge stop: a step this sharp is an edge, not shading, however
        // close the colours either side are. Looser as the tolerance is.
        let stop = if options.edge_k > 0.0 {
            (options.edge_k * (8.0 + tolerance)).min(255.0) as u8
        } else {
            255
        };
        let mut pass = vec![false; n];
        let mut soft = vec![false; n];
        let mut keyed = vec![false; n];
        pass.par_chunks_mut(self.w)
            .zip(soft.par_chunks_mut(self.w))
            .zip(keyed.par_chunks_mut(self.w))
            .enumerate()
            .for_each(|(gy, ((row, soft_row), keyed_row))| {
                for (gx, ((out, soft_out), keyed_out)) in row
                    .iter_mut()
                    .zip(soft_row.iter_mut())
                    .zip(keyed_row.iter_mut())
                    .enumerate()
                {
                    let i = gy * self.w + gx;
                    let a = |p: [u8; 3]| key_alpha(color_key_distance(hsv_of(p), r), tolerance);
                    let mean = a(self.mean[i]);
                    let smooth = self.edge[i] <= stop;
                    *soft_out = smooth && mean > 0.0;
                    *keyed_out = mean >= options.core;
                    *out = smooth && *keyed_out && a(self.lo[i]) > 0.0 && a(self.hi[i]) > 0.0;
                }
            });
        (pass, soft, keyed)
    }
}

/// Erosion (`grow` false) or dilation (true) of a cell set, `steps` times,
/// alternating the 3x3 square with the 4-neighbour cross so repeated steps
/// grow round, not square; with `within`, a dilation adds only cells of it.
fn morph_cells(
    set: &[bool],
    (w, h): (usize, usize),
    grow: bool,
    steps: u32,
    within: Option<&[bool]>,
) -> Vec<bool> {
    let mut cur = set.to_vec();
    for step in 0..steps {
        let prev = cur;
        let cross = step % 2 == 1;
        let mut next = vec![false; w * h];
        next.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let mut v = !grow;
                'n: for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        if cross && yy != y && xx != x {
                            continue;
                        }
                        if prev[yy * w + xx] == grow {
                            v = grow;
                            break 'n;
                        }
                    }
                }
                if let Some(within) = within {
                    v = v && (within[y * w + x] || prev[y * w + x]);
                }
                *out = v;
            }
        });
        cur = next;
    }
    cur
}

/// 8-connected flood of `pass` from `seed`, into `region`.
fn flood_cells(pass: &[bool], (w, h): (usize, usize), seed: (usize, usize), region: &mut [bool]) {
    let start = seed.1 * w + seed.0;
    if !pass[start] || region[start] {
        return;
    }
    let mut stack = vec![start];
    region[start] = true;
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let j = yy * w + xx;
                if pass[j] && !region[j] {
                    region[j] = true;
                    stack.push(j);
                }
            }
        }
    }
}

/// The nearest cell of `set` to `at`, within a few cells.
fn nearest_cell(
    set: &[bool],
    (w, h): (usize, usize),
    at: (usize, usize),
) -> Option<(usize, usize)> {
    const REACH: isize = 3;
    let mut best: Option<((usize, usize), isize)> = None;
    for dy in -REACH..=REACH {
        for dx in -REACH..=REACH {
            let (x, y) = (at.0 as isize + dx, at.1 as isize + dy);
            if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
                continue;
            }
            let d = dx * dx + dy * dy;
            if set[y as usize * w + x as usize] && best.is_none_or(|(_, bd)| d < bd) {
                best = Some(((x as usize, y as usize), d));
            }
        }
    }
    best.map(|(c, _)| c)
}

/// The cells connected to each sample in `refs`, each flooded with its own
/// colour, widened by a cell so the full-resolution key, not the grid, draws
/// the edge. 0 or 255 per cell.
fn wand_region(
    grid: &WandGrid,
    refs: &[&ColorRef],
    tolerance: f32,
    options: WandOptions,
) -> Vec<u8> {
    let size = (grid.w, grid.h);
    let mut region = vec![false; grid.w * grid.h];
    for r in refs {
        let (pass, soft, keyed) = grid.passable(r.hsv, tolerance, &options);
        let seed = grid.cell_of(r.at);
        let mut own = vec![false; grid.w * grid.h];
        if options.gap_close > 0 {
            // Opening by reconstruction: flood what is left once channels
            // narrower than the gap closing are closed, then win back the rim
            // the closing took, but no further.
            let core = morph_cells(&pass, size, false, options.gap_close, None);
            if let Some(start) = nearest_cell(&core, size, seed) {
                flood_cells(&core, size, start, &mut own);
                own = morph_cells(&own, size, true, options.gap_close + 1, Some(&pass));
            }
        }
        if !own.iter().any(|v| *v) {
            // A click on a thin feature: flood without closing gaps, or
            // failing that, keep the clicked cell.
            if let Some(start) = nearest_cell(&pass, size, seed) {
                flood_cells(&pass, size, start, &mut own);
            } else {
                own[seed.1 * grid.w + seed.0] = true;
            }
        }
        // The fading rim of the key around the flooded core, a few cells
        // at most, so a soft gradient is not cut off while a trail of
        // half-matching pixels cannot carry the selection on.
        if options.rim > 0 {
            own = morph_cells(&own, size, true, options.rim, Some(&soft));
        }
        // The cells on the edge that stopped the flood belong to the region
        // as far as their colour does: the key, per pixel, finds the edge.
        own = morph_cells(&own, size, true, 1, Some(&keyed));
        for (dst, src) in region.iter_mut().zip(own) {
            *dst |= src;
        }
    }
    // Softened over a cell or two, so where connectivity rather than
    // colour ends the selection (across a matching area) it fades instead
    // of stepping along the grid.
    let widened = morph_cells(&region, size, true, 1, None);
    let mut soft: Vec<f32> = widened.iter().map(|v| if *v { 1.0 } else { 0.0 }).collect();
    for _ in 0..2 {
        soft = box_blur_cells(&soft, size);
    }
    // Inside the region itself, fully connected.
    soft.into_iter()
        .zip(region)
        .map(|(v, inside)| {
            if inside {
                255
            } else {
                (v * 255.0).round().clamp(0.0, 255.0) as u8
            }
        })
        .collect()
}

/// 3x3 box blur of a cell map.
fn box_blur_cells(map: &[f32], (w, h): (usize, usize)) -> Vec<f32> {
    let mut across = vec![0.0f32; w * h];
    across.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let l = map[y * w + x.saturating_sub(1)];
            let r = map[y * w + (x + 1).min(w - 1)];
            *out = (l + map[y * w + x] + r) / 3.0;
        }
    });
    let mut down = vec![0.0f32; w * h];
    down.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let u = across[y.saturating_sub(1) * w + x];
            let d = across[(y + 1).min(h - 1) * w + x];
            *out = (u + across[y * w + x] + d) / 3.0;
        }
    });
    down
}

/// Bilinear read of a cell map at a source position, 0..1.
#[inline]
fn sample_cells(cells: &[u8], grid: &WandGrid, sx: f32, sy: f32) -> f32 {
    let gx = (sx / grid.cell as f32 - 0.5).clamp(0.0, (grid.w - 1) as f32);
    let gy = (sy / grid.cell as f32 - 0.5).clamp(0.0, (grid.h - 1) as f32);
    let (x0, y0) = (gx as usize, gy as usize);
    let (x1, y1) = ((x0 + 1).min(grid.w - 1), (y0 + 1).min(grid.h - 1));
    let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
    let at = |x: usize, y: usize| cells[y * grid.w + x] as f32;
    let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
    let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
    (top * (1.0 - fy) + bottom * fy) / 255.0
}

/// The Magic Wand selection, before the matte filters.
#[allow(clippy::too_many_arguments)]
fn wand_bitmap(
    refs: &[ColorRef],
    tolerance: f32,
    (width, height): (u32, u32),
    scale: f32,
    crop_offset: (f32, f32),
    map: &SourceMap,
    warped: &DynamicImage,
    options: WandOptions,
) -> GrayImage {
    let source = warped.dimensions();
    // Built each time (it takes a small part of the flood's time): a cache
    // keyed on the picture could not tell a picture apart from the same one
    // with a fill composited in, so would flood the old pixels.
    let grid = WandGrid::build(warped, options.grid_long);
    let adds: Vec<&ColorRef> = refs.iter().filter(|r| !r.subtract).collect();
    let subs: Vec<&ColorRef> = refs.iter().filter(|r| r.subtract).collect();
    let add_cells = wand_region(&grid, &adds, tolerance, options);
    let sub_cells = (!subs.is_empty()).then(|| wand_region(&grid, &subs, tolerance, options));

    let inv_scale = 1.0 / scale;
    // Several samples per pixel when a pixel covers several of the source's,
    // centred where the colour range samples, so the edge is antialiased.
    let offsets: &[(f32, f32)] = if options.supersample && scale < 0.75 {
        &[(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)]
    } else {
        &[(0.0, 0.0)]
    };
    let mut mask = GrayImage::new(width, height);
    if width == 0 || height == 0 {
        return mask;
    }
    mask.par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y_out, row)| {
            for (x_out, out) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                // Average over the samples that land on the photo, so the
                // first row and column aren't dimmed by offsets that fall
                // off its edge.
                let mut on_source = 0u32;
                for (dx, dy) in offsets {
                    let (sx, sy) = map.map(
                        (x_out as f32 + dx + crop_offset.0) * inv_scale,
                        (y_out as f32 + dy + crop_offset.1) * inv_scale,
                    );
                    if sx < 0.0 || sy < 0.0 || sx >= source.0 as f32 || sy >= source.1 as f32 {
                        continue;
                    }
                    on_source += 1;
                    let connected = sample_cells(&add_cells, &grid, sx, sy);
                    if connected <= 0.0 {
                        continue;
                    }
                    let p = warped.get_pixel(sx as u32, sy as u32);
                    let px = hsv_of([p[0], p[1], p[2]]);
                    let mut a = adds
                        .iter()
                        .map(|r| key_alpha(color_key_distance(px, r.hsv), tolerance))
                        .fold(0.0f32, f32::max)
                        * connected;
                    if a > 0.0
                        && let Some(sub_cells) = &sub_cells
                    {
                        let taken = sample_cells(sub_cells, &grid, sx, sy);
                        if taken > 0.0 {
                            let s = subs
                                .iter()
                                .map(|r| key_alpha(color_key_distance(px, r.hsv), tolerance))
                                .fold(0.0f32, f32::max);
                            a *= 1.0 - s * taken;
                        }
                    }
                    sum += a;
                }
                if on_source == 0 {
                    continue;
                }
                let alpha = sum / on_source as f32;
                if alpha > 0.003 {
                    *out = (alpha * 255.0) as u8;
                }
            }
        });
    mask
}

/// Selects clipped pixels: fully blown whites (all channels above the white
/// threshold) and/or crushed blacks (all channels below the black
/// threshold), with soft 3%-wide edges. Made for AI reconstruction of
/// blown/crushed regions — correctly exposed pixels stay unselected.
#[allow(clippy::too_many_arguments)]
fn generate_clipped_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&image::DynamicImage>,
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: ParametricMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let extras: ClippedExtras = serde_json::from_value(params_value.clone()).unwrap_or_default();
    let warped = warped_image?;
    let source = warped.dimensions();

    // Slider extremes disable a side: white at 100 = whites off,
    // black at 0 = blacks off — giving white-only / black-only / both.
    let white_t = extras
        .white_threshold
        .filter(|t| *t < 99.5)
        .map(|t| (t / 100.0).clamp(0.5, 1.0));
    let black_t = extras
        .black_threshold
        .filter(|t| *t > 0.5)
        .map(|t| (t / 100.0).clamp(0.0, 0.5));
    let refine: BrushMaskParameters =
        serde_json::from_value(params_value.clone()).unwrap_or_default();
    if white_t.is_none() && black_t.is_none() && refine.lines.is_empty() {
        return None;
    }

    let map = photo
        .unwrap_or_else(|| Orientation::recorded(params_value))
        .to_source(source);
    let mut mask = mask_from_source(
        width,
        height,
        scale,
        read_from(params_value, crop_offset),
        &map,
        source,
        |x, y| {
            let p = warped.get_pixel(x as u32, y as u32);
            let r = p[0] as f32 / 255.0;
            let g = p[1] as f32 / 255.0;
            let b = p[2] as f32 / 255.0;
            let min_c = r.min(g).min(b);
            let max_c = r.max(g).max(b);
            let mut alpha = 0.0f32;
            if let Some(t) = white_t {
                alpha = alpha.max(((min_c - (t - 0.03)) / 0.03).clamp(0.0, 1.0));
            }
            if let Some(t) = black_t {
                alpha = alpha.max((((t + 0.03) - max_c) / 0.03).clamp(0.0, 1.0));
            }
            if alpha > 0.003 {
                (alpha * 255.0) as u8
            } else {
                0
            }
        },
    );

    apply_solidify(&mut mask, params.solidify, scale);
    let frame = edge_frame(params_value, source, scale, (width, height));
    apply_matte_clean(&mut mask, params.clean, frame);
    apply_grow_and_feather(&mut mask, params.grow, params.feather, frame.0, frame.1);

    // Refine strokes run LAST — after thresholds, clean, grow, feather — so
    // a hand-erased region stays erased when the sliders move, and painted
    // additions aren't eaten by clean.
    if !refine.lines.is_empty() {
        apply_brush_lines(&mut mask, &refine.lines, scale, crop_offset);
    }

    Some(mask)
}

#[allow(clippy::too_many_arguments)]
fn generate_luminance_bitmap(
    params_value: &Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&image::DynamicImage>,
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    let params: ParametricMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
    let warped = warped_image?;
    let source = warped.dimensions();

    // The point was clicked on the photo as it was oriented then.
    let (target_x, target_y) = Orientation::recorded(params_value)
        .to_source(source)
        .pixel(params.target_x, params.target_y, source)?;
    let reading = Reading::of(params_value, warped);
    let luma_of = |p: [f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    let ref_luma = luma_of(reading.picked(target_x, target_y));

    let tolerance_val = (params.tolerance * 2.55).max(1.0);
    let map = photo
        .unwrap_or_else(|| Orientation::recorded(params_value))
        .to_source(source);
    let mut mask = mask_from_source(
        width,
        height,
        scale,
        read_from(params_value, crop_offset),
        &map,
        source,
        |x, y| {
            let dist = (luma_of(reading.at(x, y)) - ref_luma).abs();
            if dist <= tolerance_val {
                ((1.0 - dist / tolerance_val) * 255.0) as u8
            } else {
                0
            }
        },
    );

    apply_solidify(&mut mask, params.solidify, scale);
    let frame = edge_frame(params_value, source, scale, (width, height));
    apply_matte_clean(&mut mask, params.clean, frame);
    apply_grow_and_feather(&mut mask, params.grow, params.feather, frame.0, frame.1);
    Some(mask)
}

fn generate_all_bitmap(width: u32, height: u32) -> GrayImage {
    GrayImage::from_pixel(width, height, Luma([255]))
}

#[allow(clippy::too_many_arguments)]
fn generate_sub_mask_bitmap(
    sub_mask: &SubMask,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&DynamicImage>,
    photo: Option<Orientation>,
) -> Option<GrayImage> {
    if !sub_mask.visible {
        return None;
    }

    match sub_mask.mask_type.as_str() {
        "radial" => Some(generate_radial_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
        )),
        "linear" => Some(generate_linear_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
        )),
        "brush" => Some(generate_brush_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
        )),
        "flow" => Some(generate_flow_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
        )),
        "clipped" => generate_clipped_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            warped_image,
            photo,
        ),
        "color" => generate_color_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            warped_image,
            photo,
        ),
        "luminance" => generate_luminance_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            warped_image,
            photo,
        ),
        "ai-subject" => generate_ai_subject_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            photo,
        ),
        // AI Paint: before SAM returns (or if it fails) the raw strokes
        // render as a brush mask, so painting has live visual feedback.
        "ai-paint" => {
            let has_result = sub_mask
                .parameters
                .get("maskDataBase64")
                .and_then(|v| v.as_str())
                .map(|s| !s.is_empty())
                .unwrap_or(false);
            if has_result {
                generate_ai_subject_bitmap(
                    &sub_mask.parameters,
                    width,
                    height,
                    scale,
                    crop_offset,
                    photo,
                )
            } else {
                Some(generate_brush_bitmap(
                    &sub_mask.parameters,
                    width,
                    height,
                    scale,
                    crop_offset,
                ))
            }
        }
        "ai-foreground" => generate_ai_foreground_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            photo,
        ),
        "ai-sky" => generate_ai_sky_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            photo,
        ),
        "ai-depth" => generate_ai_depth_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            photo,
        ),
        "quick-eraser" => generate_ai_subject_bitmap(
            &sub_mask.parameters,
            width,
            height,
            scale,
            crop_offset,
            photo,
        ),
        "all" => Some(generate_all_bitmap(width, height)),
        _ => None,
    }
}

/// A mask's bitmap, each component placed with the orientation it carries:
/// for pictures in the source's own frame (fills, patches), where callers
/// set that orientation themselves.
pub fn generate_mask_bitmap(
    mask_def: &MaskDefinition,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&DynamicImage>,
) -> Option<GrayImage> {
    compose_mask_bitmap(
        mask_def,
        width,
        height,
        scale,
        crop_offset,
        warped_image,
        None,
        None,
    )
}

/// A mask's bitmap on the photo as it is shown — cropped, and oriented as
/// `photo`, the photo's current orientation — whatever orientation the mask
/// was made under. What the editor's overlay and every render use.
/// `photo_size`: the whole photo's, at full size.
#[allow(clippy::too_many_arguments)]
pub fn generate_photo_mask_bitmap(
    mask_def: &MaskDefinition,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&DynamicImage>,
    photo: Orientation,
    photo_size: Option<(u32, u32)>,
) -> Option<GrayImage> {
    compose_mask_bitmap(
        mask_def,
        width,
        height,
        scale,
        crop_offset,
        warped_image,
        Some(photo),
        photo_size,
    )
}

#[allow(clippy::too_many_arguments)]
fn compose_mask_bitmap(
    mask_def: &MaskDefinition,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&DynamicImage>,
    photo: Option<Orientation>,
    photo_size: Option<(u32, u32)>,
) -> Option<GrayImage> {
    if !mask_def.visible || mask_def.sub_masks.is_empty() {
        return None;
    }

    // Grow and Feather look past a crop's edge at the rest of the mask: made
    // with that much of the photo round it, and cut back after.
    if let Some((pw, ph)) = photo_size.filter(|_| mask_def.is_steady())
        && (mask_def.grow != 0.0 || mask_def.feather != 0.0)
    {
        let turned = photo.is_some_and(|p| p.orientation_steps % 2 == 1);
        let (pw, ph) = if turned { (ph, pw) } else { (pw, ph) };
        // At most 3% of the short side: Grow's furthest, and beyond Feather's
        // two sigmas.
        let margin = (pw.min(ph) as f32 * scale * 0.032).ceil() as u32 + 2;
        let before = |offset: f32| margin.min(offset.max(0.0) as u32);
        let after = |full: u32, offset: f32, size: u32| {
            margin.min((full as f32 * scale - offset - size as f32).max(0.0) as u32)
        };
        let (left, top) = (before(crop_offset.0), before(crop_offset.1));
        let right = after(pw, crop_offset.0, width);
        let bottom = after(ph, crop_offset.1, height);
        if left + top + right + bottom > 0 {
            let whole = compose_in_frame(
                mask_def,
                width + left + right,
                height + top + bottom,
                scale,
                (crop_offset.0 - left as f32, crop_offset.1 - top as f32),
                warped_image,
                photo,
                photo_size,
            );
            return Some(image::imageops::crop_imm(&whole, left, top, width, height).to_image());
        }
    }
    Some(compose_in_frame(
        mask_def,
        width,
        height,
        scale,
        crop_offset,
        warped_image,
        photo,
        photo_size,
    ))
}

/// `compose_mask_bitmap` of just the frame given.
#[allow(clippy::too_many_arguments)]
fn compose_in_frame(
    mask_def: &MaskDefinition,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    warped_image: Option<&DynamicImage>,
    photo: Option<Orientation>,
    photo_size: Option<(u32, u32)>,
) -> GrayImage {
    let mut final_mask = GrayImage::new(width, height);

    for sub_mask in &mask_def.sub_masks {
        if let Some(mut sub_bitmap) = generate_sub_mask_bitmap(
            sub_mask,
            width,
            height,
            scale,
            crop_offset,
            warped_image,
            photo,
        ) {
            if sub_mask.invert {
                sub_bitmap.par_iter_mut().for_each(|p| *p = 255 - *p);
            }

            let opacity_multiplier = (sub_mask.opacity / 100.0).clamp(0.0, 1.0);
            if opacity_multiplier < 1.0 {
                sub_bitmap
                    .par_iter_mut()
                    .for_each(|p| *p = (*p as f32 * opacity_multiplier) as u8);
            }

            let both = final_mask.par_iter_mut().zip(sub_bitmap.par_iter());
            match sub_mask.mode {
                SubMaskMode::Additive => both.for_each(|(p, sub)| *p = (*p).max(*sub)),
                SubMaskMode::Subtractive => both.for_each(|(p, sub)| *p = p.saturating_sub(*sub)),
                SubMaskMode::Intersect => {
                    for (x, y, pixel) in final_mask.enumerate_pixels_mut() {
                        let sub_pixel = sub_bitmap.get_pixel(x, y);
                        pixel[0] = pixel[0].min(sub_pixel[0]);
                    }
                }
            }
        }
    }

    if mask_def.grow != 0.0 || mask_def.feather != 0.0 {
        // Container-level honing works on whole objects, so it gets 3x the
        // per-component range to be visibly effective. Sized by the photo,
        // as the components' own are (`edge_frame`).
        let (width, height) = match photo_size {
            Some((w, h)) if mask_def.is_steady() => {
                let at = |v: u32| ((v as f32 * scale).round() as u32).max(1);
                (at(w), at(h))
            }
            _ => (width, height),
        };
        apply_grow_and_feather(
            &mut final_mask,
            mask_def.grow * 3.0,
            mask_def.feather * 3.0,
            width,
            height,
        );
    }

    if mask_def.invert {
        for pixel in final_mask.pixels_mut() {
            pixel[0] = 255 - pixel[0];
        }
    }

    let opacity_multiplier = (mask_def.opacity / 100.0).clamp(0.0, 1.0);
    if opacity_multiplier < 1.0 {
        for pixel in final_mask.pixels_mut() {
            pixel[0] = (pixel[0] as f32 * opacity_multiplier) as u8;
        }
    }

    final_mask
}

#[allow(clippy::too_many_arguments)]
#[tauri::command(async)]
pub fn generate_mask_overlay(
    path: Option<String>,
    mut mask_def: serde_json::Value,
    width: u32,
    height: u32,
    scale: f32,
    crop_offset: (f32, f32),
    mut js_adjustments: Option<serde_json::Value>,
    matte: Option<bool>,
    photo_size: Option<(u32, u32)>,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    if let Some(ref mut adj) = js_adjustments {
        crate::adjustment_utils::hydrate_adjustments(&state, adj);
    }

    if let Some(sub_masks) = mask_def.get_mut("subMasks").and_then(|v| v.as_array_mut()) {
        let mut cache = state.patch_cache.lock().unwrap();
        crate::adjustment_utils::hydrate_sub_masks(sub_masks, &mut cache);
    }

    let parsed_mask_def: MaskDefinition = serde_json::from_value(mask_def)
        .map_err(|e| format!("Failed to parse hydrated mask_def: {}", e))?;

    let scaled_crop_offset = (crop_offset.0 * scale, crop_offset.1 * scale);

    let warped_image = js_adjustments.as_ref().and_then(|adj| {
        let masks = std::slice::from_ref(&parsed_mask_def);
        picture_for_masks(&state, path.as_deref(), adj, masks)
    });

    // Placed on the photo as it is oriented now; without the photo's
    // adjustments, as the mask itself recorded.
    let photo = js_adjustments.as_ref().map(Orientation::of_photo);
    if let Some(gray_mask) = compose_mask_bitmap(
        &parsed_mask_def,
        width,
        height,
        scale,
        scaled_crop_offset,
        warped_image.as_deref(),
        photo,
        photo_size,
    ) {
        let mut rgba_mask = RgbaImage::new(width, height);
        if matte.unwrap_or(false) {
            // B/W matte view: exactly what the key selects, opaque.
            for (x, y, pixel) in gray_mask.enumerate_pixels() {
                let v = pixel[0];
                rgba_mask.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        } else {
            for (x, y, pixel) in gray_mask.enumerate_pixels() {
                let intensity = pixel[0];
                let alpha = (intensity as f32 * 0.5) as u8;
                rgba_mask.put_pixel(x, y, Rgba([255, 0, 0, alpha]));
            }
        }

        let mut buf = Cursor::new(Vec::new());
        rgba_mask
            .write_to(&mut buf, ImageFormat::Png)
            .map_err(|e| e.to_string())?;

        let base64_str = general_purpose::STANDARD.encode(buf.get_ref());
        let data_url = format!("data:image/png;base64,{}", base64_str);

        Ok(data_url)
    } else {
        Ok("".to_string())
    }
}

/// The picture these masks select from, if any does: the one the render of
/// `path` with these adjustments uses. Without the settings a render has (a
/// caller that sends only the geometry) or a GPU, the decoded photo, warped.
pub fn picture_for_masks(
    state: &tauri::State<AppState>,
    path: Option<&str>,
    adjustments: &Value,
    masks: &[MaskDefinition],
) -> Option<Arc<DynamicImage>> {
    if !masks.iter().any(|m| m.requires_warped_image()) {
        return None;
    }
    let context = state.gpu_context.lock().unwrap().clone();
    if let (Some(path), Some(context)) = (path, context)
        && adjustments.get("processVersion").is_some()
    {
        match crate::color_engine::application::picture_for_masks(
            &context,
            state,
            path,
            adjustments,
        ) {
            Ok(picture) => return Some(picture),
            Err(e) => log::warn!("Mask picture: {e:#}"),
        }
    }
    resolve_warped_image_for_masks(state, adjustments, masks)
}

/// `picture_for_masks` for a fill: without the fills, its own among them.
pub fn picture_for_fill(
    state: &tauri::State<AppState>,
    path: &str,
    adjustments: &Value,
    mask: &MaskDefinition,
) -> Option<Arc<DynamicImage>> {
    if !mask.requires_warped_image() {
        return None;
    }
    let mut unfilled = adjustments.clone();
    unfilled["aiPatches"] = serde_json::json!([]);
    picture_for_masks(state, Some(path), &unfilled, std::slice::from_ref(mask))
}

pub fn resolve_warped_image_for_masks(
    state: &tauri::State<AppState>,
    adjustments: &serde_json::Value,
    masks: &[MaskDefinition],
) -> Option<Arc<DynamicImage>> {
    if masks.iter().any(|m| m.requires_warped_image()) {
        get_cached_full_warped_image(state, adjustments).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod color_select_tests {
    use super::*;

    #[test]
    fn same_hue_across_shading_beats_different_hue() {
        // A red jacket in sun vs shade (same hue, very different lightness)
        // must be CLOSER than red vs orange at identical lightness.
        let red_sun = rgb_to_hsv_f(0.85, 0.15, 0.12);
        let red_shade = rgb_to_hsv_f(0.35, 0.06, 0.05);
        let orange_sun = rgb_to_hsv_f(0.85, 0.5, 0.1);

        let same_object = color_key_distance(red_shade, red_sun);
        let different_color = color_key_distance(orange_sun, red_sun);
        assert!(
            same_object < different_color,
            "shading ({same_object:.3}) must matter less than hue ({different_color:.3})"
        );
    }

    #[test]
    fn neutrals_do_not_match_saturated_refs() {
        let gray = rgb_to_hsv_f(0.5, 0.5, 0.5);
        let red = rgb_to_hsv_f(0.8, 0.2, 0.2);
        let d = color_key_distance(gray, red);
        assert!(d > 0.3, "gray should stay far from a red key (d={d:.3})");
    }

    /// A near-white reference ("super light but not white") must select by
    /// brightness, not by its meaningless hue: same-tone pixels beat pure
    /// white, mid-gray, and pale-but-saturated pixels.
    #[test]
    fn near_white_ref_selects_by_brightness() {
        let light_ref = rgb_to_hsv_f(0.92, 0.91, 0.90);
        let same_tone = color_key_distance(rgb_to_hsv_f(0.90, 0.90, 0.89), light_ref);
        let white = color_key_distance(rgb_to_hsv_f(1.0, 1.0, 1.0), light_ref);
        let mid_gray = color_key_distance(rgb_to_hsv_f(0.55, 0.55, 0.55), light_ref);
        let pale_pink = color_key_distance(rgb_to_hsv_f(0.95, 0.72, 0.72), light_ref);
        assert!(
            same_tone < white,
            "same tone ({same_tone:.3}) must beat white ({white:.3})"
        );
        assert!(
            same_tone < mid_gray,
            "same tone must beat mid-gray ({mid_gray:.3})"
        );
        assert!(
            same_tone < pale_pink,
            "same tone must beat pale saturated ({pale_pink:.3})"
        );
        assert!(
            mid_gray > 0.3,
            "mid-gray must fall outside a light-tone key"
        );
    }

    #[test]
    fn hue_distance_wraps() {
        assert!((hue_dist_deg(350.0, 10.0) - 20.0).abs() < 1e-4);
    }

    /// Solidify must merge a speckle field into one filled region — the
    /// shape a washed-out area's color key SHOULD have — so the fill
    /// router sends it to reconstruct-grade diffusion instead of treating
    /// it as lace.
    #[test]
    fn solidify_merges_speckle_into_a_region() {
        let mut mask = GrayImage::new(200, 200);
        // 3px dots every 10px across a 100x100 area.
        for gy in 0..10 {
            for gx in 0..10 {
                let (bx, by) = (50 + gx * 10, 50 + gy * 10);
                for y in by..by + 3 {
                    for x in bx..bx + 3 {
                        mask.put_pixel(x, y, Luma([255]));
                    }
                }
            }
        }
        let before: u32 = mask.pixels().map(|p| (p[0] > 127) as u32).sum();
        apply_solidify(&mut mask, 50.0, 1.0);
        let after: u32 = mask.pixels().map(|p| (p[0] > 127) as u32).sum();
        assert!(
            after > before * 5,
            "speckle must fill into a region ({before} -> {after})"
        );
        // The interior gap between dots must now be selected.
        assert!(mask.get_pixel(55, 55)[0] > 127, "inter-dot gap filled");
        // Far corners stay empty — close must not flood the frame.
        assert!(mask.get_pixel(5, 5)[0] < 32, "background untouched");
    }

    /// Refine strokes must have final say over the threshold selection:
    /// an eraser stroke clears clipped pixels, a brush stroke adds
    /// unclipped ones, and untouched clipped pixels stay selected.
    #[test]
    fn clipped_refine_strokes_have_final_say() {
        // Left half pure white (clipped), right half mid-gray.
        let mut img = image::RgbaImage::new(64, 64);
        for (x, _y, p) in img.enumerate_pixels_mut() {
            let v = if x < 32 { 255 } else { 128 };
            *p = image::Rgba([v, v, v, 255]);
        }
        let warped = image::DynamicImage::ImageRgba8(img);

        let line = |tool: &str, x: f64| {
            serde_json::json!({
                "tool": tool,
                "brushSize": 12.0,
                "feather": 0.0,
                "points": [ {"x": x, "y": 8.0}, {"x": x, "y": 24.0} ],
            })
        };
        let params = serde_json::json!({
            "whiteThreshold": 98.0,
            "blackThreshold": 0.0,
            "feather": 0.0,
            "grow": 0.0,
            "clean": 0.0,
            // Eraser inside the white half, brush inside the gray half.
            "lines": [ line("eraser", 10.0), line("brush", 50.0) ],
        });

        let mask = generate_clipped_bitmap(&params, 64, 64, 1.0, (0.0, 0.0), Some(&warped), None)
            .expect("mask should generate");

        assert!(mask.get_pixel(10, 16)[0] < 10, "erased white must clear");
        assert!(mask.get_pixel(50, 16)[0] > 200, "painted gray must add");
        assert!(
            mask.get_pixel(10, 55)[0] > 200,
            "untouched white stays selected"
        );
        assert!(
            mask.get_pixel(50, 55)[0] < 10,
            "untouched gray stays unselected"
        );
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use serde_json::json;

    fn geometry(steps: u8, flip_h: bool, flip_v: bool, rotation: f32) -> Value {
        json!({"orientationSteps": steps, "flipHorizontal": flip_h,
            "flipVertical": flip_v, "rotation": rotation})
    }

    fn all_geometries() -> Vec<Value> {
        let mut out = Vec::new();
        for steps in 0..4 {
            for (h, v) in [(false, false), (true, false), (false, true), (true, true)] {
                for rotation in [0.0, 7.0, -12.5] {
                    out.push(geometry(steps, h, v, rotation));
                }
            }
        }
        out
    }

    /// Centre of the bright pixels.
    fn centroid(image: &GrayImage) -> (f32, f32) {
        let (mut sx, mut sy, mut sw) = (0f64, 0f64, 0f64);
        for (x, y, p) in image.enumerate_pixels() {
            let w = p[0] as f64;
            sx += x as f64 * w;
            sy += y as f64 * w;
            sw += w;
        }
        ((sx / sw) as f32, (sy / sw) as f32)
    }

    fn carry(map: &GrayImage, adjustments: &Value) -> GrayImage {
        crate::apply_all_transformations(DynamicImage::ImageLuma8(map.clone()), adjustments)
            .0
            .to_luma8()
    }

    fn iou(a: &GrayImage, b: &GrayImage) -> f64 {
        let (mut both, mut either) = (0u32, 0u32);
        for (p, q) in a.pixels().zip(b.pixels()) {
            both += (p[0] > 127 && q[0] > 127) as u32;
            either += (p[0] > 127 || q[0] > 127) as u32;
        }
        both as f64 / either.max(1) as f64
    }

    /// The mapping is the inverse of what the pipeline does to the picture:
    /// a point of the source carried through every orientation lands where
    /// the map sends it back from.
    #[test]
    fn source_map_inverts_the_pipeline() {
        let size = (90u32, 60u32);
        for adjustments in all_geometries() {
            for dot in [(20u32, 15u32), (70, 44), (45, 30)] {
                let mut marker = GrayImage::new(size.0, size.1);
                for dy in 0..3 {
                    for dx in 0..3 {
                        marker.put_pixel(dot.0 + dx - 1, dot.1 + dy - 1, Luma([255]));
                    }
                }
                let (ux, uy) = centroid(&carry(&marker, &adjustments));
                let (sx, sy) = Orientation::of_photo(&adjustments)
                    .to_source(size)
                    .map(ux, uy);
                assert!(
                    (sx - dot.0 as f32).abs() <= 1.5 && (sy - dot.1 as f32).abs() <= 1.5,
                    "{adjustments}: {dot:?} came back as ({sx:.1}, {sy:.1})"
                );
            }
        }
    }

    /// A noisy photo's colour and luminance masks made now select the same
    /// pixels whatever the crop, a flip or a turn, at the size of a preview;
    /// and noise doesn't speckle them, as it does the ones made before.
    #[test]
    fn steady_masks_hold_through_crops_flips_and_turns() {
        let (w, h) = (240u32, 160u32);
        let mut seed = 7u32;
        let image = DynamicImage::ImageRgba8(RgbaImage::from_fn(w, h, |x, _| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 26) as i32 - 32;
            let base = if x < w / 2 {
                [150, 70, 60]
            } else {
                [70, 90, 150]
            };
            let [r, g, b] = base.map(|v: i32| (v + noise).clamp(0, 255) as u8);
            Rgba([r, g, b, 255])
        }));
        let make = |kind: &str, steady: bool, photo: &Value, crop: (u32, u32, u32, u32)| {
            let params = json!({"targetX": 60.0, "targetY": 80.0, "tolerance": 22.0,
                "feather": 40.0, "grow": 30.0, "clean": 20.0, "steady": steady});
            let photo = Some(Orientation::of_photo(photo));
            let (offset, scale) = ((crop.0 as f32, crop.1 as f32), 0.5);
            let of = match kind {
                "color" => generate_color_bitmap,
                _ => generate_luminance_bitmap,
            };
            of(&params, crop.2, crop.3, scale, offset, Some(&image), photo).unwrap()
        };
        let plain = geometry(0, false, false, 0.0);
        let far = |a: &GrayImage, b: &GrayImage| {
            assert_eq!(a.dimensions(), b.dimensions());
            let sum: u64 = a
                .pixels()
                .zip(b.pixels())
                .map(|(p, q)| p[0].abs_diff(q[0]) as u64)
                .sum();
            sum as f64 / (a.width() * a.height()) as f64
        };
        for kind in ["color", "luminance"] {
            let whole = make(kind, true, &plain, (0, 0, 120, 80));
            let flipped = make(kind, true, &geometry(0, true, false, 0.0), (0, 0, 120, 80));
            assert!(
                far(&image::imageops::flip_horizontal(&whole), &flipped) < 0.1,
                "{kind}"
            );
            let turned = make(kind, true, &geometry(1, false, false, 0.0), (0, 0, 80, 120));
            assert!(
                far(&image::imageops::rotate90(&whole), &turned) < 0.1,
                "{kind}"
            );
            let cut = |m: &GrayImage| image::imageops::crop_imm(m, 38, 24, 40, 30).to_image();
            let cropped = make(kind, true, &plain, (30, 16, 60, 46));
            let inner = image::imageops::crop_imm(&cropped, 8, 8, 40, 30).to_image();
            assert!(
                far(&cut(&whole), &inner) < 0.5,
                "{kind}: {}",
                far(&cut(&whole), &inner)
            );
            let rough = |m: &GrayImage| {
                let inside = image::imageops::crop_imm(m, 8, 8, 40, 60).to_image();
                let mean = inside.pixels().map(|p| p[0] as f64).sum::<f64>() / 2400.0;
                (inside
                    .pixels()
                    .map(|p| (p[0] as f64 - mean).powi(2))
                    .sum::<f64>()
                    / 2400.0)
                    .sqrt()
            };
            let before = make(kind, false, &plain, (0, 0, 120, 80));
            assert!(
                rough(&whole) < rough(&before) * 0.6,
                "{kind}: {} {}",
                rough(&whole),
                rough(&before)
            );
        }
    }

    /// A red square on grey, in the source's frame.
    fn picture() -> (DynamicImage, GrayImage) {
        let (w, h) = (120u32, 80u32);
        let mut image = RgbaImage::from_pixel(w, h, Rgba([110, 120, 115, 255]));
        let mut square = GrayImage::new(w, h);
        for y in 15..40 {
            for x in 70..105 {
                image.put_pixel(x, y, Rgba([220, 30, 25, 255]));
                square.put_pixel(x, y, Luma([255]));
            }
        }
        (DynamicImage::ImageRgba8(image), square)
    }

    fn mask_of(sub: Value) -> MaskDefinition {
        serde_json::from_value(json!({
            "id": "m", "name": "m", "visible": true, "invert": false, "opacity": 100,
            "adjustments": {}, "subMasks": [sub],
        }))
        .unwrap()
    }

    /// Clicked under one orientation, shown under another, cropped and at a
    /// smaller size: the colour and luminance masks select the square, where
    /// the photo now shows it.
    #[test]
    fn clicked_masks_follow_the_photo() {
        let (warped, square) = picture();
        let size = warped.dimensions();
        let made_under = geometry(1, false, true, 5.0);
        // The square's centre, in the frame the click was taken in.
        let clicked = centroid(&carry(&square, &made_under));
        for now in all_geometries() {
            let mut shown = now.clone();
            let (uw, uh) = if now["orientationSteps"].as_u64().unwrap() % 2 == 1 {
                (size.1, size.0)
            } else {
                size
            };
            shown["crop"] =
                json!({"x": 6, "y": 4, "width": uw - 16, "height": uh - 10, "unit": "px"});
            let expected = carry(&square, &shown);
            let (fw, fh) = expected.dimensions();
            for (kind, extra) in [
                (
                    "color",
                    json!({"samples": [{"x": clicked.0, "y": clicked.1}], "tolerance": 20}),
                ),
                ("luminance", json!({"tolerance": 5})),
            ] {
                let mut params = made_under.clone();
                params["targetX"] = json!(clicked.0);
                params["targetY"] = json!(clicked.1);
                for (k, v) in extra.as_object().unwrap() {
                    params[k] = v.clone();
                }
                let def = mask_of(json!({"id": "s", "type": kind, "visible": true,
                    "mode": "additive", "parameters": params}));
                for scale in [1.0f32, 0.5] {
                    let (w, h) = ((fw as f32 * scale) as u32, (fh as f32 * scale) as u32);
                    let mask = generate_photo_mask_bitmap(
                        &def,
                        w,
                        h,
                        scale,
                        (6.0 * scale, 4.0 * scale),
                        Some(&warped),
                        Orientation::of_photo(&now),
                        None,
                    )
                    .expect("a mask");
                    let want = image::imageops::resize(
                        &expected,
                        w,
                        h,
                        image::imageops::FilterType::Triangle,
                    );
                    let overlap = iou(&mask, &want);
                    assert!(overlap > 0.8, "{kind} {now} at {scale}: IoU {overlap:.2}");
                }
            }
        }
    }

    /// An AI matte made under one orientation is placed with the photo's
    /// current one; without it, as the mask recorded.
    #[test]
    fn ai_masks_follow_the_photo() {
        let (_, square) = picture();
        let mut png = Vec::new();
        DynamicImage::ImageLuma8(square.clone())
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let url = format!(
            "data:image/png;base64,{}",
            general_purpose::STANDARD.encode(&png)
        );
        let mut params = geometry(0, false, false, 0.0);
        params["startX"] = json!(0);
        params["startY"] = json!(0);
        params["endX"] = json!(1);
        params["endY"] = json!(1);
        params["maskDataBase64"] = json!(url);
        let def = mask_of(json!({"id": "s", "type": "ai-subject", "visible": true,
            "mode": "additive", "parameters": params}));
        for now in all_geometries() {
            let expected = carry(&square, &now);
            let (w, h) = expected.dimensions();
            let mask = generate_photo_mask_bitmap(
                &def,
                w,
                h,
                1.0,
                (0.0, 0.0),
                None,
                Orientation::of_photo(&now),
                None,
            )
            .unwrap();
            assert!(iou(&mask, &expected) > 0.9, "{now}");
        }
        let recorded = generate_mask_bitmap(&def, 120, 80, 1.0, (0.0, 0.0), None).unwrap();
        assert!(iou(&recorded, &square) > 0.9, "{}", iou(&recorded, &square));
    }

    /// Clean removes the same speckle and keeps the same solid areas at any
    /// size, and at the default preview size exactly as it always has.
    #[test]
    fn matte_clean_scales_with_the_picture() {
        let at = |scale: u32, clean: f32| {
            let (w, h) = (960 * scale, 540 * scale);
            let mut mask = GrayImage::new(w, h);
            let mut fill = |x0: u32, y0: u32, side: u32| {
                for y in y0 * scale..(y0 + side) * scale {
                    for x in x0 * scale..(x0 + side) * scale {
                        mask.put_pixel(x, y, Luma([255]));
                    }
                }
            };
            fill(100, 100, 2);
            fill(300, 200, 40);
            apply_matte_clean(&mut mask, clean, (w, h));
            (
                mask.get_pixel(101 * scale, 101 * scale)[0],
                mask.get_pixel(320 * scale, 220 * scale)[0],
            )
        };
        assert_eq!(matte_reach(1920, 1080), 1.0);
        for clean in [30.0, 100.0] {
            let (speck, solid) = at(2, clean);
            assert!(speck < 40 && solid > 230, "{clean}: {speck} {solid}");
            let (speck_large, solid_large) = at(6, clean);
            assert!(
                speck_large.abs_diff(speck) < 25 && solid_large > 230,
                "{clean}: {speck} vs {speck_large}"
            );
        }
    }
}

#[cfg(test)]
mod wand_tests {
    use super::*;
    use serde_json::json;

    const RED: Rgba<u8> = Rgba([220, 30, 25, 255]);

    /// Two red squares of exactly the same colour on grey: the one clicked
    /// and a decoy.
    fn two_squares() -> (DynamicImage, GrayImage, GrayImage) {
        let (w, h) = (120u32, 80u32);
        let mut image = RgbaImage::from_pixel(w, h, Rgba([110, 120, 115, 255]));
        let mut clicked = GrayImage::new(w, h);
        let mut decoy = GrayImage::new(w, h);
        for y in 15..40 {
            for x in 70..105 {
                image.put_pixel(x, y, RED);
                clicked.put_pixel(x, y, Luma([255]));
            }
        }
        for y in 45..72 {
            for x in 10..42 {
                image.put_pixel(x, y, RED);
                decoy.put_pixel(x, y, Luma([255]));
            }
        }
        (DynamicImage::ImageRgba8(image), clicked, decoy)
    }

    fn def(params: Value) -> MaskDefinition {
        serde_json::from_value(json!({
            "id": "m", "name": "m", "visible": true, "invert": false, "opacity": 100,
            "adjustments": {}, "subMasks": [{"id": "s", "type": "color", "visible": true,
                "mode": "additive", "parameters": params}],
        }))
        .unwrap()
    }

    fn render(params: Value, picture: &DynamicImage) -> GrayImage {
        let (w, h) = picture.dimensions();
        generate_photo_mask_bitmap(
            &def(params),
            w,
            h,
            1.0,
            (0.0, 0.0),
            Some(picture),
            Orientation::default(),
            None,
        )
        .unwrap_or_else(|| GrayImage::new(w, h))
    }

    /// Mean selection inside `region`, 0..1.
    fn inside(mask: &GrayImage, region: &GrayImage) -> f64 {
        let (mut sum, mut n) = (0f64, 0f64);
        for (m, r) in mask.pixels().zip(region.pixels()) {
            if r[0] > 127 {
                sum += m[0] as f64 / 255.0;
                n += 1.0;
            }
        }
        sum / n.max(1.0)
    }

    fn iou(a: &GrayImage, b: &GrayImage) -> f64 {
        let (mut both, mut either) = (0u32, 0u32);
        for (p, q) in a.pixels().zip(b.pixels()) {
            both += (p[0] > 127 && q[0] > 127) as u32;
            either += (p[0] > 127 || q[0] > 127) as u32;
        }
        both as f64 / either.max(1) as f64
    }

    fn sample(x: f64, y: f64, subtract: bool) -> Value {
        json!({"x": x, "y": y, "subtract": subtract})
    }

    /// Contiguous keeps the square that was clicked; the colour range takes
    /// every pixel of that colour.
    #[test]
    fn contiguous_selects_only_the_connected_region() {
        let (picture, clicked, decoy) = two_squares();
        let params = |contiguous: bool| {
            json!({"samples": [sample(85.0, 25.0, false)], "tolerance": 20,
                "feather": 0, "contiguous": contiguous})
        };
        let wand = render(params(true), &picture);
        assert!(
            inside(&wand, &clicked) > 0.95,
            "{}",
            inside(&wand, &clicked)
        );
        assert!(inside(&wand, &decoy) < 0.02, "{}", inside(&wand, &decoy));
        assert!(iou(&wand, &clicked) > 0.9, "{}", iou(&wand, &clicked));
        let range = render(params(false), &picture);
        assert!(inside(&range, &decoy) > 0.95);
        // Shift-click on the decoy adds it.
        let both = render(
            json!({"samples": [sample(85.0, 25.0, false), sample(20.0, 60.0, false)],
                "tolerance": 20, "feather": 0, "contiguous": true}),
            &picture,
        );
        assert!(inside(&both, &decoy) > 0.95 && inside(&both, &clicked) > 0.95);
    }

    /// Option-click takes a region (wand) or a colour (range) away.
    #[test]
    fn subtract_samples_take_away() {
        let (picture, clicked, decoy) = two_squares();
        let wand = render(
            json!({"samples": [sample(85.0, 25.0, false), sample(20.0, 60.0, false),
                    sample(25.0, 58.0, true)],
                "tolerance": 20, "feather": 0, "contiguous": true}),
            &picture,
        );
        assert!(
            inside(&wand, &clicked) > 0.95,
            "{}",
            inside(&wand, &clicked)
        );
        assert!(inside(&wand, &decoy) < 0.02, "{}", inside(&wand, &decoy));

        // The range: red and orange both sampled, then orange taken away.
        let mut image = picture.to_rgba8();
        let mut orange = GrayImage::new(120, 80);
        for (x, y, p) in image.enumerate_pixels_mut() {
            if decoy.get_pixel(x, y)[0] > 0 {
                *p = Rgba([235, 140, 30, 255]);
                orange.put_pixel(x, y, Luma([255]));
            }
        }
        let picture = DynamicImage::ImageRgba8(image);
        let added = json!([sample(85.0, 25.0, false), sample(20.0, 60.0, false)]);
        let range = render(
            json!({"samples": added, "tolerance": 30, "feather": 0}),
            &picture,
        );
        assert!(inside(&range, &orange) > 0.95 && inside(&range, &clicked) > 0.95);
        let mut taken = added.clone();
        taken.as_array_mut().unwrap().push(sample(25.0, 58.0, true));
        let range = render(
            json!({"samples": taken, "tolerance": 30, "feather": 0}),
            &picture,
        );
        assert!(
            inside(&range, &orange) < 0.02,
            "{}",
            inside(&range, &orange)
        );
        assert!(
            inside(&range, &clicked) > 0.95,
            "{}",
            inside(&range, &clicked)
        );
        // Only subtract samples left: nothing is selected.
        let none = render(
            json!({"samples": [sample(25.0, 58.0, true)], "tolerance": 30}),
            &picture,
        );
        assert!(none.pixels().all(|p| p[0] == 0));
    }

    /// A preview-size wand over a field that reaches the frame keeps its
    /// first row and column fully selected (the supersampling offsets that
    /// fall off the photo there used to halve them).
    #[test]
    fn wand_preview_keeps_the_frame_edge() {
        let picture =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(400, 300, Rgba([200, 210, 230, 255])));
        let params = json!({"samples": [sample(200.0, 150.0, false)], "tolerance": 20,
            "feather": 0, "solidify": 0, "clean": 0, "grow": 0, "contiguous": true});
        for scale in [0.5f32, 0.32] {
            let (w, h) = ((400.0 * scale) as u32, (300.0 * scale) as u32);
            let mask = generate_photo_mask_bitmap(
                &def(params.clone()),
                w,
                h,
                scale,
                (0.0, 0.0),
                Some(&picture),
                Orientation::default(),
                None,
            )
            .unwrap();
            let low = mask.pixels().map(|p| p[0]).min().unwrap();
            assert!(low > 250, "scale {scale}: weakest pixel {low}");
        }
    }

    /// A bright field split by a dark line with one opening: a pinhole of a
    /// pixel or two must not carry the selection across; a real opening must.
    #[test]
    fn wand_does_not_leak_through_pinholes() {
        for (w, h) in [(600u32, 200u32), (4800, 400)] {
            for (gap, leaks) in [(1u32, false), (2, false), (w / 10, true)] {
                let mut image = RgbaImage::from_pixel(w, h, Rgba([246, 246, 244, 255]));
                let line = w / 2;
                for y in 0..h {
                    if y >= h / 2 && y < h / 2 + gap {
                        continue;
                    }
                    for x in line..line + 2 {
                        image.put_pixel(x, y, Rgba([60, 64, 70, 255]));
                    }
                }
                let picture = DynamicImage::ImageRgba8(image);
                let mask = render(
                    json!({"samples": [sample(w as f64 / 4.0, h as f64 / 2.0, false)],
                        "tolerance": 20, "feather": 0, "contiguous": true}),
                    &picture,
                );
                // Selection beyond the line, past where a soft edge reaches.
                let mut far = GrayImage::new(w, h);
                for y in 0..h {
                    for x in line + 2 + w / 50..w {
                        far.put_pixel(x, y, Luma([255]));
                    }
                }
                let across = inside(&mask, &far);
                if leaks {
                    assert!(across > 0.9, "{w}: a {gap}px opening carried {across:.3}");
                } else {
                    assert!(across < 0.01, "{w}: a {gap}px pinhole leaked {across:.3}");
                }
            }
        }
    }

    /// Clicked under one orientation, shown cropped under every other: the
    /// wand still takes only the clicked square, where the photo shows it.
    #[test]
    fn wand_follows_the_photo() {
        let (picture, clicked, _) = two_squares();
        let size = picture.dimensions();
        let carry = |map: &GrayImage, adjustments: &Value| {
            crate::apply_all_transformations(DynamicImage::ImageLuma8(map.clone()), adjustments)
                .0
                .to_luma8()
        };
        let centre = |image: &GrayImage| {
            let (mut sx, mut sy, mut sw) = (0f64, 0f64, 0f64);
            for (x, y, p) in image.enumerate_pixels() {
                sx += x as f64 * p[0] as f64;
                sy += y as f64 * p[0] as f64;
                sw += p[0] as f64;
            }
            (sx / sw, sy / sw)
        };
        let made_under = json!({"orientationSteps": 3, "flipHorizontal": true,
            "flipVertical": false, "rotation": -4.0});
        let at = centre(&carry(&clicked, &made_under));
        for steps in 0..4u64 {
            for (fh, fv, rotation) in [(false, false, 0.0), (true, false, 6.0), (false, true, -9.0)]
            {
                let now = json!({"orientationSteps": steps, "flipHorizontal": fh,
                    "flipVertical": fv, "rotation": rotation});
                let (uw, uh) = if steps % 2 == 1 {
                    (size.1, size.0)
                } else {
                    size
                };
                let mut shown = now.clone();
                shown["crop"] =
                    json!({"x": 6, "y": 4, "width": uw - 16, "height": uh - 10, "unit": "px"});
                let expected = carry(&clicked, &shown);
                let (fw, fh_) = expected.dimensions();
                let mut params = made_under.clone();
                params["samples"] = json!([sample(at.0, at.1, false)]);
                params["tolerance"] = json!(20);
                params["feather"] = json!(0);
                params["contiguous"] = json!(true);
                let mask = generate_photo_mask_bitmap(
                    &def(params),
                    fw,
                    fh_,
                    1.0,
                    (6.0, 4.0),
                    Some(&picture),
                    Orientation::of_photo(&now),
                    None,
                )
                .expect("a mask");
                let overlap = iou(&mask, &expected);
                assert!(overlap > 0.85, "{now}: IoU {overlap:.2}");
            }
        }
    }

    /// The colour range as it was before the wand, verbatim: what every
    /// colour mask saved before it must still draw.
    fn old_color_bitmap(
        params_value: &Value,
        width: u32,
        height: u32,
        scale: f32,
        crop_offset: (f32, f32),
        warped: &DynamicImage,
        photo: Orientation,
    ) -> Option<GrayImage> {
        let params: ParametricMaskParameters = serde_json::from_value(params_value.clone()).ok()?;
        let source = warped.dimensions();
        let clicked = Orientation::recorded(params_value).to_source(source);
        let extras: ParametricExtras =
            serde_json::from_value(params_value.clone()).unwrap_or_default();
        let swatch = extras
            .swatch_hue
            .map(|h| (h, extras.swatch_width.unwrap_or(45.0)));
        let mut refs: Vec<(f32, f32, f32)> = Vec::new();
        if swatch.is_none() {
            let mut pts: Vec<(f64, f64)> = extras.samples.iter().map(|p| (p.x, p.y)).collect();
            if pts.is_empty() {
                pts.push((params.target_x, params.target_y));
            }
            for (x, y) in pts {
                if let Some((sx, sy)) = clicked.pixel(x, y, source) {
                    let p = warped.get_pixel(sx, sy);
                    refs.push(rgb_to_hsv_f(
                        p[0] as f32 / 255.0,
                        p[1] as f32 / 255.0,
                        p[2] as f32 / 255.0,
                    ));
                }
            }
            if refs.is_empty() {
                return None;
            }
        }
        let mut mask = GrayImage::new(width, height);
        let map = photo.to_source(source);
        for_each_source_pixel(
            width,
            height,
            scale,
            crop_offset,
            &map,
            source,
            |x_out, y_out, x_src, y_src| {
                let pixel = warped.get_pixel(x_src, y_src);
                let px = rgb_to_hsv_f(
                    pixel[0] as f32 / 255.0,
                    pixel[1] as f32 / 255.0,
                    pixel[2] as f32 / 255.0,
                );
                let alpha = if let Some((hue, width_deg)) = swatch {
                    let band = width_deg * (0.5 + params.tolerance / 60.0);
                    let norm = hue_dist_deg(px.0, hue) / band.max(1.0);
                    let hue_w = 1.0 - ((norm - 0.7) / 0.3).clamp(0.0, 1.0);
                    let sat_w = ((px.1 - 0.10) / 0.20).clamp(0.0, 1.0);
                    let val_w = ((px.2 - 0.04) / 0.06).clamp(0.0, 1.0);
                    hue_w * sat_w * val_w
                } else {
                    let d = refs
                        .iter()
                        .map(|r| color_key_distance(px, *r))
                        .fold(f32::MAX, f32::min);
                    let t = 0.05 + (params.tolerance / 100.0) * 0.85;
                    1.0 - ((d - t * 0.5) / (t * 0.5)).clamp(0.0, 1.0)
                };
                if alpha > 0.003 {
                    mask.put_pixel(x_out, y_out, Luma([(alpha * 255.0) as u8]));
                }
            },
        );
        apply_solidify(&mut mask, params.solidify, scale);
        apply_matte_clean(&mut mask, params.clean, (width, height));
        apply_grow_and_feather(&mut mask, params.grow, params.feather, width, height);
        Some(mask)
    }

    /// Colour masks saved before the wand (no `contiguous`, no `subtract`)
    /// draw exactly as before, pixel for pixel, as does `contiguous: false`.
    #[test]
    fn old_colour_masks_render_unchanged() {
        // A textured picture, so every part of the key is exercised.
        let (w, h) = (160u32, 110u32);
        let mut image = RgbaImage::new(w, h);
        for (x, y, p) in image.enumerate_pixels_mut() {
            let n = ((x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.547)
                .fract()
                .abs();
            *p = Rgba([
                (x * 255 / w) as u8,
                (60.0 + 120.0 * n) as u8,
                (y * 255 / h) as u8,
                255,
            ]);
        }
        let picture = DynamicImage::ImageRgba8(image);
        let geometry = json!({"orientationSteps": 1, "flipHorizontal": true,
            "flipVertical": false, "rotation": 3.0});
        let cases = [
            json!({"targetX": 40.0, "targetY": 30.0, "tolerance": 25}),
            json!({"samples": [{"x": 40.0, "y": 30.0}, {"x": 90.0, "y": 70.0}],
                "tolerance": 35, "solidify": 40, "clean": 15, "grow": 10, "feather": 25}),
            json!({"swatchHue": 115, "swatchWidth": 90, "tolerance": 20, "feather": 35}),
        ];
        for case in cases {
            for (params, photo) in [
                (case.clone(), Orientation::default()),
                (
                    {
                        let mut p = case.clone();
                        for (k, v) in geometry.as_object().unwrap() {
                            p[k] = v.clone();
                        }
                        p
                    },
                    Orientation::of_photo(&geometry),
                ),
            ] {
                for (scale, size) in [(1.0f32, (h, w)), (0.5, (h / 2, w / 2))] {
                    let crop = (3.0 * scale, 2.0 * scale);
                    let size = if photo.orientation_steps % 2 == 1 {
                        size
                    } else {
                        (size.1, size.0)
                    };
                    let old =
                        old_color_bitmap(&params, size.0, size.1, scale, crop, &picture, photo)
                            .unwrap();
                    for flag in [None, Some(false)] {
                        let mut p = params.clone();
                        if let Some(f) = flag {
                            p["contiguous"] = json!(f);
                        }
                        let new = generate_photo_mask_bitmap(
                            &def(p),
                            size.0,
                            size.1,
                            scale,
                            crop,
                            Some(&picture),
                            photo,
                            None,
                        )
                        .unwrap();
                        assert!(new == old, "{params} at {scale} ({flag:?}) changed");
                    }
                }
            }
        }
    }

    /// The fill path's mask: the clicks moved into the source and the mask
    /// made there, then placed on the photo, is the render's mask.
    #[test]
    fn clicks_to_source_keeps_the_selection() {
        let (picture, clicked, _) = two_squares();
        let (w, h) = picture.dimensions();
        let geometry = json!({"orientationSteps": 1, "flipHorizontal": true,
            "flipVertical": false, "rotation": 4.0});
        let shown = Orientation::of_photo(&geometry);
        // Where the clicked square's centre is on the photo as shown.
        let placed = place_source_mask(&clicked, h, w, 1.0, (0.0, 0.0), shown);
        let (mut sx, mut sy, mut sw) = (0f64, 0f64, 0f64);
        for (x, y, p) in placed.enumerate_pixels() {
            sx += x as f64 * p[0] as f64;
            sy += y as f64 * p[0] as f64;
            sw += p[0] as f64;
        }
        for contiguous in [true, false] {
            let mut params = geometry.clone();
            params["samples"] = json!([sample(sx / sw, sy / sw, false)]);
            params["targetX"] = json!(sx / sw);
            params["targetY"] = json!(sy / sw);
            params["tolerance"] = json!(20);
            params["feather"] = json!(0);
            params["contiguous"] = json!(contiguous);
            let (dw, dh, crop) = (h - 12, w - 20, (5.0, 7.0));
            let on_photo = generate_photo_mask_bitmap(
                &def(params.clone()),
                dw,
                dh,
                1.0,
                crop,
                Some(&picture),
                shown,
                None,
            )
            .unwrap();
            let mut baked = params.clone();
            clicks_to_source(&mut baked, (w, h));
            assert_eq!(Orientation::recorded(&baked), Orientation::default());
            let in_source =
                generate_mask_bitmap(&def(baked), w, h, 1.0, (0.0, 0.0), Some(&picture)).unwrap();
            let back = place_source_mask(&in_source, dw, dh, 1.0, crop, shown);
            let overlap = iou(&back, &on_photo);
            assert!(overlap > 0.95, "contiguous {contiguous}: IoU {overlap:.3}");
        }
        // An unclicked selection keeps its placeholder.
        let mut unclicked = json!({"targetX": -10000.0, "targetY": -10000.0,
            "orientationSteps": 1});
        clicks_to_source(&mut unclicked, (w, h));
        assert_eq!(unclicked["targetX"], json!(-10000.0));
    }
}

#[cfg(test)]
mod filter_tests {
    use super::*;

    fn speckle(w: u32, h: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let n = (x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B)).wrapping_mul(31);
            Luma([if (n >> 13) % 7 == 0 {
                (n >> 20) as u8
            } else {
                0
            }])
        })
    }

    /// Spread across cores, the matte filters give what they gave in one go.
    #[test]
    fn banded_filters_change_nothing() {
        for (w, h) in [(301, 977), (64, 700), (900, 40), (1, 300)] {
            let mask = speckle(w, h);
            for sigma in [0.4, 2.3, 9.7] {
                let reach = (sigma * 2.0f32).ceil() as u32 + 1;
                let blur = |m: &GrayImage| imageproc::filter::gaussian_blur_f32(m, sigma);
                assert_eq!(in_bands(&mask, reach, blur), blur(&mask), "{w}x{h} {sigma}");
                let reach = (sigma * 4.0f32).ceil() as u32 + 2;
                let blur = |m: &GrayImage| image::imageops::blur(m, sigma);
                assert_eq!(in_bands(&mask, reach, blur), blur(&mask), "{w}x{h} {sigma}");
            }
        }
    }

    #[test]
    fn growing_takes_the_brightest_around() {
        let (w, h) = (83, 61);
        let mask = speckle(w, h);
        for k in [1u8, 2, 7, 40, 90] {
            let r = k as u32;
            let around = |x: u32, y: u32, pick: fn(u8, u8) -> u8, start: u8| {
                let mut out = start;
                for v in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for u in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        out = pick(out, mask.get_pixel(u, v)[0]);
                    }
                }
                Luma([out])
            };
            let grown = GrayImage::from_fn(w, h, |x, y| around(x, y, u8::max, 0));
            let shrunk = GrayImage::from_fn(w, h, |x, y| around(x, y, u8::min, 255));
            assert_eq!(grayscale_dilate(&mask, k), grown, "{k}");
            assert_eq!(grayscale_erode(&mask, k), shrunk, "{k}");
        }
    }
}
