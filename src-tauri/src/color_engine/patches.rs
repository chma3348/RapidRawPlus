//! Compositing heal, clone and generative patches into the working space.
//!
//! A patch is pixels somebody else produced — a heal, a clone, a generated
//! fill — stored beside the edit as an 8-bit image and a mask. The previous
//! engine composites them onto whatever the decoded base happened to be,
//! which works there because nothing declares a colour space, so nothing can
//! disagree. This engine does declare one, which is why v3 refused patches
//! until now: nothing said what the stored pixels *were*.
//!
//! What they are depends on where they came from, and the patch records it:
//!
//! - `encoding: "gamma"` marks a patch lifted from float or RAW data, stored
//!   through a 1/2.4 curve so deep shadows survive eight bits. Undo the curve
//!   and the values are linear in the source's own primaries. A RAW's
//!   scene-linear values run well above one, so its patches are made from
//!   the picture divided by `raw_patch_scale` (a whole number of stops, from
//!   the picture itself) and multiplied back here.
//! - Anything else came from rendered, display-referred pixels, and is sRGB.
//!
//! A replaced sky also carries `light`: how the new sky's light changes the
//! rest of the picture (`sky_light::Relight`). It is applied to the
//! photograph's own pixels here, before the patch is laid over them, so
//! nothing in front of the sky is ever stored in eight bits. On a RAW its
//! pictures are kept as they are seen, with a `look` (`sky_light::Look`)
//! that turns them into what `encoding: "gamma"` means.
//!
//! Patches join the picture at the decoded-source stage, the same place the
//! previous engine puts them and before any geometry, so their coordinates
//! line up with the mask stored with them. When an input transform is
//! installed the source has already become scene data, so a display-referred
//! patch goes through that same transform — otherwise it would be the one
//! part of the frame that never had its rendering undone.

use crate::color_engine::config::{Primaries, ReferenceDomain, SourceColor, Transfer};
use crate::color_engine::cube::{CapturedInput, InputDomain};
use crate::color_engine::patch_gamut;
use anyhow::{Context, Result};
use base64::{Engine as _, engine::general_purpose};
use image::{DynamicImage, Rgba32FImage, imageops};
use rayon::prelude::*;
use serde_json::Value;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

/// The curve generative fills are stored through. Mirrors `LAMA_GAMMA`.
const STORED_GAMMA: f32 = 2.4;

/// The edit key holding a photo's fills, repairs and new skies.
pub const KEY: &str = "aiPatches";

pub fn visible(edits: &Value) -> Vec<&Value> {
    edits["aiPatches"]
        .as_array()
        .map(|patches| {
            patches
                .iter()
                .filter(|p| {
                    p["visible"].as_bool() != Some(false)
                        && p["patchData"]["color"]
                            .as_str()
                            .is_some_and(|s| !s.is_empty())
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The scale a RAW's patches are made at: the picture divided by this fits
/// eight bits but for its brightest 0.1% (specular highlights). A power of
/// two. It depends on the profile the RAW is developed through, so a patch
/// keeps the one it was made at (`tag_raw_scale`).
pub fn raw_patch_scale(pixels: &Rgba32FImage) -> f32 {
    scale_of(&sampled(pixels))
}

/// The scale the same picture has on the classic look, from its pixels
/// before any look: what patches made before profiles were made at.
pub fn classic_patch_scale(undeveloped: &Rgba32FImage) -> f32 {
    let mut some = sampled(undeveloped);
    super::raw_look::apply_to(&mut some);
    scale_of(&some)
}

/// A RAW's patch scales: of the picture as developed now, and on the
/// classic look, which patches that don't say theirs were made on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawScales {
    pub now: f32,
    pub classic: f32,
    /// How far past sRGB the colours drawn into this picture reach
    /// (`patch_gamut`): one where none are.
    pub reach: f32,
}

impl RawScales {
    pub fn of(frame: &super::input::DecodedFrame) -> Self {
        let now = raw_patch_scale(&frame.pixels);
        Self {
            now,
            classic: frame.classic_patch_scale.unwrap_or(now),
            reach: 1.0,
        }
    }
    /// The scale a patch was made at.
    pub fn of_patch(&self, data: &Value) -> f32 {
        data[RAW_SCALE]
            .as_f64()
            .map(|s| s as f32)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(self.classic)
    }
}

const RAW_SCALE: &str = "rawScale";
const RAW_REACH: &str = "rawReach";

/// The reach a patch was made at: one for all made before there was one.
pub fn reach_of_patch(data: &Value) -> f32 {
    data[RAW_REACH]
        .as_f64()
        .map(|r| r as f32)
        .filter(|r| r.is_finite() && *r > 1.0)
        .unwrap_or(1.0)
}

/// Draws a RAW's furthest colours into what the retouch tools can hold.
pub fn draw_in(picture: &mut DynamicImage, scales: &mut Option<RawScales>) {
    let Some(scales) = scales else { return };
    let (data, channels) = match picture {
        DynamicImage::ImageRgba32F(p) => (&mut p.as_mut()[..], 4),
        DynamicImage::ImageRgb32F(p) => (&mut p.as_mut()[..], 3),
        _ => return,
    };
    let stride = (data.len() / channels / 400_000).max(1);
    let light: Vec<f32> = data
        .chunks_exact(channels)
        .step_by(stride)
        .flat_map(|p| [p[0], p[1], p[2], 0.].map(|v| v * scales.now))
        .collect();
    let reach = patch_gamut::reach_of(&light, 1e-4);
    patch_gamut::change(data, channels, scales.reach, reach);
    scales.reach = reach;
}

/// Records on a newly made patch the scale of the picture it was made from.
pub fn tag_raw_scale(data: &mut Value, scales: Option<RawScales>) {
    if let (Some(data), Some(scales)) = (data.as_object_mut(), scales) {
        data.insert(RAW_SCALE.into(), scales.now.into());
        if scales.reach > 1.0 {
            data.insert(RAW_REACH.into(), scales.reach.into());
        }
    }
}

/// Makes `picture` (a RAW's, divided by `scales.now`) ready for a fill of
/// `mask`: divided by the scale of the light round about instead of by the
/// whole photo's. A fill is made in eight bits, and with the sun in the
/// frame a face in the shade had about ten codes of them; its result came
/// out in coloured bands.
pub fn scale_to_area(
    picture: &mut DynamicImage,
    scales: &mut Option<RawScales>,
    mask: &image::GrayImage,
) {
    /// The side of the squares the area is counted in, and how many of them
    /// round the mask belong to it.
    const SQUARE: u32 = 64;
    const ROUND: i32 = 4;
    let Some(scales) = scales else { return };
    let (w, h) = mask.dimensions();
    if (picture.width(), picture.height()) != (w, h) {
        return;
    }
    let (across, down) = (w.div_ceil(SQUARE) as i32, h.div_ceil(SQUARE) as i32);
    let mut area = vec![false; (across * down) as usize];
    for (x, y, m) in mask.enumerate_pixels() {
        if m[0] > 0 {
            area[(y / SQUARE) as usize * across as usize + (x / SQUARE) as usize] = true;
        }
    }
    let near = |x: u32, y: u32| {
        let (x, y) = ((x / SQUARE) as i32, (y / SQUARE) as i32);
        ((y - ROUND).max(0)..(y + ROUND + 1).min(down)).any(|y| {
            ((x - ROUND).max(0)..(x + ROUND + 1).min(across))
                .any(|x| area[(y * across + x) as usize])
        })
    };
    let round: Vec<bool> = (0..down)
        .flat_map(|y| (0..across).map(move |x| (x, y)))
        .map(|(x, y)| near(x as u32 * SQUARE, y as u32 * SQUARE))
        .collect();
    let (data, channels) = match picture {
        DynamicImage::ImageRgba32F(p) => (&mut p.as_mut()[..], 4),
        DynamicImage::ImageRgb32F(p) => (&mut p.as_mut()[..], 3),
        _ => return,
    };
    let mut light = Vec::new();
    for y in (0..h).step_by(3) {
        for x in (0..w).step_by(3) {
            if round[(y / SQUARE) as usize * across as usize + (x / SQUARE) as usize] {
                let i = (y as usize * w as usize + x as usize) * channels;
                let p = patch_gamut::release([data[i], data[i + 1], data[i + 2]], scales.reach);
                light.extend([p[0], p[1], p[2], 0.].map(|v| v * scales.now));
            }
        }
    }
    if light.is_empty() {
        return;
    }
    let reach = patch_gamut::reach_of(&light, 1e-3);
    patch_gamut::change(data, channels, scales.reach, reach);
    scales.reach = reach;
    let scale = scale_of(&light);
    let by = scales.now / scale;
    if by != 1. {
        data.par_chunks_mut(channels)
            .for_each(|p| p[..3].iter_mut().for_each(|v| *v *= by));
        scales.now = scale;
    }
}

fn sampled(pixels: &Rgba32FImage) -> Vec<f32> {
    let raw = pixels.as_raw();
    let stride = (raw.len() / 4 / 400_000).max(1);
    raw.chunks_exact(4)
        .step_by(stride)
        .flatten()
        .copied()
        .collect()
}

fn scale_of(raw: &[f32]) -> f32 {
    let mut peaks: Vec<f32> = raw
        .chunks_exact(4)
        .map(|p| p[0].max(p[1]).max(p[2]))
        .filter(|v| v.is_finite())
        .collect();
    if peaks.is_empty() {
        return 1.0;
    }
    let at = (peaks.len() - 1) * 999 / 1000;
    let high = *peaks.select_nth_unstable_by(at, f32::total_cmp).1;
    high.max(1.0).log2().ceil().exp2()
}

/// Composite every visible patch onto `base`, which is in `color`.
/// `scales` are a RAW's (none for anything else): what its gamma-stored
/// patches are multiplied back by.
pub fn composite(
    base: &mut Rgba32FImage,
    edits: &Value,
    color: &SourceColor,
    source_profile: Option<&[u8]>,
    input_transform: Option<(&CapturedInput, InputDomain)>,
    scales: Option<RawScales>,
) -> Result<()> {
    let patches = visible(edits);
    if patches.is_empty() {
        return Ok(());
    }
    let (width, height) = base.dimensions();
    for patch in patches {
        let raw_scale = scales.map_or(1.0, |s| s.of_patch(&patch["patchData"]));
        let conversion = conversion_key(color, source_profile, input_transform, raw_scale);
        let opacity = (patch["opacity"].as_f64().unwrap_or(100.0) as f32 / 100.0).clamp(0.0, 1.0);
        let key = (layer_identity(patch), conversion, width, height);
        let cached = layers().lock().ok().and_then(|mut c| c.find(&key));
        let layer = match cached {
            Some(layer) => layer,
            None => {
                let layer = Arc::new(build_layer(
                    patch,
                    (width, height),
                    color,
                    source_profile,
                    input_transform,
                    raw_scale,
                )?);
                if let Ok(mut c) = layers().lock() {
                    c.put(key, layer.clone());
                }
                layer
            }
        };
        layer.blend(base, opacity);
    }
    Ok(())
}

/// What a patch contributes to the picture, for cache keys: every field but
/// the ones the composite never reads (the other attempts a fill keeps, and
/// the original a re-blend can go back to). Its pictures are hashed whole —
/// in parallel, and without serialising the patch, which with a few fills
/// cost tens of milliseconds on every render — so any change to them
/// changes this.
pub fn content_identity(patch: &Value) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hash_value(
        &mut hasher,
        patch,
        &["reconstructVariants", "replacementOriginal"],
    );
    digest64(&hasher)
}

/// What a patch's converted layer depends on: its pictures, its feather and
/// (for a patch drawn as shapes) its shapes — not its opacity or whether it
/// is shown, which are applied as it is blended.
fn layer_identity(patch: &Value) -> u64 {
    let data = &patch["patchData"];
    let mut hasher = blake3::Hasher::new();
    for part in [
        &patch["id"],
        &data["color"],
        &data["mask"],
        &data["encoding"],
        &data[RAW_SCALE],
        &data["light"],
        &data["look"],
        &patch["feather"],
    ] {
        hash_value(&mut hasher, part, &[]);
    }
    if data["mask"].as_str().is_none_or(str::is_empty) {
        for part in [&patch["subMasks"], &patch["invert"], &patch["name"]] {
            hash_value(&mut hasher, part, &[]);
        }
    }
    digest64(&hasher)
}

/// What converting a patch into the working space depends on.
fn conversion_key(
    color: &SourceColor,
    source_profile: Option<&[u8]>,
    input_transform: Option<(&CapturedInput, InputDomain)>,
    raw_scale: f32,
) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(format!("{color:?}").as_bytes());
    match source_profile {
        Some(icc) => hasher.update(&[1]).update(icc),
        None => hasher.update(&[0]),
    };
    if let Some((captured, domain)) = input_transform {
        hasher.update(format!("{}|{domain:?}", captured.digest()).as_bytes());
    }
    hasher.update(&raw_scale.to_bits().to_le_bytes());
    digest64(&hasher)
}

fn digest64(hasher: &blake3::Hasher) -> u64 {
    let digest = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(first)
}

/// Feed a JSON value to `hasher` unambiguously (each value tagged with its
/// kind and length), leaving out object keys in `skip`. Long strings — the
/// pictures — are hashed in parallel pieces.
fn hash_value(hasher: &mut blake3::Hasher, value: &Value, skip: &[&str]) {
    match value {
        Value::Null => {
            hasher.update(b"n");
        }
        Value::Bool(b) => {
            hasher.update(if *b { b"t" } else { b"f" });
        }
        Value::Number(n) => {
            let text = n.to_string();
            hasher.update(b"#");
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        Value::String(s) => {
            hasher.update(b"s");
            hasher.update(&(s.len() as u64).to_le_bytes());
            hash_bytes(hasher, s.as_bytes());
        }
        Value::Array(items) => {
            hasher.update(b"[");
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                hash_value(hasher, item, skip);
            }
        }
        Value::Object(map) => {
            hasher.update(b"{");
            for (key, item) in map {
                if skip.contains(&key.as_str()) {
                    continue;
                }
                hasher.update(&(key.len() as u64).to_le_bytes());
                hasher.update(key.as_bytes());
                hash_value(hasher, item, skip);
            }
            hasher.update(b"}");
        }
    }
}

fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    const PIECE: usize = 1 << 20;
    if bytes.len() <= PIECE {
        hasher.update(bytes);
        return;
    }
    let pieces: Vec<[u8; 32]> = bytes
        .par_chunks(PIECE)
        .map(|piece| *blake3::hash(piece).as_bytes())
        .collect();
    for piece in pieces {
        hasher.update(&piece);
    }
}

/// A patch made ready to blend: converted into the working space once, and
/// kept only where it can land — the rows and columns of the photograph
/// whose mask samples touch anything above zero. Everywhere else its
/// coverage is exactly zero, so leaving those pixels alone is exactly what
/// blending them would have done.
struct Layer {
    /// Rows and columns of the photograph that may be covered.
    rows: Range<usize>,
    columns: Range<usize>,
    colour: Plane<f32, 3>,
    mask: Plane<u8, 1>,
    light: Option<LayerLight>,
}

/// A sky's light on everything else, in the working space.
struct LayerLight {
    relight: crate::sky_light::Relight,
    /// The haze's colour as light, in sRGB primaries.
    haze: [f32; 3],
    to_srgb: glam::Mat3,
    from_srgb: glam::Mat3,
}

impl LayerLight {
    fn new(
        relight: crate::sky_light::Relight,
        color: &SourceColor,
        source_profile: Option<&[u8]>,
        stored_gamma: bool,
        input_transform: Option<(&CapturedInput, InputDomain)>,
        raw_scale: f32,
    ) -> Result<Self> {
        let mut haze = image::Rgb32FImage::from_pixel(1, 1, image::Rgb(relight.haze));
        to_source_space(
            &mut haze,
            color,
            source_profile,
            stored_gamma,
            input_transform,
        )?;
        let raw_scale = if stored_gamma { raw_scale } else { 1.0 };
        let to_srgb = crate::color_engine::spaces::conversion(color.primaries, Primaries::Srgb);
        let haze = to_srgb.as_mat3() * (glam::Vec3::from(haze.get_pixel(0, 0).0) * raw_scale);
        Ok(Self {
            relight,
            haze: haze.to_array(),
            to_srgb: to_srgb.as_mat3(),
            from_srgb: to_srgb.inverse().as_mat3(),
        })
    }

    fn apply(&self, base: &mut Rgba32FImage, opacity: f32) {
        let (w, h) = base.dimensions();
        base.par_chunks_mut(w as usize * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let fy = (y as f32 + 0.5) / h as f32;
                for (x, p) in row.chunks_exact_mut(4).enumerate() {
                    let (by, mist) = self.relight.at((x as f32 + 0.5) / w as f32, fy);
                    let at = (by * opacity, mist * opacity);
                    if at == (0.0, 0.0) {
                        continue;
                    }
                    let own = self.to_srgb * glam::Vec3::new(p[0], p[1], p[2]);
                    let lit = self.relight.on(own.to_array(), self.haze, at);
                    let lit = self.from_srgb * glam::Vec3::from(lit);
                    p[..3].copy_from_slice(&lit.to_array());
                }
            });
    }
}

/// The part of a layer the blend reads, with each of those photograph rows'
/// and columns' sample positions moved into it.
struct Plane<T, const N: usize> {
    pixels: Vec<T>,
    width: usize,
    exact: bool,
    rows: Vec<(usize, usize, f32)>,
    columns: Vec<(usize, usize, f32)>,
}

impl<T: Copy, const N: usize> Plane<T, N> {
    /// Cut `pixels` (`width` wide, `N` values a pixel) down to what `at`
    /// reads for the photograph's `rows` and `columns`.
    fn cut(
        pixels: &[T],
        width: usize,
        at: &Sampler,
        rows: &Range<usize>,
        columns: &Range<usize>,
    ) -> Self {
        let rows_at = &at.rows[rows.clone()];
        let columns_at = &at.columns[columns.clone()];
        if rows_at.is_empty() || columns_at.is_empty() {
            return Self {
                pixels: Vec::new(),
                width: 0,
                exact: at.exact,
                rows: Vec::new(),
                columns: Vec::new(),
            };
        }
        let span = |taps: &[(usize, usize, f32)]| {
            let low = taps.iter().map(|t| t.0).min().unwrap_or(0);
            let high = taps.iter().map(|t| t.1).max().unwrap_or(0);
            (low, high)
        };
        let (y0, y1) = span(rows_at);
        let (x0, x1) = span(columns_at);
        let cut_width = x1 + 1 - x0;
        let mut cut = Vec::with_capacity(cut_width * (y1 + 1 - y0) * N);
        for y in y0..=y1 {
            let start = (y * width + x0) * N;
            cut.extend_from_slice(&pixels[start..start + cut_width * N]);
        }
        let shift = |taps: &[(usize, usize, f32)], by: usize| {
            taps.iter()
                .map(|&(low, high, f)| (low - by, high - by, f))
                .collect()
        };
        Self {
            pixels: cut,
            width: cut_width,
            exact: at.exact,
            rows: shift(rows_at, y0),
            columns: shift(columns_at, x0),
        }
    }

    fn bytes(&self) -> usize {
        self.pixels.len() * std::mem::size_of::<T>()
    }
}

impl Layer {
    fn bytes(&self) -> usize {
        self.colour.bytes() + self.mask.bytes()
    }

    fn blend(&self, base: &mut Rgba32FImage, opacity: f32) {
        if let Some(light) = &self.light {
            light.apply(base, opacity);
        }
        if self.rows.is_empty() || self.columns.is_empty() {
            return;
        }
        let width = base.width() as usize;
        let (colour, cw) = (&self.colour.pixels, self.colour.width);
        let (mask, mw) = (&self.mask.pixels, self.mask.width);
        let first = self.rows.start;
        base.par_chunks_mut(width * 4)
            .skip(first)
            .take(self.rows.len())
            .enumerate()
            .for_each(|(i, row)| {
                let (cy0, cy1, cfy) = self.colour.rows[i];
                let (my0, my1, mfy) = self.mask.rows[i];
                for (j, x) in self.columns.clone().enumerate() {
                    let (mx0, mx1, mfx) = self.mask.columns[j];
                    let coverage = if self.mask.exact {
                        mask[my0 * mw + mx0] as f32
                    } else {
                        let m = |yy: usize, xx: usize| mask[yy * mw + xx] as f32;
                        let top = m(my0, mx0) + (m(my0, mx1) - m(my0, mx0)) * mfx;
                        let bottom = m(my1, mx0) + (m(my1, mx1) - m(my1, mx0)) * mfx;
                        top + (bottom - top) * mfy
                    };
                    if coverage < 0.5 {
                        continue;
                    }
                    let alpha = coverage / 255.0 * opacity;
                    let (cx0, cx1, cfx) = self.colour.columns[j];
                    for c in 0..3 {
                        let patched = if self.colour.exact {
                            colour[(cy0 * cw + cx0) * 3 + c]
                        } else {
                            let v = |yy: usize, xx: usize| colour[(yy * cw + xx) * 3 + c];
                            let top = v(cy0, cx0) + (v(cy0, cx1) - v(cy0, cx0)) * cfx;
                            let bottom = v(cy1, cx0) + (v(cy1, cx1) - v(cy1, cx0)) * cfx;
                            top + (bottom - top) * cfy
                        };
                        row[x * 4 + c] = patched * alpha + row[x * 4 + c] * (1.0 - alpha);
                    }
                }
            });
    }
}

/// Decode and convert one patch for a photograph of `photo` size.
fn build_layer(
    patch: &Value,
    photo: (u32, u32),
    color: &SourceColor,
    source_profile: Option<&[u8]>,
    input_transform: Option<(&CapturedInput, InputDomain)>,
    raw_scale: f32,
) -> Result<Layer> {
    let (width, height) = photo;
    let data = &patch["patchData"];
    let feather = patch["feather"].as_f64().unwrap_or(0.0) as f32;
    let light = crate::sky_light::Relight::of_patch(data)
        .map(|relight| {
            LayerLight::new(
                relight,
                color,
                source_profile,
                data["encoding"].as_str() == Some("gamma"),
                input_transform,
                raw_scale,
            )
        })
        .transpose()?;

    // A patch smaller than the photograph (a sky shown while it is being
    // chosen is about screen size) is converted at its own size and
    // sampled into the photograph as it is blended, not enlarged first:
    // enlarging and converting a whole 24-megapixel layer took over a
    // second on every change.
    let mut colour = decode_layer(data["color"].as_str().context("Patch has no colour data")?)?;
    let stored_gamma = data["encoding"].as_str() == Some("gamma");
    if let Some(look) = crate::sky_light::Look::of_patch(data) {
        colour.par_chunks_mut(3).for_each(|p| {
            let light = look.stored([p[0], p[1], p[2]]);
            p.copy_from_slice(&light);
        });
    }
    to_source_space(
        &mut colour,
        color,
        source_profile,
        stored_gamma,
        input_transform,
    )?;
    if stored_gamma && raw_scale != 1.0 {
        colour.par_iter_mut().for_each(|v| *v *= raw_scale);
    }
    if stored_gamma {
        patch_gamut::change(&mut colour, 3, reach_of_patch(data), 1.0);
    }

    let mut mask = mask_for(patch, data, width, height)?;
    if feather > 0.0 {
        // Feathering is measured in the photograph's pixels.
        if mask.dimensions() != (width, height) {
            mask = imageops::resize(&mask, width, height, imageops::FilterType::Lanczos3);
        }
        mask = crate::ai_processing::feather_mask_inward(&mask, feather);
    }

    let colour_at = Sampler::new(colour.dimensions(), photo);
    let mask_at = Sampler::new(mask.dimensions(), photo);
    // The photograph's rows (columns) with a mask sample on a mask row
    // (column) holding anything above zero. Outside them every sample is
    // zero, and so is the coverage.
    let mw = mask.width() as usize;
    let raw = mask.as_raw();
    let lit_rows: Vec<bool> = if mw == 0 {
        Vec::new()
    } else {
        raw.par_chunks(mw)
            .map(|r| r.iter().any(|&v| v > 0))
            .collect()
    };
    let mut lit_columns = vec![false; mw];
    if mw > 0 {
        for (r, _) in raw.chunks(mw).zip(&lit_rows).filter(|(_, lit)| **lit) {
            for (lit, &v) in lit_columns.iter_mut().zip(r) {
                *lit |= v > 0;
            }
        }
    }
    let reach = |taps: &[(usize, usize, f32)], lit: &[bool]| {
        let touches =
            |t: &(usize, usize, f32)| lit.get(t.0) == Some(&true) || lit.get(t.1) == Some(&true);
        match (
            taps.iter().position(touches),
            taps.iter().rposition(touches),
        ) {
            (Some(a), Some(b)) => a..b + 1,
            _ => 0..0,
        }
    };
    let (mut rows, mut columns) = (
        reach(&mask_at.rows, &lit_rows),
        reach(&mask_at.columns, &lit_columns),
    );
    if rows.is_empty() || columns.is_empty() {
        (rows, columns) = (0..0, 0..0);
    }
    Ok(Layer {
        colour: Plane::cut(
            colour.as_raw(),
            colour.width() as usize,
            &colour_at,
            &rows,
            &columns,
        ),
        mask: Plane::cut(raw, mw, &mask_at, &rows, &columns),
        light,
        rows,
        columns,
    })
}

/// Converted layers, most recently used last, within a memory budget.
/// Without them a preview-cache miss (each preview size, each geometry
/// change, each memory trim) decoded and converted every patch's full-frame
/// picture again: a few hundred milliseconds a patch.
struct Layers {
    items: Vec<(LayerKey, Arc<Layer>)>,
}

/// The patch, how it is converted, and the photograph's size.
type LayerKey = (u64, u64, u32, u32);

const LAYER_BUDGET: usize = 512 << 20;

impl Layers {
    fn find(&mut self, key: &LayerKey) -> Option<Arc<Layer>> {
        let at = self.items.iter().position(|(k, _)| k == key)?;
        let item = self.items.remove(at);
        let layer = item.1.clone();
        self.items.push(item);
        Some(layer)
    }

    fn put(&mut self, key: LayerKey, layer: Arc<Layer>) {
        self.items.retain(|(k, _)| *k != key);
        if layer.bytes() > LAYER_BUDGET {
            return;
        }
        self.items.push((key, layer));
        while self.bytes() > LAYER_BUDGET {
            self.items.remove(0);
        }
    }

    fn bytes(&self) -> usize {
        self.items.iter().map(|(_, l)| l.bytes()).sum()
    }
}

fn layers() -> &'static Mutex<Layers> {
    static LAYERS: OnceLock<Mutex<Layers>> = OnceLock::new();
    LAYERS.get_or_init(|| Mutex::new(Layers { items: Vec::new() }))
}

/// Let go of every converted layer (memory pressure, or another photo), and
/// say about how many bytes that was.
pub fn clear_layers() -> usize {
    layers().lock().map_or(0, |mut c| {
        let freed = c.bytes();
        c.items.clear();
        freed
    })
}

/// Where each row and column of the photograph falls in a layer of another
/// size, for bilinear sampling (pixel centres aligned): the two neighbours
/// and the weight of the second. A layer of the photograph's size is read
/// exactly.
struct Sampler {
    exact: bool,
    rows: Vec<(usize, usize, f32)>,
    columns: Vec<(usize, usize, f32)>,
}

impl Sampler {
    fn new(layer: (u32, u32), photo: (u32, u32)) -> Self {
        let axis = |from: u32, to: u32| -> Vec<(usize, usize, f32)> {
            let last = from.max(1) as usize - 1;
            let step = from as f32 / to.max(1) as f32;
            (0..to as usize)
                .map(|i| {
                    let at = ((i as f32 + 0.5) * step - 0.5).clamp(0.0, last as f32);
                    let low = at.floor() as usize;
                    (low, (low + 1).min(last), at - low as f32)
                })
                .collect()
        };
        Self {
            exact: layer == photo,
            rows: axis(layer.1, photo.1),
            columns: axis(layer.0, photo.0),
        }
    }
}

/// A patch's colour, at its own size: eight bits, or sixteen for a repair
/// of a RAW.
pub(crate) fn decode_layer(encoded: &str) -> Result<image::Rgb32FImage> {
    let bytes = general_purpose::STANDARD.decode(encoded)?;
    Ok(image::load_from_memory(&bytes)?.to_rgb32f())
}

fn mask_for(patch: &Value, data: &Value, width: u32, height: u32) -> Result<image::GrayImage> {
    if let Some(encoded) = data["mask"].as_str().filter(|s| !s.is_empty()) {
        // At its own size: `composite` samples it into the photograph.
        let bytes = general_purpose::STANDARD.decode(encoded)?;
        return Ok(image::load_from_memory(&bytes)?.to_luma8());
    }
    // Older patches carry their shapes instead of a rendered mask.
    let info: crate::image_loader::PatchMaskInfo =
        serde_json::from_value(patch.clone()).context("Patch has neither a mask nor shapes")?;
    let definition = crate::mask_generation::MaskDefinition {
        id: info.id,
        name: info.name,
        visible: true,
        invert: info.invert,
        opacity: 100.0,
        grow: 0.0,
        feather: 0.0,
        adjustments: Value::Null,
        sub_masks: info.sub_masks,
    };
    crate::mask_generation::generate_mask_bitmap(&definition, width, height, 1.0, (0.0, 0.0), None)
        .context("Could not build a patch mask from its shapes")
}

/// The scene light (linear, sRGB primaries) an installed input transform
/// gives these display values, as the photograph itself was read.
pub fn scene_light_of(
    frame: &super::input::DecodedFrame,
    captured: &CapturedInput,
    display: Vec<[f32; 3]>,
) -> Result<Vec<[f32; 3]>> {
    let domain = frame
        .input_domain
        .context("the photo went through no input transform")?;
    let mut colours = image::Rgb32FImage::from_raw(
        display.len() as u32,
        1,
        display.into_iter().flatten().collect(),
    )
    .context("a row of colours")?;
    to_source_space(
        &mut colours,
        &frame.color,
        frame.source_profile.as_deref(),
        false,
        Some((captured, domain)),
    )?;
    let to_srgb =
        crate::color_engine::spaces::conversion(frame.color.primaries, Primaries::Srgb).as_mat3();
    Ok(colours
        .pixels()
        .map(|p| (to_srgb * glam::Vec3::from(p.0)).to_array())
        .collect())
}

/// Bring stored patch pixels into the space the base image is in.
fn to_source_space(
    colour: &mut image::Rgb32FImage,
    color: &SourceColor,
    source_profile: Option<&[u8]>,
    stored_gamma: bool,
    input_transform: Option<(&CapturedInput, InputDomain)>,
) -> Result<()> {
    if stored_gamma {
        // Linear already, once the storage curve is undone, in the primaries
        // the source was decoded to.
        colour
            .par_iter_mut()
            .for_each(|v| *v = v.clamp(0.0, 1.0).powf(STORED_GAMMA));
        return Ok(());
    }
    // Display pixels, in the file's own code values: the previous engine's
    // tools never colour-manage a photograph, so a heal or a fill is made in
    // whatever space the file is in. Decode them exactly as the photograph
    // was decoded — through its profile when it has one — or a patch on a
    // Display P3 file lands duller than the pixels around it.
    let mut linear = image::ImageBuffer::from_fn(colour.width(), colour.height(), |x, y| {
        let p = colour.get_pixel(x, y);
        image::Rgba([p[0], p[1], p[2], 1.0])
    });
    match source_profile {
        Some(icc) => {
            let profile = moxcms::ColorProfile::new_from_slice(icc).map_err(|e| {
                anyhow::anyhow!("The photograph's colour profile is unreadable: {e}")
            })?;
            linear = crate::color_engine::input::convert_rgb_profile(&linear, &profile)?;
        }
        None => {
            for p in linear.pixels_mut() {
                for c in 0..3 {
                    p[c] = srgb_decode(p[c]);
                }
            }
        }
    }
    match (color.reference, input_transform) {
        // The source has been through the input transform, so the patch must
        // be too, or it keeps a rendering the rest of the frame has had
        // removed. `apply_input_transform` takes linear values, as here.
        (ReferenceDomain::Scene, Some((captured, domain))) => {
            captured.apply_as(domain, &mut linear)
        }
        _ => {
            debug_assert_eq!(
                color.transfer,
                Transfer::Linear,
                "the input adapter is expected to hand back linear pixels"
            );
            if color.primaries != Primaries::Srgb {
                let matrix =
                    crate::color_engine::spaces::conversion(Primaries::Srgb, color.primaries);
                for p in linear.pixels_mut() {
                    let v = matrix * glam::DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                    p[0] = v.x as f32;
                    p[1] = v.y as f32;
                    p[2] = v.z as f32;
                }
            }
        }
    }
    for (out, src) in colour.pixels_mut().zip(linear.pixels()) {
        out.0 = [src[0], src[1], src[2]];
    }
    Ok(())
}

fn srgb_decode(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(scale: f32) -> Option<RawScales> {
        Some(RawScales {
            now: scale,
            classic: scale,
            reach: 1.0,
        })
    }
    use serde_json::json;

    fn patch_json(colour: image::RgbImage, mask: image::GrayImage, encoding: &str) -> Value {
        let encode = |image: DynamicImage| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
            general_purpose::STANDARD.encode(bytes.into_inner())
        };
        serde_json::json!({"aiPatches": [{
            "visible": true,
            "opacity": 100.0,
            "feather": 0.0,
            "patchData": {
                "color": encode(DynamicImage::ImageRgb8(colour)),
                "mask": encode(DynamicImage::ImageLuma8(mask)),
                "encoding": encoding,
            }
        }]})
    }

    fn display_source() -> SourceColor {
        SourceColor {
            primaries: Primaries::Srgb,
            transfer: Transfer::Linear,
            reference: ReferenceDomain::Display,
        }
    }

    /// A patch stored as display pixels must arrive as the same colour the
    /// A fill in the shade of a photo with the sun in it is made at the
    /// shade's own scale, and comes back as the same light.
    #[test]
    fn a_fill_is_scaled_to_the_light_around_it() {
        let light = |x: u32| if x < 512 { 0.4f32 } else { 100. };
        let mut picture = DynamicImage::ImageRgba32F(Rgba32FImage::from_fn(1536, 256, |x, _| {
            image::Rgba([light(x) / 128., light(x) / 128., light(x) / 128., 1.])
        }));
        let mask = image::GrayImage::from_fn(1536, 256, |x, _| {
            image::Luma([if x < 100 { 255 } else { 0 }])
        });
        let mut scales = Some(RawScales {
            now: 128.,
            classic: 64.,
            reach: 1.0,
        });
        scale_to_area(&mut picture, &mut scales, &mask);
        let scales = scales.unwrap();
        assert_eq!((scales.now, scales.classic), (1., 64.));
        let here = picture.to_rgb32f().get_pixel(50, 50)[0];
        assert!((here * scales.now - 0.4).abs() < 1e-5, "{here}");
    }

    /// source would have been decoded to — not as its raw stored numbers.
    #[test]
    fn a_display_patch_is_decoded_into_the_working_space() {
        let colour = image::ImageBuffer::from_pixel(4, 4, image::Rgb([128u8, 64, 200]));
        let mask = image::ImageBuffer::from_pixel(4, 4, image::Luma([255u8]));
        let mut base = image::ImageBuffer::from_pixel(4, 4, image::Rgba([0.0f32, 0.0, 0.0, 1.0]));
        composite(
            &mut base,
            &patch_json(colour, mask, "srgb"),
            &display_source(),
            None,
            None,
            None,
        )
        .unwrap();
        let got = base.get_pixel(0, 0);
        for (c, stored) in [128.0f32, 64.0, 200.0].iter().enumerate() {
            let want = srgb_decode(stored / 255.0);
            assert!(
                (got[c] - want).abs() < 1e-4,
                "channel {c}: {got:?} wanted {want}"
            );
        }
    }

    #[test]
    fn a_gamma_patch_undoes_its_storage_curve() {
        let colour = image::ImageBuffer::from_pixel(2, 2, image::Rgb([128u8, 128, 128]));
        let mask = image::ImageBuffer::from_pixel(2, 2, image::Luma([255u8]));
        let mut base = image::ImageBuffer::from_pixel(2, 2, image::Rgba([0.0f32, 0.0, 0.0, 1.0]));
        composite(
            &mut base,
            &patch_json(colour, mask, "gamma"),
            &display_source(),
            None,
            None,
            None,
        )
        .unwrap();
        let want = (128.0f32 / 255.0).powf(STORED_GAMMA);
        assert!((base.get_pixel(0, 0)[0] - want).abs() < 1e-4);
    }

    #[test]
    fn a_raw_patch_is_multiplied_back_by_its_scale() {
        // Made from the picture divided by 4, stored through the curve: the
        // render multiplies it back.
        let colour = image::ImageBuffer::from_pixel(2, 2, image::Rgb([128u8, 128, 128]));
        let mask = image::ImageBuffer::from_pixel(2, 2, image::Luma([255u8]));
        let mut base = image::ImageBuffer::from_pixel(2, 2, image::Rgba([0.0f32, 0.0, 0.0, 1.0]));
        composite(
            &mut base,
            &patch_json(colour, mask, "gamma"),
            &display_source(),
            None,
            None,
            at(4.0),
        )
        .unwrap();
        let want = 4.0 * (128.0f32 / 255.0).powf(STORED_GAMMA);
        assert!((base.get_pixel(0, 0)[0] - want).abs() < 1e-4);
    }

    /// Azure stage light is far below zero in red. A repair of it lost that
    /// and came out violet.
    #[test]
    fn stage_light_past_srgb_survives_being_a_patch() {
        let scene = [-1.4f32, 1.1, 2.6];
        let mut picture = DynamicImage::ImageRgb32F(image::ImageBuffer::from_pixel(
            64,
            64,
            image::Rgb(scene.map(|v| v / 4.0)),
        ));
        let mut scales = at(4.0);
        draw_in(&mut picture, &mut scales);
        assert!(scales.unwrap().reach > 1.5);
        let codes = crate::ai_processing::gamma_encode_deep(&picture);
        assert!(codes.iter().all(|v| *v > 0), "clipped: {:?}", codes[(0, 0)]);

        let png = |image: DynamicImage| {
            let mut out = std::io::Cursor::new(Vec::new());
            image.write_to(&mut out, image::ImageFormat::Png).unwrap();
            general_purpose::STANDARD.encode(out.into_inner())
        };
        let mask = image::GrayImage::from_pixel(64, 64, image::Luma([255]));
        let mut data = json!({
            "color": png(DynamicImage::ImageRgb16(codes)),
            "mask": png(DynamicImage::ImageLuma8(mask)),
            "encoding": "gamma",
        });
        tag_raw_scale(&mut data, scales);
        let edits = json!({"aiPatches": [{"id": "p", "patchData": data}]});

        let mut base = Rgba32FImage::from_pixel(64, 64, image::Rgba([0.0, 0.0, 0.0, 1.0]));
        composite(&mut base, &edits, &display_source(), None, None, at(4.0)).unwrap();
        // The tools' own picture, on its reach and on another one.
        let tools = |scales: Option<RawScales>| {
            let black = DynamicImage::ImageRgb32F(image::ImageBuffer::new(64, 64));
            let out = crate::image_loader::composite_patches_on_image(&black, &edits, scales);
            let p = out.unwrap().to_rgba32f().get_pixel(5, 5).0;
            patch_gamut::release([p[0], p[1], p[2]], scales.unwrap().reach)
        };
        let further = scales.map(|s| RawScales { reach: 3.0, ..s });
        let p = base.get_pixel(5, 5).0;
        for (got, by) in [
            ([p[0], p[1], p[2]], 1.0),
            (tools(scales), 4.0),
            (tools(further), 4.0),
        ] {
            for c in 0..3 {
                assert!((got[c] * by - scene[c]).abs() < 0.02, "{got:?}");
            }
        }
    }

    #[test]
    fn a_patch_keeps_the_scale_it_was_made_at() {
        let shown = RawScales {
            now: 128.0,
            classic: 32.0,
            reach: 1.0,
        };
        // Made before profiles: on the classic look, whatever is shown now.
        assert_eq!(shown.of_patch(&json!({"color": "x"})), 32.0);
        assert_eq!(shown.of_patch(&json!({"rawScale": null})), 32.0);
        let mut made = json!({"color": "x"});
        tag_raw_scale(&mut made, Some(shown));
        // Seen on another profile later, it is still what it was.
        let later = RawScales {
            now: 32.0,
            classic: 32.0,
            reach: 1.0,
        };
        assert_eq!(later.of_patch(&made), 128.0);
        let mut jpeg = json!({"color": "x"});
        tag_raw_scale(&mut jpeg, None);
        assert!(jpeg.get("rawScale").is_none());
    }

    #[test]
    fn the_classic_scale_is_the_developed_pictures() {
        let undeveloped = Rgba32FImage::from_fn(900, 700, |x, y| {
            image::Rgba([x as f32 / 300.0, y as f32 / 500.0, 0.4, 1.0])
        });
        let mut developed = undeveloped.clone();
        super::super::raw_look::apply(&mut developed);
        assert_eq!(
            classic_patch_scale(&undeveloped),
            raw_patch_scale(&developed)
        );
    }

    #[test]
    fn the_raw_patch_scale_is_whole_stops_and_fits_the_highlights() {
        let mut pixels =
            image::ImageBuffer::from_pixel(100, 100, image::Rgba([0.5f32, 2.5, 0.2, 1.0]));
        assert_eq!(raw_patch_scale(&pixels), 4.0);
        // A few specular pixels do not raise it.
        for x in 0..5 {
            pixels.put_pixel(x, 0, image::Rgba([40.0, 40.0, 40.0, 1.0]));
        }
        assert_eq!(raw_patch_scale(&pixels), 4.0);
        // Never below one.
        let dim = image::ImageBuffer::from_pixel(10, 10, image::Rgba([0.1f32, 0.1, 0.1, 1.0]));
        assert_eq!(raw_patch_scale(&dim), 1.0);
    }

    /// The mask is coverage, and zero coverage must leave the base exactly.
    #[test]
    fn the_mask_decides_where_a_patch_lands() {
        let colour = image::ImageBuffer::from_pixel(4, 1, image::Rgb([255u8, 255, 255]));
        let mask =
            image::ImageBuffer::from_fn(4, 1, |x, _| image::Luma([if x < 2 { 255u8 } else { 0 }]));
        let mut base =
            image::ImageBuffer::from_pixel(4, 1, image::Rgba([0.25f32, 0.25, 0.25, 1.0]));
        composite(
            &mut base,
            &patch_json(colour, mask, "srgb"),
            &display_source(),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            base.get_pixel(0, 0)[0] > 0.9,
            "covered pixel was not patched"
        );
        assert_eq!(
            base.get_pixel(3, 0)[0],
            0.25,
            "uncovered pixel must be untouched"
        );
    }

    #[test]
    fn a_hidden_patch_does_nothing() {
        let mut edits = patch_json(
            image::ImageBuffer::from_pixel(2, 2, image::Rgb([255u8, 0, 0])),
            image::ImageBuffer::from_pixel(2, 2, image::Luma([255u8])),
            "srgb",
        );
        edits["aiPatches"][0]["visible"] = Value::Bool(false);
        let mut base = image::ImageBuffer::from_pixel(2, 2, image::Rgba([0.1f32, 0.1, 0.1, 1.0]));
        let before = base.clone();
        composite(&mut base, &edits, &display_source(), None, None, None).unwrap();
        assert_eq!(base, before);
    }

    /// The composite as it was before layers were cut down and cached: every
    /// patch decoded, converted and blended over the whole photograph.
    fn reference(
        base: &mut Rgba32FImage,
        edits: &Value,
        color: &SourceColor,
        raw_scale: f32,
    ) -> Result<()> {
        let (width, height) = base.dimensions();
        for patch in visible(edits) {
            let data = &patch["patchData"];
            let feather = patch["feather"].as_f64().unwrap_or(0.0) as f32;
            let opacity =
                (patch["opacity"].as_f64().unwrap_or(100.0) as f32 / 100.0).clamp(0.0, 1.0);
            let mut colour = decode_layer(data["color"].as_str().unwrap())?;
            let stored_gamma = data["encoding"].as_str() == Some("gamma");
            to_source_space(&mut colour, color, None, stored_gamma, None)?;
            if stored_gamma && raw_scale != 1.0 {
                colour.par_iter_mut().for_each(|v| *v *= raw_scale);
            }
            let mut mask = mask_for(patch, data, width, height)?;
            if feather > 0.0 {
                if mask.dimensions() != (width, height) {
                    mask = imageops::resize(&mask, width, height, imageops::FilterType::Lanczos3);
                }
                mask = crate::ai_processing::feather_mask_inward(&mask, feather);
            }
            let colour_at = Sampler::new(colour.dimensions(), (width, height));
            let mask_at = Sampler::new(mask.dimensions(), (width, height));
            let (cw, mw) = (colour.width() as usize, mask.width() as usize);
            let (colour, mask) = (colour.as_raw(), mask.as_raw());
            for (y, row) in base.chunks_mut((width * 4) as usize).enumerate() {
                let (cy0, cy1, cfy) = colour_at.rows[y];
                let (my0, my1, mfy) = mask_at.rows[y];
                for x in 0..width as usize {
                    let (mx0, mx1, mfx) = mask_at.columns[x];
                    let coverage = if mask_at.exact {
                        mask[y * mw + x] as f32
                    } else {
                        let m = |yy: usize, xx: usize| mask[yy * mw + xx] as f32;
                        let top = m(my0, mx0) + (m(my0, mx1) - m(my0, mx0)) * mfx;
                        let bottom = m(my1, mx0) + (m(my1, mx1) - m(my1, mx0)) * mfx;
                        top + (bottom - top) * mfy
                    };
                    if coverage < 0.5 {
                        continue;
                    }
                    let alpha = coverage / 255.0 * opacity;
                    let (cx0, cx1, cfx) = colour_at.columns[x];
                    for c in 0..3 {
                        let patched = if colour_at.exact {
                            colour[(y * cw + x) * 3 + c]
                        } else {
                            let v = |yy: usize, xx: usize| colour[(yy * cw + xx) * 3 + c];
                            let top = v(cy0, cx0) + (v(cy0, cx1) - v(cy0, cx0)) * cfx;
                            let bottom = v(cy1, cx0) + (v(cy1, cx1) - v(cy1, cx0)) * cfx;
                            top + (bottom - top) * cfy
                        };
                        row[x * 4 + c] = patched * alpha + row[x * 4 + c] * (1.0 - alpha);
                    }
                }
            }
        }
        Ok(())
    }

    /// A fill-like patch: textured colour inside a soft-edged blob, zero
    /// outside it (as stored), at `size`, its blob centred on `centre`.
    fn blob_patch(size: (u32, u32), centre: (f32, f32), radius: f32, seed: u32) -> Value {
        let colour = image::ImageBuffer::from_fn(size.0, size.1, |x, y| {
            let d = ((x as f32 - centre.0).powi(2) + (y as f32 - centre.1).powi(2)).sqrt();
            if d > radius + 2.0 {
                return image::Rgb([0u8, 0, 0]);
            }
            let v = |k: u32| ((x * 31 + y * 17 + seed * 7 + k * 53) % 251) as u8;
            image::Rgb([v(0), v(1), v(2)])
        });
        let mask = image::ImageBuffer::from_fn(size.0, size.1, |x, y| {
            let d = ((x as f32 - centre.0).powi(2) + (y as f32 - centre.1).powi(2)).sqrt();
            image::Luma([((radius + 2.0 - d) * 64.0).clamp(0.0, 255.0) as u8])
        });
        let mut edits = patch_json(
            colour,
            mask,
            if seed.is_multiple_of(2) {
                "gamma"
            } else {
                "srgb"
            },
        );
        edits["aiPatches"][0]["id"] = json!(format!("blob-{seed}"));
        edits
    }

    fn textured_base(width: u32, height: u32) -> Rgba32FImage {
        image::ImageBuffer::from_fn(width, height, |x, y| {
            let v = ((x * 13 + y * 7) % 97) as f32 / 97.0;
            image::Rgba([v, 1.0 - v, v * 0.5, 1.0])
        })
    }

    /// Cutting a layer down to where it can land, and caching it, must give
    /// exactly the picture blending the whole layer gave — at the
    /// photograph's size and not, feathered or not, near the edges too.
    #[test]
    fn a_cut_down_layer_blends_exactly_as_the_whole_one() {
        let photo = (97u32, 61u32);
        let cases = [
            // (stored size, blob centre, radius, feather, opacity)
            ((97u32, 61u32), (40.0f32, 30.0f32), 9.0f32, 0.0f64, 100.0f64),
            ((97, 61), (3.0, 2.0), 6.0, 40.0, 80.0),
            ((97, 61), (94.0, 59.0), 7.0, 0.0, 100.0),
            // Stored smaller and larger than the photograph: sampled.
            ((40, 25), (20.0, 12.0), 5.0, 0.0, 100.0),
            ((40, 25), (38.0, 1.0), 4.0, 70.0, 100.0),
            ((300, 190), (150.0, 90.0), 30.0, 0.0, 55.0),
            ((300, 190), (10.0, 180.0), 25.0, 25.0, 100.0),
        ];
        for (seed, (size, centre, radius, feather, opacity)) in cases.into_iter().enumerate() {
            let mut edits = blob_patch(size, centre, radius, seed as u32);
            edits["aiPatches"][0]["feather"] = json!(feather);
            edits["aiPatches"][0]["opacity"] = json!(opacity);
            for raw_scale in [1.0f32, 4.0] {
                let mut want = textured_base(photo.0, photo.1);
                reference(&mut want, &edits, &display_source(), raw_scale).unwrap();
                // Twice: built, then from the cache.
                for _ in 0..2 {
                    let mut got = textured_base(photo.0, photo.1);
                    composite(
                        &mut got,
                        &edits,
                        &display_source(),
                        None,
                        None,
                        at(raw_scale),
                    )
                    .unwrap();
                    assert!(
                        got.as_raw()
                            .iter()
                            .zip(want.as_raw())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "case {seed} (raw scale {raw_scale}) differs from the whole-layer blend"
                    );
                }
            }
        }
    }

    #[test]
    fn an_empty_mask_leaves_the_photograph_alone() {
        let colour = image::ImageBuffer::from_pixel(8, 8, image::Rgb([200u8, 10, 10]));
        let mask = image::ImageBuffer::from_pixel(8, 8, image::Luma([0u8]));
        let mut edits = patch_json(colour, mask, "srgb");
        edits["aiPatches"][0]["id"] = json!("empty-mask");
        let mut base = textured_base(8, 8);
        let before = base.clone();
        composite(&mut base, &edits, &display_source(), None, None, None).unwrap();
        assert_eq!(base, before);
    }

    /// The key a prepared picture is cached under changes with any change
    /// to a patch's pictures, however small, or its blend; a layer's key
    /// ignores what is applied as it blends; neither looks at the other
    /// attempts a fill keeps.
    #[test]
    fn patch_keys_follow_what_the_render_reads() {
        let base = blob_patch((64, 48), (30.0, 20.0), 8.0, 1)["aiPatches"][0].clone();
        let colour = base["patchData"]["color"].as_str().unwrap().to_string();
        let changed = |f: &dyn Fn(&mut Value)| {
            let mut p = base.clone();
            f(&mut p);
            p
        };
        // One character of a picture, near its middle: a long string is
        // hashed in pieces, and every piece counts.
        let long = "A".repeat(3 << 20);
        let with_long = changed(&|p| p["patchData"]["color"] = json!(long));
        let mut edited = long.clone().into_bytes();
        edited[(3 << 20) / 2] = b'B';
        let with_edited = changed(&|p| {
            p["patchData"]["color"] = json!(String::from_utf8(edited.clone()).unwrap())
        });
        assert_ne!(content_identity(&with_long), content_identity(&with_edited));
        assert_ne!(layer_identity(&with_long), layer_identity(&with_edited));

        let mut flipped = colour.clone().into_bytes();
        let at = flipped.len() / 2;
        flipped[at] = if flipped[at] == b'A' { b'B' } else { b'A' };
        let recoloured = changed(&|p| {
            p["patchData"]["color"] = json!(String::from_utf8(flipped.clone()).unwrap())
        });
        let remasked = changed(&|p| p["patchData"]["mask"] = json!("other"));
        let faded = changed(&|p| p["opacity"] = json!(50.0));
        let feathered = changed(&|p| p["feather"] = json!(10.0));
        let regamma = changed(&|p| p["patchData"]["encoding"] = json!("gamma"));
        let other_attempts = changed(&|p| {
            p["patchData"]["reconstructVariants"] = json!([{"id": "attempt-1", "color": "x"}]);
            p["patchData"]["replacementOriginal"] = json!({"color": "y"});
        });

        let key = content_identity(&base);
        for other in [&recoloured, &remasked, &faded, &feathered, &regamma] {
            assert_ne!(key, content_identity(other));
        }
        assert_eq!(key, content_identity(&other_attempts));
        assert_eq!(key, content_identity(&base.clone()));

        let layer = layer_identity(&base);
        for other in [&recoloured, &remasked, &feathered, &regamma] {
            assert_ne!(layer, layer_identity(other));
        }
        assert_eq!(layer, layer_identity(&faded));
        assert_eq!(layer, layer_identity(&other_attempts));
    }

    /// A patch whose pictures change must not be served its old layer.
    #[test]
    fn a_changed_patch_is_not_served_its_old_layer() {
        let make = |value: u8| {
            let colour = image::ImageBuffer::from_pixel(6, 6, image::Rgb([value, value, value]));
            let mask = image::ImageBuffer::from_pixel(6, 6, image::Luma([255u8]));
            let mut edits = patch_json(colour, mask, "gamma");
            edits["aiPatches"][0]["id"] = json!("same-id");
            edits
        };
        for value in [40u8, 200] {
            let mut base =
                image::ImageBuffer::from_pixel(6, 6, image::Rgba([0.0f32, 0.0, 0.0, 1.0]));
            composite(&mut base, &make(value), &display_source(), None, None, None).unwrap();
            let want = (value as f32 / 255.0).powf(STORED_GAMMA);
            assert!((base.get_pixel(3, 3)[0] - want).abs() < 1e-5);
        }
    }

    /// Every stored fill in a real sidecar composites exactly as before.
    /// Needs the test photographs: `cargo test -- --ignored real_fills`.
    #[test]
    #[ignore]
    fn real_fills_composite_exactly_as_before() {
        for name in [
            "DSC08212.JPG",
            "DSC08265.JPG",
            "DSC08226.JPG",
            "DSC08203.JPG",
        ] {
            let path = format!("/Users/chrismanning/Desktop/Test Photos/{name}.dri");
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let side: Value = serde_json::from_str(&text).unwrap();
            let edits = &side["adjustments"];
            let Some(first) = visible(edits).first().map(|p| (*p).clone()) else {
                continue;
            };
            let size = decode_layer(first["patchData"]["color"].as_str().unwrap())
                .unwrap()
                .dimensions();
            for feather in [None, Some(30.0)] {
                let mut edits = edits.clone();
                if let Some(f) = feather {
                    for p in edits["aiPatches"].as_array_mut().unwrap() {
                        p["feather"] = json!(f);
                    }
                }
                let mut want = textured_base(size.0, size.1);
                reference(&mut want, &edits, &display_source(), 1.0).unwrap();
                let mut got = textured_base(size.0, size.1);
                composite(&mut got, &edits, &display_source(), None, None, None).unwrap();
                let same = got
                    .as_raw()
                    .iter()
                    .zip(want.as_raw())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{name} (feather {feather:?}) differs");
                eprintln!(
                    "{name} feather {feather:?}: identical, {} patches",
                    visible(&edits).len()
                );
            }
        }
    }
}
