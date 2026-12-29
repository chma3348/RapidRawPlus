//! How a RAW opens: through its camera's own colour profile, as Lightroom
//! opens it (docs/raw-look.md). The profiles are Adobe's, read from the
//! person's own Lightroom or Camera Raw installation; none is shipped.
//!
//! The steps are the DNG specification's: white-balanced camera RGB, clipped
//! where the sensor clipped; the camera's matrix, blended between its
//! tungsten and daylight versions by the light the photo was taken in; the
//! profile's hue/saturation map and look table; the chosen look's table; and
//! a base curve on the largest and smallest channel, the middle one keeping
//! its place between them, so hues hold. The curve is ours, fitted to
//! Lightroom's exports of unedited RAWs (`BASE_CURVE`).
//!
//! The result is a finished picture. It goes back through the captured input
//! transform, as a JPEG does, so the output transform shows it as it is
//! instead of laying a second look over it.
//!
//! A RAW whose edits predate this keeps the earlier look, `classic`
//! (raw_look.rs), until the person changes it; so does one whose camera has
//! no profile here.
use super::{
    application::LIGHT_FROM,
    config::{Primaries, ReferenceDomain, SourceColor, Transfer},
    cube::CapturedInput,
    input::DecodedFrame,
    spaces,
};
use anyhow::{Context, Result, bail, ensure};
use glam::{DMat3, DVec3};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
};

/// The edit key holding a RAW's profile.
pub const KEY: &str = "v3RawProfile";
const CLASSIC: &str = "classic";
const DEFAULT: &str = "adobe-color";
/// Adobe Color as Adobe has it, for a photo whose camera look it takes over.
const PLAIN: &str = "adobe-color-plain";
const STANDARD: &str = "adobe-standard";
const CAMERA_PREFIX: &str = "camera:";
/// Adobe's own looks: id, and the name of its file and in the menu.
const LOOKS: [(&str, &str); 4] = [
    (DEFAULT, "Adobe Color"),
    (PLAIN, "Adobe Color"),
    ("adobe-portrait", "Adobe Portrait"),
    ("adobe-neutral", "Adobe Neutral"),
];

/// The profile a RAW is developed through, by id.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProfileId(String);

impl Default for ProfileId {
    fn default() -> Self {
        Self(DEFAULT.into())
    }
}

impl ProfileId {
    pub fn classic() -> Self {
        Self(CLASSIC.into())
    }
    pub fn is_classic(&self) -> bool {
        self.0 == CLASSIC
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
    /// The edit's profile; without one, the default. Saved edits that
    /// predate profiles say `classic` by the time they get here (`stamp`).
    pub fn from_edits(edits: &Value) -> Self {
        edits
            .get(KEY)
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map_or_else(Self::default, |id| Self(id.into()))
    }
}

/// Reads a sidecar's adjustments. An edit saved before RAWs had profiles was
/// made on the classic look, and says so from here on: it must not change
/// under the person. An unedited photo has nothing to keep.
pub fn stamp<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Value, D::Error> {
    let mut adjustments = <Value as serde::Deserialize>::deserialize(deserializer)?;
    if has_a_look_to_keep(&adjustments) {
        // Edits on a camera profile measure the whole photo's light; those
        // from before measured what was left by the crop and straightening.
        let classic = adjustments.get(KEY).is_none_or(|p| p == CLASSIC);
        if classic && is_cropped(&adjustments) {
            name(&mut adjustments, LIGHT_FROM, "crop");
        }
        name_profile(&mut adjustments, ProfileId::classic());
    }
    Ok(adjustments)
}

/// Whether saved adjustments were chosen on what the photo looked like then.
/// Stricter than the grid's "edited" badge (`is_image_edited`), which leaves
/// out settings that move no slider: a look pinned as it was, highlight
/// recovery turned off, flat-field correction, and a crop from the photo's
/// top left corner.
fn has_a_look_to_keep(adjustments: &Value) -> bool {
    let set = |key: &str| adjustments.get(key).is_some_and(|v| !v.is_null());
    crate::image_processing::is_image_edited(adjustments, true, None)
        || set("v3Pipeline")
        || set("flatFieldProfile")
        || set("crop")
        || adjustments
            .get("v3RawRecovery")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "off")
}

/// Whether the picture shown is not all of the photo, or has black corners.
fn is_cropped(adjustments: &Value) -> bool {
    use crate::image_processing::{get_geometry_params_from_json, is_geometry_identity};
    adjustments.get("crop").is_some_and(|c| !c.is_null())
        || adjustments["rotation"].as_f64().is_some_and(|r| r != 0.0)
        || !is_geometry_identity(&get_geometry_params_from_json(adjustments))
}

fn name_profile(adjustments: &mut Value, profile: ProfileId) {
    name(adjustments, KEY, profile.0);
}

fn name(adjustments: &mut Value, key: &str, value: impl Into<Value>) {
    if adjustments.get(key).is_none()
        && let Some(edits) = adjustments.as_object_mut()
    {
        edits.insert(key.into(), value.into());
    }
}

/// Takes the profile off a photo that isn't a RAW: it has none, and reading
/// a sidecar's text alone can't tell. The photo's name is the sidecar's,
/// less its extension and, for a virtual copy, the copy's id.
pub fn only_for_raws(sidecar: &std::path::Path, adjustments: &mut Value) {
    let photo = sidecar.with_extension("");
    if !crate::formats::is_raw_file(&photo)
        && !crate::formats::is_raw_file(photo.with_extension(""))
    {
        if has_a_look_to_keep(adjustments) && is_cropped(adjustments) {
            name(adjustments, LIGHT_FROM, "crop");
        }
        if let Some(edits) = adjustments.as_object_mut() {
            edits.remove(KEY);
        }
    }
}

/// Before a sidecar changed by a library command is saved (settings pasted,
/// Auto Adjust, a merge's own settings): a photo with no edit until now was
/// showing the default profile, and its first edit has to say so, or the
/// next read would take it for one that predates profiles.
pub fn name_default(adjustments: &mut Value) {
    if has_a_look_to_keep(adjustments) {
        name_profile(adjustments, ProfileId::default());
        name(adjustments, LIGHT_FROM, "photo");
    }
}

// ---- The base curve ----

/// Exposure given to every RAW before the profile's tables, in stops.
const BASE_EV: f32 = 0.15;
/// First knot of `BASE_CURVE`, in stops below white; the last is white.
const CURVE_START: f32 = -13.0;
/// Linear light out for linear light in, knots even in stops: Lightroom's
/// rendering with Adobe Color, fitted to its exports of seven unedited RAWs
/// from two cameras, smoothed. Left out of the fit in turn, each photo comes
/// within 0.9 L (Oklab x100, rms) of Lightroom's.
const BASE_CURVE: [f32; 48] = [
    4.515557e-6,
    5.0273893e-6,
    5.7465213e-6,
    6.7437118e-6,
    8.125034e-6,
    1.0050423e-5,
    1.2763721e-5,
    1.664192e-5,
    2.2277107e-5,
    3.061497e-5,
    4.3192234e-5,
    6.2548075e-5,
    9.2933326e-5,
    0.00014141203,
    0.00021872477,
    0.0003395421,
    0.00052120426,
    0.0007807051,
    0.0011315553,
    0.0015839745,
    0.0021516397,
    0.0028644667,
    0.0037838211,
    0.0050175483,
    0.006735333,
    0.009185769,
    0.012714907,
    0.01778202,
    0.02496681,
    0.0349626,
    0.048567206,
    0.06668394,
    0.090350755,
    0.12075745,
    0.15918519,
    0.20681415,
    0.26437765,
    0.33173844,
    0.40758502,
    0.4894222,
    0.5739129,
    0.65746033,
    0.73675174,
    0.8091201,
    0.872676,
    0.92622364,
    0.9689661,
    1.0,
];

fn base_curve(v: f32) -> f32 {
    let last = BASE_CURVE.len() - 1;
    if v <= 0.0 {
        return 0.0;
    }
    let at = (v.log2() - CURVE_START) / -CURVE_START * last as f32;
    if at <= 0.0 {
        return BASE_CURVE[0] * v / CURVE_START.exp2();
    }
    if at >= last as f32 {
        return 1.0;
    }
    let (i, f) = (at as usize, at.fract());
    BASE_CURVE[i] * (1.0 - f) + BASE_CURVE[i + 1] * f
}

fn encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn decode(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// A smooth, never-reversing curve through points (Fritsch-Carlson).
#[derive(Clone, Debug, Default)]
struct Spline {
    x: Vec<f32>,
    y: Vec<f32>,
    slope: Vec<f32>,
}

impl Spline {
    fn new(points: &[[f32; 2]]) -> Result<Self> {
        ensure!(points.len() >= 2, "A curve needs two points");
        ensure!(
            points.iter().flatten().all(|v| v.is_finite())
                && points
                    .windows(2)
                    .all(|w| w[1][0] > w[0][0] && w[1][1] >= w[0][1]),
            "A curve must rise"
        );
        let x: Vec<f32> = points.iter().map(|p| p[0]).collect();
        let y: Vec<f32> = points.iter().map(|p| p[1]).collect();
        let d: Vec<f32> = (1..x.len())
            .map(|i| (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
            .collect();
        let n = x.len();
        let slope = (0..n)
            .map(|i| match i {
                0 => d[0],
                i if i == n - 1 => d[n - 2],
                i if d[i - 1] * d[i] <= 0.0 => 0.0,
                i => {
                    let (a, b) = (x[i] - x[i - 1], x[i + 1] - x[i]);
                    let (w1, w2) = (2.0 * b + a, b + 2.0 * a);
                    (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
                }
            })
            .collect();
        Ok(Self { x, y, slope })
    }
    fn at(&self, v: f32) -> f32 {
        let n = self.x.len();
        if v <= self.x[0] {
            return self.y[0];
        }
        if v >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let i = self.x.partition_point(|x| *x <= v) - 1;
        let h = self.x[i + 1] - self.x[i];
        let t = (v - self.x[i]) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.y[i]
            + (t3 - 2.0 * t2 + t) * h * self.slope[i]
            + (-2.0 * t3 + 3.0 * t2) * self.y[i + 1]
            + (t3 - t2) * h * self.slope[i + 1]
    }
    fn inverse(&self) -> Result<Self> {
        Self::new(
            &(0..=256)
                .map(|i| i as f32 / 256.0)
                .map(|x| [self.at(x), x])
                .collect::<Vec<_>>(),
        )
    }
}

// ---- Tables ----

/// A hue, saturation and value table: hue turned in degrees, saturation and
/// value multiplied.
#[derive(Clone, Debug, PartialEq)]
struct Table {
    hues: usize,
    saturations: usize,
    values: usize,
    data: Vec<[f32; 3]>,
    /// Its values are spaced along the sRGB curve rather than evenly.
    encoded: bool,
}

fn to_hsv(c: [f32; 3]) -> [f32; 3] {
    let v = c[0].max(c[1]).max(c[2]);
    let gap = v - c[0].min(c[1]).min(c[2]);
    if gap <= 0.0 {
        return [0.0, 0.0, v];
    }
    let h = if c[0] == v {
        (c[1] - c[2]) / gap
    } else if c[1] == v {
        2.0 + (c[2] - c[0]) / gap
    } else {
        4.0 + (c[0] - c[1]) / gap
    };
    [if h < 0.0 { h + 6.0 } else { h }, gap / v, v]
}

fn from_hsv([h, s, v]: [f32; 3]) -> [f32; 3] {
    if s <= 0.0 {
        return [v; 3];
    }
    let h = h.rem_euclid(6.0);
    let f = h.fract();
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match h as u32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

impl Table {
    fn new(dims: [usize; 3], values: &[f32], encoded: bool) -> Result<Self> {
        let [hues, saturations, count] = dims;
        ensure!(
            (1..=360).contains(&hues)
                && (2..=256).contains(&saturations)
                && (1..=256).contains(&count)
                && values.len() == hues * saturations * count * 3
                && values.iter().all(|v| v.is_finite()),
            "Unusable profile table"
        );
        let data = values.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        Ok(Self {
            hues,
            saturations,
            values: count,
            data,
            encoded,
        })
    }
    fn blend(&self, other: &Self, share: f32) -> Result<Self> {
        ensure!(
            self.data.len() == other.data.len(),
            "Mismatched profile maps"
        );
        let mut mixed = self.clone();
        for (a, b) in mixed.data.iter_mut().zip(&other.data) {
            for k in 0..3 {
                a[k] = a[k] * share + b[k] * (1.0 - share);
            }
        }
        Ok(mixed)
    }
    fn apply(&self, colour: [f32; 3]) -> [f32; 3] {
        let [h, s, v] = to_hsv(colour);
        let place = if self.encoded { encode(v) } else { v };
        let split = |at: f32, count: usize| {
            let i = (at as usize).min(count.saturating_sub(2));
            (i, at - i as f32)
        };
        let at_hue = h * self.hues as f32 / 6.0;
        let h0 = (at_hue as usize).min(self.hues - 1);
        let (fh, h1) = (at_hue - h0 as f32, (h0 + 1) % self.hues);
        let (s0, fs) = split(s.min(1.0) * (self.saturations - 1) as f32, self.saturations);
        let (v0, fv) = split(place.min(1.0) * (self.values - 1) as f32, self.values);
        let mut e = [0f32; 3];
        for (vi, wv) in [(v0, 1.0 - fv), (v0 + 1, fv)] {
            if wv == 0.0 {
                continue;
            }
            for (hi, wh) in [(h0, 1.0 - fh), (h1, fh)] {
                for (si, ws) in [(s0, 1.0 - fs), (s0 + 1, fs)] {
                    let entry = self.data[(vi * self.hues + hi) * self.saturations + si];
                    for k in 0..3 {
                        e[k] += entry[k] * wv * wh * ws;
                    }
                }
            }
        }
        let value = if self.encoded {
            decode((place * e[2]).max(0.0))
        } else {
            v * e[2].max(0.0)
        };
        from_hsv([h + e[0] / 60.0, (s * e[1]).clamp(0.0, 1.0), value])
    }
}

// ---- Reading a camera profile (.dcp) ----

#[derive(Clone, Debug)]
struct CameraProfile {
    name: String,
    /// XYZ to camera, and white-balanced camera to XYZ (D50), for the two
    /// lights the camera was measured under.
    colour: [DMat3; 2],
    forward: [DMat3; 2],
    /// Those lights' temperatures in kelvin.
    light: [f64; 2],
    map: Option<[Table; 2]>,
    look: Option<Table>,
    curve: Option<Spline>,
}

impl CameraProfile {
    fn parse(d: &[u8]) -> Result<Self> {
        let u16_at = |at: usize| -> Option<u16> {
            Some(u16::from_le_bytes(d.get(at..at + 2)?.try_into().ok()?))
        };
        let u32_at = |at: usize| -> Option<u32> {
            Some(u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?))
        };
        ensure!(d.starts_with(b"IIRC"), "Not a camera profile");
        let start = u32_at(4).context("Truncated profile")? as usize;
        let count = u16_at(start).context("Truncated profile")? as usize;
        let mut tags = HashMap::new();
        for i in 0..count {
            let e = start + 2 + 12 * i;
            let (Some(tag), Some(kind), Some(n), Some(value)) =
                (u16_at(e), u16_at(e + 2), u32_at(e + 4), u32_at(e + 8))
            else {
                bail!("Truncated profile");
            };
            let size = match kind {
                1 | 2 | 6 | 7 => 1,
                3 | 8 => 2,
                5 | 10 | 12 => 8,
                _ => 4,
            };
            let n = n as usize;
            let inline = n.checked_mul(size).context("Oversized profile tag")? <= 4;
            tags.insert(tag, (kind, n, if inline { e + 8 } else { value as usize }));
        }
        let numbers = |tag: u16| -> Option<Vec<f64>> {
            let &(kind, n, at) = tags.get(&tag)?;
            // Never more numbers than the file has bytes.
            (n <= d.len()).then_some(())?;
            (0..n)
                .map(|i| match kind {
                    3 => Some(f64::from(u16_at(at + 2 * i)?)),
                    4 => Some(f64::from(u32_at(at + 4 * i)?)),
                    10 => {
                        let below = u32_at(at + 8 * i + 4)? as i32;
                        (below != 0)
                            .then_some(f64::from(u32_at(at + 8 * i)? as i32) / f64::from(below))
                    }
                    11 => Some(f64::from(f32::from_bits(u32_at(at + 4 * i)?))),
                    _ => None,
                })
                .collect()
        };
        let matrix = |tag: u16| -> Result<DMat3> {
            let v: [f64; 9] = numbers(tag)
                .and_then(|v| v.try_into().ok())
                .context("The profile lacks a colour matrix")?;
            let m = DMat3::from_cols_array(&v).transpose();
            ensure!(
                m.is_finite() && m.determinant().abs() > 1e-9,
                "Unusable matrix"
            );
            Ok(m)
        };
        let light = |tag: u16| -> Result<f64> {
            match numbers(tag).and_then(|v| v.first().copied()) {
                Some(17.) => Ok(2850.),
                Some(21.) => Ok(6504.),
                other => bail!("Unsupported profile light {other:?}"),
            }
        };
        let table = |dims: u16, data: u16, encoding: u16| -> Result<Option<Table>> {
            let (Some(dims), Some(data)) = (numbers(dims), numbers(data)) else {
                return Ok(None);
            };
            ensure!(dims.len() == 3, "Unusable profile table");
            let values: Vec<f32> = data.iter().map(|v| *v as f32).collect();
            let encoded = numbers(encoding).is_some_and(|v| v.first() == Some(&1.));
            Table::new(
                [dims[0], dims[1], dims[2]].map(|v| v as usize),
                &values,
                encoded,
            )
            .map(Some)
        };
        let maps = (table(50937, 50938, 51107)?, table(50937, 50939, 51107)?);
        let curve = numbers(50940)
            .map(|v| {
                let points: Vec<[f32; 2]> = v
                    .chunks_exact(2)
                    .map(|p| [p[0] as f32, p[1] as f32])
                    .collect();
                Spline::new(&points)
            })
            .transpose()?;
        let name = tags
            .get(&50936)
            .and_then(|&(_, n, at)| d.get(at..at.checked_add(n)?))
            .map(|b| {
                String::from_utf8_lossy(b)
                    .trim_end_matches('\0')
                    .to_string()
            })
            .unwrap_or_default();
        Ok(Self {
            name,
            colour: [matrix(50721)?, matrix(50722)?],
            forward: [matrix(50964)?, matrix(50965)?],
            light: [light(50778)?, light(50779)?],
            map: maps.0.zip(maps.1).map(|(a, b)| [a, b]),
            look: table(50981, 50982, 51108)?,
            curve,
        })
    }

    /// How much of the first light's measurement suits a light of this
    /// colour (CIE xy): by its temperature, even in mireds.
    fn share(&self, x: f64, y: f64) -> f64 {
        // McCamy's approximation.
        let n = (x - 0.3320) / (0.1858 - y);
        let kelvin = (449. * n.powi(3) + 3525. * n * n + 6823.3 * n + 5520.33).clamp(1500., 5e4);
        ((1. / kelvin - 1. / self.light[1]) / (1. / self.light[0] - 1. / self.light[1]))
            .clamp(0., 1.)
    }

    /// `share` for the light a camera reading of white was taken in: the
    /// matrix that tells the light depends on it, so it is found in turns.
    fn share_for(&self, white: DVec3) -> f64 {
        let (mut x, mut y) = (0.3457, 0.3585);
        for _ in 0..30 {
            let g = self.share(x, y);
            let xyz = (self.colour[0] * g + self.colour[1] * (1. - g)).inverse() * white;
            let sum = xyz.element_sum();
            if !sum.is_finite() || sum.abs() < 1e-9 {
                break;
            }
            let (nx, ny) = (xyz.x / sum, xyz.y / sum);
            let moved = (nx - x).abs() + (ny - y).abs();
            (x, y) = (nx, ny);
            if moved < 1e-9 {
                break;
            }
        }
        self.share(x, y)
    }
}

// ---- Reading one of Adobe's looks (.xmp) ----

#[derive(Clone, Debug)]
struct Look {
    table: Table,
    /// Its tone curve, sRGB-encoded in and out.
    curve: Spline,
}

/// Base 85, five characters to four bytes, both least significant first; the
/// alphabet and layout as LightCraft documents them (color_table/decode.rs,
/// github.com/storytold/lightcraft, MIT or Apache-2.0).
fn base85(text: &str) -> Result<Vec<u8>> {
    const ALPHABET: &[u8; 85] =
        b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#";
    let digits: Vec<u32> = text
        .bytes()
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| ALPHABET.iter().position(|a| *a == c).map(|i| i as u32))
        .collect::<Option<_>>()
        .context("Unexpected character in a look's table")?;
    let mut out = Vec::with_capacity(digits.len() / 5 * 4 + 4);
    for group in digits.chunks(5) {
        let value = group
            .iter()
            .rev()
            .fold(0u32, |a, d| a.wrapping_mul(85).wrapping_add(*d));
        out.extend_from_slice(&value.to_le_bytes()[..group.len() - 1]);
    }
    Ok(out)
}

impl Look {
    fn parse(xmp: &str) -> Result<Self> {
        use std::io::Read;
        let document = roxmltree::Document::parse(xmp)?;
        let settings = document
            .descendants()
            .find(|n| n.attributes().any(|a| a.name() == "LookTable"))
            .context("This look has no table")?;
        let attribute = |name: &str| {
            settings
                .attributes()
                .find(|a| a.name() == name)
                .map(|a| a.value().to_string())
        };
        let id = attribute("LookTable").context("This look has no table")?;
        let packed = base85(&attribute(&format!("Table_{id}")).context("The table is missing")?)?;
        let mut data = Vec::new();
        // The largest table `Table::new` takes, and no more.
        flate2::read::ZlibDecoder::new(packed.get(4..).context("Truncated table")?)
            .take(1 << 26)
            .read_to_end(&mut data)?;
        let word = |at: usize| -> Result<u32> {
            Ok(u32::from_le_bytes(
                data.get(at..at + 4)
                    .context("Truncated table")?
                    .try_into()?,
            ))
        };
        ensure!(
            word(0)? == 0 && word(4)? == 1,
            "An unknown kind of look table"
        );
        let dims = [word(8)? as usize, word(12)? as usize, word(16)? as usize];
        let end = dims
            .iter()
            .try_fold(12usize, |a, d| a.checked_mul(*d))
            .and_then(|n| n.checked_add(20))
            .context("Oversized look table")?;
        let values: Vec<f32> = data
            .get(20..end)
            .context("Truncated table")?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let table = Table::new(dims, &values, word(end)? == 1)?;
        let points: Vec<[f32; 2]> = settings
            .descendants()
            .find(|n| n.tag_name().name() == "ToneCurvePV2012")
            .map(|n| {
                n.descendants()
                    .filter(|n| n.tag_name().name() == "li")
                    .filter_map(|n| {
                        let (x, y) = n.text()?.split_once(',')?;
                        Some([
                            x.trim().parse::<f32>().ok()? / 255.0,
                            y.trim().parse::<f32>().ok()? / 255.0,
                        ])
                    })
                    .collect()
            })
            .unwrap_or_default();
        let curve = if points.is_empty() {
            Spline::new(&[[0.0, 0.0], [1.0, 1.0]])?
        } else {
            Spline::new(&points)?
        };
        Ok(Self { table, curve })
    }
}

// ---- Where the profiles are ----

/// The app's own copies of the profiles its photos use, so an edit still
/// renders alike after Lightroom is updated or removed. Set at launch.
static KEPT: RwLock<Option<PathBuf>> = RwLock::new(None);

pub fn keep_profiles_in(folder: PathBuf) {
    if let Ok(mut kept) = KEPT.write() {
        *kept = Some(folder);
    }
}

/// Where Adobe's applications keep camera profiles, and looks.
fn adobe_folders() -> Vec<(PathBuf, PathBuf)> {
    let mut roots = Vec::new();
    for app in [
        "/Applications/Adobe Lightroom CC/Adobe Lightroom.app",
        "/Applications/Adobe Lightroom Classic/Adobe Lightroom Classic.app",
    ] {
        roots.push(PathBuf::from(app).join("Contents/Resources"));
    }
    roots.push("/Library/Application Support/Adobe/CameraRaw".into());
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(PathBuf::from(home).join("Library/Application Support/Adobe/CameraRaw"));
    }
    if let Some(data) = std::env::var_os("ProgramData") {
        roots.push(PathBuf::from(data).join("Adobe/CameraRaw"));
    }
    roots
        .into_iter()
        .map(|r| {
            (
                r.join("CameraProfiles"),
                r.join("Settings/Adobe/Profiles/Adobe Raw"),
            )
        })
        .collect()
}

/// The camera as Adobe's file names have it: maker and model, without a
/// maker said twice ("Canon Canon EOS R5").
fn camera_name(make: &str, model: &str) -> String {
    let (make, model) = (make.trim(), model.trim());
    if model.to_lowercase().starts_with(&make.to_lowercase()) {
        model.to_string()
    } else {
        format!("{make} {model}")
    }
}

/// Safe as one part of a path.
fn plain(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\', ':']) && !name.contains("..")
}

fn standard_file(camera: &str) -> String {
    format!("{camera} Adobe Standard.dcp")
}

/// A profile file's bytes: the app's copy, else Adobe's, which is then kept.
fn profile_bytes(name: &str, places: &[PathBuf]) -> Result<Vec<u8>> {
    let kept = KEPT.read().ok().and_then(|k| k.clone());
    if let Some(bytes) = kept.as_ref().and_then(|k| std::fs::read(k.join(name)).ok()) {
        return Ok(bytes);
    }
    let bytes = places
        .iter()
        .find_map(|p| std::fs::read(p).ok())
        .with_context(|| format!("No \"{name}\" found: it comes with Lightroom or Camera Raw"))?;
    if let Some(folder) = kept {
        let copied = std::fs::create_dir_all(&folder)
            .and_then(|_| tempfile::NamedTempFile::new_in(&folder))
            .and_then(|mut f| std::io::Write::write_all(&mut f, &bytes).map(|_| f))
            .and_then(|f| f.persist(folder.join(name)).map_err(|e| e.error));
        if let Err(e) = copied {
            log::warn!("Could not keep a copy of {name}: {e}");
        }
    }
    Ok(bytes)
}

#[derive(Clone)]
struct Loaded {
    profile: Arc<CameraProfile>,
    look: Option<Arc<Look>>,
}

fn load(id: &ProfileId, camera: &str) -> Result<Loaded> {
    static LOADED: Mutex<Option<HashMap<(ProfileId, String), Loaded>>> = Mutex::new(None);
    let key = (id.clone(), camera.to_string());
    if let Ok(cache) = LOADED.lock()
        && let Some(found) = cache.as_ref().and_then(|c| c.get(&key))
    {
        return Ok(found.clone());
    }
    ensure!(plain(camera), "Unusable camera name");
    let folders = adobe_folders();
    let (file, places): (String, Vec<PathBuf>) =
        if let Some(name) = id.as_str().strip_prefix(CAMERA_PREFIX) {
            ensure!(plain(name), "Unusable profile name");
            let file = format!("{camera} {name}.dcp");
            let places = folders
                .iter()
                .map(|(p, _)| p.join("Camera").join(camera).join(&file))
                .collect();
            (file, places)
        } else {
            let file = standard_file(camera);
            let places = folders
                .iter()
                .map(|(p, _)| p.join("Adobe Standard").join(&file))
                .collect();
            (file, places)
        };
    let look = match LOOKS.iter().find(|(look, _)| *look == id.as_str()) {
        Some((_, name)) => Some(read_look(name, &folders)?),
        None => {
            ensure!(
                id.as_str() == STANDARD || id.as_str().starts_with(CAMERA_PREFIX),
                "Unknown RAW profile \"{}\"",
                id.as_str()
            );
            None
        }
    };
    let profile = CameraProfile::parse(&profile_bytes(&file, &places)?)
        .with_context(|| format!("Could not read {file}"))?;
    let loaded = Loaded {
        profile: Arc::new(profile),
        look,
    };
    if let Ok(mut cache) = LOADED.lock() {
        cache
            .get_or_insert_with(HashMap::new)
            .insert(key, loaded.clone());
    }
    Ok(loaded)
}

fn read_look(name: &str, folders: &[(PathBuf, PathBuf)]) -> Result<Arc<Look>> {
    let file = format!("{name}.xmp");
    let places: Vec<PathBuf> = folders.iter().map(|(_, l)| l.join(&file)).collect();
    let text = String::from_utf8(profile_bytes(&file, &places)?)?;
    let look = Look::parse(&text).with_context(|| format!("Could not read {file}"))?;
    Ok(Arc::new(look))
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Choice {
    pub id: String,
    pub name: String,
}

/// The profiles there are for this camera, in the order to offer them; empty
/// when it has none (no Lightroom here, or a camera Adobe has no profile
/// for). `film`: it was shot in the camera's FL look, which Adobe Color then
/// has, and there is one without.
pub fn choices(make: &str, model: &str, film: bool) -> Vec<Choice> {
    let camera = camera_name(make, model);
    if !plain(&camera) {
        return Vec::new();
    }
    let mut found: Vec<Choice> = LOOKS
        .iter()
        .filter(|(id, _)| film || *id != PLAIN)
        .map(|(id, name)| match *id {
            DEFAULT if film => (id.to_string(), format!("{name} + camera FL")),
            _ => (id.to_string(), name.to_string()),
        })
        .chain([(STANDARD.to_string(), "Adobe Standard".to_string())])
        .filter(|(id, _)| load(&ProfileId(id.clone()), &camera).is_ok())
        .map(|(id, name)| Choice { id, name })
        .collect();
    let prefix = format!("{camera} ");
    let mut own: Vec<Choice> = Vec::new();
    for (profiles, _) in adobe_folders() {
        let Ok(files) = std::fs::read_dir(profiles.join("Camera").join(&camera)) else {
            continue;
        };
        for file in files.flatten() {
            let file = file.file_name().to_string_lossy().into_owned();
            if let Some(name) = file
                .strip_prefix(&prefix)
                .and_then(|n| n.strip_suffix(".dcp"))
                && plain(name)
                && !own
                    .iter()
                    .any(|c| c.id.strip_prefix(CAMERA_PREFIX) == Some(name))
            {
                own.push(Choice {
                    id: format!("{CAMERA_PREFIX}{name}"),
                    name: name.to_string(),
                });
            }
        }
    }
    own.sort_by(|a, b| a.name.cmp(&b.name));
    found.extend(own);
    found
}

// ---- Developing ----

/// XYZ (D50) to linear ProPhoto RGB, and ProPhoto to linear sRGB (D65,
/// Bradford), by rows.
const XYZ_TO_PROPHOTO: [[f64; 3]; 3] = [
    [1.345_943_3, -0.255_607_5, -0.051_111_8],
    [-0.544_598_9, 1.508_167_3, 0.020_535_1],
    [0.0, 0.0, 1.211_812_8],
];
const PROPHOTO_TO_SRGB: [[f64; 3]; 3] = [
    [2.034_367_7, -0.727_560_0, -0.306_798_5],
    [-0.228_822_6, 1.231_725_4, -0.002_921_6],
    [-0.008_557_7, -0.153_276_1, 1.161_844_0],
];

type Rows = [[f32; 3]; 3];

fn rows(m: DMat3) -> Rows {
    let c = m.transpose().to_cols_array_2d();
    c.map(|r| r.map(|v| v as f32))
}

fn by_rows(m: &[[f64; 3]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(m).transpose()
}

fn mul(m: &Rows, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

/// Everything one photo's pixels go through, to linear sRGB as displayed.
struct Development {
    to_prophoto: Rows,
    to_srgb: Rows,
    map: Option<Table>,
    looks: Vec<Table>,
    gain: f32,
    tone: Box<dyn Fn(f32) -> f32 + Send + Sync>,
    /// With the colours of the camera's FL look.
    film: bool,
}

impl Development {
    /// `gains`: the photo's white balance, green at one.
    fn new(loaded: &Loaded, colour_look: Option<&Look>, gains: DVec3) -> Result<Self> {
        let profile = &loaded.profile;
        let white = gains.recip() / gains.recip().max_element();
        let share = profile.share_for(white);
        let forward = profile.forward[0] * share + profile.forward[1] * (1. - share);
        let map = profile
            .map
            .as_ref()
            .map(|[a, b]| a.blend(b, share as f32))
            .transpose()?;
        let mut looks: Vec<Table> = profile.look.iter().cloned().collect();
        looks.extend(loaded.look.iter().map(|l| l.table.clone()));
        // `BASE_CURVE` was fitted with Adobe Color's own curve in it: take
        // that off and put the chosen look's on.
        let tone: Box<dyn Fn(f32) -> f32 + Send + Sync> =
            match (&profile.curve, &loaded.look, colour_look) {
                (Some(own), _, _) => {
                    let own = own.clone();
                    Box::new(move |v| own.at(v))
                }
                (None, chosen, Some(colour)) => {
                    let off = colour.curve.inverse()?;
                    let on = chosen.as_ref().map(|l| l.curve.clone());
                    Box::new(move |v| {
                        let base = off.at(encode(base_curve(v)));
                        decode(on.as_ref().map_or(base, |c| c.at(base)))
                    })
                }
                (None, _, None) => Box::new(base_curve),
            };
        Ok(Self {
            to_prophoto: rows(by_rows(&XYZ_TO_PROPHOTO) * forward),
            to_srgb: rows(by_rows(&PROPHOTO_TO_SRGB)),
            map,
            looks,
            gain: BASE_EV.exp2(),
            tone,
            film: false,
        })
    }

    /// White-balanced camera RGB (green's ceiling at one) to linear sRGB.
    fn pixel(&self, camera: [f32; 3]) -> [f32; 3] {
        // No channel past green's ceiling: where the sensor clipped, white
        // stays white and a sunset goes to gold, then white.
        let c = mul(&self.to_prophoto, camera.map(|v| v.clamp(0.0, 1.0))).map(|v| v.max(0.0));
        let c = self.map.as_ref().map_or(c, |t| t.apply(c));
        let mut c = c.map(|v| (v * self.gain).min(1.0));
        for look in &self.looks {
            c = look.apply(c).map(|v| v.min(1.0));
        }
        let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
        let (top, bottom) = ((self.tone)(hi), (self.tone)(lo));
        let c = if hi > lo {
            c.map(|v| bottom + (top - bottom) * (v - lo) / (hi - lo))
        } else {
            [top; 3]
        };
        let mut c = mul(&self.to_srgb, c);
        if self.film {
            // The look was measured on what is shown; what lies past sRGB's
            // edge moves along with it.
            let shown = ease_into_srgb(c);
            let film = super::camera_look::film(shown);
            c = std::array::from_fn(|k| c[k] + film[k] - shown[k]);
        }
        ease_into_srgb(c)
    }
}

/// Colours past sRGB's edge brought inside it: too bright a channel stops at
/// the top, as Lightroom's export does, so a red light stays red rather than
/// paling; one below zero ends at nothing, also as Lightroom's does, but
/// gets there along a curve: the display's steep start turned noise about a
/// hard stop into speckle.
///
/// The curve has to be short. One that left a blue light some red (more of
/// it the further past the edge it was) turned every blue lamp violet, 5 to
/// 7 degrees off both the camera's own picture and Lightroom's.
fn ease_into_srgb(c: [f32; 3]) -> [f32; 3] {
    const EDGE: f32 = 0.97;
    let c = c.map(|v| v.min(1.0));
    let peak = c[0].max(c[1]).max(c[2]);
    if peak <= 0.0 {
        return [0.0; 3];
    }
    c.map(|v| {
        // How far this channel falls short of the brightest, 1 at zero.
        let short = (peak - v) / peak;
        if short <= EDGE {
            return v;
        }
        peak * (1.0 - EDGE) * (-(short - EDGE) / (1.0 - EDGE)).exp()
    })
}

/// The camera `frame` came from, when its decoder calibrated it.
pub fn camera_of(frame: &DecodedFrame) -> Option<(String, String)> {
    let c = frame.provenance.calibration.as_ref()?;
    Some((
        c["camera_make"].as_str()?.to_string(),
        c["camera_model"].as_str()?.to_string(),
    ))
}

/// Whether `frame` was shot in the camera's FL look.
pub fn is_film(frame: &DecodedFrame) -> bool {
    let calibration = frame.provenance.calibration.as_ref();
    calibration.and_then(|c| c["creative_look"].as_u64()) == Some(u64::from(super::camera_look::FL))
}

/// How bright a white-balanced camera colour is, green counting as twice.
fn light(c: [f32; 3]) -> f32 {
    0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2]
}

/// Every pixel through `development`, `undo` taking it back to camera RGB.
///
/// Its colour is first steadied over the 3x3 pixels around it, its own
/// brightness kept: the tables and curve bend, so noise pushed through them
/// pixel by pixel does not average out. A dark portrait at ISO 12800 came
/// out 4 degrees redder and 8% paler than the same picture without noise;
/// steadied, within one degree and 3%. The sensor reads red and blue only
/// every other pixel, so no real colour detail is lost.
///
/// `shown` takes the finished picture to the scene light the output
/// transform shows as it; see `with_headroom`.
fn develop(
    pixels: &mut image::Rgba32FImage,
    development: &Development,
    undo: &Rows,
    shown: &(dyn Fn([f32; 3]) -> [f32; 3] + Sync),
) {
    const STRIP: usize = 64;
    let (width, height) = (pixels.width() as usize, pixels.height() as usize);
    if width == 0 || height == 0 {
        return;
    }
    let camera = |row: &[f32]| -> Vec<[f32; 3]> {
        row.chunks_exact(4)
            .map(|p| mul(undo, [p[0], p[1], p[2]]))
            .collect()
    };
    let samples: &mut [f32] = pixels.as_mut();
    let ceiling = green_ceiling(samples, undo);
    // The rows either side of each strip, read before any is written.
    let edges: Vec<[Vec<[f32; 3]>; 2]> = (0..height.div_ceil(STRIP))
        .map(|i| {
            let row = |y: usize| camera(&samples[y * width * 4..(y + 1) * width * 4]);
            let first = i * STRIP;
            let last = (first + STRIP).min(height) - 1;
            [
                row(first.saturating_sub(1)),
                row((last + 1).min(height - 1)),
            ]
        })
        .collect();
    samples
        .par_chunks_mut(STRIP * width * 4)
        .zip(edges)
        .for_each(|(strip, [above, below])| {
            let mut rows = vec![above];
            rows.extend(strip.chunks_exact(width * 4).map(camera));
            rows.push(below);
            for (y, out) in strip.chunks_exact_mut(width * 4).enumerate() {
                for (x, p) in out.chunks_exact_mut(4).enumerate() {
                    let mut mean = [0f32; 3];
                    for row in &rows[y..y + 3] {
                        for near in [x.saturating_sub(1), x, (x + 1).min(width - 1)] {
                            for k in 0..3 {
                                mean[k] += row[near][k] / 9.0;
                            }
                        }
                    }
                    let scale = light(rows[y + 1][x]).max(0.0) / light(mean).max(1e-6);
                    let camera = mean.map(|v| v * scale);
                    p[..3].copy_from_slice(&with_headroom(development, shown, camera, ceiling));
                }
            }
        });
}

/// Where green clips. A little past one on cameras whose stated white level
/// is below the sensor's own; merged brackets go well past and never do.
///
/// The brightest greens pile up at the ceiling, so it is what nine in ten of
/// them stay under. The very brightest is no guide: demosaicing overshoots.
fn green_ceiling(samples: &[f32], undo: &Rows) -> f32 {
    const LOWEST: f32 = 0.98;
    const STEP: f32 = 0.002;
    const BINS: usize = 100;
    let counts = samples
        .par_chunks(1 << 16)
        .map(|part| {
            let mut counts = [0usize; BINS];
            for p in part.chunks_exact(4) {
                let green = mul(undo, [p[0], p[1], p[2]])[1];
                if green >= LOWEST {
                    counts[(((green - LOWEST) / STEP) as usize).min(BINS - 1)] += 1;
                }
            }
            counts
        })
        .reduce(
            || [0usize; BINS],
            |a, b| std::array::from_fn(|i| a[i] + b[i]),
        );
    let total: usize = counts.iter().sum();
    let mut below = 0;
    for (i, n) in counts.iter().enumerate() {
        below += n;
        if below * 10 >= total * 9 {
            return if total == 0 {
                1.0
            } else if i + 1 == BINS {
                f32::INFINITY
            } else {
                (LOWEST + (i + 1) as f32 * STEP).max(1.0)
            };
        }
    }
    1.0
}

/// The scene light for a pixel of the finished picture, with what lies past
/// white kept.
///
/// The finished picture stops at white, and just below it a step of one part
/// in a hundred is a stop of light: taken back to scene light on its own, a
/// sunset gave Highlights nothing but noise. The sun became a grey patch in
/// a khaki sky, specks around its edge. So as a pixel nears white, its
/// colour and detail come from the same pixel developed `HEADROOM` stops
/// darker, at the brightness that still shows it as white as before.
fn with_headroom(
    development: &Development,
    shown: &(dyn Fn([f32; 3]) -> [f32; 3] + Sync),
    camera: [f32; 3],
    ceiling: f32,
) -> [f32; 3] {
    const HEADROOM: f32 = 2.0;
    /// Where the darker development starts to take over, and has: by how
    /// bright the pixel is, and by its weakest channel.
    const FROM: f32 = 0.7;
    const TO: f32 = 0.96;
    const PALE: f32 = 0.4;
    const WHITE: f32 = 1.0;
    /// How far the light shown as almost white is above the darker one's.
    const LIFT: f32 = 6.0;
    /// How much further where every channel clipped: brighter than it reads.
    const CORE: f32 = 1.0;
    /// How far red may lead green in the gold beside a clipped light.
    const GOLD: f32 = 0.6;
    /// How far blue may lead green beside a clipped blue light.
    const AZURE: f32 = 0.9;
    let mut picture = development.pixel(camera);
    let ease = |v: f32, from: f32, to: f32| {
        let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // The strongest channel stops at the limit while the others go on filling
    // up, and the profile then lets it slip back a little: a dip hardly seen,
    // but taken back to scene light it was stops deep, and Highlights drew it
    // as a dull band round every blown lamp. It stays where it had got to.
    for c in 0..3 {
        let held = ease(camera[c], 0.5, 1.0) * ease(picture[c], 0.8, 0.9);
        picture[c] += (1.0 - picture[c]).max(0.0) * held;
    }
    let light = shown(picture);
    // White is every channel, not only a high reading: a lime or a sky blue
    // reads as bright as a pale cloud, and lifted as one it left the profile's
    // colour for a washed-out ring round every such lamp.
    let weakest = picture[0].min(picture[1]).min(picture[2]);
    let near_white = ease(luma(picture), FROM, TO) * ease(weakest, PALE, WHITE);
    if near_white <= 0.0 {
        return light;
    }
    // Red and blue, lifted by white balance, go on rising after green has
    // stopped. They are held near it as it nears its ceiling: a sun goes from
    // orange to gold to white, never to magenta.
    let (mut within, mut core) = (camera, 0.0);
    if ceiling.is_finite() {
        let held = ease(camera[1], 0.6 * ceiling, 0.99 * ceiling);
        let green = camera[1].min(ceiling);
        let lead = 1.0 + GOLD * (1.0 - camera[2] / green.max(1e-6)).clamp(0.0, 1.0);
        within[0] += (camera[0].min(green * lead) - camera[0]) * held;
        // A blue light the other way round: blue may lead while red is low,
        // and joins green as red fills up. Held to green outright, the rim
        // of every blown blue lamp turned teal once Highlights showed it.
        let blue_lead = 1.0 + AZURE * (1.0 - camera[0] / green.max(1e-6)).clamp(0.0, 1.0);
        within[2] += (camera[2].min(green * blue_lead) - camera[2]) * held;
        core = ease(
            camera[0].min(camera[1]).min(camera[2]),
            0.8 * ceiling,
            0.99 * ceiling,
        );
    }
    let scale = (-HEADROOM).exp2();
    let dark = shown(development.pixel(within.map(|v| v * scale)));
    let (now, below) = (luma(light), luma(dark));
    if now <= 0.0 || below <= 0.0 {
        return light;
    }
    let lift = LIFT * (1.0 + CORE * core) / scale;
    let level = ((now / below).ln() * (1.0 - near_white) + lift.ln() * near_white).exp();
    std::array::from_fn(|c| light[c] + near_white * (dark[c] * level - light[c]))
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Develop a decoded RAW (calibrated scene-linear sRGB) through profile `id`,
/// in place, leaving linear sRGB scene light that `input`'s matching output
/// transform shows as the profile's picture. An error leaves it untouched.
pub fn apply(frame: &mut DecodedFrame, id: &ProfileId, input: &CapturedInput) -> Result<()> {
    let calibration = frame
        .provenance
        .calibration
        .as_ref()
        .context("This RAW's decoder gives no camera calibration")?;
    let numbers = |key: &str| -> Option<Vec<f64>> {
        calibration[key]
            .as_array()?
            .iter()
            .map(Value::as_f64)
            .collect()
    };
    let decoded: [f64; 9] = numbers("camera_to_linear_srgb")
        .and_then(|v| v.try_into().ok())
        .context("Missing camera matrix")?;
    let wb: [f64; 3] = numbers("white_balance_rgb")
        .and_then(|v| v.try_into().ok())
        .context("Missing white balance")?;
    let gains = DVec3::from_array(wb) / wb[1];
    ensure!(
        gains.is_finite() && gains.min_element() > 0.,
        "Unusable white balance"
    );
    let (make, model) = camera_of(frame).context("Unknown camera")?;
    let loaded = load(id, &camera_name(&make, &model))?;
    // The base curve holds Adobe Color's; without that look at hand the
    // curve is used as it is.
    let colour = read_colour_look();
    let mut development = Development::new(&loaded, colour.as_deref(), gains)?;
    development.film = id.as_str() == DEFAULT && is_film(frame);
    let undo = rows(DMat3::from_diagonal(gains) * DMat3::from_cols_array(&decoded).inverse());
    // What the sensor saw: the profile has its own way with clipped light.
    if let Some(original) = &frame.unrecovered {
        original.restore(&mut frame.pixels);
    }
    let back = rows(spaces::conversion(
        Primaries::DavinciWideGamut,
        Primaries::Srgb,
    ));
    let shown = |c: [f32; 3]| mul(&back, super::cube::input_transform(&input.srgb, c));
    develop(&mut frame.pixels, &development, &undo, &shown);
    frame.color = SourceColor {
        primaries: Primaries::Srgb,
        transfer: Transfer::Linear,
        reference: ReferenceDomain::Scene,
    };
    let shown = if loaded.profile.name.is_empty() {
        id.as_str()
    } else {
        &loaded.profile.name
    };
    frame
        .provenance
        .interpretation
        .push_str(&format!(" + camera_profile_1({}, {shown})", id.as_str()));
    Ok(())
}

/// Whether camera profiles can be used on this machine at all.
pub fn installed() -> bool {
    read_colour_look().is_some()
}

fn read_colour_look() -> Option<Arc<Look>> {
    static LOOK: Mutex<Option<Arc<Look>>> = Mutex::new(None);
    let mut held = LOOK.lock().ok()?;
    if held.is_none() {
        *held = read_look("Adobe Color", &adobe_folders()).ok();
    }
    held.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_table(entry: [f32; 3], encoded: bool) -> Table {
        let values: Vec<f32> = std::iter::repeat_n(entry, 6 * 4 * 3).flatten().collect();
        Table::new([6, 4, 3], &values, encoded).unwrap()
    }

    /// A profile file with two lights, plain matrices and, if given, a curve.
    fn dcp(curve: Option<&[f32]>) -> Vec<u8> {
        let mut data = vec![0u8; 8];
        data[..4].copy_from_slice(b"IIRC");
        let mut tags: Vec<(u16, u16, u32, u32)> = Vec::new();
        let mut matrix = |tag: u16, m: [[f64; 3]; 3], data: &mut Vec<u8>| {
            let at = data.len() as u32;
            for v in m.iter().flatten() {
                data.extend_from_slice(&((v * 10_000.0).round() as i32).to_le_bytes());
                data.extend_from_slice(&10_000i32.to_le_bytes());
            }
            tags.push((tag, 10, 9, at));
        };
        let camera = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // White to D50's XYZ, as every forward matrix takes it.
        let forward = [[0.6, 0.2, 0.1642], [0.3, 0.6, 0.1], [0.0, 0.0, 0.8249]];
        matrix(50721, camera, &mut data);
        matrix(50722, camera, &mut data);
        matrix(50964, forward, &mut data);
        matrix(50965, forward, &mut data);
        tags.push((50778, 3, 1, 17));
        tags.push((50779, 3, 1, 21));
        let at = data.len() as u32;
        data.extend_from_slice(b"Test look\0\0\0");
        tags.push((50936, 2, 10, at));
        if let Some(curve) = curve {
            let at = data.len() as u32;
            data.extend(curve.iter().flat_map(|v| v.to_le_bytes()));
            tags.push((50940, 11, curve.len() as u32, at));
        }
        tags.sort();
        let start = data.len() as u32;
        data[4..8].copy_from_slice(&start.to_le_bytes());
        data.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        for (tag, kind, n, value) in tags {
            data.extend_from_slice(&tag.to_le_bytes());
            data.extend_from_slice(&kind.to_le_bytes());
            data.extend_from_slice(&n.to_le_bytes());
            data.extend_from_slice(&value.to_le_bytes());
        }
        data
    }

    fn development() -> Development {
        let loaded = Loaded {
            profile: Arc::new(CameraProfile::parse(&dcp(None)).unwrap()),
            look: None,
        };
        Development::new(&loaded, None, DVec3::new(2.0, 1.0, 1.6)).unwrap()
    }

    #[test]
    fn hue_saturation_and_value_go_there_and_back() {
        for c in [
            [0.2, 0.5, 0.9],
            [0.9, 0.2, 0.1],
            [0.1, 0.8, 0.3],
            [0.7, 0.1, 0.6],
            [0.4, 0.4, 0.4],
            [0.0, 0.0, 0.0],
        ] {
            let back = from_hsv(to_hsv(c));
            assert!(
                (0..3).all(|k| (back[k] - c[k]).abs() < 1e-6),
                "{c:?} {back:?}"
            );
        }
    }

    #[test]
    fn a_table_turns_hue_and_scales_the_rest() {
        let c = [0.6, 0.3, 0.1];
        for encoded in [false, true] {
            let same = flat_table([0.0, 1.0, 1.0], encoded).apply(c);
            assert!((0..3).all(|k| (same[k] - c[k]).abs() < 1e-5), "{same:?}");
        }
        let turned = to_hsv(flat_table([30.0, 0.5, 0.8], false).apply(c));
        let before = to_hsv(c);
        assert!((turned[0] - before[0] - 0.5).abs() < 1e-5);
        assert!((turned[1] - before[1] * 0.5).abs() < 1e-5);
        assert!((turned[2] - before[2] * 0.8).abs() < 1e-5);
        assert!(Table::new([6, 4, 3], &[0.0; 7], false).is_err());
    }

    #[test]
    fn the_base_curve_rises_smoothly_from_black_to_white() {
        assert_eq!(base_curve(0.0), 0.0);
        assert_eq!(base_curve(1.0), 1.0);
        let mut last = 0.0;
        for i in 1..=4000 {
            let v = base_curve(i as f32 / 4000.0);
            assert!(v >= last, "at {i}");
            last = v;
        }
        // Middle grey opens lighter than the sensor's, as Lightroom has it.
        assert!((0.35..0.5).contains(&base_curve(0.18)));
    }

    #[test]
    fn greys_stay_grey_and_clipped_white_is_white() {
        let d = development();
        for v in [0.001, 0.02, 0.18, 0.5, 0.9, 1.0, 3.0] {
            let [r, g, b] = d.pixel([v; 3]);
            assert!(
                (r - g).abs() < 2e-3 && (b - g).abs() < 2e-3,
                "{v}: {r} {g} {b}"
            );
        }
        // Red and blue read past green's ceiling once white balanced.
        let white = d.pixel([2.0, 1.0, 1.6]);
        assert!(white.iter().all(|v| *v > 0.995), "{white:?}");
    }

    /// A sun's glow: red clips first, then green; it must go through gold to
    /// white, never back toward pink.
    #[test]
    fn a_bright_warm_light_goes_to_gold_then_white() {
        let d = development();
        let mut last = f32::NEG_INFINITY;
        for i in 0..40 {
            let light = 0.4 + i as f32 * 0.05;
            let [r, g, b] = d.pixel([light, light * 0.6, light * 0.25]);
            assert!(r >= g - 1e-4 && g >= b - 1e-4, "{light}: {r} {g} {b}");
            assert!(g >= last - 1e-4, "green fell at {light}");
            last = g;
        }
    }

    /// Noise must not change what colour a dark patch is on average, and
    /// brightness detail must come through as sharp as it was.
    #[test]
    fn a_clipped_sun_goes_to_white_without_magenta() {
        let d = development();
        let shown = |c: [f32; 3]| c;
        // Outward from the core: every channel at its limit, then less blue.
        for blue in [1.6, 1.2, 0.9, 0.6] {
            let c = with_headroom(&d, &shown, [2.0, 1.0, blue], 1.0);
            assert!(c.iter().all(|v| v.is_finite() && *v >= 0.0), "{c:?}");
            assert!(c[1] >= 0.98 * c[2] && c[0] >= 0.98 * c[1], "{blue}: {c:?}");
        }
        // A sensor said to go past one, and a merged bracket with no limit.
        let frame = |g: f32| -> Vec<f32> {
            (0..1000)
                .flat_map(|i| {
                    let g = if i < 990 { g } else { g + 0.05 };
                    [g, g, g, 1.0]
                })
                .collect()
        };
        let same = rows(DMat3::IDENTITY);
        assert!((green_ceiling(&frame(1.066), &same) - 1.066).abs() < 0.005);
        assert_eq!(green_ceiling(&frame(0.5), &same), 1.0);
        assert_eq!(green_ceiling(&frame(6.0), &same), f32::INFINITY);
    }

    #[test]
    fn the_rim_of_a_clipped_blue_lamp_is_blue_not_teal() {
        let d = development();
        let shown = |c: [f32; 3]| c;
        for red in [0.2, 0.4, 0.6] {
            let c = with_headroom(&d, &shown, [red, 1.0, 1.9], 1.0);
            assert!(c[2] > 1.05 * c[1], "{red}: {c:?}");
        }
        // Once red has filled up too it is white.
        let c = with_headroom(&d, &shown, [1.0, 1.0, 1.9], 1.0);
        assert!((c[2] / c[1] - 1.0).abs() < 0.05, "{c:?}");
    }

    /// A lime or a sky-blue lamp reads as bright as a cloud but is not near
    /// white. Lifted as one, it was washed out in a ring round every lamp.
    #[test]
    fn a_vivid_lamp_keeps_the_profiles_colour_however_bright() {
        let d = development();
        let shown = |c: [f32; 3]| c;
        let mut vivid = 0;
        for hue in 0..24 {
            let hue = hue as f32 / 4.0;
            let pure =
                [0.0, 4.0, 2.0].map(|o| (((hue + o) % 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0));
            for floor in [0.02, 0.06, 0.15, 0.4] {
                let mut last = 0.0;
                for i in 1..=100 {
                    let light = i as f32 / 50.0;
                    let camera = std::array::from_fn(|c| {
                        [2.0, 1.0, 1.6][c] * light * (floor + (1.0 - floor) * pure[c])
                    });
                    let picture = d.pixel(camera);
                    let now = with_headroom(&d, &shown, camera, 1.0);
                    if picture.iter().any(|v| *v < 0.4) {
                        vivid += usize::from(luma(picture) > 0.7);
                        // But for a channel at its limit, which stays there.
                        for c in 0..3 {
                            let held = picture[c] > 0.8 && now[c] > picture[c] && now[c] <= 1.0;
                            assert!(held || now[c] == picture[c], "{camera:?}: {now:?}");
                        }
                    }
                    assert!(now.iter().all(|v| v.is_finite()), "{camera:?}: {now:?}");
                    let now = luma(now);
                    assert!(now > 0.97 * last, "a dark ring at {camera:?}");
                    last = now;
                }
            }
        }
        assert!(vivid > 50, "only {vivid} bright vivid colours were tried");
    }

    /// The strongest channel of a lamp stops at the limit while the others
    /// fill up. Where it slipped back meanwhile, Highlights drew a dull band
    /// round the lamp: scene light just under white is that steep.
    #[test]
    fn a_blown_lamps_strongest_channel_never_falls_back() {
        // A profile that shows pale colours darker than vivid ones.
        let mut d = development();
        let paler: Vec<f32> = std::iter::repeat_n([0.6, 0.72, 0.9, 1.0], 6 * 3)
            .flatten()
            .flat_map(|value| [0.0, 1.0, value])
            .collect();
        d.looks.push(Table::new([6, 4, 3], &paler, false).unwrap());
        // As steep near white as the display's transform is, taken backwards.
        let shown = |c: [f32; 3]| c.map(|v| v / (1.0125 - v));
        for lamp in [
            [0.22f32, 0.27, 0.9],
            [0.1, 0.5, 0.9],
            [0.5, 0.1, 0.9],
            [0.1, 0.9, 0.5],
            [0.9, 0.2, 0.1],
        ] {
            let strongest = (0..3).max_by(|a, b| lamp[*a].total_cmp(&lamp[*b])).unwrap();
            let mut most = 0f32;
            for i in 1..=80 {
                let light = 0.2 * (i as f32 / 20.0).exp2();
                let camera = std::array::from_fn(|c| (lamp[c] * light).min([2.0, 1.0, 1.9][c]));
                if d.pixel(camera).iter().all(|v| *v > 0.8) {
                    break;
                }
                let now = with_headroom(&d, &shown, camera, 1.0)[strongest];
                assert!(now > 0.93 * most, "{lamp:?} at {light}: {now} after {most}");
                // Past this every step is white on screen, and Highlights
                // brings it all down alike.
                most = most.max(now).min(50.0);
            }
        }
    }

    #[test]
    fn light_past_white_is_kept_for_highlights() {
        let d = development();
        // The picture's own light, as a transform that is exact would give.
        let shown = |c: [f32; 3]| c;
        let at = |v: f32| luma(with_headroom(&d, &shown, [v; 3], 1.0));
        let mut last = 0.0;
        for i in 1..=100 {
            let v = i as f32 / 50.0;
            let now = at(v);
            assert!(now > last, "stops rising at {v}");
            assert!(now >= luma(d.pixel([v; 3])) - 1e-6, "darker at {v}");
            last = now;
        }
        // Ordinary tones are the picture's, untouched.
        assert_eq!(at(0.05), luma(d.pixel([0.05; 3])));
    }

    #[test]
    fn noise_does_not_shift_colour() {
        let d = development();
        let same = rows(DMat3::IDENTITY);
        let (w, h) = (96u32, 150u32);
        let dark = [0.012f32, 0.006, 0.002];
        let mut state = 7u32;
        let mut noise = || {
            // Sum of uniforms: near enough to normal, spread about one.
            (0..12).fold(-6.0f32, |a, _| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                a + (state >> 8) as f32 / (1u32 << 24) as f32
            })
        };
        let noisy = image::Rgba32FImage::from_fn(w, h, |_, _| {
            let c = dark.map(|v| (v + 0.0015 * noise()).max(0.0));
            image::Rgba([c[0], c[1], c[2], 1.0])
        });
        let mean = |image: &image::Rgba32FImage| -> [f32; 3] {
            let n = (w * h) as f32;
            image
                .pixels()
                .fold([0f32; 3], |a, p| std::array::from_fn(|k| a[k] + p.0[k] / n))
        };
        let paleness = |c: [f32; 3]| c[2] / c[0];
        let clean = d.pixel(mean(&noisy));
        let mut steadied = noisy.clone();
        develop(&mut steadied, &d, &same, &|c| c);
        let mut alone = noisy;
        for p in alone.pixels_mut() {
            let c = d.pixel([p[0], p[1], p[2]]);
            p.0[..3].copy_from_slice(&c);
        }
        let off = |c: [f32; 3]| (paleness(c) - paleness(clean)).abs();
        assert!(off(mean(&steadied)) < 0.5 * off(mean(&alone)));

        // A one-pixel grey line, crossing strips, stays as bright and sharp.
        let mut line = image::Rgba32FImage::from_fn(9, 150, |x, _| {
            let v = if x == 4 { 0.2 } else { 0.1 };
            image::Rgba([v, v, v, 1.0])
        });
        develop(&mut line, &d, &same, &|c| c);
        for y in 0..150 {
            for x in 0..9 {
                let want = d.pixel([if x == 4 { 0.2 } else { 0.1 }; 3]);
                let got = line.get_pixel(x, y);
                assert!((got[1] - want[1]).abs() < 1e-4, "{x},{y}: {got:?} {want:?}");
            }
        }
    }

    /// Stage lights: a red past sRGB's edge stays red, and noise about zero
    /// in a blue laser's red channel barely shows.
    #[test]
    fn vivid_lights_keep_their_colour_without_speckle() {
        let [r, g, b] = ease_into_srgb([1.6, -0.1, 0.02]);
        assert!(r == 1.0 && g < 0.03 && b < 0.03 && g > 0.0, "{r} {g} {b}");
        // Noise about zero moves it less than a hard stop would (measured on
        // real blue lights at full size: no noisier than the longer curve).
        let red = |noise: f32| encode(ease_into_srgb([noise, 0.1, 0.95])[0]) * 255.0;
        assert!(red(0.03) - red(-0.03) < 0.8 * 255.0 * encode(0.03));
        // A blue light far past the edge keeps no red to turn it violet.
        assert!(red(-0.07) < 6.0, "{}", red(-0.07));
        // Ordinary colours, and a deep sky, are not touched.
        for c in [
            [0.6, 0.35, 0.25],
            [0.1, 0.25, 0.6],
            [0.8, 0.3, 0.1],
            [0.2; 3],
        ] {
            assert_eq!(ease_into_srgb(c), c);
        }
    }

    #[test]
    fn everything_lands_inside_srgb() {
        let d = development();
        for r in 0..8 {
            for g in 0..8 {
                for b in 0..8 {
                    let c = d.pixel([r, g, b].map(|v| v as f32 / 5.0 - 0.1));
                    assert!(c.iter().all(|v| (0.0..=1.0).contains(v)), "{c:?}");
                }
            }
        }
    }

    #[test]
    fn profiles_are_read_and_damaged_ones_refused() {
        let good = dcp(Some(&[0.0, 0.0, 0.5, 0.7, 1.0, 1.0]));
        let p = CameraProfile::parse(&good).unwrap();
        assert_eq!(p.name, "Test look");
        assert_eq!(p.light, [2850., 6504.]);
        assert!((p.curve.unwrap().at(0.5) - 0.7).abs() < 1e-6);
        assert!(p.map.is_none() && p.look.is_none());
        for cut in 0..good.len() {
            let _ = CameraProfile::parse(&good[..cut]);
        }
        assert!(CameraProfile::parse(&good[..good.len() - 4]).is_err());
        assert!(CameraProfile::parse(b"II*\0").is_err());
    }

    #[test]
    fn tungsten_photos_take_the_tungsten_measurement() {
        let p = CameraProfile::parse(&dcp(None)).unwrap();
        let white = |x: f64, y: f64| DVec3::new(x / y, 1., (1. - x - y) / y);
        assert!(p.share_for(white(0.4476, 0.4074)) > 0.98);
        assert!(p.share_for(white(0.3127, 0.3290)) < 0.02);
        let between = p.share_for(white(0.3805, 0.3768));
        assert!((0.3..0.7).contains(&between), "{between}");
    }

    #[test]
    fn a_curve_undoes_itself() {
        let c =
            Spline::new(&[[0.0, 0.0], [0.1, 0.06], [0.5, 0.5], [0.9, 0.95], [1.0, 1.0]]).unwrap();
        let back = c.inverse().unwrap();
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            assert!((back.at(c.at(v)) - v).abs() < 2e-3, "{v}");
        }
        assert!(Spline::new(&[[0.0, 0.0], [0.5, 0.6], [0.4, 0.7]]).is_err());
    }

    #[test]
    fn looks_are_read_from_their_text() {
        // Base 85 of a zlib stream holding a 1x2x1 table that only darkens.
        use std::io::Write;
        const ALPHABET: &[u8; 85] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#";
        let mut raw: Vec<u8> = [0u32, 1, 1, 2, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        for v in [0.0f32, 1.0, 0.5, 0.0, 1.0, 0.5] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        let mut packed = (raw.len() as u32).to_le_bytes().to_vec();
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&raw).unwrap();
        packed.extend(z.finish().unwrap());
        let mut text = String::new();
        for chunk in packed.chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            let mut v = u32::from_le_bytes(b);
            for _ in 0..=chunk.len() {
                text.push(ALPHABET[(v % 85) as usize] as char);
                v /= 85;
            }
        }
        let text = text.replace('&', "&amp;").replace('"', "&quot;");
        let xmp = format!(
            r#"<r xmlns:crs="c" xmlns:rdf="r"><rdf:D crs:LookTable="AB" crs:Table_AB="{text}"><crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128, 140</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012></rdf:D></r>"#
        );
        let look = Look::parse(&xmp).unwrap();
        assert_eq!((look.table.hues, look.table.saturations), (1, 2));
        assert!((look.table.apply([0.8, 0.4, 0.2])[0] - 0.4).abs() < 1e-6);
        assert!((look.curve.at(128.0 / 255.0) - 140.0 / 255.0).abs() < 1e-5);
        assert!(Look::parse("<a/>").is_err());
    }

    #[test]
    fn saved_edits_keep_the_look_they_were_made_on() {
        use crate::image_processing::ImageMetadata;
        let read = |adjustments: Value| {
            let text = serde_json::json!({"version": 1, "rating": 0, "adjustments": adjustments});
            serde_json::from_str::<ImageMetadata>(&text.to_string())
                .unwrap()
                .adjustments
        };
        let edited = read(serde_json::json!({"processVersion": 3, "exposure": 0.5}));
        assert!(ProfileId::from_edits(&edited).is_classic());
        // Nothing was edited: it opens as any new photo does.
        for unedited in [Value::Null, serde_json::json!({"processVersion": 3})] {
            assert_eq!(ProfileId::from_edits(&read(unedited)), ProfileId::default());
        }
        let chosen = read(serde_json::json!({"exposure": 0.5, KEY: "adobe-portrait"}));
        assert_eq!(chosen[KEY], "adobe-portrait");
    }

    #[test]
    fn names_that_leave_the_folder_are_refused() {
        for id in ["camera:../../x", "camera:a/b", "nonsense"] {
            assert!(load(&ProfileId(id.into()), "Sony ILCE-7CM2").is_err());
        }
        assert!(load(&ProfileId::default(), "../x").is_err());
        assert_eq!(camera_name("Canon", "Canon EOS R5"), "Canon EOS R5");
        assert_eq!(camera_name("Sony", "ILCE-9"), "Sony ILCE-9");
    }

    /// With Lightroom installed, its own files read: `cargo test -- --ignored`.
    #[test]
    #[ignore = "needs Adobe Lightroom"]
    fn the_installed_profiles_are_read() {
        let names: Vec<String> = choices("Sony", "ILCE-7CM2", false)
            .into_iter()
            .map(|c| c.name)
            .collect();
        assert!(
            names.starts_with(&["Adobe Color".into(), "Adobe Portrait".into()]),
            "{names:?}"
        );
        assert!(names.contains(&"Camera ST".to_string()), "{names:?}");
        assert!(choices("Nobody", "Camera 1", true).is_empty());
    }

    #[test]
    fn a_look_kept_without_a_slider_stays_classic() {
        let read = |json: &str| -> Value {
            let text = format!(r#"{{"version":1,"rating":0,"adjustments":{json}}}"#);
            serde_json::from_str::<crate::image_processing::ImageMetadata>(&text)
                .unwrap()
                .adjustments
        };
        for kept in [
            r#"{"v3Pipeline":{"engine":"x"}}"#,
            r#"{"v3RawRecovery":"off"}"#,
            r#"{"crop":{"x":0,"y":0,"width":3000,"height":2000}}"#,
            r#"{"flatFieldProfile":"some-profile"}"#,
        ] {
            assert!(ProfileId::from_edits(&read(kept)).is_classic(), "{kept}");
        }
        for open in [
            "null",
            "{}",
            r#"{"processVersion":3,"crop":null,"v3Pipeline":null,"flatFieldProfile":null}"#,
        ] {
            assert!(!ProfileId::from_edits(&read(open)).is_classic(), "{open}");
        }
    }

    /// Highlights, Dehaze and the like used to measure what the crop left of
    /// the photo. Edits cropped then keep that; everything else measures the
    /// whole photo, so cropping no longer changes the light.
    #[test]
    fn only_crops_from_before_measure_the_crop() {
        use crate::exif_processing::load_sidecar;
        let dir = tempfile::tempdir().unwrap();
        let from = |photo: &str, json: &str| {
            let sidecar = dir.path().join(format!("{photo}.dri"));
            let text = format!(r#"{{"version":1,"rating":0,"adjustments":{json}}}"#);
            std::fs::write(&sidecar, text).unwrap();
            let edits = load_sidecar(&sidecar).adjustments;
            edits.get(LIGHT_FROM).and_then(Value::as_str) == Some("crop")
        };
        let crop = r#""crop":{"x":9,"y":9,"width":300,"height":200}"#;
        for photo in ["a.ARW", "a.jpg"] {
            for before in [
                format!(r#"{{"highlights":-50,{crop}}}"#),
                r#"{"highlights":-50,"rotation":2.5}"#.into(),
                r#"{"highlights":-50,"transformVertical":20}"#.into(),
            ] {
                assert!(from(photo, &before), "{photo} {before}");
            }
            for whole in [
                "null".into(),
                r#"{"highlights":-50}"#.into(),
                format!(r#"{{"highlights":-50,"v3LightFrom":"photo",{crop}}}"#),
            ] {
                assert!(!from(photo, &whole), "{photo} {whole}");
            }
        }
        // A RAW on a camera profile was edited since.
        let since = format!(r#"{{"highlights":-50,"v3RawProfile":"adobe-color",{crop}}}"#);
        assert!(!from("a.ARW", &since));
    }

    /// Settings pasted in the library onto a photo never edited: it was
    /// showing the default profile, and must go on showing it.
    #[test]
    fn a_first_edit_from_the_library_keeps_the_profile_shown() {
        use crate::exif_processing::{load_sidecar, modify_sidecar};
        let dir = tempfile::tempdir().unwrap();
        let sidecar = dir.path().join("a.ARW.dri");
        let brighten = || {
            modify_sidecar(&sidecar, |m| {
                if !m.adjustments.is_object() {
                    m.adjustments = serde_json::json!({});
                }
                m.adjustments["exposure"] = 0.5.into();
                true
            })
            .unwrap();
        };
        brighten();
        assert_eq!(load_sidecar(&sidecar).adjustments[KEY], DEFAULT);
        // One edited before profiles stays classic.
        std::fs::write(
            &sidecar,
            r#"{"version":1,"rating":0,"adjustments":{"contrast":20}}"#,
        )
        .unwrap();
        brighten();
        assert_eq!(load_sidecar(&sidecar).adjustments[KEY], CLASSIC);
        // A photo that isn't a RAW has no profile.
        let jpeg = dir.path().join("a.jpg.dri");
        std::fs::write(
            &jpeg,
            r#"{"version":1,"rating":0,"adjustments":{"contrast":20}}"#,
        )
        .unwrap();
        assert!(load_sidecar(&jpeg).adjustments.get(KEY).is_none());
        // A rating is not an edit.
        std::fs::remove_file(&sidecar).unwrap();
        modify_sidecar(&sidecar, |m| {
            m.rating = 3;
            true
        })
        .unwrap();
        assert!(load_sidecar(&sidecar).adjustments.get(KEY).is_none());
    }
}
