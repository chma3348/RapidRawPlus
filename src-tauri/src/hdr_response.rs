//! The tone curve a bracket of finished pictures was rendered with, found
//! from the bracket itself.
//!
//! A camera's JPEG is not light: its contrast curve is baked in. Taken for
//! light, two frames 2.5 stops apart disagreed by up to four, a different
//! amount at each brightness, and the merge mixed that into orange and blue
//! patches in whites and a muddier picture. The frames show the same scene at
//! known exposures, so the curve is the one that makes them agree (Debevec
//! and Malik, 1997). RAWs are light already and need none of this.

use image::Rgb32FImage;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Points the curve is held at, evenly over sRGB-encoded brightness.
const KNOTS: usize = 24;
/// Mid grey, encoded: where a value is the light it says.
const GREY: f64 = 0.46;
/// Up to here a merge has the curve put back; past it the light goes on
/// rising as steeply as there, so highlights the curve would have squeezed
/// into white stay apart.
const SHOULDER: f32 = 0.8;

fn encode(v: f32) -> f32 {
    let v = v.max(0.0);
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

/// Where `e` (encoded) falls between two knots.
fn place(e: f32) -> (usize, f32) {
    let at = e.clamp(0.0, 1.0) * (KNOTS - 1) as f32;
    let i = (at as usize).min(KNOTS - 2);
    (i, at - i as f32)
}

pub struct Response {
    /// How many stops more light there was than the value says, at each knot.
    stops: [f32; KNOTS],
}

/// One spot in two frames, encoded, and the stops between their exposures.
struct Pair {
    brighter: f32,
    darker: f32,
    apart: f32,
}

impl Response {
    /// `None` when the frames cannot tell: too little of them is neutral,
    /// still and well exposed in two, or no curve makes them agree.
    pub fn of(frames: &[Rgb32FImage], exposures: &[f32]) -> Option<Self> {
        let mut order: Vec<usize> = (0..frames.len()).collect();
        order.sort_by(|a, b| exposures[*b].total_cmp(&exposures[*a]));
        let mut pairs = Vec::new();
        for two in order.windows(2) {
            let apart = (exposures[two[0]] / exposures[two[1]]).log2();
            if apart >= 0.3 {
                pairs.extend(spots(&frames[two[0]], &frames[two[1]], apart));
            }
        }
        if pairs.len() < 600 {
            return None;
        }
        let fitted = fit(&pairs)?;
        let off = |r: &Self| {
            let mut off: Vec<f32> = pairs.iter().map(|p| r.disagreement(p).abs()).collect();
            let middle = off.len() / 2;
            *off.select_nth_unstable_by(middle, f32::total_cmp).1
        };
        let before = off(&Self {
            stops: [0.0; KNOTS],
        });
        let after = off(&fitted);
        log::info!("[hdr] tone curve: frames disagreed by {before:.2} stops, now {after:.2}");
        (after < 0.3 && after < before).then_some(fitted)
    }

    fn at(&self, e: f32) -> f32 {
        let (i, t) = place(e);
        self.stops[i] * (1.0 - t) + self.stops[i + 1] * t
    }

    fn disagreement(&self, p: &Pair) -> f32 {
        let light = |e: f32| decode(e).log2() + self.at(e);
        light(p.brighter) - light(p.darker) - p.apart
    }

    /// The light a value (linear, white at 1) stands for.
    pub fn light(&self, v: f32) -> f32 {
        if v <= 0.0 {
            return v;
        }
        v * self.at(encode(v)).exp2()
    }

    /// How much of a change in light shows in the value.
    fn contrast(&self, v: f32) -> f32 {
        let e = encode(v).clamp(0.03, 0.97);
        let (a, b) = (decode(e - 0.02), decode(e + 0.02));
        let light = (self.light(b) / self.light(a)).log2();
        ((b / a).log2() / light.max(1e-3)).clamp(0.05, 1.0)
    }

    /// How far to trust the light of a pixel whose brightest channel is `v`:
    /// less where the curve is flat and the least error is stops of light,
    /// and not at all near white, where a channel that has stopped tints it.
    pub fn trust(&self, v: f32) -> f32 {
        let t = ((encode(v) - 0.88) / 0.1).clamp(0.0, 1.0);
        self.contrast(v) * (1.0 - t * t * (3.0 - 2.0 * t))
    }

    /// Merged light, in the reference frame's units, shown as that frame's
    /// rendering shows it.
    pub fn show(&self, merged: &mut Rgb32FImage) {
        const STEPS: usize = 1024;
        // Light at evenly spaced encoded values, rising all the way.
        let table: Vec<f32> = (0..=STEPS)
            .map(|i| self.light(decode(i as f32 / STEPS as f32)))
            .collect();
        let knee = (SHOULDER * STEPS as f32) as usize;
        let shoulder = decode(knee as f32 / STEPS as f32);
        let slope = self.contrast(shoulder);
        merged.par_iter_mut().for_each(|v| {
            if *v <= 0.0 {
                return;
            }
            *v = if *v >= table[knee] {
                shoulder * (*v / table[knee]).powf(slope)
            } else {
                let i = table[..=knee].partition_point(|l| l <= v).max(1) - 1;
                let t = (*v - table[i]) / (table[i + 1] - table[i]).max(1e-9);
                decode((i as f32 + t) / STEPS as f32)
            };
        });
    }
}

/// Neutral, even spots well exposed in both frames. A coloured one will not
/// do: the camera mixed its channels as well as bending them.
fn spots(brighter: &Rgb32FImage, darker: &Rgb32FImage, apart: f32) -> Vec<Pair> {
    const NEAR: u32 = 2;
    let (w, h) = brighter.dimensions();
    if w <= 2 * NEAR || h <= 2 * NEAR {
        return Vec::new();
    }
    let step = (((w as f64 * h as f64) / 60_000.0).sqrt() as u32).max(1);
    let seen = |f: &Rgb32FImage, x, y| f.get_pixel(x, y).0.map(encode);
    let grey_and_even = |f: &Rgb32FImage, x: u32, y: u32| {
        let p = seen(f, x, y);
        let (hi, lo) = (p[0].max(p[1]).max(p[2]), p[0].min(p[1]).min(p[2]));
        let even = [(x - NEAR, y), (x + NEAR, y), (x, y - NEAR), (x, y + NEAR)]
            .into_iter()
            .all(|(x, y)| {
                let q = seen(f, x, y);
                (0..3).all(|c| (q[c] - p[c]).abs() < 0.05)
            });
        (hi < 0.98 && lo > 0.03 && hi - lo < 0.12 && even).then_some(p)
    };
    let mut found = Vec::new();
    for y in (NEAR..h - NEAR).step_by(step as usize) {
        for x in (NEAR..w - NEAR).step_by(step as usize) {
            if let (Some(a), Some(b)) = (grey_and_even(brighter, x, y), grey_and_even(darker, x, y))
            {
                found.extend((0..3).map(|c| Pair {
                    brighter: a[c],
                    darker: b[c],
                    apart,
                }));
            }
        }
    }
    found
}

/// The smooth curve under which the pairs agree best, those that never will
/// (something moved) counting for ever less.
fn fit(pairs: &[Pair]) -> Option<Response> {
    const SMOOTH: f64 = 0.4;
    const PLAIN: f64 = 1e-4;
    let mut crowd = [0usize; KNOTS];
    for p in pairs {
        crowd[place(p.darker).0] += 1;
    }
    let mut response = Response {
        stops: [0.0; KNOTS],
    };
    for pass in 0..6 {
        let mut m = DMatrix::<f64>::identity(KNOTS, KNOTS) * PLAIN;
        let mut v = DVector::<f64>::zeros(KNOTS);
        for p in pairs {
            let off = f64::from(response.disagreement(p));
            let trust = if pass == 0 {
                1.0
            } else {
                1.0 / (1.0 + (off / 0.3).powi(2))
            };
            let trust = trust / crowd[place(p.darker).0] as f64;
            let ((i, s), (j, t)) = (place(p.brighter), place(p.darker));
            let (s, t) = (f64::from(s), f64::from(t));
            let row = [(i, 1.0 - s), (i + 1, s), (j, t - 1.0), (j + 1, -t)];
            let plain = decode(p.brighter).log2() - decode(p.darker).log2();
            let want = f64::from(p.apart - plain);
            for (a, wa) in row {
                v[a] += trust * wa * want;
                for (b, wb) in row {
                    m[(a, b)] += trust * wa * wb;
                }
            }
        }
        for k in 1..KNOTS - 1 {
            for (a, wa) in [(k - 1, 1.0), (k, -2.0), (k + 1, 1.0)] {
                for (b, wb) in [(k - 1, 1.0), (k, -2.0), (k + 1, 1.0)] {
                    m[(a, b)] += SMOOTH * wa * wb;
                }
            }
        }
        let (grey, t) = place(GREY as f32);
        for (a, wa) in [(grey, 1.0 - f64::from(t)), (grey + 1, f64::from(t))] {
            for (b, wb) in [(grey, 1.0 - f64::from(t)), (grey + 1, f64::from(t))] {
                m[(a, b)] += 1e3 * wa * wb;
            }
        }
        let solved = m.cholesky()?.solve(&v);
        response.stops = std::array::from_fn(|k| solved[k] as f32);
    }
    // Brighter is never less light.
    for k in 1..KNOTS {
        let value = |k: usize| decode((k as f32 / (KNOTS - 1) as f32).max(0.01)).log2();
        let least = value(k - 1) + response.stops[k - 1] + 0.02 - value(k);
        response.stops[k] = response.stops[k].max(least);
    }
    response
        .stops
        .iter()
        .all(|s| s.is_finite())
        .then_some(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdr_merge::{MergeOptions, merge_frames};
    use image::Rgb;

    /// The contrast curve a camera might give its JPEGs, light in and out.
    fn camera(light: f32) -> f32 {
        let v = light.powf(1.35) * 1.9;
        v / (1.0 + v)
    }

    /// Greys from deep shadow to well past white, pale colours among them.
    fn scene() -> Rgb32FImage {
        Rgb32FImage::from_fn(400, 300, |x, y| {
            let light = 0.01 * (x as f32 / 400.0 * 10.0).exp2();
            let tint = 0.94 + 0.02 * (y / 50) as f32;
            Rgb([light, light * tint, light * tint * tint])
        })
    }

    fn bracket() -> (Vec<Rgb32FImage>, [f32; 3]) {
        let exposures = [1.0 / 1000.0, 1.0 / 177.0, 1.0 / 31.0];
        let frames = exposures.map(|e| {
            let mut frame = scene();
            // Eight bits, as a JPEG has.
            frame.iter_mut().for_each(|v| {
                *v = decode((encode(camera(*v * e * 177.0)) * 255.0).round() / 255.0);
            });
            frame
        });
        (frames.into(), exposures)
    }

    fn merged(response: Option<Response>) -> Rgb32FImage {
        let (frames, exposures) = bracket();
        let options = MergeOptions {
            response,
            normalise: false,
            ..Default::default()
        };
        let mut out = merge_frames(&frames, &exposures, &options).unwrap();
        crate::hdr_output::place_at(&mut out, exposures[1]);
        if let Some(curve) = &options.response {
            curve.show(&mut out);
        }
        out
    }

    #[test]
    fn a_jpeg_bracket_merges_to_its_middle_frame_and_keeps_whites_clean() {
        let (frames, exposures) = bracket();
        let found = Response::of(&frames, &exposures).expect("a curve");
        let (plain, out) = (merged(None), merged(Some(found)));
        let (mut worst, mut worst_plain) = (0f32, 0f32);
        let (mut tint, mut last) = (0f32, 0f32);
        for x in 0..400 {
            let (a, b) = (frames[1].get_pixel(x, 150), out.get_pixel(x, 150));
            if (0.02..0.55).contains(&a[1]) {
                let off = |v: f32| (v / a[1]).log2().abs();
                worst = worst.max(off(b[1]));
                worst_plain = worst_plain.max(off(plain.get_pixel(x, 150)[1]));
            }
            // Up to where the darkest frame itself is near white.
            if a[1] > 0.02 && encode(frames[0].get_pixel(x, 150)[0]) < 0.85 {
                // A grey is no more coloured than the scene it came from.
                let q = scene().get_pixel(x, 150).0;
                tint = tint.max((b[2] / b[0]).log2().abs() - 1.5 * (q[2] / q[0]).log2().abs());
                assert!(
                    b[1] > 0.95 * last,
                    "light falls back at {x}: {} after {last}",
                    b[1]
                );
                last = last.max(b[1]);
            }
        }
        assert!(worst < 0.15, "midtones moved by {worst} stops");
        assert!(worst_plain > 0.4, "nothing to put right: {worst_plain}");
        assert!(tint < 0.05, "greys tinted by {tint} stops");
        assert!(last > 1.5, "no light kept past white: {last}");
    }

    #[test]
    fn frames_that_are_light_already_are_left_as_they_are() {
        let exposures = [0.001, 0.004];
        let frames = exposures.map(|e| {
            let mut frame = scene();
            frame
                .iter_mut()
                .for_each(|v| *v = (*v * e * 250.0).min(1.0));
            frame
        });
        if let Some(found) = Response::of(&frames, &exposures) {
            for v in [0.02, 0.1, 0.3, 0.6] {
                let off = (found.light(v) / v).log2().abs();
                assert!(off < 0.1, "{v} moved by {off} stops");
            }
        }
        // Nothing to go by: one exposure twice.
        assert!(Response::of(&[scene(), scene()], &[0.01, 0.01]).is_none());
    }
}
