//! Where Transform and lens correction put each point of the photo, so what
//! was placed on it before they changed can stay on what it was placed on.
//! The same mapping as `image_processing::warp_image_geometry`, by point.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{GrayImage, ImageFormat, Luma};
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::image_processing::{
    GeometryParams, build_transform_matrices, compute_lens_auto_crop_scale,
    get_geometry_params_from_json, is_geometry_identity,
};

struct WarpMap {
    params: GeometryParams,
    /// From the photo as decoded to where Transform puts it, and back.
    forward: Matrix3<f64>,
    back: Matrix3<f64>,
    centre: (f64, f64),
    half_diagonal: f64,
    auto_crop: f64,
    lens: bool,
    identity: bool,
    /// Past this, a strong correction folds the photo back on itself.
    reach: f64,
}

fn through(m: &Matrix3<f64>, (x, y): (f64, f64)) -> (f64, f64) {
    let v = m * Vector3::new(x, y, 1.0);
    let z = if v.z.abs() > 1e-6 { v.z } else { 1e-6 };
    (v.x / z, v.y / z)
}

impl WarpMap {
    fn of(edits: &Value, width: u32, height: u32) -> Self {
        let params = get_geometry_params_from_json(edits);
        let (w, h) = (width as f32, height as f32);
        let (forward, cx, cy, half_diagonal) = build_transform_matrices(&params, w, h);
        let forward = forward.map(f64::from);
        let lens = params.lens_distortion_enabled
            && [
                params.lens_dist_k1,
                params.lens_dist_k2,
                params.lens_dist_k3,
            ]
            .iter()
            .any(|k| k.abs() > 1e-6);
        let auto_crop = if lens || params.distortion.abs() > 1e-3 {
            compute_lens_auto_crop_scale(&params, w, h)
        } else {
            1.0
        };
        let mut map = Self {
            forward,
            back: forward.try_inverse().unwrap_or_else(Matrix3::identity),
            centre: (f64::from(cx), f64::from(cy)),
            half_diagonal,
            auto_crop,
            lens,
            identity: is_geometry_identity(&params),
            params,
            reach: 0.0,
        };
        let step = 0.01;
        while map.reach < 4.0 && map.radius(map.reach + step) > map.radius(map.reach) {
            map.reach += step;
        }
        map
    }

    /// How far from the centre of the photo as decoded lies what is shown
    /// `r` from it, both as parts of half the diagonal, before Transform.
    fn radius(&self, r: f64) -> f64 {
        let p = &self.params;
        let mut r = r / self.auto_crop;
        if self.lens {
            let [k1, k2, k3] = [p.lens_dist_k1, p.lens_dist_k2, p.lens_dist_k3].map(f64::from);
            let r2 = r * r;
            let bent = if p.lens_model == 1 {
                r * (k1 * r2 * r + k2 * r2 + k3 * r + (1.0 - k1 - k2 - k3))
            } else {
                r * (1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2)
            };
            r += (bent - r) * f64::from(p.lens_distortion_amount) * 2.5;
        }
        let k = f64::from(p.distortion) / 100.0 * 2.5;
        r * (1.0 + k * r * r)
    }

    fn scaled(&self, (x, y): (f64, f64), scale: impl Fn(f64) -> f64) -> (f64, f64) {
        let (dx, dy) = (x - self.centre.0, y - self.centre.1);
        let r = dx.hypot(dy) / self.half_diagonal;
        if r < 1e-9 {
            return (x, y);
        }
        let s = scale(r) / r;
        (self.centre.0 + dx * s, self.centre.1 + dy * s)
    }

    fn is_radial(&self) -> bool {
        self.lens || self.auto_crop != 1.0 || self.params.distortion.abs() > 1e-3
    }

    /// The point of the photo as decoded that is shown at this one.
    fn to_photo(&self, shown: (f64, f64)) -> (f64, f64) {
        let p = through(&self.back, shown);
        if self.is_radial() {
            self.scaled(p, |r| self.radius(r))
        } else {
            p
        }
    }

    /// Where a point of the photo as decoded is shown.
    fn shown_at(&self, at: (f64, f64)) -> (f64, f64) {
        let p = if self.is_radial() {
            self.scaled(at, |target| {
                if self.radius(self.reach) <= target {
                    return self.reach;
                }
                let mut r = target.min(self.reach);
                for _ in 0..12 {
                    let off = self.radius(r) - target;
                    let slope = (self.radius(r + 1e-4) - self.radius(r - 1e-4)) / 2e-4;
                    if off.abs() < 1e-7 || slope.abs() < 1e-3 {
                        break;
                    }
                    r = (r - off / slope).clamp(0.0, self.reach);
                }
                r
            })
        } else {
            at
        };
        through(&self.forward, p)
    }
}

/// A matte of the photo shown one way, as it is with the photo shown another.
/// Where that shows more of the photo, the matte goes on as at its edge, so a
/// sky stays selected to the corner.
fn carry_matte(matte: &GrayImage, from: &WarpMap, to: &WarpMap) -> GrayImage {
    let (w, h) = matte.dimensions();
    let mut out = GrayImage::new(w, h);
    out.par_chunks_mut(w as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let (sx, sy) = from.shown_at(to.to_photo((x as f64, y as f64)));
                let sx = sx.clamp(0.0, f64::from(w - 1));
                let sy = sy.clamp(0.0, f64::from(h - 1));
                let (x0, y0) = (sx.floor(), sy.floor());
                let (fx, fy) = (sx - x0, sy - y0);
                let at = |dx: f64, dy: f64| {
                    let x = ((x0 + dx) as u32).min(w - 1);
                    let y = ((y0 + dy) as u32).min(h - 1);
                    let Luma([v]) = *matte.get_pixel(x, y);
                    f64::from(v)
                };
                let top = at(0.0, 0.0) * (1.0 - fx) + at(1.0, 0.0) * fx;
                let bottom = at(0.0, 1.0) * (1.0 - fx) + at(1.0, 1.0) * fx;
                *o = (top * (1.0 - fy) + bottom * fy).round() as u8;
            }
        });
    out
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Placed {
    /// Points of the photo as shown, before its turns, flips and
    /// straightening.
    points: Vec<(f64, f64)>,
    /// Mattes of it, as saved in a mask.
    mattes: Vec<String>,
}

#[derive(Serialize)]
pub struct Carried {
    points: Vec<(f64, f64)>,
    mattes: Vec<String>,
}

fn carry(placed: Placed, from: &Value, to: &Value, size: (u32, u32)) -> Result<Carried, String> {
    let maps = |(w, h): (u32, u32)| (WarpMap::of(from, w, h), WarpMap::of(to, w, h));
    let (before, after) = maps(size);
    if before.identity && after.identity {
        return Ok(Carried {
            points: placed.points,
            mattes: placed.mattes,
        });
    }
    let points = placed
        .points
        .iter()
        .map(|p| after.shown_at(before.to_photo(*p)))
        .collect();
    let mattes = placed
        .mattes
        .iter()
        .map(|saved| {
            let (prefix, data) = match saved.find(',') {
                Some(i) => saved.split_at(i + 1),
                None => ("", saved.as_str()),
            };
            let bytes = STANDARD.decode(data).map_err(|e| e.to_string())?;
            let matte = image::load_from_memory(&bytes)
                .map_err(|e| e.to_string())?
                .into_luma8();
            // A fill's placeholder, the size of a pixel.
            if matte.width() < 2 || matte.height() < 2 {
                return Ok(saved.clone());
            }
            let (before, after) = maps(matte.dimensions());
            let mut png = std::io::Cursor::new(Vec::new());
            carry_matte(&matte, &before, &after)
                .write_to(&mut png, ImageFormat::Png)
                .map_err(|e| e.to_string())?;
            Ok(format!("{prefix}{}", STANDARD.encode(png.get_ref())))
        })
        .collect::<Result<_, String>>()?;
    Ok(Carried { points, mattes })
}

/// Masks and strokes placed on the photo under one Transform and lens
/// correction (`from`), for the same photo under another (`to`).
#[tauri::command]
pub async fn carry_through_warp(
    placed: Placed,
    from: Value,
    to: Value,
    width: u32,
    height: u32,
) -> Result<Carried, String> {
    tauri::async_runtime::spawn_blocking(move || carry(placed, &from, &to, (width, height)))
        .await
        .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgb, Rgb32FImage};
    use serde_json::json;

    fn warps() -> Vec<Value> {
        vec![
            json!({}),
            json!({"transformVertical": 30, "transformHorizontal": -20}),
            json!({"transformRotate": 6, "transformScale": 130, "transformAspect": -15,
                "transformXOffset": 5, "transformYOffset": -8}),
            json!({"transformDistortion": 25}),
            json!({"transformDistortion": -20, "transformVertical": 15}),
            json!({"lensDistortionParams": {"k1": -0.05, "k2": 0.02, "k3": 0.0, "model": 0}}),
            json!({"lensDistortionParams": {"k1": 0.01, "k2": -0.04, "k3": 0.02, "model": 1},
                "transformHorizontal": 25}),
        ]
    }

    /// A dot lands where the engine's own warp puts it, and comes back.
    #[test]
    fn points_land_where_the_picture_does() {
        let (w, h) = (360u32, 240u32);
        for edits in warps() {
            let map = WarpMap::of(&edits, w, h);
            for dot in [(90.0, 70.0), (250.0, 160.0), (180.0, 120.0)] {
                let picture = Rgb32FImage::from_fn(w, h, |x, y| {
                    let d = (f64::from(x) - dot.0).hypot(f64::from(y) - dot.1);
                    Rgb([(1.0 - d / 5.0).max(0.0) as f32; 3])
                });
                let warped = crate::image_processing::warp_image_geometry(
                    &DynamicImage::ImageRgb32F(picture),
                    get_geometry_params_from_json(&edits),
                )
                .into_rgb32f();
                let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
                for (x, y, p) in warped.enumerate_pixels() {
                    let v = f64::from(p[0]);
                    (sx, sy, n) = (sx + v * f64::from(x), sy + v * f64::from(y), n + v);
                }
                let (x, y) = map.shown_at(dot);
                let off = (sx / n - x).hypot(sy / n - y);
                assert!(off < 0.6, "{edits} {dot:?}: {off:.2} px off");
                let back = map.to_photo((x, y));
                let off = (back.0 - dot.0).hypot(back.1 - dot.1);
                assert!(off < 0.01, "{edits} {dot:?}: back {off:.3} px off");
            }
        }
    }

    /// A matte made on the photo shown one way covers the same subject when
    /// it is shown another.
    #[test]
    fn a_matte_stays_on_its_subject() {
        let (w, h) = (360u32, 240u32);
        let subject = GrayImage::from_fn(w, h, |x, y| {
            Luma([if (120..220).contains(&x) && (80..150).contains(&y) {
                255
            } else {
                0
            }])
        });
        let shown = |edits: &Value| {
            crate::image_processing::warp_image_geometry(
                &DynamicImage::ImageLuma8(subject.clone()),
                get_geometry_params_from_json(edits),
            )
            .into_luma8()
        };
        for from in warps() {
            for to in warps() {
                let (a, b) = (WarpMap::of(&from, w, h), WarpMap::of(&to, w, h));
                let carried = carry_matte(&shown(&from), &a, &b);
                let wrong = carried
                    .pixels()
                    .zip(shown(&to).pixels())
                    .filter(|(p, q)| p[0].abs_diff(q[0]) > 128)
                    .count();
                assert!(wrong < 60, "{from} to {to}: {wrong} pixels wrong");
            }
        }
    }
}
