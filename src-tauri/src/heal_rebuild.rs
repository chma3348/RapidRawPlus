//! Healing a spot by painting what belongs there.
//!
//! Copying from one place (`heal_engine`) is right on open ground and wrong
//! where something runs through the spot: no other place in the photo has
//! that edge at that angle, and what is copied shows as a disc. A small
//! erase model carries lines across. Over 300 blemishes put on 30 real
//! photos it came nearer the untouched photo in every kind, and left
//! less than half as many bad repairs.
//!
//! The model sees the spot at the photo's own size with what lies round it.
//! A stroke too long for that is painted in stretches, each seeing the one
//! before; one too thick is painted smaller. The photo's own grain is lent
//! to the result.

use crate::heal_engine::{Picture, Spot};
use anyhow::Result;
use image::GrayImage;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

/// What paints: the side of a square, its red, green and blue planes in
/// display codes 0 to 1, and one where it is to be painted. Answers planes.
pub type Paint<'a> = dyn FnMut(usize, Vec<f32>, Vec<f32>) -> Result<Vec<f32>> + 'a;

/// The photo seen on each side of what is painted.
const ROUND: usize = 128;
/// The largest square shown at once.
const LARGEST: usize = 768;
/// How much of a long stroke is painted at a time.
const STRETCH: usize = 256;
/// Thicker than this is painted smaller than it lies in the photo.
const THICK: f32 = 420.;

/// Dark surroundings are shown lighter, as an exposure would: a gain, with
/// a shoulder above the knee that reaches white at the brightest thing in
/// view. A plain gain sent a bright leaf beside a dark wall over the top,
/// and it came back grey; a curve from black up bent the colours.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lift {
    gain: f32,
    /// How far over the knee the brightest goes, in lengths of the shoulder.
    peak: f32,
}

impl Lift {
    const KNEE: f32 = 0.75;

    /// For the light round the hole, and the brightest in view.
    pub(crate) fn new(mut round: Vec<f32>, brightest: f32) -> Lift {
        let none = Lift { gain: 1., peak: 1. };
        if round.is_empty() {
            return none;
        }
        let mid = round.len() / 2;
        let typical = *round.select_nth_unstable_by(mid, f32::total_cmp).1;
        if typical >= 0.35 {
            return none;
        }
        let gain = 0.48 / typical.max(1. / 256.);
        let peak = (brightest.max(typical) * gain - Self::KNEE) / (1. - Self::KNEE);
        Lift {
            gain,
            peak: peak.max(1.),
        }
    }
    pub(crate) fn up(self, v: f32) -> f32 {
        let v = v.max(0.) * self.gain;
        if v <= Self::KNEE {
            return v;
        }
        let over = (v - Self::KNEE) / (1. - Self::KNEE);
        let part = over * (1. + over / self.peak.powi(2)) / (1. + over);
        Self::KNEE + (1. - Self::KNEE) * part.min(1.)
    }
    pub(crate) fn down(self, v: f32) -> f32 {
        let v = v.clamp(0., 1.);
        let v = if v <= Self::KNEE {
            v
        } else {
            let left = 1. - (v - Self::KNEE) / (1. - Self::KNEE);
            let most = self.peak.powi(2);
            let over = ((left * left + 4. * (1. - left) / most).sqrt() - left) * most / 2.;
            Self::KNEE + (1. - Self::KNEE) * over
        };
        v / self.gain
    }
}

/// What each channel is multiplied by before the model sees it, from what
/// lies `round` the hole. It learnt from ordinary photographs: a wall under
/// a red stage light, red many times the rest, it patched with a purple
/// disc. A light that strong is evened out to grey, which it paints well.
/// A blue sky beside a white sign is no such light, and is left: it is one
/// only where nearly all there is has its colour.
fn uncast(round: &[[f32; 3]]) -> [f32; 3] {
    /// Coloured this much (codes, one channel over another) it begins to
    /// be evened out, and this much it is evened out whole.
    const FROM: f32 = 1.8;
    const TO: f32 = 2.8;
    const DARK: f32 = 1. / 512.;
    if round.is_empty() {
        return [1.; 3];
    }
    let at = |mut all: Vec<f32>, part: usize| {
        let at = (all.len() - 1) * part / 100;
        *all.select_nth_unstable_by(at, f32::total_cmp).1
    };
    let most = |p: &[f32; 3]| p[0].max(p[1]).max(p[2]);
    let typical: [f32; 3] = std::array::from_fn(|c| at(round.iter().map(|p| p[c]).collect(), 50));
    let brightest = most(&typical);
    // The least coloured of what is bright enough to tell.
    let coloured: Vec<f32> = round
        .iter()
        .filter(|p| most(p) >= brightest * 0.5)
        .map(|p| most(p) / p[0].min(p[1]).min(p[2]).max(DARK))
        .collect();
    if coloured.is_empty() {
        return [1.; 3];
    }
    // All channels by the same part, or it would only change colour.
    let t = ((at(coloured, 5) - FROM) / (TO - FROM)).clamp(0., 1.);
    let part = t * t * (3. - 2. * t);
    typical.map(|v| (brightest / v.max(DARK)).clamp(1., 16.).powf(part))
}

/// A piece of the photo in display codes 0 to 1, three to a sample.
struct Piece {
    w: usize,
    h: usize,
    codes: Vec<f32>,
    hole: Vec<bool>,
}

impl Piece {
    fn paint_square(&mut self, x0: usize, y0: usize, side: usize, paint: &mut Paint) -> Result<()> {
        let (x1, y1) = ((x0 + side).min(self.w), (y0 + side).min(self.h));
        let place = |x: usize, y: usize| (y0 + y).min(y1 - 1) * self.w + (x0 + x).min(x1 - 1);
        let near = 24;
        let (mut left, mut top, mut right, mut bottom) = (usize::MAX, usize::MAX, 0, 0);
        for y in y0..y1 {
            for x in x0..x1 {
                if self.hole[y * self.w + x] {
                    (left, top) = (left.min(x), top.min(y));
                    (right, bottom) = (right.max(x), bottom.max(y));
                }
            }
        }
        if left == usize::MAX {
            return Ok(());
        }
        let mut light = Vec::new();
        for y in top.saturating_sub(near)..(bottom + near + 1).min(self.h) {
            for x in left.saturating_sub(near)..(right + near + 1).min(self.w) {
                let i = y * self.w + x;
                if !self.hole[i] {
                    let p = &self.codes[i * 3..i * 3 + 3];
                    light.push([p[0], p[1], p[2]]);
                }
            }
        }
        let cast = uncast(&light);
        let light: Vec<f32> = light
            .iter()
            .map(|p| (0..3).map(|c| p[c] * cast[c]).fold(0., f32::max))
            .collect();
        let mut brightest = 0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * self.w + x;
                if !self.hole[i] {
                    let p = &self.codes[i * 3..i * 3 + 3];
                    brightest = (0..3).map(|c| p[c] * cast[c]).fold(brightest, f32::max);
                }
            }
        }
        let lift = Lift::new(light, brightest);
        let mut planes = vec![0f32; side * side * 3];
        let mut holes = vec![0f32; side * side];
        for y in 0..side {
            for x in 0..side {
                let i = place(x, y);
                holes[y * side + x] = self.hole[i] as u8 as f32;
                for c in 0..3 {
                    planes[(c * side + y) * side + x] = lift.up(self.codes[i * 3 + c] * cast[c]);
                }
            }
        }
        let painted = paint(side, planes, holes)?;
        anyhow::ensure!(
            painted.len() == side * side * 3,
            "the erase model answered with a picture of another size"
        );
        for y in 0..y1 - y0 {
            for x in 0..x1 - x0 {
                let i = place(x, y);
                if self.hole[i] {
                    for c in 0..3 {
                        self.codes[i * 3 + c] =
                            lift.down(painted[(c * side + y) * side + x]) / cast[c];
                    }
                }
            }
        }
        Ok(())
    }

    /// Paints every hole, in one go or in stretches.
    fn paint(&mut self, paint: &mut Paint) -> Result<()> {
        let (w, h) = (self.w, self.h);
        let longest = w.max(h);
        if longest <= LARGEST {
            return self.paint_square(0, 0, longest.div_ceil(64) * 64, paint);
        }
        // The stretch's own part of the hole is painted; the rest of it stays
        // a hole to be seen as one, until its turn.
        let side = STRETCH + 2 * ROUND;
        let whole = self.hole.clone();
        for cy in (0..h).step_by(STRETCH) {
            for cx in (0..w).step_by(STRETCH) {
                let own = |i: usize| {
                    let (x, y) = (i % w, i / w);
                    x >= cx && x < cx + STRETCH && y >= cy && y < cy + STRETCH
                };
                if !(cy..(cy + STRETCH).min(h))
                    .any(|y| (cx..(cx + STRETCH).min(w)).any(|x| whole[y * w + x]))
                {
                    continue;
                }
                let start =
                    |at: usize, all: usize| at.saturating_sub(ROUND).min(all.saturating_sub(side));
                let before = self.codes.clone();
                self.paint_square(start(cx, w), start(cy, h), side, paint)?;
                for i in 0..w * h {
                    if self.hole[i] {
                        if own(i) {
                            self.hole[i] = false;
                        } else {
                            self.codes[i * 3..i * 3 + 3].copy_from_slice(&before[i * 3..i * 3 + 3]);
                        }
                    }
                }
            }
        }
        self.hole = whole;
        Ok(())
    }

    /// The piece at another size, each sample the mean of what it covers or
    /// between its neighbours. A sample any part of which is hole is hole.
    fn sized(&self, w: usize, h: usize) -> Piece {
        let mut to = Piece {
            w,
            h,
            codes: vec![0.; w * h * 3],
            hole: vec![false; w * h],
        };
        let (kx, ky) = (self.w as f32 / w as f32, self.h as f32 / h as f32);
        // Triangle weights, as wide as the step where that is more than one.
        let weights = |at: usize, k: f32, all: usize| -> Vec<(usize, f32)> {
            let (middle, wide) = ((at as f32 + 0.5) * k - 0.5, k.max(1.));
            let from = (middle - wide).ceil() as i64;
            let to = (middle + wide).floor() as i64;
            let mut found: Vec<(usize, f32)> = (from..=to)
                .map(|i| {
                    let share = 1. - (i as f32 - middle).abs() / wide;
                    (i.clamp(0, all as i64 - 1) as usize, share)
                })
                .filter(|(_, share)| *share > 0.)
                .collect();
            let sum: f32 = found.iter().map(|(_, s)| s).sum();
            found.iter_mut().for_each(|(_, s)| *s /= sum);
            found
        };
        let across: Vec<_> = (0..w).map(|x| weights(x, kx, self.w)).collect();
        for y in 0..h {
            let down = weights(y, ky, self.h);
            for (x, across) in across.iter().enumerate() {
                let mut p = [0f32; 3];
                let mut hole = false;
                for (sy, a) in &down {
                    for (sx, b) in across {
                        let i = sy * self.w + sx;
                        hole |= self.hole[i];
                        for (c, p) in p.iter_mut().enumerate() {
                            *p += self.codes[i * 3 + c] * a * b;
                        }
                    }
                }
                let i = y * w + x;
                to.codes[i * 3..i * 3 + 3].copy_from_slice(&p);
                to.hole[i] = hole;
            }
        }
        to
    }
}

/// Spots already painted, newest last. A retouch heals all its spots again
/// at every stroke; the ones nothing changed about come from here.
static PAINTED: Mutex<Vec<(u64, Vec<f32>)>> = Mutex::new(Vec::new());
/// Samples kept in all: about 130 MB.
const KEPT: usize = 32 << 20;

fn key(piece: &Piece, cover: &[f32]) -> u64 {
    let mut hash = std::hash::DefaultHasher::new();
    (piece.w, piece.h).hash(&mut hash);
    piece.hole.hash(&mut hash);
    for v in piece.codes.iter().chain(cover) {
        hash.write_u32(v.to_bits());
    }
    hash.finish()
}

fn remembered(key: u64) -> Option<Vec<f32>> {
    let mut all = PAINTED.lock().unwrap_or_else(|e| e.into_inner());
    let at = all.iter().position(|(k, _)| *k == key)?;
    let found = all.remove(at);
    all.push(found);
    all.last().map(|(_, codes)| codes.clone())
}

fn remember(key: u64, codes: &[f32]) {
    let mut all = PAINTED.lock().unwrap_or_else(|e| e.into_inner());
    all.push((key, codes.to_vec()));
    let mut held: usize = all.iter().map(|(_, c)| c.len()).sum();
    while held > KEPT {
        held -= all.remove(0).1.len();
    }
}

/// Heals one spot of `image` in place by painting it. `occupied` marks every
/// spot on the photo, this one included: none of them is shown as photo
/// until it has been healed, which `done` says.
pub fn rebuild(
    image: &mut impl Picture,
    spot: &Spot,
    occupied: &GrayImage,
    done: impl Fn(u32, u32) -> bool,
    paint: &mut Paint,
) -> Result<()> {
    let (iw, ih) = image.size();
    let scale = (2. * spot.inner_radius() / THICK).max(1.);
    let round = (ROUND as f32 * scale).ceil() as i32;
    let x0 = (spot.x0 - round).max(0) as u32;
    let y0 = (spot.y0 - round).max(0) as u32;
    let x1 = (spot.x0 + spot.w as i32 + round).min(iw as i32) as u32;
    let y1 = (spot.y0 + spot.h as i32 + round).min(ih as i32) as u32;
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut piece = Piece {
        w,
        h,
        codes: Vec::with_capacity(w * h * 3),
        hole: Vec::with_capacity(w * h),
    };
    for y in y0..y1 {
        for x in x0..x1 {
            piece
                .codes
                .extend(image.code(x, y).map(|v| (v / 255.).clamp(0., 1.)));
            let own = spot.alpha_at(x as i32, y as i32) > 0.;
            piece
                .hole
                .push(own || (occupied.get_pixel(x, y)[0] > 0 && !done(x, y)));
        }
    }
    let share =
        |i: usize| spot.alpha_at((x0 as usize + i % w) as i32, (y0 as usize + i / w) as i32);
    // Other spots still to be healed lend no grain.
    let cover: Vec<f32> = (0..w * h)
        .map(|i| match share(i) {
            a if a > 0. => a,
            _ if piece.hole[i] => 1. / 1024.,
            _ => 0.,
        })
        .collect();
    let key = key(&piece, &cover);
    if let Some(codes) = remembered(key) {
        piece.codes = codes;
    } else {
        if scale > 1. {
            let size = |v: usize| ((v as f32 / scale).round() as usize).max(1);
            let mut small = piece.sized(size(w), size(h));
            small.paint(paint)?;
            let large = small.sized(w, h);
            for i in 0..w * h {
                if piece.hole[i] {
                    piece.codes[i * 3..i * 3 + 3].copy_from_slice(&large.codes[i * 3..i * 3 + 3]);
                }
            }
        } else {
            piece.paint(paint)?;
        }
        crate::texture_copy::add(&mut piece.codes, w, h, &cover, None, scale, 7);
        remember(key, &piece.codes);
    }
    for i in 0..w * h {
        let a = share(i);
        if a > 0. {
            let (x, y) = (x0 + (i % w) as u32, y0 + (i / w) as u32);
            let old = image.code(x, y);
            let new: [f32; 3] = std::array::from_fn(|c| {
                old[c] * (1. - a) + piece.codes[i * 3 + c].clamp(0., 1.) * 255. * a
            });
            image.set_code(x, y, new);
        }
    }
    Ok(())
}

/// The erase model (LaMa) as what paints.
pub fn eraser(
    model: &Mutex<ort::session::Session>,
) -> impl FnMut(usize, Vec<f32>, Vec<f32>) -> Result<Vec<f32>> + '_ {
    move |side, planes, holes| {
        let s = side as i64;
        let photo = ort::value::Tensor::from_array(([1, 3, s, s], planes))?;
        let hole = ort::value::Tensor::from_array(([1, 1, s, s], holes))?;
        let mut model = model.lock().unwrap_or_else(|e| e.into_inner());
        let answer = model.run(ort::inputs!["image" => photo, "mask" => hole])?;
        let (_, codes) = answer[0].try_extract_tensor::<f32>()?;
        Ok(codes.iter().map(|v| v / 255.).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn disc(cx: i32, cy: i32, r: i32) -> Spot {
        let side = (2 * r + 1) as usize;
        let alpha = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as i32 - r, (i / side) as i32 - r);
                (x * x + y * y <= r * r) as u8 as f32
            })
            .collect();
        Spot {
            x0: cx - r,
            y0: cy - r,
            w: side,
            h: side,
            alpha,
        }
    }

    fn taken(w: u32, h: u32, spot: &Spot) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            image::Luma([(spot.alpha_at(x as i32, y as i32) > 0.) as u8 * 255])
        })
    }

    /// Paints each row's hole in the colour that row has at its left end.
    fn rows(side: usize, planes: Vec<f32>, holes: Vec<f32>) -> Result<Vec<f32>> {
        let mut out = planes;
        for c in 0..3 {
            for y in 0..side {
                let row = (c * side + y) * side;
                for x in 0..side {
                    if holes[y * side + x] > 0. {
                        out[row + x] = out[row];
                    }
                }
            }
        }
        Ok(out)
    }

    fn striped(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |_, y| {
            let v = if y % 40 < 20 { 30 } else { 200 };
            Rgba([v, v / 2, v, 255])
        })
    }

    #[test]
    fn a_line_runs_on_through_the_spot_and_nothing_else_changes() {
        for (r, width) in [(20, 600), (260, 1500)] {
            let clean = striped(width, 900);
            let spot = disc(width as i32 / 2, 450, r);
            let mut photo = clean.clone();
            let occupied = taken(width, 900, &spot);
            for (p, m) in photo.pixels_mut().zip(occupied.pixels()) {
                if m[0] > 0 {
                    *p = Rgba([255, 0, 0, 255]);
                }
            }
            let damaged = photo.clone();
            rebuild(&mut photo, &spot, &occupied, |_, _| false, &mut rows).unwrap();
            let mut far = 0;
            for (x, y, p) in photo.enumerate_pixels() {
                let (was, clean) = (damaged.get_pixel(x, y), clean.get_pixel(x, y));
                if occupied.get_pixel(x, y)[0] == 0 {
                    assert_eq!(p, was);
                // Painted smaller, a thick spot's lines are a little soft.
                } else if (0..3).any(|c| p[c].abs_diff(clean[c]) > 70) {
                    far += 1;
                }
            }
            assert!(far * 50 < r * r * 3, "{far} wrong of a spot {r} across");
        }
    }

    #[test]
    fn a_long_stroke_is_painted_in_stretches() {
        let clean = striped(2400, 400);
        let (w, h) = (2000, 13);
        let spot = Spot {
            x0: 200,
            y0: 190,
            w,
            h,
            alpha: vec![1.; w * h],
        };
        let mut photo = clean.clone();
        let occupied = taken(2400, 400, &spot);
        let (mut times, mut largest) = (0, 0);
        let mut paint = |side: usize, planes: Vec<f32>, holes: Vec<f32>| {
            (times, largest) = (times + 1, largest.max(side));
            rows(side, planes, holes)
        };
        rebuild(&mut photo, &spot, &occupied, |_, _| false, &mut paint).unwrap();
        assert!(times > 4 && largest <= LARGEST, "{times} of {largest}");
        for (p, c) in photo.pixels().zip(clean.pixels()) {
            assert!((0..3).all(|i| p[i].abs_diff(c[i]) <= 3), "{p:?} {c:?}");
        }
    }

    #[test]
    fn a_spot_nothing_changed_about_is_not_painted_again() {
        let spot = disc(150, 160, 11);
        let occupied = taken(300, 300, &spot);
        let mut times = 0;
        let mut results = Vec::new();
        for _ in 0..2 {
            let mut photo = striped(300, 300);
            let mut paint = |side: usize, planes: Vec<f32>, holes: Vec<f32>| {
                times += 1;
                rows(side, planes, holes)
            };
            rebuild(&mut photo, &spot, &occupied, |_, _| false, &mut paint).unwrap();
            results.push(photo);
        }
        assert_eq!(times, 1);
        assert!(results[0] == results[1]);
    }

    #[test]
    fn a_bright_leaf_beside_a_dark_wall_stays_bright() {
        for typical in [0.004, 0.05, 0.2, 0.5] {
            for brightest in [0.5, 1.] {
                let lift = Lift::new(vec![typical; 9], brightest);
                assert!(lift.up(typical) > 0.44, "{}", lift.up(typical));
                for v in [0., 0.003, 0.1, 0.4, 0.5] {
                    let back = lift.down(lift.up(v));
                    assert!((back - v).abs() < 2e-3, "{v} came back {back} at {typical}");
                }
            }
        }
    }

    #[test]
    fn a_strong_light_is_evened_out_and_a_mild_one_left() {
        let of = |p: [f32; 3]| uncast(&[p; 90]);
        assert_eq!(of([0.5, 0.45, 0.4]), [1.; 3]);
        // A deep blue sky with the corner of a white sign.
        let mut round = [[0.2, 0.4, 0.75]; 90];
        round[..9].fill([0.8, 0.8, 0.78]);
        assert_eq!(uncast(&round), [1.; 3]);
        for light in [[0.5, 0.06, 0.05], [0.05, 0.3, 0.7], [0.7, 0.45, 0.2]] {
            let by = of(light);
            for c in 0..3 {
                assert!((light[c] * by[c] - light.into_iter().fold(0., f32::max)).abs() < 1e-3);
            }
        }
    }

    /// A model that greys whatever is far from grey, as the real one does.
    #[test]
    fn a_wall_in_red_light_is_healed_red() {
        let wall = [130u8, 14, 12];
        let mut photo = image::RgbaImage::from_fn(300, 300, |x, y| {
            let near = (x as i32 - 150).pow(2) + (y as i32 - 150).pow(2) < 144;
            let [r, g, b] = if near { [30, 5, 5] } else { wall };
            image::Rgba([r, g, b, 255])
        });
        let mask = GrayImage::from_fn(300, 300, |x, y| {
            let near = (x as i32 - 150).pow(2) + (y as i32 - 150).pow(2) < 324;
            image::Luma([if near { 255 } else { 0 }])
        });
        let spot = Spot::from_mask(&mask).unwrap();
        let mut muted = |side: usize, planes: Vec<f32>, _: Vec<f32>| {
            // The corner's colour, half way to grey.
            let n = side * side;
            let p = [planes[0], planes[n], planes[2 * n]];
            let grey = (p[0] + p[1] + p[2]) / 3.;
            Ok((0..3 * n).map(|i| (p[i / n] + grey) / 2.).collect())
        };
        rebuild(&mut photo, &spot, &mask, |_, _| false, &mut muted).unwrap();
        let healed = photo.get_pixel(150, 150);
        for c in 0..3 {
            assert!(healed[c].abs_diff(wall[c]) <= 3, "{healed:?}");
        }
    }
}
