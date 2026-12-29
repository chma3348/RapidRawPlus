//! Colours a RAW holds that sRGB cannot, kept through the retouch tools.
//!
//! A RAW is handled in linear sRGB primaries, and under stage lights its
//! light runs far below zero there: an azure lamp's red, a deep red's blue.
//! Every tool and every stored patch stops at zero, so a repair in blue
//! light came out violet. The tools are given the picture with those colours
//! drawn in until the furthest fits, which is undone exactly when the patch
//! is laid in. Where a photo has none, nothing is changed.

use rayon::prelude::*;

/// Colours less pure than this are left exactly as they are: how far a
/// channel is below the brightest one, as a part of it. One is where sRGB
/// ends.
const FROM: f32 = 0.8;
/// The furthest that is kept.
const MOST: f32 = 8.0;

/// The reach `light` (true light, four values a pixel) needs: one when all
/// of it but `part` fits sRGB as it is.
pub fn reach_of(light: &[f32], part: f32) -> f32 {
    // Darker than this it is noise, which has no colour worth keeping.
    const SEEN: f32 = 0.02;
    let mut far: Vec<f32> = light
        .chunks_exact(4)
        .filter_map(|p| {
            let most = p[0].max(p[1]).max(p[2]);
            let far = 1.0 - p[0].min(p[1]).min(p[2]) / most;
            (most > SEEN && far.is_finite()).then_some(far)
        })
        .collect();
    if far.is_empty() {
        return 1.0;
    }
    let at = ((far.len() - 1) as f64 * f64::from(1.0 - part)) as usize;
    let far = *far.select_nth_unstable_by(at, f32::total_cmp).1;
    if far <= 1.02 {
        1.0
    } else {
        ((far * 4.0).ceil() / 4.0).min(MOST)
    }
}

/// How sharply the curve bends for `reach` to land on one.
fn bend(reach: f32) -> f32 {
    (reach - FROM) * (1.0 - FROM) / (reach - 1.0)
}

fn each(p: [f32; 3], far: impl Fn(f32) -> f32) -> [f32; 3] {
    let most = p[0].max(p[1]).max(p[2]);
    if most <= 0.0 {
        return p;
    }
    p.map(|v| most * (1.0 - far(1.0 - v / most)))
}

pub fn press(p: [f32; 3], reach: f32) -> [f32; 3] {
    if reach <= 1.0 {
        return p;
    }
    let s = bend(reach);
    each(p, |d| {
        if d <= FROM {
            d
        } else {
            let over = d.min(reach) - FROM;
            FROM + over / (1.0 + over / s)
        }
    })
}

pub fn release(p: [f32; 3], reach: f32) -> [f32; 3] {
    if reach <= 1.0 {
        return p;
    }
    let s = bend(reach);
    each(p, |d| {
        if d <= FROM {
            d
        } else {
            let over = d.min(1.0) - FROM;
            FROM + over / (1.0 - over / s)
        }
    })
}

/// From one reach to another, in place.
pub fn change(pixels: &mut [f32], channels: usize, from: f32, to: f32) {
    if from == to {
        return;
    }
    pixels.par_chunks_mut(channels).for_each(|p| {
        let new = press(release([p[0], p[1], p[2]], from), to);
        p[..3].copy_from_slice(&new);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressing_is_undone_and_leaves_ordinary_colours_alone() {
        for reach in [1.25f32, 2.0, 4.5, 8.0] {
            for far in [0.0, 0.3, 0.79, 0.9, 1.0, 1.2, 2.0, 4.0, 7.9] {
                if far > reach {
                    continue;
                }
                let p = [3.0 * (1.0 - far), 1.7, 3.0];
                let inside = press(p, reach);
                assert!(inside.iter().all(|v| *v >= -1e-5), "{inside:?}");
                if far <= FROM {
                    assert!((inside[0] - p[0]).abs() < 1e-5);
                }
                let back = release(inside, reach);
                for c in 0..3 {
                    assert!((back[c] - p[c]).abs() < 0.003, "{reach} {p:?} {back:?}");
                }
            }
        }
        let p = [-0.5, 0.2, 1.0];
        assert_eq!(press(p, 1.0), p);
        assert_eq!(release(p, 1.0), p);
    }

    #[test]
    fn a_photo_without_such_colours_needs_no_reach() {
        let ordinary: Vec<f32> = (0..400)
            .flat_map(|i| [0.9, 0.5, i as f32 / 400.0, 1.0])
            .collect();
        assert_eq!(reach_of(&ordinary, 1e-3), 1.0);
        // Noise in the dark does not count.
        let noise = [0.01, -0.02, 0.0, 1.0].repeat(400);
        assert_eq!(reach_of(&noise, 1e-3), 1.0);
        let azure = [-1.0, 0.6, 1.0, 1.0].repeat(400);
        assert_eq!(reach_of(&azure, 1e-3), 2.0);
    }
}
