//! Fine texture for something painted at less than the photograph's size,
//! taken from the photograph itself.
//!
//! The photograph shows what its ground, sky or wall looks like both soft
//! and sharp. Softened as much as the painting is, each spot round about is
//! compared with each spot painted; the best match lends what its softening
//! took away, grain included. Matches are found as PatchMatch does (Barnes
//! et al., 2009): a good match, shifted along, is good next door too.

use rayon::prelude::*;

/// How much less alike a place may be that goes along with a neighbour's.
const WHOLE: f32 = 0.0003;
/// Samples each way in a compared patch.
const SIDE: i32 = 5;
/// Steps from black to white in which grain is told apart.
pub const TONES: usize = 32;

fn noise(mut v: u64) -> u64 {
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
    v ^ (v >> 31)
}

/// Gaussian blur of `n` channels.
fn soften(data: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.).ceil() as i32;
    let kernel: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f32 / (2. * sigma * sigma)).exp())
        .collect();
    let sum: f32 = kernel.iter().sum();
    let pass = |from: &[f32], across: bool| {
        let mut to = vec![0f32; from.len()];
        to.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let mut p = [0f32; 3];
                for (k, i) in kernel.iter().zip(-r..=r) {
                    let (sx, sy) = if across {
                        ((x as i32 + i).clamp(0, w as i32 - 1) as usize, y)
                    } else {
                        (x, (y as i32 + i).clamp(0, h as i32 - 1) as usize)
                    };
                    for c in 0..3 {
                        p[c] += from[(sy * w + sx) * 3 + c] * k;
                    }
                }
                for c in 0..3 {
                    row[x * 3 + c] = p[c] / sum;
                }
            }
        });
        to
    };
    pass(&pass(data, true), false)
}

/// How much softening a picture painted `stretch` times smaller stands for.
/// Grain is finer than anything painted, even at full size.
fn softness(stretch: f32) -> f32 {
    (0.45 * stretch).max(1.1)
}

/// How much there is of the two sizes of fine detail in `picture`, on average.
pub fn detail(picture: &[f32], w: usize, h: usize, stretch: f32) -> [f32; 2] {
    let sigma = softness(stretch);
    let soft = soften(picture, w, h, sigma);
    let softer = soften(&soft, w, h, sigma * 2.);
    let all = |fine: &[f32], coarse: &[f32]| {
        let sum: f32 = fine
            .iter()
            .zip(coarse)
            .map(|(f, c)| (f - c) * (f - c))
            .sum();
        sum / (w * h) as f32
    };
    [all(picture, &soft), all(&soft, &softer)]
}

/// What is new in a photograph, by share of each pixel, and the photograph's
/// own grain at each of the `TONES`: a new thing gets that, and none of the
/// texture round about.
pub struct Fresh {
    pub share: Vec<f32>,
    pub grain: Vec<[f32; 2]>,
}

/// How much detail the photograph has near each filled square in what has its
/// colour. A road is often painted smoother than it lies, and what is painted
/// can't tell of that. By squares of `side` pixels, and `None` where nothing
/// round about is like it.
fn around(
    soft: &[f32],
    energy: &[Vec<f32>; 3],
    cover: &[f32],
    (w, h, side): (usize, usize, usize),
) -> Vec<Option<[f32; 3]>> {
    /// Most that a colour may differ, in display codes.
    const ALIKE: f32 = 0.05;
    /// Fewest squares that tell enough, those near by counting in full.
    const FEWEST: f32 = 6.;
    let (cols, rows) = (w.div_ceil(side), h.div_ceil(side));
    struct Cell {
        colour: [f32; 3],
        detail: [f32; 3],
        filled: usize,
    }
    let cells: Vec<Cell> = (0..cols * rows)
        .into_par_iter()
        .map(|c| {
            let (x0, y0) = (c % cols * side, c / cols * side);
            let mut cell = Cell {
                colour: [0.; 3],
                detail: [0.; 3],
                filled: 0,
            };
            let mut n = 0.;
            for y in y0..(y0 + side).min(h) {
                for i in y * w + x0..y * w + (x0 + side).min(w) {
                    n += 1.;
                    cell.filled += (cover[i] > 0.) as usize;
                    for c in 0..3 {
                        cell.colour[c] += soft[i * 3 + c];
                        for (d, e) in cell.detail.iter_mut().zip(energy) {
                            *d += e[i * 3 + c];
                        }
                    }
                }
            }
            cell.colour = cell.colour.map(|v| v / n);
            cell.detail = cell.detail.map(|v| v / n);
            cell
        })
        .collect();
    let reach = {
        let filled = cells.iter().filter(|c| c.filled > 0).count() as f32;
        (filled.sqrt() * 0.5).max(4.)
    };
    cells
        .par_iter()
        .enumerate()
        .map(|(at, cell)| {
            if cell.filled == 0 {
                return None;
            }
            let mut near: Vec<(f32, [f32; 3])> = cells
                .iter()
                .enumerate()
                .filter(|(_, o)| o.filled == 0)
                .filter(|(_, o)| (0..3).all(|c| (o.colour[c] - cell.colour[c]).abs() < ALIKE))
                .filter_map(|(o, other)| {
                    let across = (o % cols).abs_diff(at % cols) as f32;
                    // Ground further off is higher up, and finer.
                    let up = (o / cols).abs_diff(at / cols) as f32 * 2.;
                    let weight = (-across.hypot(up) / reach).exp();
                    (weight > 0.01).then_some((weight, other.detail))
                })
                .collect();
            let all: f32 = near.iter().map(|n| n.0).sum();
            if all < FEWEST {
                return None;
            }
            let mut rough = [0.; 3];
            for (band, rough) in rough.iter_mut().enumerate() {
                near.sort_unstable_by(|a, b| a.1[band].total_cmp(&b.1[band]));
                let mut sum = 0.;
                let middle = near.iter().find(|n| {
                    sum += n.0;
                    sum > all * 0.4
                });
                *rough = middle.map_or(0., |n| n.1[band]);
            }
            // A road painted smooth still has a little to see. What has none
            // is smooth itself: a pale sky was given the grit of the few
            // specks of it between the leaves of a palm.
            if cell.detail[1] < rough[1] * 0.015 {
                return None;
            }
            Some(rough)
        })
        .collect()
}

/// Adds texture where `cover` is above nothing, as far as it says, to what
/// was painted `stretch` times smaller than it lies in `picture` (RGB in display
/// codes, 0 to 1).
pub fn add(
    picture: &mut [f32],
    w: usize,
    h: usize,
    cover: &[f32],
    fresh: Option<&Fresh>,
    stretch: f32,
    seed: u64,
) {
    let sigma = softness(stretch);
    let soft = soften(picture, w, h, sigma);
    let step = (stretch * 0.8).round().max(1.) as i32;
    let reach = SIDE / 2 * step;
    let edge = reach.max((sigma * 3.).ceil() as i32) + 1;
    // Usable to copy from: the whole patch untouched.
    let mut bad = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut run = 0;
        for x in 0..w {
            run += (cover[y * w + x] > 0.) as u32;
            bad[(y + 1) * (w + 1) + x + 1] = bad[y * (w + 1) + x + 1] + run;
        }
    }
    let usable = |x: i32, y: i32| {
        let (x0, y0, x1, y1) = (x - edge, y - edge, x + edge + 1, y + edge + 1);
        if x0 < 0 || y0 < 0 || x1 > w as i32 || y1 > h as i32 {
            return false;
        }
        let at = |x: i32, y: i32| bad[y as usize * (w + 1) + x as usize];
        at(x1, y1) + at(x0, y0) == at(x0, y1) + at(x1, y0)
    };
    let sources: Vec<(i32, i32)> = (0..h as i32)
        .flat_map(|y| (0..w as i32).map(move |x| (x, y)))
        .filter(|(x, y)| (x + y * 3) % 5 == 0 && usable(*x, *y))
        .collect();
    if sources.len() < 64 {
        return;
    }
    let sample = |x: i32, y: i32, c: usize| {
        let (x, y) = (x.clamp(0, w as i32 - 1), y.clamp(0, h as i32 - 1));
        soft[(y as usize * w + x as usize) * 3 + c]
    };
    // What softening took from each match, in two sizes: film grain is
    // coarser than a pixel. A poor match lends less. The stones of a road are
    // coarser still, and painted, unless it was painted smooth.
    let softer = soften(&soft, w, h, sigma * 2.);
    let softest = soften(&soft, w, h, sigma * 4.);
    let less = |fine: &[f32], coarse: &[f32]| -> Vec<f32> {
        fine.iter().zip(coarse).map(|(f, c)| f - c).collect()
    };
    let bands = [
        less(picture, &soft),
        less(&soft, &softer),
        less(&softer, &softest),
    ];
    // How much of it there is about each spot.
    let about = |band: &[f32], sigma: f32| {
        let energy: Vec<f32> = band.iter().map(|d| d * d).collect();
        soften(&energy, w, h, sigma * 3.)
    };
    let energies = [
        about(&bands[0], sigma),
        about(&bands[1], sigma * 2.),
        about(&bands[2], sigma * 3.),
    ];
    let side = (w.max(h) / 96).max(16);
    let expected = around(&soft, &energies, cover, (w, h, side));
    let expected = |i: usize| expected[i / w / side * w.div_ceil(side) + i % w / side];
    let energy = |n: usize, i: usize| energies[n][i * 3..i * 3 + 3].iter().sum::<f32>();
    // How unlike two patches are: shape first, tone a little.
    let unlike = |t: (i32, i32), s: (i32, i32), cap: f32| {
        let (mut sum, mut square) = ([0f32; 3], 0f32);
        for j in -(SIDE / 2)..=SIDE / 2 {
            for i in -(SIDE / 2)..=SIDE / 2 {
                for (c, sum) in sum.iter_mut().enumerate() {
                    let d = sample(t.0 + i * step, t.1 + j * step, c)
                        - sample(s.0 + i * step, s.1 + j * step, c);
                    *sum += d;
                    square += d * d;
                }
            }
            if square * 0.1 > cap {
                return f32::MAX;
            }
        }
        let n = (SIDE * SIDE) as f32;
        let mean = sum.iter().map(|s| s * s).sum::<f32>() / n;
        // A road painted smooth is most like the paint of a car.
        let at = |(x, y): (i32, i32)| y as usize * w + x as usize;
        let smooth = expected(at(t)).map_or(0., |e| {
            let less = (e[0] / energy(0, at(s)).max(1e-9)).ln().clamp(0., 3.);
            less * less * 0.001
        });
        (square - mean * 0.9) / n + smooth
    };
    let targets: Vec<usize> = (0..w * h).filter(|i| cover[*i] > 1. / 512.).collect();
    type Match = (i32, i32, f32);
    let mut field: Vec<Match> = vec![(0, 0, f32::MAX); w * h];
    let place = |i: usize| ((i % w) as i32, (i / w) as i32);
    let first: Vec<Match> = targets
        .par_iter()
        .map(|i| {
            let mut best = (0, 0, f32::MAX);
            for k in 0..8 {
                let s =
                    sources[(noise(seed ^ ((*i as u64) << 8 | k)) % sources.len() as u64) as usize];
                let d = unlike(place(*i), s, best.2);
                if d < best.2 {
                    best = (s.0, s.1, d);
                }
            }
            best
        })
        .collect();
    targets.iter().zip(first).for_each(|(i, m)| field[*i] = m);
    let span = w.max(h) as f32;
    for round in 0..7u64 {
        for jump in [4i32, 1] {
            let next: Vec<Match> = targets
                .par_iter()
                .map(|i| {
                    let t = place(*i);
                    let mut best = field[*i];
                    for (dx, dy) in [(jump, 0), (-jump, 0), (0, jump), (0, -jump)] {
                        let (x, y) = (t.0 + dx, t.1 + dy);
                        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                            continue;
                        }
                        let m = field[y as usize * w + x as usize];
                        let s = (m.0 - dx, m.1 - dy);
                        if m.2 == f32::MAX || s == (best.0, best.1) || !usable(s.0, s.1) {
                            continue;
                        }
                        // Going along with a neighbour copies whole pieces.
                        // What is painted smooth is as like one place as
                        // another, and would be given noise for stones.
                        let d = unlike(t, s, best.2 + WHOLE) * 0.9 - WHOLE;
                        if d < best.2 {
                            best = (s.0, s.1, (d + WHOLE) / 0.9);
                        }
                    }
                    if jump == 1 {
                        let mut r = span;
                        let mut k = 0;
                        while r > 2. {
                            let v = noise(seed ^ (*i as u64) << 16 ^ round << 8 ^ k);
                            let off = |v: u64| ((v & 0xffff) as f32 / 32768. - 1.) * r;
                            let s = (best.0 + off(v) as i32, best.1 + off(v >> 16) as i32);
                            if usable(s.0, s.1) {
                                let d = unlike(t, s, best.2);
                                if d < best.2 * 0.9 {
                                    best = (s.0, s.1, d);
                                }
                            }
                            r *= 0.4;
                            k += 1;
                        }
                    }
                    best
                })
                .collect();
            targets.iter().zip(next).for_each(|(i, m)| field[*i] = m);
        }
    }
    let tone = |i: usize| {
        let light = (soft[i * 3] + soft[i * 3 + 1] + soft[i * 3 + 2]) / 3.;
        (light * 31.).clamp(0., 31.) as usize
    };
    let mut all = vec![0f32; picture.len()];
    for (n, ((band, coarse), sigma)) in bands
        .iter()
        .zip([
            Some((&soft, &softer)),
            Some((&softer, &softest)),
            // The painting has that size itself.
            None,
        ])
        .zip([sigma, sigma * 2., sigma * 3.])
        .enumerate()
    {
        // What was painted has some of its own: only what is missing is lent.
        let energy = |i: usize| energy(n, i);
        // The photograph's plain grain at each tone, and how much there is to
        // see at each spot: a smooth one gets no more than plain grain.
        let mut plain: Vec<Vec<f32>> = vec![Vec::new(); TONES];
        for (x, y) in sources.iter().step_by(3) {
            let i = *y as usize * w + *x as usize;
            plain[tone(i)].push(energy(i));
        }
        let plain: Vec<f32> = plain
            .iter_mut()
            .map(|all| {
                if all.len() < 50 {
                    return f32::MAX;
                }
                let n = all.len() * 3 / 10;
                *all.select_nth_unstable_by(n, f32::total_cmp).1
            })
            .collect();
        // Grain changes little from one tone to the next. More of it at one
        // is texture: all that is so dark is rough stone, and a dark pot
        // would be given its specks. A tone not seen goes by those that are.
        let plain: Vec<f32> = (0..TONES)
            .map(|t| {
                let near = |(o, p): (usize, &f32)| p * (1. + o.abs_diff(t) as f32 * 0.12);
                let all = plain.iter().enumerate();
                all.map(near).fold(f32::MAX, f32::min)
            })
            .collect();
        let seen = coarse.map(|(a, b)| {
            let seen: Vec<f32> = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).collect();
            soften(&seen, w, h, sigma * 3.)
        });
        let mut lent = vec![0f32; picture.len()];
        let found: Vec<[f32; 3]> = targets
            .par_iter()
            .map(|i| {
                let (x, y, d) = field[*i];
                if d == f32::MAX {
                    return [0.; 3];
                }
                let s = y as usize * w + x as usize;
                let there = energy(s).max(1e-9);
                let mut most = seen.as_ref().map_or(0., |s| {
                    plain[tone(*i)] * 2. + s[i * 3..i * 3 + 3].iter().sum::<f32>() * 6.
                });
                if let Some(e) = expected(*i) {
                    most = most.max(e[n]);
                }
                if let Some(f) = fresh {
                    // Cloth was given the grain of the planks behind it.
                    let grain = f.grain[tone(*i)].get(n).copied().unwrap_or(0.);
                    most = most.min(there) * (1. - f.share[*i]) + grain * f.share[*i];
                }
                let missing = (there.min(most) - energy(*i)) / there;
                let trust = (-d / 0.02).exp() * missing.max(0.).sqrt();
                std::array::from_fn(|c| band[s * 3 + c] * trust)
            })
            .collect();
        for (i, l) in targets.iter().zip(found) {
            lent[i * 3..i * 3 + 3].copy_from_slice(&l);
        }
        // Where all is smooth neighbours borrow from far apart, and one of
        // them from beside a hard edge: a speck, unlike all lent about it.
        let size: Vec<f32> = lent.iter().map(|l| l.abs()).collect();
        let usual = soften(&size, w, h, sigma * 5.);
        for i in 0..lent.len() {
            let most = usual[i] * 3.;
            all[i] += lent[i].clamp(-most, most) * cover[i / 3].min(1.);
        }
    }
    for i in targets {
        for c in i * 3..i * 3 + 3 {
            picture[c] = (picture[c] + all[c]).clamp(0., 1.);
        }
    }
}
