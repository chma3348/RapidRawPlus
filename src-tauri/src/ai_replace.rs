//! AI Remove and Replace: paint over something and have it taken away, or
//! say what should be there instead, on FLUX.2 [klein] 4B.
//!
//! The painting is done by `python/ai_fill.py`, a worker process this module
//! keeps (`Worker`). Everything about the photograph is done here: how much
//! of the scene the model sees, hiding the selection from it, and fitting
//! what it painted back in. Three things it does were settled by looking at
//! results on real photographs:
//!
//! * The selection is hidden from the model under flat green. Shown the
//!   subject it often kept it; hidden under grey, noise or the colours round
//!   about, it copied those into thin selections.
//! * A removal changes nothing outside the selection. Following a subject's
//!   shadow out of it once took an unselected person away too.
//! * Something new is added to the cleaned scene and only it and its shadow
//!   kept. It may run a little past the selection; held to it, sails and
//!   hooves were cut off.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgb, RgbImage, imageops};
use rayon::prelude::*;
use serde_json::{Value, json};
use tauri::Emitter;

use crate::ai_commands::{MaskComponent, mask_components};
use crate::heal_engine::Deep;

/// A picture in display codes, 0 to 1.
type Picture = ImageBuffer<Rgb<f32>, Vec<f32>>;

/// The model's own files, relative to the engine's models folder.
const MODEL_FILES: [&str; 4] = [
    "diffusion_models/flux-2-klein-4b.safetensors",
    "loras/flux2-klein-4b-erase-v1.safetensors",
    "loras/erase-v1-embeds/prompt_embeds.safetensors",
    "vae/flux2-vae.safetensors",
];
/// Reads prompts: needed to put something in, not to take something away.
const READER_FILE: &str = "text_encoders/qwen_3_4b.safetensors";
/// The version the worker was written and checked against.
pub(crate) const MLX: &str = "mlx==0.32.5";

/// Pixels the model paints at once, and the grain its sides come in.
const CANVAS: f64 = 1024.0 * 1024.0;
const PATCH: u32 = 16;
/// The removal add-on's strength at each step. On throughout it leaves a
/// fine grid and soft texture; on for the first step only, the subject
/// comes back.
const REMOVE_STEPS: [f32; 4] = [1., 1., 0., 0.];
const REPLACE_STEPS: [f32; 4] = [0.; 4];
/// Most separate areas painted one by one; beyond it the nearest share.
const MAX_AREAS: usize = 6;

// ---------- Asking the model ----------

/// One picture for the model to paint.
pub struct Ask {
    size: (u32, u32),
    /// What to paint; none to take away what the green hides.
    prompt: Option<String>,
    references: Vec<(RgbImage, f32)>,
    steps: Vec<f32>,
    seed: u64,
}

/// What paints: the worker, or a stand-in in tests.
pub trait Painter {
    fn paint(&mut self, ask: &Ask, step: &mut dyn FnMut(usize, usize)) -> Result<Picture>;
}

fn replace_prompt(wish: &str) -> String {
    let wish = wish.trim().trim_end_matches('.');
    format!(
        "Replace the solid green area with {wish} in the scene, photorealistic, natural size, lit \
         like the rest of the photo, with a natural contact shadow. The whole subject, edge to \
         edge, fits inside the green area with background visible all around it. No green remains."
    )
}

fn add_prompt(wish: &str) -> String {
    let wish = wish.trim().trim_end_matches('.');
    format!(
        "Add {wish} inside the red outline, large in it, and remove the red outline. \
         Photorealistic, whole and uncropped, natural size for the scene, the photo's own light, \
         focus and grain, with a natural contact shadow. Keep everything else exactly the same."
    )
}

// ---------- The photograph ----------

/// How the photograph is turned to be seen; the model sees it that way up.
#[derive(Clone, Copy, Default)]
pub struct Turn {
    pub steps: u8,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl Turn {
    fn show<P: image::Pixel + 'static>(
        self,
        image: ImageBuffer<P, Vec<P::Subpixel>>,
    ) -> ImageBuffer<P, Vec<P::Subpixel>> {
        let mut image = match self.steps % 4 {
            1 => imageops::rotate90(&image),
            2 => imageops::rotate180(&image),
            3 => imageops::rotate270(&image),
            _ => image,
        };
        if self.flip_h {
            imageops::flip_horizontal_in_place(&mut image);
        }
        if self.flip_v {
            imageops::flip_vertical_in_place(&mut image);
        }
        image
    }

    fn store<P: image::Pixel + 'static>(
        self,
        mut image: ImageBuffer<P, Vec<P::Subpixel>>,
    ) -> ImageBuffer<P, Vec<P::Subpixel>> {
        if self.flip_v {
            imageops::flip_vertical_in_place(&mut image);
        }
        if self.flip_h {
            imageops::flip_horizontal_in_place(&mut image);
        }
        match self.steps % 4 {
            1 => imageops::rotate270(&image),
            2 => imageops::rotate180(&image),
            3 => imageops::rotate90(&image),
            _ => image,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Area {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Area {
    fn pixels(self) -> f64 {
        self.w as f64 * self.h as f64
    }
    fn around(a: Area, b: Area) -> Area {
        let (x, y) = (a.x.min(b.x), a.y.min(b.y));
        Area {
            x,
            y,
            w: (a.x + a.w).max(b.x + b.w) - x,
            h: (a.y + a.h).max(b.y + b.h) - y,
        }
    }
}

/// Something to paint in one go.
#[derive(Clone, Debug)]
struct Part {
    area: Area,
    /// The labels of its pixels.
    ids: Vec<u32>,
    /// A stretch of something long and thin, seen from close by.
    close: bool,
}

/// The part of the photograph shown for a selection: as much again round it,
/// and nearly square, for the scene to be understood. A stretch of a wire
/// has plenty round it as it is.
fn view(sel: Area, close: bool, (width, height): (u32, u32)) -> Area {
    let long = sel.w.max(sel.h) as i64;
    let pad = (long / if close { 6 } else { 2 })
        .max(width.max(height) as i64 / 12)
        .max(64);
    let (w, h) = (sel.w as i64 + 2 * pad, sel.h as i64 + 2 * pad);
    let (w, h) = (w.max(h * 4 / 5), h.max(w * 4 / 5));
    // Slid back into the frame before it is cut to it.
    let fit = |at: i64, of: i64, side: i64, all: i64| {
        let side = side.min(all);
        let start = (at + of / 2 - side / 2).clamp(0, all - side);
        (start as u32, side as u32)
    };
    let (x, w) = fit(sel.x as i64, sel.w as i64, w, width as i64);
    let (y, h) = fit(sel.y as i64, sel.h as i64, h, height as i64);
    Area { x, y, w, h }
}

/// The part shown to put something new into a selection: from close by, where
/// the model paints it large. Seen from further off it painted the thing
/// elsewhere in the scene, or not at all.
fn near_view(sel: Area, (width, height): (u32, u32)) -> Area {
    let long = sel.w.max(sel.h);
    let pad = (long as f32 * 0.22) as u32;
    let least = 480.min(width.max(height) / 2);
    let (w, h) = ((sel.w + 2 * pad).max(least), (sel.h + 2 * pad).max(least));
    let (w, h) = (w.max(h * 4 / 5).min(width), h.max(w * 4 / 5).min(height));
    let at = |start: u32, of: u32, side: u32, all: u32| {
        (start as i64 + of as i64 / 2 - side as i64 / 2).clamp(0, (all - side) as i64) as u32
    };
    Area {
        x: at(sel.x, sel.w, w, width),
        y: at(sel.y, sel.h, h, height),
        w,
        h,
    }
}

/// The size the model paints a view at.
fn canvas(w: u32, h: u32) -> (u32, u32) {
    let scale = (CANVAS / (w as f64 * h as f64)).sqrt().min(2.0);
    let side = |v: u32| {
        let patches = (v as f64 * scale / PATCH as f64).round() as u32;
        // Even in patches: the mask is shown at half size.
        (patches.max(2) / 2 * 2) * PATCH
    };
    (side(w), side(h))
}

/// Divides what is long and thin (wires, a fishing rod) into stretches: seen
/// whole it would be painted at a fraction of the photograph's size, and the
/// scene round it changed for nothing. `labels` is numbered anew to match.
fn divide(labels: &mut [u32], found: Vec<MaskComponent>, size: (u32, u32)) -> Vec<Part> {
    /// How long a stretch is about, and how many there are at most each way.
    const STRETCH: f32 = 1800.;
    const MOST: u32 = 3;
    let mut parts = Vec::new();
    let mut next = found.iter().map(|c| c.id).max().unwrap_or(0) + 1;
    for c in found {
        let area = Area {
            x: c.min_x,
            y: c.min_y,
            w: c.max_x - c.min_x + 1,
            h: c.max_y - c.min_y + 1,
        };
        let seen = view(area, false, size);
        let stretch = seen.w as f32 / canvas(seen.w, seen.h).0 as f32;
        let across = |len: u32| ((len as f32 / STRETCH).round() as u32).clamp(1, MOST);
        let (nx, ny) = (across(area.w), across(area.h));
        let long = area.w.max(area.h) as f32;
        let whole = |labels: &[u32]| {
            c.area as f64 > area.pixels() * 0.25
                && thickness(labels, c.id, area, size.0) > long * 0.12
        };
        if stretch < 2.5 || nx * ny == 1 || whole(labels) {
            parts.push(Part {
                area,
                ids: vec![c.id],
                close: false,
            });
            continue;
        }
        let mut cells: Vec<Option<(u32, u32, u32, u32)>> = vec![None; (nx * ny) as usize];
        for y in area.y..area.y + area.h {
            for x in area.x..area.x + area.w {
                let l = &mut labels[y as usize * size.0 as usize + x as usize];
                if *l == c.id {
                    let cell = (y - area.y) * ny / area.h * nx + (x - area.x) * nx / area.w;
                    *l = next + cell;
                    let b = cells[cell as usize].get_or_insert((x, y, x, y));
                    *b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
                }
            }
        }
        for (n, b) in cells.iter().enumerate() {
            if let Some((x0, y0, x1, y1)) = *b {
                parts.push(Part {
                    area: Area {
                        x: x0,
                        y: y0,
                        w: x1 - x0 + 1,
                        h: y1 - y0 + 1,
                    },
                    ids: vec![next + n as u32],
                    close: true,
                });
            }
        }
        next += nx * ny;
    }
    parts
}

/// How wide a labelled part is where it is widest.
fn thickness(labels: &[u32], id: u32, area: Area, width: u32) -> f32 {
    const STEP: u32 = 4;
    let (w, h) = ((area.w / STEP + 2) as usize, (area.h / STEP + 2) as usize);
    let outside: Vec<bool> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            if x == 0 || y == 0 || x as usize == w - 1 || y as usize == h - 1 {
                return true;
            }
            let (x, y) = (area.x + (x - 1) * STEP, area.y + (y - 1) * STEP);
            labels[y as usize * width as usize + x as usize] != id
        })
        .collect();
    distance(&outside, w, h).into_iter().fold(0., f32::max) * 2. * STEP as f32
}

/// Puts parts together that share a picture when it is not much larger than
/// their own two would be.
fn gather(mut all: Vec<Part>, size: (u32, u32)) -> Vec<Part> {
    let join = |a: &Part, b: &Part| Part {
        area: Area::around(a.area, b.area),
        ids: a.ids.iter().chain(&b.ids).copied().collect(),
        close: a.close || b.close,
    };
    // Specks by the hundred would take the pairs below for ever.
    while all.len() > 64 {
        all.sort_by_key(|p| (p.area.y / 256, p.area.x));
        all = all
            .chunks(2)
            .map(|c| match c {
                [a, b] => join(a, b),
                one => one[0].clone(),
            })
            .collect();
    }
    let seen = |p: &Part| view(p.area, p.close, size).pixels();
    loop {
        let mut best: Option<(f64, usize, usize)> = None;
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                let cost = seen(&join(&all[i], &all[j])) / (seen(&all[i]) + seen(&all[j]));
                if best.is_none_or(|(c, ..)| cost < c) {
                    best = Some((cost, i, j));
                }
            }
        }
        match best {
            // Two stretches put together again would be as far off as before.
            Some((cost, i, j))
                if cost
                    < if all[i].close || all[j].close {
                        0.6
                    } else {
                        1.2
                    }
                    || all.len() > MAX_AREAS =>
            {
                let b = all.swap_remove(j);
                all[i] = join(&all[i], &b);
            }
            _ => return all,
        }
    }
}

// ---------- Plane arithmetic ----------

/// A soft blur of `n` interleaved channels, in three box passes.
fn blur(data: &[f32], w: usize, h: usize, n: usize, sigma: f32) -> Vec<f32> {
    let r = (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round() as usize;
    if r == 0 {
        return data.to_vec();
    }
    let row = |from: &[f32], to: &mut [f32], len: usize| {
        for c in 0..n {
            let at = |i: isize| from[i.clamp(0, len as isize - 1) as usize * n + c] as f64;
            let r = r as isize;
            let mut sum: f64 = (-r..=r).map(at).sum();
            for i in 0..len as isize {
                to[i as usize * n + c] = (sum / (2 * r + 1) as f64) as f32;
                sum += at(i + r + 1) - at(i - r);
            }
        }
    };
    let turn = |from: &[f32], w: usize, h: usize| {
        let mut to = vec![0f32; from.len()];
        to.par_chunks_mut(h * n).enumerate().for_each(|(x, col)| {
            for y in 0..h {
                col[y * n..][..n].copy_from_slice(&from[(y * w + x) * n..][..n]);
            }
        });
        to
    };
    let pass = |mut from: Vec<f32>, len: usize| {
        let mut to = vec![0f32; from.len()];
        for _ in 0..3 {
            to.par_chunks_mut(len * n)
                .zip(from.par_chunks(len * n))
                .for_each(|(to, from)| row(from, to, len));
            std::mem::swap(&mut from, &mut to);
        }
        from
    };
    let across = turn(&pass(data.to_vec(), w), w, h);
    turn(&pass(across, h), h, w)
}

/// How far each pixel is from the nearest one `inside`.
fn distance(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    use imageproc::distance_transform::euclidean_squared_distance_transform;
    if !inside.contains(&true) {
        return vec![f32::MAX; inside.len()];
    }
    let mask = GrayImage::from_fn(w as u32, h as u32, |x, y| {
        Luma([inside[y as usize * w + x as usize] as u8 * 255])
    });
    euclidean_squared_distance_transform(&mask)
        .pixels()
        .map(|p| p[0].sqrt() as f32)
        .collect()
}

/// The difference the model made to the tones round the selection, carried
/// across it from nearby first: added to what was painted, it meets the
/// photograph.
fn carry(diff: &[f32], known: &[f32], w: usize, h: usize) -> Vec<f32> {
    let weighted: Vec<f32> = diff
        .chunks(3)
        .zip(known)
        .flat_map(|(d, k)| [d[0] * k, d[1] * k, d[2] * k])
        .collect();
    let mut out = vec![0f32; diff.len()];
    let mut left = vec![1f32; known.len()];
    const REACHES: [f32; 7] = [6., 12., 24., 48., 96., 192., 400.];
    for (n, reach) in REACHES.into_iter().enumerate() {
        let near = blur(known, w, h, 1, reach);
        let value = blur(&weighted, w, h, 3, reach);
        for i in 0..known.len() {
            let share = if n + 1 == REACHES.len() {
                left[i]
            } else {
                left[i] * (near[i] / 0.25).clamp(0., 1.)
            };
            for c in 0..3 {
                out[i * 3 + c] += value[i * 3 + c] / near[i].max(1e-4) * share;
            }
            left[i] -= share;
        }
    }
    out
}

/// The largest channel's difference between two pictures, softened.
fn apart(a: &[f32], b: &[f32], w: usize, h: usize, soft: f32) -> Vec<f32> {
    let d: Vec<f32> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    blur(&d, w, h, 3, soft)
        .chunks(3)
        .map(|d| d.iter().fold(0f32, |m, v| m.max(v.abs())))
        .collect()
}

/// Brings what was painted to the photograph's tones.
/// `added` if something new was asked for, which may reach past the selection.
fn match_tones(photo: &Picture, painted: &mut Picture, hidden: &[f32], added: bool) {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let far: Vec<f32> = hidden.iter().map(|d| (*d > 6.) as u8 as f32).collect();
    if far.iter().all(|k| *k == 0.) {
        return;
    }
    let diff: Vec<f32> = photo
        .iter()
        .zip(painted.iter())
        .map(|(o, g)| o - g)
        .collect();
    let mut known = far.clone();
    let mut tone;
    let unlike = |tone: &[f32], strict: f32, known: &mut [f32]| {
        let odd = apart(&diff, tone, w, h, 2.5);
        for ((k, f), o) in known.iter_mut().zip(&far).zip(odd) {
            let o = o * strict;
            *k = f * (-o * o).exp();
        }
    };
    if added {
        // What the model really changed (a hoof set down past the selection)
        // says nothing about the tones: first anything far from the
        // difference most of the picture shows, then anything unlike its
        // surroundings.
        tone = usual_difference(&diff, &far);
        for strict in [12., 25.5, 25.5] {
            unlike(&tone, strict, &mut known);
            tone = carry(&diff, &known, w, h);
        }
    } else {
        // A removal only changes tones there; a whole sky painted lighter
        // must be followed, not taken for something new.
        tone = carry(&diff, &known, w, h);
        for _ in 0..2 {
            unlike(&tone, 10., &mut known);
            tone = carry(&diff, &known, w, h);
        }
    }
    for (g, t) in painted.iter_mut().zip(tone) {
        *g = (*g + t).clamp(0., 1.);
    }
    if !added {
        take_out_spill(photo, painted, hidden);
    }
}

/// The selection is hidden under green, and in a dark photo a trace of it
/// stays in what is painted there. Nothing is left greener than the
/// surroundings are where they are as bright.
fn take_out_spill(photo: &Picture, painted: &mut Picture, hidden: &[f32]) {
    const TONES: usize = 80;
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let soft = |of: &Picture| blur(of, w, h, 3, 9.);
    let green = |p: &[f32]| p[1] - (p[0] + p[2]) / 2.;
    let light = |p: &[f32]| (p[0] + p[1] + p[2]) / 3.;
    let tone = |p: &[f32]| ((light(p) * TONES as f32) as usize).min(TONES - 1);
    let mut seen = vec![Vec::new(); TONES];
    for (p, d) in soft(photo).chunks(3).zip(hidden).step_by(5) {
        // As far off as the blur reaches, clear of what is being removed.
        if *d > 24. {
            seen[tone(p)].push(green(p));
        }
    }
    let most: Vec<Option<f32>> = (0..TONES)
        .map(|t| {
            let near = t.saturating_sub(1)..(t + 2).min(TONES);
            let mut all: Vec<f32> = seen[near].concat();
            let at = all.len() * 9 / 10;
            (all.len() >= 60).then(|| *all.select_nth_unstable_by(at, f32::total_cmp).1)
        })
        .collect();
    let over: Vec<f32> = soft(painted)
        .chunks(3)
        .map(|p| most[tone(p)].map_or(0., |most| (green(p) - most).max(0.)))
        .collect();
    let over = blur(&over, w, h, 1, 9.);
    for ((p, over), d) in painted.chunks_mut(3).zip(over).zip(hidden) {
        if *d <= 24. {
            // Taken from the green, given to the others: as bright as before.
            for (v, share) in p.iter_mut().zip([1. / 3., -2. / 3., 1. / 3.]) {
                *v = (*v + over * share).clamp(0., 1.);
            }
        }
    }
}

/// The difference most of the picture shows, everywhere.
fn usual_difference(diff: &[f32], far: &[f32]) -> Vec<f32> {
    let usual: [f32; 3] = std::array::from_fn(|c| {
        let mut all: Vec<f32> = diff
            .chunks(3)
            .zip(far)
            .step_by(7)
            .filter(|(_, f)| **f > 0.)
            .map(|(d, _)| d[c])
            .collect();
        if all.is_empty() {
            return 0.;
        }
        let middle = all.len() / 2;
        *all.select_nth_unstable_by(middle, f32::total_cmp).1
    });
    usual.into_iter().cycle().take(diff.len()).collect()
}

/// Where something new runs past the selection: strong changes that touch
/// it, with their soft edges, up to a fifth of its size away.
fn beyond(photo: &Picture, painted: &Picture, from: &[f32], long: f32) -> Vec<bool> {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let changed = apart(photo, painted, w, h, 1.5);
    let limit = long * 0.2;
    let strong = GrayImage::from_fn(w as u32, h as u32, |x, y| {
        let i = y as usize * w + x as usize;
        Luma([(from[i] <= 4. || (changed[i] > 30. / 255. && from[i] < limit)) as u8 * 255])
    });
    let (labels, _) = mask_components(&strong, 127);
    let mut touching = std::collections::HashSet::new();
    for (l, d) in labels.iter().zip(from) {
        if *d == 0. && *l != 0 {
            touching.insert(*l);
        }
    }
    let object: Vec<bool> = (0..w * h)
        .map(|i| touching.contains(&labels[i]) && changed[i] > 30. / 255. && from[i] > 3.)
        .collect();
    let near = distance(&object, w, h);
    let mut all: Vec<bool> = (0..w * h)
        .map(|i| {
            from[i] == 0.
                || (near[i] <= 5. && from[i] < limit && (changed[i] > 12. / 255. || from[i] < 4.))
        })
        .collect();
    // Small gaps closed.
    let out = distance(&all, w, h);
    let wide: Vec<bool> = out.iter().map(|d| *d > 3.).collect();
    for (a, d) in all.iter_mut().zip(distance(&wide, w, h)) {
        *a = *a || d > 3.;
    }
    all
}

// ---------- One fill ----------

/// A photograph in display codes, and what to do to it.
pub struct Job {
    pub photo: Deep,
    pub selection: GrayImage,
    /// Empty to take the selection away.
    pub wish: String,
    pub seed: u64,
    pub turn: Turn,
}

/// The photograph filled, and where it changed.
pub struct Filled {
    pub photo: Deep,
    pub changed: GrayImage,
}

/// How a RAW's light is shown to the model: as a photograph of it, exposed
/// for the surroundings of the selection and with a shoulder for the
/// highlights, and back again without loss. A RAW is kept with room for the
/// sun, which leaves the rest of the scene a tenth of the range: a fill
/// painted from that came out in blotches of violet and yellow.
#[derive(Clone, Copy, Debug)]
pub struct Exposure {
    /// The scene's light is this times what the picture holds.
    scale: f32,
    gain: f32,
    /// How far over the knee the brightest light round about goes, in
    /// lengths of the shoulder: shown as white, so that white painted is
    /// never brighter than the scene.
    peak: f32,
}

impl Exposure {
    /// Light up to here is shown as it is; above, ever more compressed.
    const KNEE: f32 = 0.5;
    /// What the middle tone round the selection is shown as.
    const MIDDLE: f32 = 0.2;

    /// For `picture`, linear and `scale` times darker than the scene.
    pub fn of(picture: &DynamicImage, scale: f32, selection: &GrayImage) -> Self {
        let (w, h) = selection.dimensions();
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for (x, y, m) in selection.enumerate_pixels() {
            if m[0] > 0 {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            }
        }
        let (mut light, mut peaks) = (Vec::new(), Vec::new());
        if x0 <= x1 {
            let pad = ((x1 - x0).max(y1 - y0) / 2).max(w.max(h) / 12);
            let step = ((x1 - x0).max(y1 - y0) / 400).max(4) as usize;
            for y in (y0.saturating_sub(pad)..(y1 + pad).min(h)).step_by(step) {
                for x in (x0.saturating_sub(pad)..(x1 + pad).min(w)).step_by(step) {
                    if selection.get_pixel(x, y)[0] == 0 {
                        let p = linear(picture, x, y);
                        light.push((p[0].max(0.) + p[1].max(0.) + p[2].max(0.)) / 3. * scale);
                        peaks.push(p[0].max(p[1]).max(p[2]) * scale);
                    }
                }
            }
        }
        let at = |of: &mut Vec<f32>, part: f32, or: f32| {
            if of.is_empty() {
                return or;
            }
            let at = ((of.len() - 1) as f32 * part) as usize;
            *of.select_nth_unstable_by(at, f32::total_cmp).1
        };
        let middle = at(&mut light, 0.5, Self::MIDDLE);
        let gain = (Self::MIDDLE / middle.max(1e-4)).clamp(0.125, 6.);
        let peak = at(&mut peaks, 0.999, 1.) * gain;
        let peak = ((peak - Self::KNEE) / (1. - Self::KNEE)).max(1.);
        Self { scale, gain, peak }
    }

    /// Light in the picture, as a display code from 0 to 1.
    fn show(self, light: f32) -> f32 {
        let v = (light * self.scale * self.gain).max(0.);
        let v = if v > Self::KNEE {
            let over = (v - Self::KNEE) / (1. - Self::KNEE);
            let part = over * (1. + over / self.peak.powi(2)) / (1. + over);
            Self::KNEE + (1. - Self::KNEE) * part.min(1.)
        } else {
            v
        };
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    }

    fn light(self, code: f32) -> f32 {
        let v = if code <= 0.04045 {
            code / 12.92
        } else {
            ((code + 0.055) / 1.055).powf(2.4)
        };
        let v = if v > Self::KNEE {
            let left = (1. - (v - Self::KNEE) / (1. - Self::KNEE)).max(0.);
            let most = self.peak.powi(2);
            let over = ((left * left + 4. * (1. - left) / most).sqrt() - left) * most / 2.;
            Self::KNEE + (1. - Self::KNEE) * over
        } else {
            v
        };
        v / (self.scale * self.gain)
    }

    pub fn photo(self, picture: &DynamicImage) -> Deep {
        let (w, h) = (picture.width(), picture.height());
        let mut out = Deep::new(w, h);
        out.par_chunks_mut(w as usize * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, to) in row.chunks_mut(3).enumerate() {
                    let p = linear(picture, x as u32, y as u32);
                    for c in 0..3 {
                        to[c] = (self.show(p[c]) * 65535.).round() as u16;
                    }
                }
            });
        out
    }

    /// A filled photo as patches of RAWs are stored: the picture's own
    /// light, through `gamma`.
    pub fn stored(self, photo: &mut Deep, gamma: f32) {
        let code = |v: usize| {
            let light = self.light(v as f32 / 65535.).clamp(0., 1.);
            (light.powf(1. / gamma) * 65535.).round() as u16
        };
        let codes: Vec<u16> = (0..=65535).into_par_iter().map(code).collect();
        photo.par_iter_mut().for_each(|v| *v = codes[*v as usize]);
    }
}

fn linear(picture: &DynamicImage, x: u32, y: u32) -> [f32; 3] {
    match picture {
        DynamicImage::ImageRgba32F(p) => {
            let p = p.get_pixel(x, y);
            [p[0], p[1], p[2]]
        }
        DynamicImage::ImageRgb32F(p) => p.get_pixel(x, y).0,
        _ => {
            let p = image::GenericImageView::get_pixel(picture, x, y);
            [p[0], p[1], p[2]].map(|v| v as f32 / 255.)
        }
    }
}

fn cut<P: image::Pixel<Subpixel: 'static> + 'static>(
    of: &ImageBuffer<P, Vec<P::Subpixel>>,
    a: Area,
) -> ImageBuffer<P, Vec<P::Subpixel>> {
    imageops::crop_imm(of, a.x, a.y, a.w, a.h).to_image()
}

fn to_picture(deep: &Deep) -> Picture {
    let codes = deep
        .as_raw()
        .par_iter()
        .map(|v| *v as f32 / 65535.)
        .collect();
    Picture::from_raw(deep.width(), deep.height(), codes).expect("same size")
}

fn to_eight(picture: &Picture) -> RgbImage {
    let codes = picture
        .iter()
        .map(|v| (v.clamp(0., 1.) * 255.).round() as u8);
    RgbImage::from_raw(picture.width(), picture.height(), codes.collect()).expect("same size")
}

/// `picture` made this size. Large reductions are averaged first, which is
/// as good and many times quicker.
fn sized(picture: &Picture, (w, h): (u32, u32)) -> Picture {
    imageops::resize(picture, w, h, imageops::FilterType::Lanczos3)
}

/// Lays `painted` over the photograph at `area` as far as `cover` says.
fn lay(done: &mut Filled, area: Area, painted: &Picture, cover: &ImageBuffer<Luma<f32>, Vec<f32>>) {
    for (x, y, p) in painted.enumerate_pixels() {
        let a = cover.get_pixel(x, y)[0];
        if a < 1. / 512. {
            continue;
        }
        let (x, y) = (area.x + x, area.y + y);
        let at = done.photo.get_pixel_mut(x, y);
        for c in 0..3 {
            let old = at[c] as f32;
            at[c] = (old + (p[c].clamp(0., 1.) * 65535. - old) * a.min(1.)).round() as u16;
        }
        done.changed.put_pixel(x, y, Luma([255]));
    }
}

/// Fills the selection, asking `painter` for each part of it. `progress` is
/// told how far along the whole is, 0 to 1.
///
/// Something new is put in in two goes: what is there is taken away, and the
/// thing added to the clean scene, of which only it and its shadow are kept.
/// Painted into the hole in one go, it came with a patch of scene that did
/// not fit the rest.
pub fn fill(job: Job, painter: &mut dyn Painter, progress: &mut dyn FnMut(f32)) -> Result<Filled> {
    let size = job.photo.dimensions();
    if job.selection.dimensions() != size {
        bail!("the selection is not the photograph's size");
    }
    let wish = job.wish.trim();
    let mut done = Filled {
        photo: job.photo,
        changed: GrayImage::new(size.0, size.1),
    };
    let (seed, turn) = (job.seed, job.turn);
    if wish.is_empty() {
        cover_over(
            &mut done,
            &job.selection,
            "",
            true,
            seed,
            turn,
            painter,
            progress,
        )?;
        return Ok(done);
    }
    let mut laid = cover_over(
        &mut done,
        &job.selection,
        "",
        false,
        seed,
        turn,
        painter,
        &mut |at| progress(at * 0.4),
    )?;
    let (labels, found) = mask_components(&job.selection, 40);
    let whole = found.iter().map(|c| Part {
        area: Area {
            x: c.min_x,
            y: c.min_y,
            w: c.max_x - c.min_x + 1,
            h: c.max_y - c.min_y + 1,
        },
        ids: vec![c.id],
        close: false,
    });
    let parts = gather(whole.collect(), size);
    let count = parts.len() as f32;
    for (n, part) in parts.iter().enumerate() {
        let mut own = vec![false; found.iter().map(|c| c.id as usize).max().unwrap_or(0) + 1];
        part.ids.iter().for_each(|id| own[*id as usize] = true);
        let codes = labels
            .iter()
            .map(|l| own[*l as usize] as u8 * 255)
            .collect();
        let mine = GrayImage::from_raw(size.0, size.1, codes).expect("same size");
        let mut told = |at: f32| progress(0.4 + 0.6 * (n as f32 + at) / count);
        let mut new = None;
        for attempt in 0..2 {
            let seed = seed + n as u64 * 1000 + attempt * 500;
            new = add(
                &mut done,
                part.area,
                &mine,
                wish,
                seed,
                turn,
                painter,
                &mut |at| told((attempt as f32 + at) * 0.35),
            )?;
            if new.is_some() {
                break;
            }
            log::info!("[replace] nothing new landed in the selection");
        }
        let new = match new {
            Some(new) => vec![new],
            None => cover_over(
                &mut done,
                &mine,
                wish,
                false,
                seed,
                turn,
                painter,
                &mut |_| {},
            )?,
        };
        // Texture for the thing and the scene put behind it together.
        let mut all = new;
        let near = |l: &Laid| {
            l.area.x < part.area.x + part.area.w
                && part.area.x < l.area.x + l.area.w
                && l.area.y < part.area.y + part.area.h
                && part.area.y < l.area.y + l.area.h
        };
        let (behind, rest) = laid.into_iter().partition(near);
        laid = rest;
        all.extend::<Vec<Laid>>(behind);
        if let Some(all) = Laid::together(all) {
            add_texture(&mut done, &all, seed);
        }
        told(1.);
    }
    Ok(done)
}

/// Where a picture was laid over the photograph.
struct Laid {
    area: Area,
    cover: ImageBuffer<Luma<f32>, Vec<f32>>,
    /// How many of the photograph's pixels one of the picture's covers.
    stretch: f32,
}

impl Laid {
    fn together(all: Vec<Laid>) -> Option<Laid> {
        let area = all.iter().map(|l| l.area).reduce(Area::around)?;
        let mut cover = ImageBuffer::new(area.w, area.h);
        for l in &all {
            let (dx, dy) = (l.area.x - area.x, l.area.y - area.y);
            for (x, y, a) in l.cover.enumerate_pixels() {
                let at: &mut Luma<f32> = cover.get_pixel_mut(x + dx, y + dy);
                at[0] = at[0].max(a[0]);
            }
        }
        let stretch = all.iter().fold(0f32, |m, l| m.max(l.stretch));
        Some(Laid {
            area,
            cover,
            stretch,
        })
    }
}

/// Least and greatest of each channel within `r` pixels.
fn range(data: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    let over = |pick: fn(f32, f32) -> f32| {
        let pass = |from: &[f32], across: bool| {
            let mut to = vec![0f32; from.len()];
            to.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let (at, all) = if across { (x, w) } else { (y, h) };
                    for c in 0..3 {
                        row[x * 3 + c] = (at.saturating_sub(r)..=(at + r).min(all - 1))
                            .map(|k| {
                                let (x, y) = if across { (k, y) } else { (x, k) };
                                from[(y * w + x) * 3 + c]
                            })
                            .reduce(pick)
                            .expect("not empty");
                    }
                }
            });
            to
        };
        pass(&pass(data, true), false)
    };
    (over(f32::min), over(f32::max))
}

/// What of `painted` is new in the scene, and its shadow: how far each pixel
/// is to be kept. None if nothing new is in the selection.
fn new_things(
    photo: &Picture,
    painted: &Picture,
    selection: &[bool],
    long: f32,
) -> Option<Vec<f32>> {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let far = distance(selection, w, h);
    let selected = selection.iter().filter(|s| **s).count() as f32;
    let (o, g) = (blur(photo, w, h, 3, 1.2), blur(painted, w, h, 3, 1.2));
    // The scene is painted again a pixel or two off, so only what lies
    // outside the tones round about counts.
    let ((lo, ho), (lg, hg)) = (range(&o, w, h, 3), range(&g, w, h, 3));
    let strong: Vec<bool> = (0..w * h)
        .map(|i| {
            (i * 3..i * 3 + 3).any(|c| {
                let out = (g[c] - ho[c])
                    .max(lo[c] - g[c])
                    .max(o[c] - hg[c])
                    .max(lg[c] - o[c]);
                out > 18. / 255.
            })
        })
        .collect();
    let mask = |of: &dyn Fn(usize) -> bool| {
        GrayImage::from_fn(w as u32, h as u32, |x, y| {
            Luma([of(y as usize * w + x as usize) as u8 * 255])
        })
    };
    let wide = distance(&strong, w, h);
    let (labels, found) = mask_components(&mask(&|i| wide[i] <= 4. && far[i] < long * 0.3), 127);
    let most = found.iter().map(|c| c.id as usize).max().unwrap_or(0) + 1;
    let (mut all, mut within) = (vec![0f32; most], vec![0f32; most]);
    for (l, s) in labels.iter().zip(selection) {
        all[*l as usize] += 1.;
        within[*l as usize] += *s as u8 as f32;
    }
    let landed = |i: usize| i > 0 && within[i] > all[i] * 0.35 && all[i] > selected * 0.006;
    let largest = (0..most)
        .filter(|i| landed(*i))
        .map(|i| all[i])
        .fold(0., f32::max);
    if largest == 0. {
        return None;
    }
    let mut core: Vec<bool> = labels
        .iter()
        .map(|l| landed(*l as usize) && all[*l as usize] > largest * 0.08)
        .collect();
    // Gaps closed, and what it encloses is part of it.
    let out: Vec<bool> = distance(&core, w, h).iter().map(|d| *d > 3.).collect();
    let back = distance(&out, w, h);
    core.iter_mut().zip(back).for_each(|(c, d)| *c |= d > 3.);
    let (labels, found) = mask_components(&mask(&|i| !core[i]), 127);
    for c in found {
        let open =
            c.min_x == 0 || c.min_y == 0 || c.max_x as usize == w - 1 || c.max_y as usize == h - 1;
        if !open {
            for (k, l) in core.iter_mut().zip(&labels) {
                *k |= *l == c.id;
            }
        }
    }
    // Its shadow: fainter, near by, and joined to it.
    let reach = distance(&core, w, h);
    let mut shade: Vec<f32> = apart(photo, painted, w, h, 3.)
        .iter()
        .zip(reach.iter().zip(&far))
        .map(|(d, (reach, far))| {
            ((d * 255. - 4.) / 6.).clamp(0., 1.)
                * (1. - (reach - long * 0.2) / (long * 0.12)).clamp(0., 1.)
                * (1. - (far - long * 0.25) / (long * 0.1)).clamp(0., 1.)
        })
        .collect();
    let (labels, _) = mask_components(&mask(&|i| core[i] || shade[i] > 0.15), 127);
    let joined: std::collections::HashSet<u32> = labels
        .iter()
        .zip(&core)
        .filter(|(_, c)| **c)
        .map(|(l, _)| *l)
        .collect();
    for (s, l) in shade.iter_mut().zip(&labels) {
        if *l == 0 || !joined.contains(l) {
            *s = 0.;
        }
    }
    let core: Vec<f32> = core.iter().map(|c| *c as u8 as f32).collect();
    let core = blur(&core, w, h, 1, 1.5);
    let shade = blur(&shade, w, h, 1, 2.5);
    Some(core.iter().zip(shade).map(|(c, s)| c.max(s)).collect())
}

/// Adds `wish` to the scene where `own` is selected. None, and nothing
/// changed, if the model put it elsewhere or left it out.
#[allow(clippy::too_many_arguments)]
fn add(
    done: &mut Filled,
    selected: Area,
    own: &GrayImage,
    wish: &str,
    seed: u64,
    turn: Turn,
    painter: &mut dyn Painter,
    progress: &mut dyn FnMut(f32),
) -> Result<Option<Laid>> {
    const RED: Rgb<u8> = Rgb([255, 0, 0]);
    let started = Instant::now();
    let area = near_view(selected, done.photo.dimensions());
    let shown = turn.show(cut(&done.photo, area));
    let full = shown.dimensions();
    let (w, h) = canvas(full.0, full.1);
    let photo = sized(&to_picture(&shown), (w, h));
    let small = imageops::resize(
        &turn.show(cut(own, area)),
        w,
        h,
        imageops::FilterType::Triangle,
    );
    let selection: Vec<bool> = small.pixels().map(|p| p[0] > 40).collect();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (x, y, p) in small.enumerate_pixels() {
        if p[0] > 40 {
            (x0, y0) = (x0.min(x), y0.min(y));
            (x1, y1) = (x1.max(x), y1.max(y));
        }
    }
    if x0 > x1 {
        return Ok(None);
    }
    let on_line = |x: u32, y: u32| {
        x >= x0
            && x <= x1
            && y >= y0
            && y <= y1
            && (x < x0 + 5 || x + 5 > x1 || y < y0 + 5 || y + 5 > y1)
    };
    let mut outlined = to_eight(&photo);
    for (x, y, p) in outlined.enumerate_pixels_mut() {
        if on_line(x, y) {
            *p = RED;
        }
    }
    let ask = Ask {
        size: (w, h),
        prompt: Some(add_prompt(wish)),
        references: vec![(outlined, 1.)],
        steps: REPLACE_STEPS.to_vec(),
        seed,
    };
    let mut painted = painter.paint(&ask, &mut |s, of| progress(s as f32 / of.max(1) as f32))?;
    if painted.dimensions() != (w, h) {
        bail!("the model's picture is the wrong size");
    }
    // The outline is sometimes left in.
    let (mut line, mut left) = (0, 0);
    for (x, y, p) in painted.enumerate_pixels() {
        if on_line(x, y) {
            let o = photo.get_pixel(x, y);
            let red = |p: &Rgb<f32>| p[0] > 0.6 && p[1] < 0.25 && p[2] < 0.25;
            line += 1;
            left += (red(p) && !red(o)) as u32;
        }
    }
    if left * 6 > line {
        return Ok(None);
    }
    match_tones(&photo, &mut painted, &vec![f32::MAX; selection.len()], true);
    let long = (x1 - x0).max(y1 - y0) as f32;
    let Some(cover) = new_things(&photo, &painted, &selection, long) else {
        return Ok(None);
    };
    let cover = ImageBuffer::<Luma<f32>, _>::from_raw(w, h, cover).expect("same size");
    let cover = imageops::resize(&cover, full.0, full.1, imageops::FilterType::CatmullRom);
    let cover = turn.store(cover);
    lay(done, area, &turn.store(sized(&painted, full)), &cover);
    let stretch = full.0 as f32 / w as f32;
    log::info!(
        "[replace] added to {}x{} painted at {w}x{h} (stretched {stretch:.1}x) in {:.1}s",
        selected.w,
        selected.h,
        started.elapsed().as_secs_f32()
    );
    Ok(Some(Laid {
        area,
        cover,
        stretch,
    }))
}

/// Paints over the selection in one go for each part of it, with `wish` if
/// it says anything, and with the photograph's texture if asked for.
#[allow(clippy::too_many_arguments)]
fn cover_over(
    done: &mut Filled,
    selection: &GrayImage,
    wish: &str,
    texture: bool,
    seed: u64,
    turn: Turn,
    painter: &mut dyn Painter,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<Laid>> {
    let size = done.photo.dimensions();
    let (mut labels, found) = mask_components(selection, 40);
    let areas = gather(divide(&mut labels, found, size), size);
    if areas.is_empty() {
        bail!("The selection is empty. Brush over an area, then try again.");
    }
    let mut all = Vec::new();
    let count = areas.len() as f32;
    let last = labels.iter().max().map_or(0, |l| *l as usize);
    // What is still to be taken away: hidden wherever it is in sight.
    let mut waiting = vec![true; last + 1];
    waiting[0] = false;
    for (n, part) in areas.iter().enumerate() {
        let selected = part.area;
        let started = Instant::now();
        let area = view(selected, part.close, size);
        let mut own = vec![false; last + 1];
        part.ids.iter().for_each(|id| own[*id as usize] = true);
        let of = |which: &[bool]| {
            let mask = GrayImage::from_fn(area.w, area.h, |x, y| {
                let l = labels[(area.y + y) as usize * size.0 as usize + (area.x + x) as usize];
                Luma([which[l as usize] as u8 * 255])
            });
            turn.show(mask)
        };
        let (mine, unseen) = (of(&own), of(&waiting));
        part.ids.iter().for_each(|id| waiting[*id as usize] = false);
        let shown = turn.show(cut(&done.photo, area));
        let (w, h) = canvas(shown.width(), shown.height());
        let photo = sized(&to_picture(&shown), (w, h));
        let (wu, hu) = (w as usize, h as usize);
        let chosen = |mask: &GrayImage| -> Vec<bool> {
            let small = imageops::resize(mask, w, h, imageops::FilterType::Triangle);
            small.pixels().map(|p| p[0] > 40).collect()
        };
        let selection = chosen(&mine);
        let from = distance(&selection, wu, hu);
        let from_unseen = distance(&chosen(&unseen), wu, hu);
        // Hidden a little past the selection, whose edge the subject's own
        // edge often reaches.
        let grown = w.max(h) as f32 * 0.0105;
        let mut hole = to_eight(&photo);
        for (p, d) in hole.pixels_mut().zip(&from_unseen) {
            if *d <= grown {
                *p = Rgb([0, 255, 0]);
            }
        }
        let place = RgbImage::from_fn(w, h, |x, y| {
            Rgb([(from_unseen[y as usize * wu + x as usize] <= grown) as u8 * 255; 3])
        });
        let place = imageops::resize(&place, w / 2, h / 2, imageops::FilterType::Triangle);
        let ask = Ask {
            size: (w, h),
            prompt: (!wish.is_empty()).then(|| replace_prompt(wish)),
            references: vec![(hole, 1.), (place, 2.)],
            steps: if wish.is_empty() {
                REMOVE_STEPS.to_vec()
            } else {
                REPLACE_STEPS.to_vec()
            },
            seed: seed + n as u64 * 1000,
        };
        let mut told = |at: f32| progress((n as f32 + at) / count);
        let mut painted = painter.paint(&ask, &mut |s, of| {
            told(0.05 + 0.9 * s as f32 / of.max(1) as f32)
        })?;
        if painted.dimensions() != (w, h) {
            bail!("the model's picture is the wrong size");
        }
        let hidden: Vec<f32> = from_unseen.iter().map(|d| (d - grown).max(0.)).collect();
        match_tones(&photo, &mut painted, &hidden, !wish.is_empty());
        let covered = if wish.is_empty() {
            selection
        } else {
            let long = selected.w.max(selected.h) as f32 * w as f32 / shown.width() as f32;
            beyond(&photo, &painted, &from, long)
        };
        let cover: Vec<f32> = distance(&covered, wu, hu)
            .iter()
            .map(|d| (*d <= 6.) as u8 as f32)
            .collect();
        let cover = ImageBuffer::<Luma<f32>, _>::from_raw(w, h, blur(&cover, wu, hu, 1, 2.5))
            .expect("same size");
        let full = shown.dimensions();
        let cover = imageops::resize(&cover, full.0, full.1, imageops::FilterType::CatmullRom);
        let cover = turn.store(cover);
        lay(done, area, &turn.store(sized(&painted, full)), &cover);
        let stretch = full.0 as f32 / w as f32;
        log::info!(
            "[replace] area {}x{} of {}x{} painted at {w}x{h} (stretched {stretch:.1}x) in {:.1}s",
            selected.w,
            selected.h,
            size.0,
            size.1,
            started.elapsed().as_secs_f32()
        );
        let laid = Laid {
            area,
            cover,
            stretch,
        };
        if texture {
            add_texture(done, &laid, seed);
        }
        told(1.);
        all.push(laid);
    }
    Ok(all)
}

/// Gives what was laid the photograph's own fine texture and grain. (Having
/// the model paint it again piece by piece was tried: it took twice as long
/// and turned gravel to beads and grass to specks.)
fn add_texture(done: &mut Filled, laid: &Laid, seed: u64) {
    if laid.stretch < 1.4 {
        return;
    }
    let started = Instant::now();
    let (width, height) = done.photo.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, a) in laid.cover.enumerate_pixels() {
        if a[0] > 1. / 512. {
            (x0, y0) = (x0.min(laid.area.x + x), y0.min(laid.area.y + y));
            (x1, y1) = (x1.max(laid.area.x + x), y1.max(laid.area.y + y));
        }
    }
    if x0 > x1 {
        return;
    }
    let pad = ((x1 - x0).max(y1 - y0) / 4).clamp(200, 700);
    let (x0, y0) = (x0.saturating_sub(pad), y0.saturating_sub(pad));
    let area = Area {
        x: x0,
        y: y0,
        w: (x1 + pad).min(width - 1) - x0 + 1,
        h: (y1 + pad).min(height - 1) - y0 + 1,
    };
    let mut picture = to_picture(&cut(&done.photo, area));
    // Nothing filled is copied from, whichever part it belongs to.
    let cover: Vec<f32> = (0..area.h)
        .flat_map(|y| (0..area.w).map(move |x| (area.x + x, area.y + y)))
        .map(|(x, y)| {
            let a = if x >= laid.area.x
                && y >= laid.area.y
                && x < laid.area.x + laid.area.w
                && y < laid.area.y + laid.area.h
            {
                laid.cover.get_pixel(x - laid.area.x, y - laid.area.y)[0]
            } else {
                0.
            };
            a.max((done.changed.get_pixel(x, y)[0] > 0) as u8 as f32 / 1024.)
        })
        .collect();
    let before = picture.clone();
    let (w, h) = (area.w as usize, area.h as usize);
    crate::texture_copy::add(&mut picture, w, h, &cover, laid.stretch, seed);
    for ((x, y, p), old) in picture.enumerate_pixels().zip(before.pixels()) {
        if p != old {
            let to = p.0.map(|v| (v.clamp(0., 1.) * 65535.).round() as u16);
            done.photo.put_pixel(area.x + x, area.y + y, Rgb(to));
        }
    }
    log::info!(
        "[replace] texture from the photograph in {:.1}s",
        started.elapsed().as_secs_f32()
    );
}

// ---------- The worker ----------

const WORKER: &str = include_str!("../python/ai_fill.py");
/// How long the worker keeps the model in memory once it is not used.
const IDLE_SECONDS: &str = "240";
/// Longest wait for the next word from it: a cold start on a slow disk.
const PATIENCE: Duration = Duration::from_secs(600);

static RUNNING: Mutex<Option<Worker>> = Mutex::new(None);
static CANCELLED: AtomicBool = AtomicBool::new(false);
/// The process, to be ended while a fill holds `RUNNING`.
static PROCESS: Mutex<Option<Child>> = Mutex::new(None);

/// What a cancelled fill fails with; the interface says nothing more of it.
pub const CANCELLED_MESSAGE: &str = "Cancelled";

struct Worker {
    input: ChildStdin,
    lines: Receiver<String>,
    folder: tempfile::TempDir,
    bits: u32,
    asked: u64,
}

/// Bits a weight: a Mac with 16 GB holds the model only at half size.
fn bits() -> u32 {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    if system.total_memory() > 20 << 30 {
        8
    } else {
        4
    }
}

fn models(engine: &Path) -> PathBuf {
    engine.join("ComfyUI/models")
}

impl Worker {
    fn start(app: &tauri::AppHandle) -> Result<Self> {
        let engine = crate::comfy_engine::engine_dir(app)?;
        let folder = tempfile::Builder::new().prefix("darkroom_fill").tempdir()?;
        let script = folder.path().join("ai_fill.py");
        std::fs::write(&script, WORKER)?;
        let mut command = std::process::Command::new(engine.join("venv/bin/python"));
        command
            .arg(&script)
            .arg(models(&engine))
            .arg(engine.join("ComfyUI/comfy/text_encoders/qwen25_tokenizer"))
            .arg(IDLE_SECONDS)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(match crate::comfy_engine::engine_log(app) {
                Some((_, err)) => err,
                None => Stdio::null(),
            });
        let mut child = command.spawn().context("Could not start the fill engine")?;
        let input = child
            .stdin
            .take()
            .context("no way to ask the fill engine")?;
        let output = child
            .stdout
            .take()
            .context("no way to hear the fill engine")?;
        let (tell, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if tell.send(line).is_err() {
                    break;
                }
            }
        });
        if let Some(mut old) = PROCESS.lock().unwrap().replace(child) {
            let _ = old.kill();
            let _ = old.wait();
        }
        Ok(Worker {
            input,
            lines,
            folder,
            bits: bits(),
            asked: 0,
        })
    }

    fn hear(&self) -> Result<Value> {
        let since = Instant::now();
        loop {
            if CANCELLED.load(Ordering::SeqCst) {
                bail!(CANCELLED_MESSAGE);
            }
            match self.lines.recv_timeout(Duration::from_millis(200)) {
                Ok(line) => return Ok(serde_json::from_str(&line)?),
                Err(RecvTimeoutError::Timeout) if since.elapsed() < PATIENCE => {}
                Err(RecvTimeoutError::Timeout) => bail!("The fill engine stopped answering."),
                Err(RecvTimeoutError::Disconnected) => {
                    if CANCELLED.load(Ordering::SeqCst) {
                        bail!(CANCELLED_MESSAGE);
                    }
                    bail!("The fill engine closed unexpectedly. It may have run out of memory.")
                }
            }
        }
    }
}

impl Painter for Worker {
    fn paint(&mut self, ask: &Ask, step: &mut dyn FnMut(usize, usize)) -> Result<Picture> {
        self.asked += 1;
        let file = |name: String| self.folder.path().join(name);
        let mut references = Vec::new();
        for (n, (picture, spread)) in ask.references.iter().enumerate() {
            let path = file(format!("reference{n}.png"));
            picture.save(&path)?;
            references.push(json!({ "path": path, "step": spread }));
        }
        let out = file("painted.raw".into());
        let mut request = json!({
            "id": self.asked,
            "width": ask.size.0,
            "height": ask.size.1,
            "seed": ask.seed,
            "refs": references,
            "remove": ask.steps,
            "out": out,
            "bits": self.bits,
        });
        if let Some(prompt) = &ask.prompt {
            request["prompt"] = json!(prompt);
        }
        writeln!(self.input, "{request}")?;
        self.input.flush()?;
        loop {
            let said = self.hear()?;
            if said["id"] != json!(self.asked) {
                continue;
            }
            if let Some(error) = said["error"].as_str() {
                bail!("The fill engine failed: {error}");
            }
            if said["done"] == json!(true) {
                log::info!(
                    "[replace] painted {}x{} in {}s, {:.1} GB at most",
                    ask.size.0,
                    ask.size.1,
                    said["seconds"],
                    said["peak"].as_f64().unwrap_or(0.) / (1u64 << 30) as f64
                );
                break;
            }
            if let (Some(at), Some(of)) = (said["step"].as_u64(), said["steps"].as_u64()) {
                step(at as usize, of as usize);
            }
        }
        let bytes = std::fs::read(&out)?;
        let codes: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.)
            .collect();
        Picture::from_raw(ask.size.0, ask.size.1, codes)
            .filter(|p| p.as_raw().len() == bytes.len() / 2)
            .context("the model's picture is incomplete")
    }
}

/// Whether this Mac can run it and its files are all here.
pub fn ready(app: &tauri::AppHandle) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && crate::comfy_engine::is_installed(app)
        && crate::comfy_engine::engine_dir(app)
            .is_ok_and(|d| MODEL_FILES.iter().all(|f| models(&d).join(f).is_file()))
}

/// Whether prompts can be read too.
pub fn reads_prompts(app: &tauri::AppHandle) -> bool {
    ready(app)
        && crate::comfy_engine::engine_dir(app)
            .is_ok_and(|d| models(&d).join(READER_FILE).is_file())
}

/// Adds Apple's MLX to the engine's Python where an engine installed before
/// this tool lacks it. Asked once a run.
async fn ensure_mlx(app: &tauri::AppHandle) -> Result<()> {
    static PRESENT: OnceLock<()> = OnceLock::new();
    if PRESENT.get().is_some() {
        return Ok(());
    }
    let python = crate::comfy_engine::engine_dir(app)?.join("venv/bin/python");
    let has = |python: PathBuf| {
        std::process::Command::new(python)
            .args(["-c", "import mlx.core"])
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    let probe = python.clone();
    if !tokio::task::spawn_blocking(move || has(probe)).await? {
        tell(app, "installing", 0.);
        crate::comfy_engine::add_package(app, MLX).await?;
    }
    let _ = PRESENT.set(());
    Ok(())
}

fn tell(app: &tauri::AppHandle, stage: &str, at: f32) {
    let _ = app.emit("ai-replace-progress", json!({ "stage": stage, "at": at }));
}

/// Fills `job` with the model, starting it if need be.
pub async fn run(app: &tauri::AppHandle, job: Job) -> Result<Filled> {
    CANCELLED.store(false, Ordering::SeqCst);
    if !job.wish.trim().is_empty() && !reads_prompts(app) {
        bail!(
            "Putting something new in needs the prompt reader (Qwen3 4B). Download it in \
             Settings, under the AI engine's models."
        );
    }
    ensure_mlx(app).await?;
    tell(app, "starting", 0.);
    let app = app.clone();
    tokio::task::spawn_blocking(move || {
        let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        // Left alone it closes itself, which shows when it is next needed.
        let gone = PROCESS
            .lock()
            .unwrap()
            .as_mut()
            .is_none_or(|p| !matches!(p.try_wait(), Ok(None)));
        if gone {
            *running = None;
        }
        if running.is_none() {
            *running = Some(Worker::start(&app)?);
        }
        let worker = running.as_mut().expect("just started");
        let result = fill(job, worker, &mut |at| tell(&app, "painting", at));
        if result.is_err() {
            // Whatever state it is in, the next fill starts afresh.
            *running = None;
            stop();
        }
        result
    })
    .await
    .map_err(|e| anyhow!("The fill failed: {e}"))?
}

/// Ends the worker, giving its memory back.
pub fn stop() {
    if let Some(mut process) = PROCESS.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = process.kill();
        let _ = process.wait();
    }
}

/// Stops the fill that is running.
#[tauri::command]
pub fn cancel_ai_replace() {
    CANCELLED.store(true, Ordering::SeqCst);
    stop();
}

/// What the interface needs to know to offer it.
#[tauri::command]
pub fn ai_replace_status(app_handle: tauri::AppHandle) -> Value {
    json!({ "ready": ready(&app_handle), "prompts": reads_prompts(&app_handle) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Paints one flat colour where the green is and the reference elsewhere,
    /// a little darker overall, as the model often does.
    struct Flat {
        colour: [f32; 3],
        darker: f32,
        asked: Vec<Ask>,
        /// Also paint this far past the green.
        spill: i64,
    }

    impl Flat {
        fn new(colour: [f32; 3]) -> Self {
            Flat {
                colour,
                darker: 0.,
                asked: Vec::new(),
                spill: 0,
            }
        }
    }

    impl Painter for Flat {
        fn paint(&mut self, ask: &Ask, step: &mut dyn FnMut(usize, usize)) -> Result<Picture> {
            step(0, ask.steps.len());
            let seen = &ask.references[0].0;
            let green = |x: i64, y: i64| {
                x >= 0
                    && y >= 0
                    && x < seen.width() as i64
                    && y < seen.height() as i64
                    && seen.get_pixel(x as u32, y as u32).0 == [0, 255, 0]
            };
            let picture = Picture::from_fn(ask.size.0, ask.size.1, |x, y| {
                let (x, y, s) = (x as i64, y as i64, self.spill);
                let new = green(x, y)
                    || (s > 0
                        && [(s, 0), (-s, 0), (0, s), (0, -s)]
                            .iter()
                            .any(|d| green(x + d.0, y + d.1)));
                Rgb(if new {
                    self.colour
                } else {
                    seen.get_pixel(x as u32, y as u32)
                        .0
                        .map(|v| v as f32 / 255.)
                }
                .map(|v| v - self.darker))
            });
            self.asked.push(Ask {
                size: ask.size,
                prompt: ask.prompt.clone(),
                references: ask.references.clone(),
                steps: ask.steps.clone(),
                seed: ask.seed,
            });
            Ok(picture)
        }
    }

    fn grey(w: u32, h: u32) -> Deep {
        // Not flat: the last bits must come through untouched.
        Deep::from_fn(w, h, |x, y| {
            Rgb([30000 + ((x * 7 + y * 13) % 101) as u16; 3])
        })
    }

    fn boxed(w: u32, h: u32, a: Area) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            Luma([(x >= a.x && y >= a.y && x < a.x + a.w && y < a.y + a.h) as u8 * 255])
        })
    }

    fn job(photo: Deep, selection: GrayImage, wish: &str) -> Job {
        Job {
            photo,
            selection,
            wish: wish.into(),
            seed: 1,
            turn: Turn::default(),
        }
    }

    const SPOT: Area = Area {
        x: 300,
        y: 200,
        w: 80,
        h: 100,
    };

    #[test]
    fn a_removal_changes_nothing_outside_the_selection() {
        let photo = grey(900, 700);
        let mut painter = Flat::new([0.45; 3]);
        painter.spill = 30;
        let done = fill(
            job(photo.clone(), boxed(900, 700, SPOT), ""),
            &mut painter,
            &mut |_| {},
        )
        .unwrap();
        for (x, y, p) in photo.enumerate_pixels() {
            let near = x + 14 > SPOT.x
                && y + 14 > SPOT.y
                && x < SPOT.x + SPOT.w + 14
                && y < SPOT.y + SPOT.h + 14;
            if !near {
                assert_eq!(p, done.photo.get_pixel(x, y), "changed at {x},{y}");
                assert_eq!(done.changed.get_pixel(x, y)[0], 0);
            }
        }
        let middle = done.photo.get_pixel(340, 250)[0] as f32 / 65535.;
        assert!((middle - 0.45).abs() < 0.02, "{middle}");
        assert!(painter.asked[0].prompt.is_none());
        assert_eq!(painter.asked[0].steps, REMOVE_STEPS);
    }

    #[test]
    fn the_models_own_darkening_is_taken_out() {
        let mut painter = Flat::new([30050. / 65535.; 3]);
        painter.darker = 0.06;
        let done = fill(
            job(grey(900, 700), boxed(900, 700, SPOT), ""),
            &mut painter,
            &mut |_| {},
        )
        .unwrap();
        let middle = done.photo.get_pixel(340, 250)[0] as f32;
        assert!((middle - 30050.).abs() < 330., "{middle}");
    }

    #[test]
    fn something_new_may_run_a_little_past_the_selection() {
        let run = |wish| {
            let mut painter = Flat::new([0.9, 0.1, 0.1]);
            painter.spill = 24;
            fill(
                job(grey(900, 700), boxed(900, 700, SPOT), wish),
                &mut painter,
                &mut |_| {},
            )
            .unwrap()
        };
        // Twelve pixels out: past the edge a removal softens over.
        let at = |f: &Filled| f.photo.get_pixel(SPOT.x + SPOT.w + 12, 250)[0];
        assert!(at(&run("a red box")) > 50000);
        assert!(at(&run("")) < 32000);
    }

    /// Adds a red box with a shadow, inside the red outline or away from it.
    struct Adds {
        elsewhere: u32,
        asked: usize,
    }

    impl Painter for Adds {
        fn paint(&mut self, ask: &Ask, _: &mut dyn FnMut(usize, usize)) -> Result<Picture> {
            let seen = &ask.references[0].0;
            let mut picture = Picture::from_fn(ask.size.0, ask.size.1, |x, y| {
                let p = seen.get_pixel(x, y).0;
                // The scene comes back darker, without outline or green.
                let p = if p[0] == p[1] { p } else { [117; 3] };
                Rgb(p.map(|v| v as f32 / 255. - 0.04))
            });
            if ask.prompt.is_none() {
                return Ok(picture);
            }
            self.asked += 1;
            let line = |x: &u32, y: &u32| seen.get_pixel(*x, *y).0 == [255, 0, 0];
            let (w, h) = ask.size;
            let Some(y0) = (0..h).find(|y| (0..w).any(|x| line(&x, y))) else {
                return Ok(picture);
            };
            let x0 = (0..w).find(|x| line(x, &y0)).unwrap();
            let (x0, y0) = (x0 + 40, y0 + 40);
            let (x0, y0) = if self.elsewhere > 0 {
                self.elsewhere -= 1;
                (10, 10)
            } else {
                (x0, y0)
            };
            for y in y0..y0 + 120 {
                for x in x0..x0 + 160 {
                    let new = if x < x0 + 100 {
                        [0.8, 0.1, 0.1]
                    } else {
                        [0.36; 3]
                    };
                    picture.put_pixel(x, y, Rgb(new));
                }
            }
            Ok(picture)
        }
    }

    #[test]
    fn a_raw_is_shown_as_a_photograph_and_comes_back_as_it_was() {
        // The sun in the frame: the scene is a 128th of what it was.
        let scene = |x: u32| [0.3f32, 0.2, 0.17].map(|v| v * (1. + x as f32 / 20.) / 128.);
        let picture = image::Rgb32FImage::from_fn(200, 100, |x, _| Rgb(scene(x)));
        let selection = GrayImage::from_fn(200, 100, |x, _| Luma([(x / 20 == 5) as u8 * 255]));
        let picture = DynamicImage::ImageRgb32F(picture);
        let look = Exposure::of(&picture, 128., &selection);
        let mut photo = look.photo(&picture);
        let middle = photo.get_pixel(150, 50)[1] / 257;
        assert!((90..200).contains(&middle), "shown at {middle}");
        look.stored(&mut photo, 2.4);
        for x in [0, 60, 120, 199] {
            for y in [3, 50] {
                let (is, was) = (photo.get_pixel(x, y), linear(&picture, x, y));
                for c in 0..3 {
                    let is = (is[c] as f32 / 65535.).powf(2.4);
                    assert!(
                        (is / was[c] - 1.).abs() < 0.03,
                        "{x},{y}: {is} for {}",
                        was[c]
                    );
                }
            }
        }
    }

    #[test]
    fn a_trace_of_the_hiding_green_is_taken_out_and_leaves_stay_green() {
        let hidden: Vec<f32> = (0..200 * 200)
            .map(|i| (((i % 200) as f32 - 100.).abs() - 40.).max(0.))
            .collect();
        for (round, painted, green) in [
            ([0.15, 0.19, 0.27], [0.15, 0.23, 0.27], -0.02),
            ([0.2, 0.35, 0.15], [0.2, 0.35, 0.15], 0.175),
        ] {
            let photo = Picture::from_pixel(200, 200, Rgb(round));
            let mut fill = Picture::from_pixel(200, 200, Rgb(painted));
            take_out_spill(&photo, &mut fill, &hidden);
            let p = fill.get_pixel(100, 100);
            assert!((p[1] - (p[0] + p[2]) / 2. - green).abs() < 0.004, "{p:?}");
        }
    }

    #[test]
    fn only_the_new_thing_and_its_shadow_are_kept() {
        for elsewhere in [0, 1] {
            let photo = grey(900, 700);
            let spot = Area {
                x: 300,
                y: 200,
                w: 240,
                h: 200,
            };
            let mut painter = Adds {
                elsewhere,
                asked: 0,
            };
            let done = fill(
                job(photo.clone(), boxed(900, 700, spot), "a red box"),
                &mut painter,
                &mut |_| {},
            )
            .unwrap();
            // Put elsewhere the first time, it is asked for again.
            assert_eq!(painter.asked as u32, 1 + elsewhere);
            let red = |x: u32, y: u32| {
                let p = done.photo.get_pixel(x, y);
                p[0] > 40000 && p[1] < 15000
            };
            let count = (0..700).flat_map(|y| (0..900).map(move |x| (x, y)));
            let count = count.filter(|(x, y)| red(*x, *y)).count();
            assert!(count > 1000, "{count}");
            for (x, y, p) in photo.enumerate_pixels() {
                let far = x + 20 < spot.x || y + 20 < spot.y || x > 560 || y > 420;
                assert!(
                    !far || p == done.photo.get_pixel(x, y),
                    "changed at {x},{y}"
                );
            }
            // Beside it the scene keeps its own tones.
            let beside = done.photo.get_pixel(520, 380)[0] as i32;
            assert!((beside - 30050).abs() < 700, "{beside}");
        }
    }

    #[test]
    fn a_turned_photo_is_shown_upright_and_filled_where_it_was_painted() {
        for steps in 0..4 {
            for (flip_h, flip_v) in [(false, false), (true, false), (true, true)] {
                let mut photo = grey(800, 600);
                // The top left corner as stored.
                for y in 0..20 {
                    for x in 0..20 {
                        photo.put_pixel(x, y, Rgb([60000; 3]));
                    }
                }
                let turn = Turn {
                    steps,
                    flip_h,
                    flip_v,
                };
                let shown = turn.show(photo.clone());
                assert_eq!(turn.store(shown), photo);
                let mut painter = Flat::new([0.9, 0.1, 0.1]);
                let done = fill(
                    Job {
                        turn,
                        ..job(photo.clone(), boxed(800, 600, SPOT), "")
                    },
                    &mut painter,
                    &mut |_| {},
                )
                .unwrap();
                assert!(done.photo.get_pixel(340, 250)[0] > 50000);
                assert_eq!(done.photo.get_pixel(5, 5), photo.get_pixel(5, 5));
            }
        }
    }

    #[test]
    fn far_apart_areas_are_painted_one_by_one_and_near_ones_together() {
        let size = (6000, 4000);
        let part = |id, x, y| Part {
            area: Area {
                x,
                y,
                w: 100,
                h: 100,
            },
            ids: vec![id],
            close: false,
        };
        assert_eq!(
            gather(vec![part(1, 100, 100), part(2, 260, 100)], size).len(),
            1
        );
        assert_eq!(
            gather(vec![part(1, 100, 100), part(2, 5000, 3500)], size).len(),
            2
        );
        let many: Vec<_> = (0..300)
            .map(|i| part(i + 1, (i % 20) * 290, (i / 20) * 260))
            .collect();
        let grouped = gather(many, size);
        assert!(grouped.len() <= MAX_AREAS);
        assert_eq!(grouped.iter().map(|g| g.ids.len()).sum::<usize>(), 300);
    }

    #[test]
    fn a_long_wire_is_painted_in_stretches_and_a_person_whole() {
        let size = (6000, 4000);
        let split = |mask: &GrayImage| {
            let (mut labels, found) = mask_components(mask, 40);
            let parts = gather(divide(&mut labels, found, size), size);
            for (x, y, p) in mask.enumerate_pixels().step_by(97) {
                let l = labels[(y * size.0 + x) as usize];
                assert_eq!(parts.iter().any(|q| q.ids.contains(&l)), p[0] > 0);
            }
            parts
        };
        let wire = GrayImage::from_fn(size.0, size.1, |x, y| {
            Luma([(y.abs_diff(300 + x / 6) < 20) as u8 * 255])
        });
        let parts = split(&wire);
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|p| p.close && p.area.w <= 2001));
        let person = Area {
            x: 2000,
            y: 500,
            w: 1200,
            h: 3000,
        };
        assert_eq!(split(&boxed(size.0, size.1, person)).len(), 1);
    }

    #[test]
    fn views_stay_in_the_frame_and_canvases_fit_the_model() {
        for (w, h) in [(6000, 4000), (640, 480), (300, 2400)] {
            for (x, y, sw, sh) in [(0, 0, 40, 40), (w - 30, h - 30, 30, 30), (0, 0, w, h)] {
                let v = view(Area { x, y, w: sw, h: sh }, false, (w, h));
                assert!(v.x <= x && v.y <= y && v.x + v.w >= x + sw && v.y + v.h >= y + sh);
                assert!(v.x + v.w <= w && v.y + v.h <= h);
                let (cw, ch) = canvas(v.w, v.h);
                assert!(cw % 32 == 0 && ch % 32 == 0 && cw > 0 && ch > 0);
                assert!(cw as f64 * ch as f64 <= CANVAS * 1.15);
            }
        }
    }

    #[test]
    fn an_empty_selection_says_so() {
        let mut painter = Flat::new([0.5; 3]);
        let empty = job(grey(200, 200), GrayImage::new(200, 200), "");
        assert!(fill(empty, &mut painter, &mut |_| {}).is_err());
        assert!(painter.asked.is_empty());
    }
}
