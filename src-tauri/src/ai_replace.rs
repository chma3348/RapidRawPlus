//! AI Remove and Replace: paint over something and have it taken away, or
//! say what should be there instead, on FLUX.2 [klein].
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
use tauri::{Emitter, Manager};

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
/// FLUX.2 [klein] 9B and its own prompt reader. It builds things better and
/// follows words about light, but takes twice the memory and time, and Black
/// Forest Labs' licence for it is non-commercial. Used where it is found, on
/// a Mac with room for it; the removal add-on fits the 4B model only.
const LARGE_FILES: [&str; 2] = ["unet/flux-2-klein-9b-Q8_0.gguf", "clip/Qwen3-8B-Q8_0.gguf"];
/// Memory it is used from, and from which both models are kept ready.
const LARGE_FROM: u64 = 30 << 30;
const BOTH_FROM: u64 = 40 << 30;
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
/// A small picture in fewer steps, to see in a few seconds whether there is
/// anything to be done.
const GLANCE_STEPS: [f32; 2] = [0.; 2];
const GLANCE: f64 = CANVAS * 0.4;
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
    /// For the larger model, which `Painter::large` says is there.
    large: bool,
}

/// What paints: the worker, or a stand-in in tests.
pub trait Painter {
    fn paint(&mut self, ask: &Ask, step: &mut dyn FnMut(usize, usize)) -> Result<Picture>;

    /// Whether it can be told in words what to do.
    fn reads(&self) -> bool {
        false
    }

    /// Whether the larger model is there for putting things in.
    fn large(&self) -> bool {
        false
    }

    /// The outline of the thing that takes up `within` in `picture`, white
    /// on black, if it can be told.
    fn outline(&mut self, _picture: &RgbImage, _within: Area) -> Option<GrayImage> {
        None
    }
}

fn replace_prompt(wish: &str) -> String {
    let wish = wish.trim().trim_end_matches('.');
    format!(
        "Replace the solid green area with {wish} in the scene, photorealistic, natural size, lit \
         like the rest of the photo, with a natural contact shadow. The whole subject, edge to \
         edge, fits inside the green area with background visible all around it. No green remains."
    )
}

fn ground_prompt(wish: &str) -> String {
    let wish = wish.trim().trim_end_matches('.');
    format!(
        "Replace the solid green area with {wish} that is part of the scene and thins out \
         irregularly into what surrounds it, photorealistic, in the photo's own light, perspective \
         and focus. No green area remains."
    )
}

/// "a dog" as "one single dog, only one,". Asked for "a dog" the model paints
/// two grown into each other now and then, or one far too large: of twelve
/// tried this way none was.
fn one_of(wish: &str) -> String {
    let wish = wish.trim().trim_end_matches('.');
    // "a patch of snow" is as much of it as was brushed.
    const MUCH: [&str; 9] = [
        "patch", "field", "layer", "bed", "pile", "carpet", "lot", "bunch", "group",
    ];
    let much = |rest: &str| {
        let mut words = rest.split_whitespace().map(str::to_lowercase);
        let much = words.any(|w| MUCH.contains(&w.as_str()));
        much && words.next().is_some_and(|w| w == "of")
    };
    match wish.split_once(' ') {
        Some((first, rest))
            if ["a", "an", "one"].contains(&first.to_lowercase().as_str()) && !much(rest) =>
        {
            format!("one single {}, only one,", rest.trim_start())
        }
        _ => wish.to_string(),
    }
}

/// For an outline `long` times as long as it is wide, in the open `sky` or
/// with something to stand on, in words for the `large` model or the other.
fn add_prompt(wish: &str, long: f32, sky: bool, large: bool) -> String {
    let wish = one_of(wish);
    // One thing asked to be "large in it" came out at two thirds of the
    // outline or less; this way it fills it. In a strip it would run out at
    // the sides: asked to fill one, a gull was painted twice as tall.
    let size = if wish.starts_with("one single ") && long < 3.5 {
        "so large that it fills the red outline from edge to edge"
    } else {
        "inside the red outline, large in it"
    };
    // The larger model does as it is told about size, light and what a thing
    // rests on; in the sky it would put ground there. The other paints it
    // paler. Told of water, it painted a puddle under a scooter; of weight, a
    // horse lying down; of a contact shadow, a hard one under a soft sky.
    if large && !sky {
        let size = if size.starts_with("so large") {
            "entirely inside the red outline and nearly as large as it"
        } else {
            size
        };
        return format!(
            "Add {wish} {size}, and remove the red outline. \
             Photorealistic, whole and uncropped, natural size for the scene. It touches \
             what is already under it there and is lit only by the light of this photo, with the \
             same softness, colours and shadows as the things around it. Keep everything else \
             exactly the same."
        );
    }
    // A balloon was given a shadow on the sky, or on ground that is not there.
    let shadow = if sky {
        "complete in every part, up in the air, without any shadow"
    } else {
        "with a soft contact shadow"
    };
    // Asked for the photo's grain it painted speckles, larger than any grain;
    // that is lent by the photograph. And a shadow not called soft is one of
    // the sun, under a grey sky too.
    format!(
        "Add {wish} {size}, and remove the red outline. \
         Photorealistic, whole and uncropped, natural size for the scene, in the photo's own light \
         and focus, {shadow}. Keep everything else exactly the same."
    )
}

/// A shadow on the ground, or a reflection in it, stays when what cast it is
/// removed without words. Told of it, the model takes that away as well, and
/// leaves the shadows of what is still there.
const TRACE_PROMPT: &str = "Remove the leftover shadow and reflection on the ground at the red \
     outline, where someone used to stand, and remove the red outline. Continue the ground there in \
     even light. Keep everything else exactly the same.";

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
pub struct Area {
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
    canvas_of(w, h, CANVAS)
}

fn canvas_of(w: u32, h: u32, pixels: f64) -> (u32, u32) {
    let scale = (pixels / (w as f64 * h as f64)).sqrt().min(2.0);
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
    match_tones_of(photo, painted, hidden, added, false);
}

/// `thing` if what stands in the scene has tones of its own to keep.
fn match_tones_of(
    photo: &Picture,
    painted: &mut Picture,
    hidden: &[f32],
    added: bool,
    thing: bool,
) {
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
    if thing {
        // As light changes: what takes a little off bright grass takes next to
        // nothing off a dark coat before it, which else turns to black metal,
        // and a sky painted too purple leaves a white sail white.
        let ground = carry(painted, &known, w, h);
        for ((g, t), b) in painted.iter_mut().zip(tone).zip(ground) {
            let share = if *g < b {
                *g / b.max(0.02)
            } else {
                (1. - *g) / (1. - b).max(0.02)
            };
            *g = (*g + t * share.clamp(0., 1.)).clamp(0., 1.);
        }
    } else {
        for (g, t) in painted.iter_mut().zip(tone) {
            *g = (*g + t).clamp(0., 1.);
        }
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

/// What black and white look like in a photograph: lifted in haze and on old
/// film, white warm at sunset.
#[derive(Clone, Copy, Debug)]
struct Extremes {
    black: [f32; 3],
    white: [f32; 3],
}

impl Extremes {
    fn of(photo: &Deep) -> Self {
        let step = (photo.len() / 3 / 200_000).max(1);
        let mut some: Vec<[f32; 3]> = photo
            .as_raw()
            .chunks_exact(3)
            .step_by(step)
            .map(|p| std::array::from_fn(|c| p[c] as f32 / 65535.))
            .collect();
        Self::among(&mut some)
    }

    fn among(some: &mut [[f32; 3]]) -> Self {
        let light = |p: &[f32; 3]| p[0] + p[1] + p[2];
        some.sort_unstable_by(|a, b| light(a).total_cmp(&light(b)));
        let part = (some.len() / 200).max(1);
        let mean = |of: &[[f32; 3]]| {
            let n = of.len().max(1) as f32;
            std::array::from_fn(|c| of.iter().map(|p| p[c]).sum::<f32>() / n)
        };
        Self {
            black: mean(&some[..part.min(some.len())]),
            white: mean(&some[some.len().saturating_sub(part)..]),
        }
    }
}

/// Holds something added to the darkest and lightest tones of the
/// photograph, if it goes beyond them.
fn hold_to(photo: Extremes, painted: &mut Picture, cover: &[f32]) {
    let mut thing: Vec<[f32; 3]> = painted
        .pixels()
        .zip(cover)
        .filter(|(_, c)| **c > 0.9)
        .map(|(p, _)| p.0)
        .collect();
    // A photo of one tone all over (a wall, fog) says nothing about either.
    let light = |p: [f32; 3]| (p[0] + p[1] + p[2]) / 3.;
    if thing.len() < 200 || light(photo.white) - light(photo.black) < 0.4 {
        return;
    }
    let own = Extremes::among(&mut thing);
    // A photo with nothing white in it doesn't say what white is there.
    let white = light(photo.white);
    let top = photo.white.iter().fold(0f32, |m, v| m.max(*v));
    // Haze lies over it as it does over the rest, in its own colour.
    let haze = light(photo.black);
    let lift = (haze.min(0.3) - light(own.black)).max(0.) / haze.max(0.01);
    // A cream or red one is no white: told that white is the blue of the sky
    // there, a balloon lost its red. Of that only the brightness is held.
    let most = own.white.iter().fold(0f32, |m, v| m.max(*v)).max(0.01);
    let least = own.white.iter().fold(1f32, |m, v| m.min(*v));
    let plain = 1. - (((most - least) / most - 0.1) / 0.15).clamp(0., 1.);
    let dim = (white / light(own.white).max(0.01)).min(1.);
    let map: [(f32, f32); 3] = std::array::from_fn(|c| {
        let low = own.black[c] + lift * photo.black[c];
        let high = if white > 0.7 && top > 0. {
            let as_white = own.white[c].min(photo.white[c].max(0.75 * top));
            as_white * plain + own.white[c] * dim * (1. - plain)
        } else {
            own.white[c]
        };
        let span = (own.white[c] - own.black[c]).max(0.05);
        let gain = ((high - low) / span).clamp(0.5, 1.);
        (low - own.black[c] * gain, gain)
    });
    for p in painted.pixels_mut() {
        for (v, (add, gain)) in p.0.iter_mut().zip(map) {
            *v = (*v * gain + add).clamp(0., 1.);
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

/// Where a removal is laid: over the selection, over what it left behind that
/// the model took away too (its shadow, a foot outside the brush, the end of
/// a wire), and up to where the painting and the photograph agree best, so
/// that the join follows the scene and not the brush. `still` is how far off
/// what is yet to be removed is, `seen` the painting to find traces in. Also says which traces lie past the join.
fn with_its_traces(
    photo: &Picture,
    painted: &Picture,
    seen: &Picture,
    from: &[f32],
    still: &[f32],
    long: f32,
) -> (Vec<bool>, Vec<bool>) {
    /// The join is this far from the selection at most, and at least.
    const BAND: f32 = 22.;
    const LEAST: f32 = 3.;
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let changed = apart(photo, seen, w, h, 3.);
    let limit = (long * 1.1).max(BAND * 2.);
    let trace: Vec<bool> = (0..w * h)
        .map(|i| changed[i] > 7. / 255. && from[i] < limit && still[i] > 8.)
        .collect();
    // Shapes, across small gaps: a shadow on grass comes in pieces.
    let shapes = |of: &dyn Fn(usize) -> bool| {
        let wide = distance(&(0..w * h).map(of).collect::<Vec<_>>(), w, h);
        let mask = GrayImage::from_fn(w as u32, h as u32, |x, y| {
            Luma([(wide[y as usize * w + x as usize] <= 4.) as u8 * 255])
        });
        mask_components(&mask, 127).0
    };
    let labels = shapes(&|i| trace[i] || from[i] <= LEAST);
    let joined: std::collections::HashSet<u32> = labels
        .iter()
        .zip(from)
        .filter(|(_, d)| **d == 0.)
        .map(|(l, _)| *l)
        .collect();
    let joined: Vec<bool> = (0..w * h)
        .map(|i| trace[i] && from[i] > LEAST && joined.contains(&labels[i]))
        .collect();
    // Of those, what is plain to see somewhere. The rest is only painted a
    // little differently.
    let labels = shapes(&|i| joined[i]);
    let most = labels.iter().max().map_or(0, |l| *l as usize);
    let (mut peak, mut count) = (vec![0f32; most + 1], vec![0u32; most + 1]);
    for i in (0..w * h).filter(|i| joined[*i]) {
        let l = labels[i] as usize;
        peak[l] = peak[l].max(changed[i]);
        count[l] += 1;
    }
    // A shadow, or something thin (the rest of a wire): a neighbour the model
    // painted anew is neither.
    let outside: Vec<bool> = joined.iter().map(|j| !*j).collect();
    let deep = distance(&outside, w, h);
    let darker: Vec<f32> = photo
        .pixels()
        .zip(seen.pixels())
        .map(|(o, g)| (0..3).map(|c| g[c] - o[c]).sum())
        .collect();
    let darker = blur(&darker, w, h, 1, 3.);
    // How dark each shape is against what is there without it, and how evenly:
    // a shadow is the same ground made darker, a thing has tones of its own.
    let (o, g) = (
        blur(photo.as_raw(), w, h, 3, 2.),
        blur(seen.as_raw(), w, h, 3, 2.),
    );
    let ratio = |i: usize, c: usize| ((o[i * 3 + c] + 0.02) / (g[i * 3 + c] + 0.02)).ln();
    let mut even = vec![([0f32; 3], [0f32; 3], 0f32); most + 1];
    let (mut dark, mut thick) = (vec![0u32; most + 1], vec![0f32; most + 1]);
    for i in (0..w * h).filter(|i| joined[*i]) {
        let l = labels[i] as usize;
        dark[l] += (darker[i] > 0.) as u32;
        thick[l] = thick[l].max(deep[i]);
        if deep[i] > 2. {
            let (sum, square, n) = &mut even[l];
            for c in 0..3 {
                sum[c] += ratio(i, c);
                square[c] += ratio(i, c).powi(2);
            }
            *n += 1.;
        }
    }
    let shadow = |l: usize| {
        let (sum, square, n) = even[l];
        let mean = sum.map(|v| v / n.max(1.));
        let spread: f32 = (0..3)
            .map(|c| (square[c] / n.max(1.) - mean[c] * mean[c]).max(0.).sqrt())
            .sum();
        let tint = mean.iter().copied().fold(f32::MIN, f32::max)
            - mean.iter().copied().fold(f32::MAX, f32::min);
        dark[l] * 5 > count[l] * 4 && spread / 3. < 0.45 && tint < 0.35
    };
    let taken: Vec<bool> = (0..w * h)
        .map(|i| {
            let l = labels[i] as usize;
            let trace = || thick[l] < 7. || shadow(l);
            from[i] == 0. || (joined[i] && peak[l] > 18. / 255. && count[l] > 60 && trace())
        })
        .collect();
    let near = distance(&taken, w, h);
    // Both sides grow towards each other, first where they differ most: they
    // meet where they differ least.
    let detail = apart(photo, painted, w, h, 1.5);
    let mut side: Vec<u8> = near
        .iter()
        .map(|d| {
            if *d <= LEAST {
                1
            } else {
                (*d > BAND) as u8 * 2
            }
        })
        .collect();
    let mut open = std::collections::BinaryHeap::new();
    let neighbours = |i: usize| {
        let (x, y) = (i % w, i / w);
        [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ]
        .into_iter()
        .flatten()
    };
    let urgent = |i: usize| (detail[i] * 65535.) as u32;
    for i in 0..w * h {
        if side[i] != 0 && neighbours(i).any(|n| side[n] == 0) {
            open.push((urgent(i), std::cmp::Reverse(i)));
        }
    }
    while let Some((_, std::cmp::Reverse(i))) = open.pop() {
        for n in neighbours(i) {
            if side[n] == 0 {
                side[n] = side[i];
                open.push((urgent(n), std::cmp::Reverse(n)));
            }
        }
    }
    let past = taken.iter().zip(from).map(|(t, d)| *t && *d > BAND);
    (side.iter().map(|s| *s == 1).collect(), past.collect())
}

/// The trace found in a view, followed past the edge of it: whatever looks
/// like it there and is joined to it. Gives where it is and in which part of
/// the photograph.
fn to_its_end(
    whole: &Deep,
    area: Area,
    turn: Turn,
    photo: &Picture,
    painted: &Picture,
    past: &[bool],
    most: usize,
) -> (GrayImage, Area) {
    let (width, height) = whole.dimensions();
    let (x, y) = (area.x.saturating_sub(area.w), area.y.saturating_sub(area.h));
    let wide = Area {
        x,
        y,
        w: (area.x + area.w * 2).min(width) - x,
        h: (area.y + area.h * 2).min(height) - y,
    };
    let (w, h) = photo.dimensions();
    // The view itself, upright as the photograph is stored.
    let mask = turn.store(GrayImage::from_fn(w, h, |x, y| {
        Luma([past[(y * w + x) as usize] as u8 * 255])
    }));
    let scale = mask.width() as f32 / area.w as f32;
    let to = |v: u32| ((v as f32 * scale).round() as u32).max(1);
    let (sw, sh) = (to(wide.w), to(wide.h));
    let (left, top) = (to(area.x - x) - 1, to(area.y - y) - 1);
    let small = sized(&to_picture(&cut(whole, wide)), (sw, sh));
    let small = blur(small.as_raw(), sw as usize, sh as usize, 3, 2.);
    // What sets it apart: its colour, and what is there without it.
    let (mut has, mut had, mut n) = ([0f32; 3], [0f32; 3], 0f32);
    for ((p, g), t) in photo.pixels().zip(painted.pixels()).zip(past) {
        if *t {
            for c in 0..3 {
                has[c] += p[c];
                had[c] += g[c];
            }
            n += 1.;
        }
    }
    let away: [f32; 3] = std::array::from_fn(|c| (has[c] - had[c]) / n.max(1.));
    let size: f32 = away.iter().map(|v| v * v).sum::<f32>().max(1e-6);
    let like = |i: usize| {
        let along: f32 = (0..3)
            .map(|c| (small[i * 3 + c] - had[c] / n.max(1.)) * away[c])
            .sum();
        along > 0.6 * size
    };
    let inside = |x: u32, y: u32| {
        x >= left && y >= top && x < left + mask.width() && y < top + mask.height()
    };
    let mut is = vec![false; (sw * sh) as usize];
    let mut open = Vec::new();
    for (x, y, p) in mask.enumerate_pixels() {
        let (x, y) = (x + left, y + top);
        if p[0] > 0 && x < sw && y < sh {
            is[(y * sw + x) as usize] = true;
            open.push((x, y));
        }
    }
    let known = is.clone();
    let mut more = 0;
    while let Some((x, y)) = open.pop() {
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let (x, y) = (x as i32 + dx, y as i32 + dy);
                if x < 0 || y < 0 || x >= sw as i32 || y >= sh as i32 {
                    continue;
                }
                let (x, y) = (x as u32, y as u32);
                let i = (y * sw + x) as usize;
                // A few pixels of the view's own edge are not to be trusted.
                let far = !inside(x, y)
                    || x < left + 4
                    || y < top + 4
                    || x + 4 >= left + mask.width()
                    || y + 4 >= top + mask.height();
                if !is[i] && far && like(i) {
                    is[i] = true;
                    more += 1;
                    open.push((x, y));
                }
            }
        }
    }
    // More than was brushed: the rest of the scene is as dark.
    let is = if more > most { known } else { is };
    let near = distance(&is, sw as usize, sh as usize);
    let grown = GrayImage::from_fn(sw, sh, |x, y| {
        Luma([(near[(y * sw + x) as usize] <= 6.) as u8 * 255])
    });
    let grown = imageops::resize(&grown, wide.w, wide.h, imageops::FilterType::Triangle);
    (grown, wide)
}

/// Leaves out of what is `covered` the ground that was brushed over along with
/// something: where the photograph already shows what was painted, it stays.
/// Grass and waves painted anew are of another size than those round them.
fn give_back(photo: &Picture, painted: &Picture, covered: Vec<bool>) -> Vec<bool> {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let off: Vec<f32> = (photo.iter().zip(painted.iter()))
        .map(|(o, g)| o - g)
        .collect();
    let least = |of: &[f32]| of[0].abs() + of[1].abs() + of[2].abs();
    // Something broad, or a wire: that is told from ground by how uneven the
    // ground is itself.
    let broad: Vec<f32> = blur(&off, w, h, 3, 3.5).chunks(3).map(least).collect();
    let fine: Vec<f32> = blur(&off, w, h, 3, 1.2).chunks(3).map(least).collect();
    let rough_at = |of: &Picture| -> Vec<f32> {
        let (a, b) = (blur(of, w, h, 3, 1.2), blur(of, w, h, 3, 6.));
        (a.chunks(3).zip(b.chunks(3)))
            .map(|(a, b)| least(&[a[0] - b[0], a[1] - b[1], a[2] - b[2]]))
            .collect()
    };
    let rough = |of: &Picture| blur(&rough_at(of), w, h, 1, 8.);
    let uneven = rough(painted);
    // An aerial against the sky is thinner than a pixel here and hardly seen.
    // It is told from the grain of the photograph's own plainest places.
    let grain = {
        let own = rough(photo);
        let mut plain: Vec<f32> = (own.iter().zip(&covered).step_by(7))
            .filter(|(_, c)| !**c)
            .map(|(r, _)| *r)
            .collect();
        let at = plain.len() / 10;
        if plain.is_empty() {
            0.
        } else {
            *plain.select_nth_unstable_by(at, f32::total_cmp).1
        }
    };
    // A wire lit from one side is dark and bright a pixel apart, which any
    // blur makes nothing of. It is sharp where the painting is not, and the
    // photograph seldom is.
    let sharp = |of: &Picture| -> Vec<f32> {
        let own: Vec<f32> = (of.chunks(3).zip(blur(of, w, h, 3, 1.2).chunks(3)))
            .map(|(a, b)| least(&[a[0] - b[0], a[1] - b[1], a[2] - b[2]]))
            .collect();
        blur(&own, w, h, 1, 1.2)
    };
    let (own, new) = (sharp(photo), blur(&sharp(painted), w, h, 1, 8.));
    let usual = {
        let mut all: Vec<f32> = (own.iter().zip(&covered).step_by(7))
            .filter(|(_, c)| !**c)
            .map(|(r, _)| *r)
            .collect();
        let at = all.len() / 2;
        if all.is_empty() {
            0.
        } else {
            *all.select_nth_unstable_by(at, f32::total_cmp).1
        }
    };
    let wire = |i: usize| own[i] / (0.03 + new[i].max(usual) * 4.);
    let differs = as_mask(w, h, |i| {
        let line = 0.04 + uneven[i].max(grain) * 4.;
        covered[i] && (broad[i] > 0.09 + uneven[i] * 0.8 || fine[i] > line || wire(i) > 1.)
    });
    let (labels, found) = mask_components(&differs, 127);
    // A small thing that only the painting has was not asked for: a fly in an
    // empty sky.
    let mut detail = vec![[0f32; 2]; labels.len() + 1];
    for (l, (own, new)) in labels
        .iter()
        .zip(rough_at(photo).iter().zip(rough_at(painted)))
    {
        let of = &mut detail[*l as usize];
        *of = [of[0] + own, of[1] + new];
    }
    let specks: std::collections::HashSet<u32> = found
        .iter()
        .filter(|c| {
            let [own, new] = detail[c.id as usize];
            c.area < 14 || c.area < 150 && own < new * 0.5
        })
        .map(|c| c.id)
        .collect();
    let mut other: Vec<bool> = labels
        .iter()
        .map(|l| *l > 0 && !specks.contains(l))
        .collect();
    // From where a wire is plain to see it is followed to its end, but not
    // the edge of a sign all along.
    let away = distance(&other, w, h);
    let faint = as_mask(w, h, |i| {
        other[i] || covered[i] && wire(i) > 0.4 && away[i] <= 12.
    });
    let (labels, _) = mask_components(&faint, 127);
    let plain: std::collections::HashSet<u32> = (labels.iter().zip(&other))
        .filter(|(_, o)| **o)
        .map(|(l, _)| *l)
        .collect();
    for (o, l) in other.iter_mut().zip(&labels) {
        *o = plain.contains(l);
    }
    let long = w.max(h) as f32;
    close(&mut other, w, h, long * 0.012);
    fill_holes(&mut other, w, h);
    let near = distance(&other, w, h);
    let kept: Vec<bool> = (near.iter().zip(&covered))
        .map(|(d, c)| *c && *d <= long * 0.012)
        .collect();
    let count = |of: &[bool]| of.iter().filter(|p| **p).count() as f32;
    log::info!(
        "[replace] {:.2} of what was painted differs",
        count(&kept) / count(&covered)
    );
    kept
}

/// What the join tells of the colours further in: a pillar painted too red
/// where it meets the photograph is so all the way across, but not the shutter
/// beside it. So each place goes by those parts of the join that have its own
/// colour, and by nothing where there are none.
fn by_colour(
    painted: &Picture,
    diff: &[f32],
    known: &[f32],
    inside: &[bool],
    (w, h): (usize, usize),
) -> Vec<[f32; 3]> {
    /// Side of the squares the join is taken in.
    const SIDE: usize = 6;
    /// How far a colour may be off and still be of the same thing.
    const ALIKE: f32 = 0.035;
    struct Known {
        at: [f32; 2],
        colour: [f32; 3],
        diff: [f32; 3],
        weight: f32,
    }
    let soft = blur(painted, w, h, 3, 2.);
    let mut join = Vec::new();
    for y0 in (0..h).step_by(SIDE) {
        for x0 in (0..w).step_by(SIDE) {
            let (mut n, mut colour, mut off) = (0., [0.; 3], [0.; 3]);
            for y in y0..(y0 + SIDE).min(h) {
                for i in y * w + x0..y * w + (x0 + SIDE).min(w) {
                    n += known[i];
                    for c in 0..3 {
                        colour[c] += soft[i * 3 + c] * known[i];
                        off[c] += diff[i * 3 + c] * known[i];
                    }
                }
            }
            if n > 4. {
                join.push(Known {
                    at: [x0 as f32, y0 as f32],
                    colour: colour.map(|v| v / n),
                    diff: off.map(|v| v / n),
                    weight: n / (SIDE * SIDE) as f32,
                });
            }
        }
    }
    let reach = w.max(h) as f32 * 0.15;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            if !inside[i] {
                return [0.; 3];
            }
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let (mut all, mut sum) = (0., [0.; 3]);
            for k in &join {
                let off = (0..3).fold(0., |s, c| s + (k.colour[c] - soft[i * 3 + c]).powi(2));
                if off > ALIKE * ALIKE * 9. {
                    continue;
                }
                let away = (k.at[0] - x).hypot(k.at[1] - y);
                let much = k.weight * (-off / (2. * ALIKE * ALIKE) - away / reach).exp();
                all += much;
                for (sum, diff) in sum.iter_mut().zip(k.diff) {
                    *sum += diff * much;
                }
            }
            sum.map(|s| s / all.max(2.))
        })
        .collect()
}

/// Evens out the step in colour along the join of a removal: what is left of
/// it at the join itself, fading out over a hand's breadth.
fn even_out(photo: &Picture, painted: &mut Picture, covered: &[bool], from: &[f32]) {
    const REACH: f32 = 45.;
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let outside: Vec<bool> = covered.iter().map(|c| !*c).collect();
    let deep = distance(&outside, w, h);
    let over = distance(covered, w, h);
    let diff: Vec<f32> = photo
        .iter()
        .zip(painted.iter())
        .map(|(o, g)| o - g)
        .collect();
    // Both pictures show the scene there, and much the same of it. So they do
    // where part of what was selected is left as it was: without it a pale
    // patch of sky stood where a boat had been.
    let known: Vec<f32> = (0..w * h)
        .map(|i| {
            let near = over[i] < 10. && deep[i] < 10. && (from[i] > 2. || !covered[i]);
            let most = (0..3).fold(0f32, |m, c| m.max(diff[i * 3 + c].abs()));
            near as u8 as f32 * (-(most / 0.12).powi(2)).exp()
        })
        .collect();
    if known.iter().all(|k| *k == 0.) {
        return;
    }
    let tone = carry(&diff, &known, w, h);
    let inside: Vec<bool> = (0..w * h).map(|i| covered[i] || over[i] < 10.).collect();
    let alike = by_colour(painted, &diff, &known, &inside, (w, h));
    for (i, p) in painted.pixels_mut().enumerate() {
        if inside[i] {
            let much = (-deep[i] / REACH).exp();
            for c in 0..3 {
                let all = tone[i * 3 + c] * much + alike[i][c] * (1. - much);
                p[c] = (p[c] + all).clamp(0., 1.);
            }
        }
    }
}

/// The selection with a ragged edge, for ground: grass, ivy or snow does not
/// stop along the line of a brush. It only ever gets smaller.
fn ragged(selection: &GrayImage, area: Area, seed: u64) -> GrayImage {
    let (w, h) = (area.w as usize, area.h as usize);
    let long = area.w.max(area.h) as f32;
    let depth = |x: u32, y: u32| selection.get_pixel(area.x + x, area.y + y)[0] > 40;
    let outside: Vec<bool> = (0..w * h)
        .map(|i| !depth((i % w) as u32, (i / w) as u32))
        .collect();
    // The sides it reaches the picture's own edge at stay whole.
    let deep = distance(&outside, w, h);
    let (all_w, all_h) = selection.dimensions();
    let to_border = |x: usize, y: usize| {
        let mut far = f32::MAX;
        for (at, open) in [
            (x, area.x > 2),
            (y, area.y > 2),
            (w - 1 - x, area.x + area.w + 2 < all_w),
            (h - 1 - y, area.y + area.h + 2 < all_h),
        ] {
            if open {
                far = far.min(at as f32 + 1.);
            }
        }
        far
    };
    let noise = |x: i64, y: i64, layer: u64| {
        let mut v = seed ^ (layer << 56) ^ ((x as u64) << 28) ^ (y as u64 & 0xfff_ffff);
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((v ^ (v >> 31)) & 0xffff) as f32 / 65535.
    };
    let smooth = |x: f32, y: f32, layer: u64| {
        let (x0, y0) = (x.floor(), y.floor());
        let ease = |t: f32| t * t * (3. - 2. * t);
        let (fx, fy) = (ease(x - x0), ease(y - y0));
        let at = |dx: i64, dy: i64| noise(x0 as i64 + dx, y0 as i64 + dy, layer);
        let top = at(0, 0) + (at(1, 0) - at(0, 0)) * fx;
        let low = at(0, 1) + (at(1, 1) - at(0, 1)) * fx;
        top + (low - top) * fy
    };
    let mut out = GrayImage::new(all_w, all_h);
    for y in 0..h {
        for x in 0..w {
            let layers = [(0.16, 0.45), (0.06, 0.33), (0.022, 0.22)];
            let rough: f32 = layers
                .iter()
                .enumerate()
                .map(|(n, (size, much))| {
                    let size = size * long;
                    much * smooth(x as f32 / size, y as f32 / size, n as u64)
                })
                .sum();
            let deep = deep[y * w + x].min(to_border(x, y));
            // Never more than an eighth is given away, and mostly less.
            if deep > 0. && deep > (rough - 0.25).max(0.) * long * 0.2 {
                out.put_pixel(area.x + x as u32, area.y + y as u32, Luma([255]));
            }
        }
    }
    out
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
    /// Light a photograph shows as white. A blown lamp is recorded far
    /// brighter, and white painted next to one stood for all of that.
    const LAMP: f32 = 16.;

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
        let peak = at(&mut peaks, 0.999, 1.).min(Self::LAMP) * gain;
        let peak = ((peak - Self::KNEE) / (1. - Self::KNEE)).max(1.);
        Self { scale, gain, peak }
    }

    /// Light in the picture, as display codes from 0 to 1. The brightest
    /// channel sets how far all three are compressed, so a colour painted a
    /// little lighter comes back a little lighter: taken one by one, a
    /// painted azure's blue came back forty times its green, a hard blue.
    fn show(self, light: [f32; 3]) -> [f32; 3] {
        let p = light.map(|v| (v * self.scale * self.gain).max(0.));
        let most = p[0].max(p[1]).max(p[2]);
        let by = if most > Self::KNEE {
            let over = (most - Self::KNEE) / (1. - Self::KNEE);
            let part = over * (1. + over / self.peak.powi(2)) / (1. + over);
            (Self::KNEE + (1. - Self::KNEE) * part.min(1.)) / most
        } else {
            1.
        };
        p.map(|v| {
            let v = v * by;
            if v <= 0.0031308 {
                v * 12.92
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            }
        })
    }

    fn light(self, codes: [f32; 3]) -> [f32; 3] {
        let p = codes.map(|code| {
            if code <= 0.04045 {
                code / 12.92
            } else {
                ((code + 0.055) / 1.055).powf(2.4)
            }
        });
        let most = p[0].max(p[1]).max(p[2]);
        let by = if most > Self::KNEE {
            let left = (1. - (most - Self::KNEE) / (1. - Self::KNEE)).max(0.);
            let peak = self.peak.powi(2);
            let over = ((left * left + 4. * (1. - left) / peak).sqrt() - left) * peak / 2.;
            (Self::KNEE + (1. - Self::KNEE) * over) / most
        } else {
            1.
        };
        p.map(|v| v * by / (self.scale * self.gain))
    }

    pub fn photo(self, picture: &DynamicImage) -> Deep {
        let (w, h) = (picture.width(), picture.height());
        let mut out = Deep::new(w, h);
        out.par_chunks_mut(w as usize * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, to) in row.chunks_mut(3).enumerate() {
                    let codes = self.show(linear(picture, x as u32, y as u32));
                    for c in 0..3 {
                        to[c] = (codes[c] * 65535.).round() as u16;
                    }
                }
            });
        out
    }

    /// A filled photo as patches of RAWs are stored: the picture's own
    /// light, through `gamma`.
    pub fn stored(self, photo: &mut Deep, gamma: f32) {
        photo.par_chunks_mut(3).for_each(|p| {
            let light = self.light([p[0], p[1], p[2]].map(|v| v as f32 / 65535.));
            for (v, light) in p.iter_mut().zip(light) {
                *v = (light.clamp(0., 1.).powf(1. / gamma) * 65535.).round() as u16;
            }
        });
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
/// Something new is put in in two goes: what is there, if anything, is taken
/// away, and the thing added to the clean scene, of which only it and its shadow are kept.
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
    let parts = Selected::of(&job.selection);
    // What is large enough to stand on the ground and be seen to.
    let mut standing: Vec<&Selected> = parts.iter().filter(|p| p.stands(size)).collect();
    standing.sort_by_key(|p| std::cmp::Reverse(p.count));
    standing.truncate(if painter.reads() { MOST_TRACED } else { 0 });
    if wish.is_empty() {
        let share = 1. / (1. + standing.len() as f32);
        cover_over(
            &mut done,
            &job.selection,
            "",
            true,
            seed,
            turn,
            painter,
            &mut |at| progress(at * share),
        )?;
        for (n, part) in standing.iter().enumerate() {
            let mut told = |at: f32| progress((n as f32 + 1. + at) * share);
            let mine = part.mask(size);
            if let Some(laid) =
                remove_traces(&mut done, part.area, &mine, seed, turn, painter, &mut told)?
            {
                add_texture(&mut done, &laid, seed);
            }
        }
        return Ok(done);
    }
    let tones = Extremes::of(&done.photo);
    // Empty sky stays the photograph's own: painted anew it comes out with
    // other clouds, and a balloon put before those was made of glass.
    let mut taken = GrayImage::new(size.0, size.1);
    for part in &parts {
        let Some(kept) = holds_something(&done.photo, part) else {
            continue;
        };
        let mask = part.mask(size);
        for (i, t) in taken.iter_mut().enumerate() {
            if mask.as_raw()[i] > 0 && kept.as_raw()[i] == 0 {
                *t = job.selection.as_raw()[i];
            }
        }
    }
    let cleaned = if taken.iter().any(|t| *t > 0) {
        0.4
    } else {
        0.
    };
    let mut laid = if cleaned > 0. {
        cover_over(
            &mut done,
            &taken,
            "",
            false,
            seed,
            turn,
            painter,
            &mut |at| progress(at * cleaned),
        )?
    } else {
        log::info!("[replace] nothing there to take away first");
        vec![]
    };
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
        let mut told = |at: f32| progress(cleaned + (1. - cleaned) * (n as f32 + at) / count);
        let (mut new, mut ground) = (None, false);
        for attempt in 0..2 {
            let seed = seed + n as u64 * 1000 + attempt * 500;
            match add(
                &mut done,
                part.area,
                &mine,
                wish,
                tones,
                seed,
                turn,
                false,
                painter,
                &mut |at| told((attempt as f32 + at) * 0.35),
            )? {
                New::Thing(laid) => {
                    new = Some(laid);
                    break;
                }
                New::Ground => {
                    ground = true;
                    break;
                }
                New::Nothing => {
                    log::info!("[replace] nothing new landed in the selection");
                }
            }
        }
        let single = one_of(wish).starts_with("one single ");
        let (asked, mine) = if ground && !single {
            (ground_prompt(wish), ragged(&mine, part.area, seed))
        } else {
            (replace_prompt(wish), mine)
        };
        let new = match new {
            Some(new) => vec![new],
            None => cover_over(
                &mut done,
                &mine,
                &asked,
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

/// Whether all that is selected is open sky: calm all the way up to the top
/// of the photograph as it is shown, as light as most of it or lighter, and
/// not the colour of a painted wall.
fn in_the_sky(photo: &Deep, selected: &GrayImage, turn: Turn) -> bool {
    /// Over 45 selections 0.98 or more of every one in the sky was calm up to
    /// the top, and 0.94 or less of the others.
    const SHARE: f32 = 0.96;
    const CALM: f32 = 0.035;
    let (w, h) = photo.dimensions();
    let scale = 240. / w.max(h) as f32;
    let side = |v: u32| ((v as f32 * scale).round() as u32).max(8);
    let small = (side(w), side(h));
    let seen = turn.show(sized(&to_picture(photo), small));
    let triangle = imageops::FilterType::Triangle;
    let mask = turn.show(imageops::resize(selected, small.0, small.1, triangle));
    let (w, h) = (seen.width() as usize, seen.height() as usize);
    let soft = blur(&seen, w, h, 3, 0.7);
    let step = |i: usize, j: usize| {
        (0..3)
            .map(|c| (soft[i * 3 + c] - soft[j * 3 + c]).abs())
            .fold(0., f32::max)
    };
    let calm = as_mask(w, h, |i| {
        let (right, below) = (i % w + 1 < w, i / w + 1 < h);
        (!right || step(i, i + 1) < CALM) && (!below || step(i, i + w) < CALM)
    });
    let (labels, _) = mask_components(&calm, 127);
    let up: std::collections::HashSet<u32> =
        labels[..w].iter().copied().filter(|l| *l > 0).collect();
    let picked: Vec<usize> = (0..w * h).filter(|i| mask.as_raw()[*i] >= 20).collect();
    let calm = picked.iter().filter(|i| up.contains(&labels[**i])).count();
    if picked.is_empty() || (calm as f32) < picked.len() as f32 * SHARE {
        return false;
    }
    let mean = |c: usize| {
        picked.iter().map(|i| seen.as_raw()[i * 3 + c]).sum::<f32>() / picked.len() as f32
    };
    let (red, green, blue) = (mean(0), mean(1), mean(2));
    let mut light: Vec<f32> = (seen.pixels()).map(|p| (p[0] + p[1] + p[2]) / 3.).collect();
    light.sort_unstable_by(f32::total_cmp);
    (red + green + blue) / 3. >= light[light.len() / 2] && blue > red * 0.55
}

/// Whether there is something in `part` of the selection that its surroundings
/// do not have, and that must go before something else is put there. Sky, sand,
/// water or a wall runs on round it. If so, with white on what the edge of the
/// selection only cuts off, which stays: of a leg whose shoe was brushed over,
/// the model made an arm.
fn holds_something(photo: &Deep, part: &Selected) -> Option<GrayImage> {
    /// Over 44 selections, 0.03 or less of every empty one was this strange to
    /// its surroundings, and 0.13 or more of every one with something in it.
    const STRANGE: f32 = 0.05;
    const SHARE: f32 = 0.06;
    let size = photo.dimensions();
    let round = (part.area.w.max(part.area.h) as f32 * 0.6) as u32;
    let (x, y) = (
        part.area.x.saturating_sub(round),
        part.area.y.saturating_sub(round),
    );
    let area = Area {
        x,
        y,
        w: (part.area.x + part.area.w + round).min(size.0) - x,
        h: (part.area.y + part.area.h + round).min(size.1) - y,
    };
    let scale = 160. / area.w.max(area.h) as f32;
    let side = |v: u32| ((v as f32 * scale).round() as u32).max(8);
    let (w, h) = (side(area.w), side(area.h));
    let seen = sized(&to_picture(&cut(photo, area)), (w, h));
    let triangle = imageops::FilterType::Triangle;
    let mask = imageops::resize(&cut(&part.mask(size), area), w, h, triangle);
    let (w, h) = (w as usize, h as usize);
    let touched: Vec<bool> = mask.pixels().map(|p| p[0] >= 20).collect();
    let far = distance(&touched, w, h);

    // Each spot by its colour, the colour round it, and how rough it is.
    let (near, wide) = (blur(&seen, w, h, 3, 1.5), blur(&seen, w, h, 3, 5.));
    let grey: Vec<f32> = seen.pixels().map(|p| (p[0] + p[1] + p[2]) / 3.).collect();
    let rough: Vec<f32> = (grey.iter().zip(blur(&grey, w, h, 1, 1.5)))
        .map(|(g, b)| (g - b).powi(2))
        .collect();
    let rough = blur(&rough, w, h, 1, 2.);
    let spot = |i: usize| -> [f32; 7] {
        std::array::from_fn(|c| match c {
            0..3 => near[i * 3 + c],
            3..6 => wide[i * 3 + c - 3] * 0.7,
            _ => rough[i].max(0.).sqrt() * 2.,
        })
    };
    let outside: Vec<[f32; 7]> = (0..w * h).filter(|i| far[*i] > 2.).map(spot).collect();
    let inside: Vec<[f32; 7]> = (0..w * h)
        .filter(|i| mask.as_raw()[*i] > 127)
        .map(spot)
        .collect();
    let none = || GrayImage::new(size.0, size.1);
    if outside.is_empty() || inside.is_empty() {
        return Some(none());
    }
    let strange: Vec<bool> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let a = spot(i);
            let like = |b: &[f32; 7]| {
                let off: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
                off < STRANGE * STRANGE
            };
            mask.as_raw()[i] > 127 && !outside.iter().any(like)
        })
        .collect();
    let chosen: Vec<bool> = mask.iter().map(|m| *m > 127).collect();
    let cut = cut_off(&strange, &chosen, w, h);
    let of = |which: &dyn Fn(usize) -> bool| {
        (0..w * h).filter(|i| strange[*i] && which(*i)).count() as f32 / inside.len() as f32
    };
    let share = of(&|i| !cut[i]);
    log::info!(
        "[replace] {share:.2} of the selection is unlike what is round it, {:.2} cut off by its edge",
        of(&|i| cut[i])
    );
    if share <= SHARE {
        return None;
    }
    let mut kept = none();
    if cut.contains(&true) {
        // With a little round it: its own edge is not strange.
        let near = distance(&cut, w, h);
        let small = as_mask(w, h, |i| near[i] <= 3.);
        let full = imageops::resize(&small, area.w, area.h, triangle);
        for (x, y, p) in full.enumerate_pixels() {
            kept.put_pixel(area.x + x, area.y + y, Luma([(p[0] > 127) as u8 * 255]));
        }
    }
    Some(kept)
}

/// Which of the `strange` spots in the selection are a small thing of their
/// own that its edge runs through, and not a piece of something larger there.
fn cut_off(strange: &[bool], chosen: &[bool], w: usize, h: usize) -> Vec<bool> {
    /// A shoe across the grass was 13 from the rest, a strip between two
    /// people who were to go 3: left there, it became a third.
    const APART: f32 = 8.;
    let not: Vec<bool> = chosen.iter().map(|c| !c).collect();
    let (edge, near) = (distance(&not, w, h), distance(strange, w, h));
    let (labels, found) = mask_components(&as_mask(w, h, |i| near[i] <= 1.5 && chosen[i]), 127);
    let all = chosen.iter().filter(|c| **c).count().max(1) as f32;
    let share = |area: u32| area as f32 / all;
    let is = |id: u32| labels.iter().map(|l| *l == id).collect::<Vec<bool>>();
    let large: Vec<bool> = (labels.iter())
        .map(|l| found.iter().any(|c| c.id == *l && share(c.area) > 0.06))
        .collect();
    let from_large = distance(&large, w, h);
    let mut cut = vec![false; w * h];
    for c in found
        .iter()
        .filter(|c| (0.015..0.06).contains(&share(c.area)))
    {
        let own = is(c.id);
        let spots = || (0..w * h).filter(|i| own[*i]);
        let at_edge = spots().filter(|i| edge[*i] <= 2.).count() as f32;
        if at_edge > (c.area as f32).sqrt() * 2. && spots().all(|i| from_large[i] > APART) {
            spots().for_each(|i| cut[i] = true);
        }
    }
    cut
}

/// How many removed things' shadows are looked for: each takes as long as
/// removing them did.
const MOST_TRACED: usize = 2;

/// One connected part of a selection.
struct Selected {
    area: Area,
    count: usize,
    within: GrayImage,
    /// How wide it is where it is widest.
    thick: f32,
}

impl Selected {
    fn of(selection: &GrayImage) -> Vec<Selected> {
        let (labels, found) = mask_components(selection, 40);
        let width = selection.width();
        let one = |c: &MaskComponent| {
            let area = Area {
                x: c.min_x,
                y: c.min_y,
                w: c.max_x - c.min_x + 1,
                h: c.max_y - c.min_y + 1,
            };
            Selected {
                area,
                count: c.area as usize,
                within: GrayImage::from_fn(area.w, area.h, |x, y| {
                    let at = (area.y + y) as usize * width as usize + (area.x + x) as usize;
                    Luma([(labels[at] == c.id) as u8 * 255])
                }),
                thick: thickness(&labels, c.id, area, width),
            }
        };
        found.iter().filter(|c| c.area > 400).map(one).collect()
    }

    /// A wire, a stick or a speck of dust throws no shadow worth looking for.
    fn stands(&self, (w, h): (u32, u32)) -> bool {
        let photo = w.max(h) as f32;
        self.thick > photo * 0.012 && self.area.w.max(self.area.h) as f32 > photo * 0.04
    }

    fn mask(&self, (w, h): (u32, u32)) -> GrayImage {
        let mut whole = GrayImage::new(w, h);
        imageops::replace(
            &mut whole,
            &self.within,
            self.area.x as i64,
            self.area.y as i64,
        );
        whole
    }
}

/// Where a picture was laid over the photograph.
struct Laid {
    area: Area,
    cover: ImageBuffer<Luma<f32>, Vec<f32>>,
    /// How many of the photograph's pixels one of the picture's covers.
    stretch: f32,
    /// How far each pixel is of a thing that was asked for, and not of the
    /// ground, if there is one.
    thing: Option<ImageBuffer<Luma<f32>, Vec<f32>>>,
}

impl Laid {
    fn together(all: Vec<Laid>) -> Option<Laid> {
        let area = all.iter().map(|l| l.area).reduce(Area::around)?;
        let mut cover = ImageBuffer::new(area.w, area.h);
        let mut thing = all
            .iter()
            .any(|l| l.thing.is_some())
            .then(|| ImageBuffer::new(area.w, area.h));
        for l in &all {
            let (dx, dy) = (l.area.x - area.x, l.area.y - area.y);
            let put = |from: &ImageBuffer<Luma<f32>, Vec<f32>>,
                       to: &mut ImageBuffer<Luma<f32>, Vec<f32>>| {
                for (x, y, a) in from.enumerate_pixels() {
                    let at = to.get_pixel_mut(x + dx, y + dy);
                    at[0] = at[0].max(a[0]);
                }
            };
            put(&l.cover, &mut cover);
            if let (Some(from), Some(to)) = (&l.thing, &mut thing) {
                put(from, to);
            }
        }
        let stretch = all.iter().fold(0f32, |m, l| m.max(l.stretch));
        Some(Laid {
            area,
            cover,
            stretch,
            thing,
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

/// What came of asking for something new.
enum New<T> {
    Thing(T),
    /// Not a thing but what the ground or wall is made of: grass, snow.
    Ground,
    /// It was painted elsewhere, or not at all.
    Nothing,
}

/// Where two pictures of a scene (softened a little) differ. It is painted
/// again a pixel or two off, so only what lies outside the tones round about
/// counts.
fn changed(o: &[f32], g: &[f32], w: usize, h: usize) -> Vec<bool> {
    let ((lo, ho), (lg, hg)) = (range(o, w, h, 3), range(g, w, h, 3));
    (0..w * h)
        .map(|i| {
            (i * 3..i * 3 + 3).any(|c| {
                let out = (g[c] - ho[c])
                    .max(lo[c] - g[c])
                    .max(o[c] - hg[c])
                    .max(lg[c] - o[c]);
                out > 18. / 255.
            })
        })
        .collect()
}

fn as_mask(w: usize, h: usize, of: impl Fn(usize) -> bool) -> GrayImage {
    GrayImage::from_fn(w as u32, h as u32, |x, y| {
        Luma([of(y as usize * w + x as usize) as u8 * 255])
    })
}

/// Whether `dark` is `light` in shadow: less of every colour, by about as
/// much.
fn in_shadow(light: &[f32], dark: &[f32]) -> bool {
    let less: [f32; 3] = std::array::from_fn(|c| ((light[c] + 0.03) / (dark[c] + 0.03)).ln());
    let (least, most) = (
        less[0].min(less[1]).min(less[2]),
        less[0].max(less[1]).max(less[2]),
    );
    least > -0.02 && most - least < 0.35
}

/// Something new in the scene: how far each pixel is of the thing itself,
/// how far of its shadow on what was there before, and how far of ground
/// that is painted anew along with it.
struct Found {
    thing: Vec<f32>,
    shade: Vec<f32>,
    anew: Vec<f32>,
}

/// How much detail `painted` has round each pixel that `photo` doesn't, or
/// the other way round. A shadow only darkens what is there, and has none.
fn new_detail(photo: &[f32], painted: &[f32], w: usize, h: usize) -> Vec<f32> {
    let ratio: Vec<f32> = photo
        .iter()
        .zip(painted)
        .map(|(o, g)| ((g + 0.05) / (o + 0.05)).ln())
        .collect();
    let broad = blur(&ratio, w, h, 3, 5.);
    let fine: Vec<f32> = ratio
        .chunks_exact(3)
        .zip(broad.chunks_exact(3))
        .map(|(r, b)| (0..3).map(|c| (r[c] - b[c]).abs()).sum::<f32>() / 3.)
        .collect();
    blur(&fine, w, h, 1, 4.)
}

/// How much alike the details of both are round each pixel, from -1 to 1;
/// 0 where the photograph has none.
fn same_detail(photo: &[f32], painted: &[f32], w: usize, h: usize) -> Vec<f32> {
    let fine = |p: &[f32]| -> Vec<f32> {
        let light: Vec<f32> = p
            .chunks_exact(3)
            .map(|p| (p[0] + p[1] + p[2]) / 3.)
            .collect();
        let broad = blur(&light, w, h, 1, 5.);
        light.iter().zip(broad).map(|(l, b)| l - b).collect()
    };
    let (o, g) = (fine(photo), fine(painted));
    let times = |a: &[f32], b: &[f32]| {
        let all: Vec<f32> = a.iter().zip(b).map(|(a, b)| a * b).collect();
        blur(&all, w, h, 1, 5.)
    };
    let (both, own, other) = (times(&o, &g), times(&o, &o), times(&g, &g));
    (0..w * h)
        .map(|i| {
            if own[i].max(0.).sqrt() < 0.006 {
                0.
            } else {
                both[i] / (own[i] * other[i]).max(1e-10).sqrt()
            }
        })
        .collect()
}

/// Takes away what is less than twice `r` wide.
fn open(region: &mut [bool], w: usize, h: usize, r: f32) {
    let out: Vec<bool> = region.iter().map(|r| !r).collect();
    let kept: Vec<bool> = distance(&out, w, h).iter().map(|d| *d > r).collect();
    let back = distance(&kept, w, h);
    region
        .iter_mut()
        .zip(back)
        .for_each(|(c, d)| *c &= d <= r + 0.5);
}

/// What was asked for, and where.
#[derive(Clone, Copy)]
struct Asked {
    /// One thing, not ground of another kind.
    single: bool,
    /// Up in the open sky.
    sky: bool,
    /// How far it may go past the selection, as a share of its size.
    past: f32,
}

/// What of `painted` is new. `outline` is asked for the outline of the thing
/// in a part of it.
fn new_things(
    photo: &Picture,
    painted: &Picture,
    selection: &[bool],
    long: f32,
    Asked { single, sky, past }: Asked,
    outline: &mut dyn FnMut(Area) -> Option<GrayImage>,
) -> New<Found> {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let far = distance(selection, w, h);
    let selected = selection.iter().filter(|s| **s).count() as f32;
    let (o, g) = (blur(photo, w, h, 3, 1.2), blur(painted, w, h, 3, 1.2));
    let strong = changed(&o, &g, w, h);
    let wide = distance(&strong, w, h);
    let (labels, found) = mask_components(
        &as_mask(w, h, |i| wide[i] <= 4. && far[i] < long * past),
        127,
    );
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
        return New::Nothing;
    }
    // Up in the sky whatever hangs on it is of it too, on lines so thin that
    // they hardly differ: a paraglider's, with the pilot under them.
    let mut hangs = vec![false; w * h];
    if sky {
        let lines = fine_lines(&g, &strong, w, h);
        let part: Vec<bool> = (0..w * h).map(|i| strong[i] || lines[i] > 0.5).collect();
        let near = distance(&part, w, h);
        let joined = as_mask(w, h, |i| near[i] <= 3. && far[i] < long * past);
        let (joined, _) = mask_components(&joined, 127);
        let main = labels
            .iter()
            .position(|l| landed(*l as usize) && all[*l as usize] == largest);
        let main = main.map_or(0, |i| joined[i]);
        hangs = joined.iter().map(|j| *j > 0 && *j == main).collect();
    }
    let mut core: Vec<bool> = (0..w * h)
        .map(|i| {
            let l = labels[i] as usize;
            landed(l) && all[l] > largest * 0.08 || hangs[i] && wide[i] <= 2.
        })
        .collect();
    // Gaps closed, and what it encloses is part of it.
    close(&mut core, w, h, 3.);
    fill_holes(&mut core, w, h);
    // Ground of another kind (grass, snow) is painted right up to the line
    // and stops there. A thing touches it here and there.
    let inside = distance(&selection.iter().map(|s| !*s).collect::<Vec<_>>(), w, h);
    let (mut line, mut full) = (0, 0);
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        let within = x > 12 && y > 12 && x + 13 < w && y + 13 < h;
        if within && inside[i] >= 5. && inside[i] < 7. {
            line += 1;
            full += core[i] as usize;
        }
    }
    // One thing may fill all of it too, but then it has an outline.
    let filled = full as f32 >= line.max(1) as f32 * if single { 0.55 } else { 0.3 };
    if filled && !single {
        return New::Ground;
    }
    let fresh = new_detail(&o, &g, w, h);
    let usual = {
        let mut all: Vec<f32> = (0..w * h)
            .filter(|i| wide[*i] > 4.)
            .map(|i| fresh[i])
            .collect();
        all.sort_unstable_by(f32::total_cmp);
        all.get(all.len() / 2).copied().unwrap_or(0.)
    };
    let much = (usual * 3.).max(0.05);
    let same = same_detail(&o, &g, w, h);
    let lighter = |i: usize| (i * 3..i * 3 + 3).any(|c| g[c] > o[c] + 0.01);
    let shaded = |i: usize| {
        let (o, g) = (&o[i * 3..i * 3 + 3], &g[i * 3..i * 3 + 3]);
        // Out of the sun there is the light of the sky, which has little red
        // and most blue. The ground still shows in it.
        let less = |c: usize| ((o[c] + 0.03) / (g[c] + 0.03)).ln();
        let (red, green, blue) = (less(0), less(1), less(2));
        let blue_light =
            red > green - 0.05 && green > blue - 0.05 && blue > -0.02 && red - blue < 1.5;
        // Sand may have none to show; there a faint one is as smooth.
        let smooth = red < 0.6 && fresh[i] < much * 0.5;
        !sky && (in_shadow(o, g)
            || blue_light && (smooth || same[i] > 0.15 && fresh[i] < much * 1.5))
    };
    // Its shadow: fainter, near by, and joined to it.
    // Below it further off too: in water it is mirrored all the way down.
    let reach = distance(&core, w, h);
    let across = bounds(&core, w).map_or(0..0, |b| b.x as usize..(b.x + b.w) as usize);
    let mut under = vec![false; w * h];
    for i in w..w * h {
        under[i] = across.contains(&(i % w)) && (core[i - w] || under[i - w]);
    }
    let mut shade: Vec<f32> = apart(photo, painted, w, h, 3.)
        .iter()
        .enumerate()
        .map(|(i, d)| {
            // One thrown by a low sun is long.
            let more = if under[i] || shaded(i) {
                long * 0.5
            } else {
                0.
            };
            ((d * 255. - 4.) / 6.).clamp(0., 1.)
                * (1. - (reach[i] - long * 0.2 - more) / (long * 0.12)).clamp(0., 1.)
                * (1. - (far[i] - long * 0.25 - more) / (long * 0.1)).clamp(0., 1.)
        })
        .collect();
    let (labels, _) = mask_components(&as_mask(w, h, |i| core[i] || shade[i] > 0.15), 127);
    let keep_joined_to = |thing: &[bool], shade: &mut [f32]| {
        let joined: std::collections::HashSet<u32> = labels
            .iter()
            .zip(thing)
            .filter(|(_, c)| **c)
            .map(|(l, _)| *l)
            .collect();
        for (s, l) in shade.iter_mut().zip(&labels) {
            if *l == 0 || !joined.contains(l) {
                *s = 0.;
            }
        }
    };
    // What differs is not the whole of it: where a thing looks like what was
    // behind it (a pale sail before a cloud) the scene showed through. And
    // it is more than it: the ground close by, painted over smoother. So it
    // is cut out along its own outline, where that can be found.
    let own: Vec<bool> = (0..w * h)
        .map(|i| core[i] && strong[i] && !shaded(i))
        .collect();
    // Specks of its shadow are in there too, some of them far off.
    let body = {
        let mut body = own.clone();
        open(&mut body, w, h, 3.);
        let (labels, _) = mask_components(&as_mask(w, h, |i| body[i]), 127);
        let size = sizes(&labels);
        let largest = size.iter().copied().fold(0., f32::max);
        for (b, l) in body.iter_mut().zip(&labels) {
            *b &= size[*l as usize] > largest * 0.05;
        }
        if body.contains(&true) {
            body
        } else {
            own.clone()
        }
    };
    let mut outlined_in = |area: Area, of: &[bool]| {
        let found: Vec<bool> = outline(area)?.pixels().map(|p| p[0] > 127).collect();
        fits(&found, of, area, w).then_some(found)
    };
    let mut thing = core.clone();
    let mut cut_out = false;
    if let Some(mut outlined) = bounds(&body, w).and_then(|area| outlined_in(area, &body)) {
        // Grey wings before a grey sky look like a shadow, and only the body
        // was asked about. Unlike one, they have details of their own.
        let seen = bounds(&body, w).zip(bounds(&core, w));
        let wider = seen.filter(|(a, b)| b.w * b.h > a.w * a.h * 5 / 4);
        if let Some(whole) = wider.and_then(|(_, area)| outlined_in(area, &core)) {
            let count = |of: &dyn Fn(usize) -> bool| (0..w * h).filter(|i| of(*i)).count();
            let more = count(&|i| whole[i] && !outlined[i]);
            let detailed = count(&|i| whole[i] && !outlined[i] && fresh[i] > much * 0.6);
            let kept = count(&|i| whole[i] && outlined[i]);
            if detailed * 2 > more && kept * 100 > count(&|i| outlined[i]) * 85 {
                outlined = whole;
            }
        }
        let near = distance(&outlined, w, h);
        // What is new beside it is of it as well, a rope or a twig. A plank
        // or a line on the road painted a little lighter is not.
        let (labels, _) = mask_components(&as_mask(w, h, |i| own[i] && near[i] > 1.5), 127);
        let (size, mut ground) = (sizes(&labels), vec![0f32; labels.len() + 1]);
        for (i, l) in labels.iter().enumerate() {
            ground[*l as usize] += (same[i] > 0.3) as u8 as f32;
        }
        // Nor is a dark speck at the rim of its shadow.
        let mut shadow: Vec<bool> = (0..w * h).map(|i| core[i] && shaded(i)).collect();
        open(&mut shadow, w, h, 3.);
        let by_shadow = distance(&shadow, w, h);
        let mut rim = vec![0f32; size.len()];
        for (i, l) in labels.iter().enumerate() {
            rim[*l as usize] += (by_shadow[i] < 5. && !lighter(i)) as u8 as f32;
        }
        let beside = |i: usize| {
            let l = labels[i] as usize;
            l > 0 && ground[l] < size[l] * 0.5 && rim[l] < size[l] * 0.6
        };
        thing = (0..w * h).map(|i| near[i] <= 1.5 || beside(i)).collect();
        close(&mut thing, w, h, 1.5);
        fill_holes(&mut thing, w, h);
        log::info!("[replace] cut out along its outline");
        cut_out = true;
    }
    if filled && !cut_out {
        return New::Ground;
    }
    for (i, s) in shade.iter_mut().enumerate() {
        *s = if core[i] && (thing[i] || shaded(i) || !own[i]) {
            1.
        } else if own[i] {
            !lighter(i) as u8 as f32
        } else {
            *s
        };
    }
    // A balloon is given one too, hanging in the sky below it.
    keep_joined_to(&thing, &mut shade);
    // Its outline may leave a part of it out for being as dark as the ground,
    // and grass came through the side of a basket. Such a notch has the thing
    // on most sides, where a shadow has it on one, and the ground's own
    // details, still to be seen in a shadow, are not in it.
    let mut notches = thing.clone();
    let width = thing.iter().filter(|t| **t).count() as f32;
    close(&mut notches, w, h, width.sqrt() * 0.12);
    for (i, n) in notches.iter_mut().enumerate() {
        *n &= core[i] && !thing[i];
    }
    open(&mut notches, w, h, 2.);
    let (labels, _) = mask_components(&as_mask(w, h, |i| notches[i]), 127);
    // Of each: pixels, those unlike the ground, its sides, those by the thing.
    let mut each = vec![[0f32; 4]; labels.len() + 1];
    for y in 4..h.saturating_sub(4) {
        for x in 4..w.saturating_sub(4) {
            let i = y * w + x;
            if !notches[i] {
                continue;
            }
            let other = same[i] != 0. && same[i] < 0.3 && fresh[i] > much * 0.5;
            let of = &mut each[labels[i] as usize];
            of[0] += 1.;
            of[1] += other as u8 as f32;
            for next in [i - 4, i + 4, i - 4 * w, i + 4 * w] {
                if !notches[next] {
                    of[2] += 1.;
                    of[3] += thing[next] as u8 as f32;
                }
            }
        }
    }
    for i in (0..w * h).filter(|i| notches[*i]) {
        let [all, other, sides, by_it] = each[labels[i] as usize];
        thing[i] |= other > all * 0.4 && by_it > sides * 0.6;
    }
    // Ground seen through it (between twigs, in a wheel) is the photograph's
    // where its own details are still there.
    let mut seen: Vec<bool> = (0..w * h)
        .map(|i| thing[i] && same[i] > 0.6 && fresh[i] < much)
        .collect();
    open(&mut seen, w, h, 3.);
    // A speck of it is chance: foam that a white breast happens to resemble.
    let least = thing.iter().filter(|t| **t).count() as f32 * 0.01;
    let (labels, _) = mask_components(&as_mask(w, h, |i| seen[i]), 127);
    let size = sizes(&labels);
    for (s, l) in seen.iter_mut().zip(&labels) {
        *s &= size[*l as usize] > least;
    }
    for i in (0..w * h).filter(|i| seen[*i]) {
        thing[i] = false;
        // A shadow under a blue sky is bluer, but no part of it lighter.
        if lighter(i) {
            shade[i] = 0.;
        }
    }
    // And where it stands the ground may have been painted anew (a rock made
    // larger, water with its reflection): no shadow on what was there.
    let mut anew: Vec<bool> = (0..w * h)
        .map(|i| !thing[i] && !seen[i] && shade[i] > 0.3 && fresh[i] > much && same[i] < 0.6)
        .collect();
    open(&mut anew, w, h, 5.);
    let anew: Vec<f32> = anew.iter().map(|a| *a as u8 as f32).collect();
    let thing: Vec<f32> = thing.iter().map(|c| *c as u8 as f32).collect();
    New::Thing(Found {
        thing: blur(&thing, w, h, 1, 1.5),
        shade: blur(&shade, w, h, 1, 2.5),
        anew: blur(&anew, w, h, 1, 3.),
    })
}

/// How each pixel of a painted sky differs from the calm sky round it, and by
/// how much that varies itself, apart from the `strong` changes.
fn off_the_sky(painted: &[f32], strong: &[bool], w: usize, h: usize) -> (Vec<[f32; 3]>, f32) {
    let near = distance(strong, w, h);
    let sky: Vec<f32> = near.iter().map(|d| (*d > 4.) as u8 as f32).collect();
    let seen: Vec<f32> = (0..w * h * 3).map(|i| painted[i] * sky[i / 3]).collect();
    let (sum, share) = (blur(&seen, w, h, 3, 6.), blur(&sky, w, h, 1, 6.));
    let apart: Vec<[f32; 3]> = (0..w * h)
        .map(|i| {
            if share[i] < 0.02 {
                return [0.; 3];
            }
            std::array::from_fn(|c| painted[i * 3 + c] - sum[i * 3 + c] / share[i])
        })
        .collect();
    let calm = (0..w * h).filter(|i| near[*i] > 4.);
    let mut calm: Vec<f32> = calm.map(|i| most_of(apart[i])).collect();
    calm.sort_unstable_by(f32::total_cmp);
    let usual = calm.get(calm.len() / 2).copied().unwrap_or(0.);
    (apart, usual)
}

fn most_of(off: [f32; 3]) -> f32 {
    off.iter().fold(0., |m, v| m.max(v.abs()))
}

/// How far each pixel of a painted sky is on a thin line across it that is
/// plain to see.
fn fine_lines(painted: &[f32], strong: &[bool], w: usize, h: usize) -> Vec<f32> {
    let (apart, usual) = off_the_sky(painted, strong, w, h);
    let least = (usual * 4.).max(0.012);
    (apart.iter())
        .map(|a| ((most_of(*a) - least) / least).clamp(0., 1.))
        .collect()
}

/// Which pixels lie between those of `part`: the shape of a band round it.
fn between(part: &[bool], w: usize, h: usize) -> Vec<bool> {
    let ends = (0..h).flat_map(|y| {
        let row = &part[y * w..(y + 1) * w];
        let first = row.iter().position(|p| *p);
        let last = row.iter().rposition(|p| *p);
        [first, last]
            .into_iter()
            .flatten()
            .map(move |x| (x as f32, y as f32))
    });
    let ends: Vec<(f32, f32)> = ends.collect();
    // The leftmost and the rightmost of each row, with no dents.
    let side = |right: f32| {
        let mut band: Vec<(f32, f32)> = Vec::new();
        for p in &ends {
            while let [.., a, b] = band[..] {
                let turn = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
                if turn * right > 0. {
                    break;
                }
                band.pop();
            }
            match band.last_mut() {
                Some(l) if l.1 == p.1 => {
                    l.0 = if right > 0. {
                        l.0.max(p.0)
                    } else {
                        l.0.min(p.0)
                    }
                }
                _ => band.push(*p),
            }
        }
        move |y: f32| {
            let n = band.partition_point(|p| p.1 < y);
            let b = band.get(n)?;
            let a = band[n.saturating_sub(1)];
            let t = if b.1 > a.1 {
                (y - a.1) / (b.1 - a.1)
            } else {
                1.
            };
            (y >= band[0].1).then_some(a.0 + (b.0 - a.0) * t)
        }
    };
    let (left, right) = (side(-1.), side(1.));
    (0..h)
        .flat_map(|y| {
            let ends = left(y as f32).zip(right(y as f32));
            (0..w).map(move |x| ends.is_some_and(|(a, b)| x as f32 >= a && x as f32 <= b))
        })
        .collect()
}

/// Lays the lines between the parts of a `thing` up in the sky on `cover`,
/// as strong as they were painted: a paraglider's are little more than the
/// grain of the sky they are seen against.
fn keep_lines(photo: &Picture, painted: &mut Picture, thing: &[f32], cover: &mut [f32]) {
    const FULL: f32 = 0.08;
    let (w, h) = (painted.width() as usize, painted.height() as usize);
    let strong: Vec<bool> = thing.iter().map(|t| *t > 0.05).collect();
    let (apart, usual) = off_the_sky(painted, &strong, w, h);
    let least = (usual * 2.).max(0.006);
    let within = between(&strong, w, h);
    let seen = as_mask(w, h, |i| {
        within[i] && !strong[i] && most_of(apart[i]) > least
    });
    // Grain is in specks, and a line is not.
    let (labels, _) = mask_components(&seen, 127);
    let size = sizes(&labels);
    let long = (w.max(h) / 25) as f32;
    let (photo, painted): (&[f32], &mut [f32]) = (photo.as_raw(), &mut *painted);
    for i in 0..w * h {
        if labels[i] == 0 || size[labels[i] as usize] < long {
            continue;
        }
        let a = (most_of(apart[i]) / FULL).min(1.) * (1. - cover[i]);
        let all = a + cover[i];
        for c in 0..3 {
            let line = photo[i * 3 + c] + apart[i][c] * (1. - cover[i]) / a.max(1e-6);
            let at = &mut painted[i * 3 + c];
            *at = ((line * a + *at * cover[i]) / all.max(1e-6)).clamp(0., 1.);
        }
        cover[i] = all;
    }
}

/// How many pixels each of the labels has.
fn sizes(labels: &[u32]) -> Vec<f32> {
    let mut size = vec![0f32; labels.iter().max().map_or(0, |l| *l as usize) + 1];
    labels.iter().for_each(|l| size[*l as usize] += 1.);
    size
}

/// Closes gaps up to twice `r` wide.
fn close(region: &mut [bool], w: usize, h: usize, r: f32) {
    let out: Vec<bool> = distance(region, w, h).iter().map(|d| *d > r).collect();
    let back = distance(&out, w, h);
    region.iter_mut().zip(back).for_each(|(c, d)| *c |= d > r);
}

/// Adds what the region encloses.
fn fill_holes(region: &mut [bool], w: usize, h: usize) {
    let (labels, found) = mask_components(&as_mask(w, h, |i| !region[i]), 127);
    let open: std::collections::HashSet<u32> = found
        .iter()
        .filter(|c| {
            c.min_x == 0 || c.min_y == 0 || c.max_x as usize == w - 1 || c.max_y as usize == h - 1
        })
        .map(|c| c.id)
        .collect();
    for (r, l) in region.iter_mut().zip(&labels) {
        *r |= !open.contains(l);
    }
}

/// The box round a region.
fn bounds(region: &[bool], w: usize) -> Option<Area> {
    let spots = region.iter().enumerate().filter(|(_, r)| **r);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, _) in spots {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    (x0 <= x1).then(|| Area {
        x: x0 as u32,
        y: y0 as u32,
        w: (x1 - x0 + 1) as u32,
        h: (y1 - y0 + 1) as u32,
    })
}

/// Whether an outline `found` in `area` is of what is new there, `own`, and
/// not of something else.
fn fits(found: &[bool], own: &[bool], area: Area, w: usize) -> bool {
    let slack = (area.w.max(area.h) / 16) as usize;
    let (x0, y0) = (area.x as usize, area.y as usize);
    let (x1, y1) = (x0 + area.w as usize, y0 + area.h as usize);
    let (mut all, mut inside, mut both, mut new) = (0f32, 0f32, 0f32, 0f32);
    for (i, (f, o)) in found.iter().zip(own).enumerate() {
        let (x, y) = (i % w, i / w);
        let near = x + slack >= x0 && x < x1 + slack && y + slack >= y0 && y < y1 + slack;
        all += *f as u8 as f32;
        inside += (*f && near) as u8 as f32;
        both += (*f && *o) as u8 as f32;
        new += *o as u8 as f32;
    }
    inside > all * 0.9 && both > new * 0.4
}

/// On which sides of `area`, as it is shown, the photograph goes on: left,
/// top, right and bottom.
fn open_sides(area: Area, size: (u32, u32), turn: Turn) -> (bool, bool, bool, bool) {
    let open = turn.show(GrayImage::from_fn(3, 3, |x, y| {
        let ends = (x == 0 && area.x == 0)
            || (y == 0 && area.y == 0)
            || (x == 2 && area.x + area.w == size.0)
            || (y == 2 && area.y + area.h == size.1);
        Luma([!ends as u8])
    }));
    let open = |x, y| open.get_pixel(x, y)[0] > 0;
    (open(0, 1), open(1, 0), open(2, 1), open(1, 2))
}

/// How far each pixel is from where the view ends though the photograph goes
/// on: 0 there, 1 from a little way in.
fn from_the_end(
    w: usize,
    h: usize,
    (left, top, right, bottom): (bool, bool, bool, bool),
) -> impl Fn(usize) -> f32 {
    let fade = w.max(h) as f32 * 0.08;
    move |i| {
        let (x, y) = (i % w, i / w);
        [(left, x), (top, y), (right, w - 1 - x), (bottom, h - 1 - y)]
            .into_iter()
            .filter(|(open, _)| *open)
            .map(|(_, d)| (d as f32 / fade).min(1.))
            .fold(1., f32::min)
    }
}

/// Whether more than `least` pixels of something new are where the view ends
/// though the photograph goes on.
fn runs_out(
    thing: &[f32],
    w: usize,
    h: usize,
    sides: (bool, bool, bool, bool),
    least: usize,
) -> bool {
    // Its outline may stop a little short of it.
    let along = |on: bool, n: usize, at: &dyn Fn(usize, usize) -> usize| {
        on && (2..9).any(|d| (0..n).filter(|i| thing[at(*i, d)] > 0.5).count() > least)
    };
    along(sides.0, h, &|y, d| y * w + d)
        || along(sides.1, w, &|x, d| d * w + x)
        || along(sides.2, h, &|y, d| y * w + w - 1 - d)
        || along(sides.3, w, &|x, d| (h - 1 - d) * w + x)
}

/// Throws the shadow of something new on the photograph itself, which keeps
/// its own texture. In haze it is no blacker than the darkest there.
fn relight(
    done: &mut Filled,
    area: Area,
    turn: Turn,
    photo: &Picture,
    painted: &Picture,
    found: &Found,
    tones: Extremes,
) {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let known: Vec<f32> = found
        .thing
        .iter()
        .map(|t| (*t < 0.02) as u8 as f32)
        .collect();
    let round = blur(&known, w, h, 1, 2.);
    let soft = |p: &Picture| {
        let only: Vec<f32> = p
            .iter()
            .enumerate()
            .map(|(i, v)| v * known[i / 3])
            .collect();
        blur(&only, w, h, 3, 2.)
    };
    let (before, after) = (soft(photo), soft(painted));
    // Darker is a share of the light; lighter (a glint) is added.
    let mut share = Picture::from_pixel(w as u32, h as u32, Rgb([1.; 3]));
    let mut more = Picture::new(w as u32, h as u32);
    // It fades out where the view ends, unless the photograph does too.
    let inside = from_the_end(w, h, open_sides(area, done.photo.dimensions(), turn));
    for (i, (s, m)) in share.pixels_mut().zip(more.pixels_mut()).enumerate() {
        let part = found.shade[i] * (round[i] * 20.).min(1.) * inside(i);
        if part <= 0. {
            continue;
        }
        let at = |of: &[f32]| -> [f32; 3] { std::array::from_fn(|c| of[i * 3 + c] / round[i]) };
        let (was, is) = (at(&before), at(&after));
        let light = |p: [f32; 3]| (p[0] + p[1] + p[2]) / 3.;
        let least = light(tones.black).min(light(was));
        let back = ((least - light(is)) / (light(was) - light(is)).max(0.01)).clamp(0., 1.);
        for c in 0..3 {
            let (b, a) = (was[c], is[c] + (was[c] - is[c]) * back);
            if a < b {
                s[c] = 1. + ((a + 0.01) / (b + 0.01) - 1.) * part;
            } else {
                m[c] = (a - b) * part;
            }
        }
    }
    let full = turn.show(GrayImage::new(area.w, area.h)).dimensions();
    let whole = |p: &Picture| {
        turn.store(imageops::resize(
            p,
            full.0,
            full.1,
            imageops::FilterType::Triangle,
        ))
    };
    let (share, more) = (whole(&share), whole(&more));
    for ((x, y, s), m) in share.enumerate_pixels().zip(more.pixels()) {
        let off = |c: usize| (1. - s[c]).max(m[c]);
        if off(0).max(off(1)).max(off(2)) < 1. / 512. {
            continue;
        }
        let (x, y) = (area.x + x, area.y + y);
        let at = done.photo.get_pixel_mut(x, y);
        for c in 0..3 {
            let v = at[c] as f32 * s[c] + m[c] * 65535.;
            at[c] = v.round().clamp(0., 65535.) as u16;
        }
        done.changed.put_pixel(x, y, Luma([255]));
    }
}

/// A part of the photograph as the model saw it, with a selection outlined
/// in red, and what it painted when asked about that.
struct Seen {
    full: (u32, u32),
    photo: Picture,
    painted: Picture,
    selection: Vec<bool>,
    /// The longer side of the selection.
    long: f32,
}

/// How the model is asked about an outlined part of the photograph.
#[derive(Clone, Copy)]
struct How<'a> {
    pixels: f64,
    steps: &'a [f32],
    large: bool,
    /// The outline's sides as a share of the selection's.
    outline: f32,
}

/// Asks about the selection `own` in `area`; `prompt` is given how many times
/// as long as wide its outline is. `None` if the outline was left in.
#[allow(clippy::too_many_arguments)]
fn ask_about(
    done: &Filled,
    area: Area,
    own: &GrayImage,
    prompt: &dyn Fn(f32) -> String,
    how: How,
    seed: u64,
    turn: Turn,
    painter: &mut dyn Painter,
    progress: &mut dyn FnMut(f32),
) -> Result<Option<Seen>> {
    const RED: Rgb<u8> = Rgb([255, 0, 0]);
    let shown = turn.show(cut(&done.photo, area));
    let full = shown.dimensions();
    let (w, h) = canvas_of(full.0, full.1, how.pixels);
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
    let sides = ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32);
    let long = sides.0.max(sides.1) / sides.0.min(sides.1);
    let thick = (5. * (how.pixels / CANVAS).sqrt()).round() as u32;
    let less = |side: f32| (side * (1. - how.outline) / 2.) as u32;
    let (left, right) = (x0 + less(sides.0), x1 - less(sides.0));
    let (top, bottom) = (y0 + less(sides.1), y1 - less(sides.1));
    let on_line = |x: u32, y: u32| {
        let near = x < left + thick || x + thick > right || y < top + thick || y + thick > bottom;
        x >= left && x <= right && y >= top && y <= bottom && near
    };
    let mut outlined = to_eight(&photo);
    for (x, y, p) in outlined.enumerate_pixels_mut() {
        if on_line(x, y) {
            *p = RED;
        }
    }
    let ask = Ask {
        size: (w, h),
        prompt: Some(prompt(long)),
        references: vec![(outlined, 1.)],
        steps: how.steps.to_vec(),
        seed,
        large: how.large,
    };
    let painted = painter.paint(&ask, &mut |s, of| progress(s as f32 / of.max(1) as f32))?;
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
    Ok(Some(Seen {
        full,
        photo,
        painted,
        selection,
        long: (x1 - x0).max(y1 - y0) as f32,
    }))
}

/// Lays `painted` over `area` as far as `cover` says, and tells where.
fn lay_seen(
    done: &mut Filled,
    area: Area,
    turn: Turn,
    seen: &Seen,
    painted: &Picture,
    cover: Vec<f32>,
) -> Laid {
    let (w, h) = painted.dimensions();
    let cover = ImageBuffer::<Luma<f32>, _>::from_raw(w, h, cover).expect("same size");
    let (fw, fh) = seen.full;
    let cover = turn.store(imageops::resize(
        &cover,
        fw,
        fh,
        imageops::FilterType::CatmullRom,
    ));
    lay(done, area, &turn.store(sized(painted, seen.full)), &cover);
    Laid {
        area,
        cover,
        stretch: fw as f32 / w as f32,
        thing: None,
    }
}

/// Takes away the shadow or reflection that what was removed from `own` left
/// on the ground.
fn remove_traces(
    done: &mut Filled,
    selected: Area,
    own: &GrayImage,
    seed: u64,
    turn: Turn,
    painter: &mut dyn Painter,
    progress: &mut dyn FnMut(f32),
) -> Result<Option<Laid>> {
    let size = done.photo.dimensions();
    let more = selected.w.max(selected.h) / 4;
    let (x, y) = (
        selected.x.saturating_sub(more),
        selected.y.saturating_sub(more),
    );
    let area = near_view(
        Area {
            x,
            y,
            w: (selected.x + selected.w + more).min(size.0) - x,
            h: (selected.y + selected.h + more).min(size.1) - y,
        },
        size,
    );
    let prompt = |_| TRACE_PROMPT.to_string();
    let mut look = |(pixels, steps): (f64, &[f32]), least: f32, from: f32, to: f32| {
        let mut told = |at: f32| progress(from + (to - from) * at);
        let how = How {
            pixels,
            steps,
            large: false,
            outline: 1.,
        };
        let seen = ask_about(
            done, area, own, &prompt, how, seed, turn, painter, &mut told,
        )?;
        Ok::<_, anyhow::Error>(seen.map(|mut seen| {
            let found = traces(&mut seen, least);
            (seen, found)
        }))
    };
    // Most leave nothing, which a glance tells.
    let Some((_, glanced)) = look((GLANCE, &GLANCE_STEPS), 0.4, 0., 0.2)? else {
        return Ok(None);
    };
    if !glanced.pixels().any(|p| p[0] > 0) {
        return Ok(None);
    }
    let Some((seen, found)) = look((CANVAS, &REPLACE_STEPS), 0.8, 0.2, 1.)? else {
        return Ok(None);
    };
    // Nothing is changed on the word of one look alone: painting the scene
    // again, the model also makes this or that a little lighter.
    let (w, h) = found.dimensions();
    let glanced = imageops::resize(&glanced, w, h, imageops::FilterType::Triangle);
    let (labels, all) = mask_components(&found, 127);
    let mut both = vec![0u64; all.iter().map(|c| c.id as usize).max().unwrap_or(0) + 1];
    for (l, g) in labels.iter().zip(glanced.pixels()) {
        both[*l as usize] += (g[0] > 127) as u64;
    }
    let sure: Vec<bool> = {
        let sure = |c: &&MaskComponent| both[c.id as usize] * 10 > c.area as u64 * 3;
        let ids: Vec<u32> = all.iter().filter(sure).map(|c| c.id).collect();
        labels.iter().map(|l| ids.contains(l)).collect()
    };
    if !sure.contains(&true) {
        return Ok(None);
    }
    let (w, h) = (w as usize, h as usize);
    let reach = distance(&sure, w, h);
    let cover: Vec<f32> = reach.iter().map(|d| (*d <= 6.) as u8 as f32).collect();
    let cover = blur(&cover, w, h, 1, 3.);
    log::info!("[replace] took a shadow or reflection along");
    Ok(Some(lay_seen(
        done,
        area,
        turn,
        &seen,
        &seen.painted,
        cover,
    )))
}

/// Brings what was painted to the photograph's tones, and finds where it is
/// without a shadow or reflection that the photograph still has: lighter,
/// close to the selection and not much larger or smaller than it.
/// It must be darker than the ground round it by `least` of that ground's own
/// unevenness.
fn traces(seen: &mut Seen, least: f32) -> GrayImage {
    let (w, h) = (seen.photo.width() as usize, seen.photo.height() as usize);
    // Broad, for a reflection may be faint and broken by ripples.
    let broad = 4. * ((w * h) as f64 / CANVAS).sqrt() as f32;
    // What came out lighter is not to be taken for the model's own tones.
    let diff: Vec<f32> = (seen.photo.iter().zip(seen.painted.iter()))
        .map(|(o, g)| o - g)
        .collect();
    let usual = usual_difference(&diff, &vec![f32::MAX; w * h]);
    let off: Vec<f32> = diff.iter().zip(&usual).map(|(d, u)| u - d).collect();
    let lighter: Vec<bool> = blur(&off, w, h, 3, broad)
        .chunks(3)
        .map(|d| d[0] + d[1] + d[2] > 6. / 255.)
        .collect();
    let hidden = distance(&lighter, w, h);
    match_tones(&seen.photo, &mut seen.painted, &hidden, true);

    let far = distance(&seen.selection, w, h);
    let selected = seen.selection.iter().filter(|s| **s).count() as f32;
    let off: Vec<f32> = (seen.painted.iter().zip(seen.photo.iter()))
        .map(|(g, o)| g - o)
        .collect();
    let more: Vec<f32> = blur(&off, w, h, 3, broad)
        .chunks(3)
        .map(|d| d[0] + d[1] + d[2])
        .collect();
    let (labels, found) = mask_components(&as_mask(w, h, |i| more[i] > 12. / 255.), 127);
    let most = found.iter().map(|c| c.id as usize).max().unwrap_or(0) + 1;
    let (mut near, mut peak) = (vec![f32::MAX; most], vec![0f32; most]);
    for (i, l) in labels.iter().enumerate() {
        near[*l as usize] = near[*l as usize].min(far[i]);
        peak[*l as usize] = peak[*l as usize].max(more[i]);
    }
    let fits = |size: f32, near: f32| {
        near < seen.long * 0.35 && size > selected * 0.02 && size < selected * 1.5
    };
    let mut all = vec![false; w * h];
    for c in &found {
        let id = c.id as usize;
        if !fits(c.area as f32, near[id]) || peak[id] <= 45. / 255. {
            continue;
        }
        let part: Vec<bool> = labels.iter().map(|l| *l == c.id).collect();
        if stood_out(seen, &part, broad, least) {
            all.iter_mut().zip(&part).for_each(|(a, p)| *a |= p);
            continue;
        }
        // A shadow may hang together with rock beside it that was painted a
        // little lighter too, and be no darker than the ground with that
        // counted in. What changed most is looked at by itself.
        let core = as_mask(w, h, |i| part[i] && more[i] > peak[id] * 0.4);
        let (labels, cores) = mask_components(&core, 127);
        for core in &cores {
            let own: Vec<bool> = labels.iter().map(|l| *l == core.id).collect();
            let close = (far.iter().zip(&own).filter(|(_, o)| **o)).map(|(f, _)| *f);
            if !fits(core.area as f32, close.fold(f32::MAX, f32::min)) {
                continue;
            }
            // With its soft edge.
            let edge = distance(&own, w, h);
            let own: Vec<bool> = (0..w * h)
                .map(|i| part[i] && edge[i] <= broad * 2.)
                .collect();
            if stood_out(seen, &own, broad, least) {
                all.iter_mut().zip(&own).for_each(|(a, p)| *a |= p);
            }
        }
    }
    as_mask(w, h, |i| all[i])
}

/// Whether `part` was darker than the ground round it, and is like that ground
/// as painted. A shadow is; a rock, a window or a stretch of
/// sky that the model merely painted a little lighter is not.
fn stood_out(seen: &Seen, part: &[bool], broad: f32, least: f32) -> bool {
    let (w, h) = (seen.photo.width() as usize, seen.photo.height() as usize);
    let size = part.iter().filter(|p| **p).count() as f32;
    let selected = part.iter().zip(&seen.selection);
    if selected.filter(|(p, s)| **p && **s).count() as f32 > size * 0.5 {
        // What was just painted there is no shadow left behind.
        return false;
    }
    let light = |picture: &Picture| -> Vec<f32> {
        blur(picture, w, h, 3, broad)
            .chunks(3)
            .map(|p| p[0] + p[1] + p[2])
            .collect()
    };
    let (photo, painted) = (light(&seen.photo), light(&seen.painted));
    let far = distance(part, w, h);
    let round = broad..broad + (size.sqrt() * 0.25).max(broad * 2.);
    let ground: Vec<f32> = (0..w * h)
        .filter(|i| !part[*i] && round.contains(&far[*i]))
        .map(|i| photo[i])
        .collect();
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let within = |v: &[f32]| {
        let own = v.iter().zip(part).filter(|(_, p)| **p);
        own.map(|(v, _)| *v).sum::<f32>() / size
    };
    let level = mean(&ground);
    let spread = mean(
        &ground
            .iter()
            .map(|v| (v - level).powi(2))
            .collect::<Vec<_>>(),
    )
    .sqrt();
    let darker = level - within(&photo);
    let lifted = within(&painted) - within(&photo);
    darker > 0. && darker > spread * least && lifted > darker * 0.5
}

/// Adds `wish` to the scene where `own` is selected, if it is a thing and
/// the model puts it there. Otherwise nothing is changed. `wide` leaves it
/// more room round the selection.
#[allow(clippy::too_many_arguments)]
fn add(
    done: &mut Filled,
    selected: Area,
    own: &GrayImage,
    wish: &str,
    tones: Extremes,
    seed: u64,
    turn: Turn,
    wide: bool,
    painter: &mut dyn Painter,
    progress: &mut dyn FnMut(f32),
) -> Result<New<Laid>> {
    let started = Instant::now();
    let size = done.photo.dimensions();
    let area = if wide {
        let more = selected.w.max(selected.h) / 2;
        let (x, y) = (
            selected.x.saturating_sub(more),
            selected.y.saturating_sub(more),
        );
        let (w, h) = (
            (selected.x + selected.w + more).min(size.0) - x,
            (selected.y + selected.h + more).min(size.1) - y,
        );
        near_view(Area { x, y, w, h }, size)
    } else {
        near_view(selected, size)
    };
    let sky = in_the_sky(&done.photo, own, turn);
    let large = painter.large();
    let prompt = |long| add_prompt(wish, long, sky, large);
    let how = How {
        pixels: CANVAS,
        steps: &REPLACE_STEPS,
        large,
        // What ran out of the view was larger than its outline, and the larger
        // model makes it so again: a cone came out over a metre tall.
        outline: if large && wide { 0.75 } else { 1. },
    };
    let seen = ask_about(done, area, own, &prompt, how, seed, turn, painter, progress)?;
    let Some(mut seen) = seen else {
        return Ok(New::Nothing);
    };
    let all = vec![f32::MAX; seen.selection.len()];
    let plain = seen.painted.clone();
    match_tones_of(&seen.photo, &mut seen.painted, &all, true, true);
    let eight = to_eight(&seen.painted);
    let mut found = match new_things(
        &seen.photo,
        &seen.painted,
        &seen.selection,
        seen.long,
        Asked {
            single: one_of(wish).starts_with("one single "),
            sky,
            past: if wide { 0.7 } else { 0.3 },
        },
        &mut |within| painter.outline(&eight, within),
    ) {
        New::Thing(found) => found,
        New::Ground => return Ok(New::Ground),
        New::Nothing => return Ok(New::Nothing),
    };
    if sky {
        found.shade.fill(0.);
    }
    let (w, h) = (plain.width() as usize, plain.height() as usize);
    let sides = open_sides(area, size, turn);
    let all_new: Vec<f32> = (found.thing.iter().zip(&found.anew))
        .map(|(t, a)| t.max(*a))
        .collect();
    // The tip of a long shadow may fade out there, a broad one looks cut.
    let broad = w.max(h) / 10;
    let cut_off =
        !wide && (runs_out(&all_new, w, h, sides, 5) || runs_out(&found.shade, w, h, sides, broad));
    if cut_off {
        // A tail longer than was allowed for would end in a straight cut.
        log::info!("[replace] it runs out of the view: shown more of the photograph");
        let more = add(
            done, selected, own, wish, tones, seed, turn, true, painter, progress,
        )?;
        if let New::Thing(laid) = more {
            return Ok(New::Thing(laid));
        }
    } else if wide {
        // With more room it may grow all over what was not selected.
        let within: f32 = (all_new.iter().zip(&seen.selection))
            .map(|(n, s)| if *s { *n } else { 0. })
            .sum();
        if within < all_new.iter().sum::<f32>() * 0.55 {
            log::info!("[replace] too much of it is outside the selection");
            return Ok(New::Nothing);
        }
    }
    // Once more, now that it is known what is new: a brown muzzle before grass
    // as light as it was taken for that grass, and given its colour.
    let new: Vec<bool> = all_new.iter().map(|n| *n > 0.02).collect();
    let mut painted = plain;
    match_tones_of(&seen.photo, &mut painted, &distance(&new, w, h), true, true);
    relight(done, area, turn, &seen.photo, &painted, &found, tones);
    hold_to(tones, &mut painted, &found.thing);
    let inside = from_the_end(w, h, sides);
    let mut cover: Vec<f32> = (found.thing.iter().zip(&found.anew).enumerate())
        .map(|(i, (t, a))| (if cut_off { t * inside(i) } else { *t }).max(a * inside(i)))
        .collect();
    if sky {
        keep_lines(&seen.photo, &mut painted, &found.thing, &mut cover);
    }
    let mut laid = lay_seen(done, area, turn, &seen, &painted, cover);
    let (w, h) = painted.dimensions();
    let thing = ImageBuffer::<Luma<f32>, _>::from_raw(w, h, found.thing).expect("same size");
    let (fw, fh) = seen.full;
    let triangle = imageops::FilterType::Triangle;
    laid.thing = Some(turn.store(imageops::resize(&thing, fw, fh, triangle)));
    log::info!(
        "[replace] added to {}x{} (stretched {:.1}x) in {:.1}s",
        selected.w,
        selected.h,
        laid.stretch,
        started.elapsed().as_secs_f32()
    );
    Ok(New::Thing(laid))
}

/// Paints over the selection in one go for each part of it, as `asked` or to
/// take away what is there, and with the photograph's texture if asked for.
#[allow(clippy::too_many_arguments)]
fn cover_over(
    done: &mut Filled,
    selection: &GrayImage,
    asked: &str,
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
    let mut again = 0;
    let mut n = 0;
    let mut selected = areas[0].area;
    while let Some(part) = areas.get(n) {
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
        let mut others = waiting.clone();
        part.ids.iter().for_each(|id| others[*id as usize] = false);
        let others = of(&others);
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
            prompt: (!asked.is_empty()).then(|| asked.to_string()),
            references: vec![(hole, 1.), (place, 2.)],
            steps: if asked.is_empty() {
                REMOVE_STEPS.to_vec()
            } else {
                REPLACE_STEPS.to_vec()
            },
            seed: seed + n as u64 * 1000,
            large: false,
        };
        // Room is left for painting it once more.
        let from_to = [(0., 0.8), (0.8, 1.)][again];
        let mut told =
            |at: f32| progress((n as f32 + from_to.0 + (from_to.1 - from_to.0) * at) / count);
        let mut painted = painter.paint(&ask, &mut |s, of| {
            told(0.05 + 0.9 * s as f32 / of.max(1) as f32)
        })?;
        if painted.dimensions() != (w, h) {
            bail!("the model's picture is the wrong size");
        }
        let hidden: Vec<f32> = from_unseen.iter().map(|d| (d - grown).max(0.)).collect();
        // For finding what else is gone: here a shadow taken away is not
        // mistaken for the model's own lightening, and followed.
        let mut plain = painted.clone();
        match_tones(&photo, &mut plain, &hidden, true);
        match_tones(&photo, &mut painted, &hidden, !asked.is_empty());
        let long = selected.w.max(selected.h) as f32 * w as f32 / shown.width() as f32;
        let covered = if asked.is_empty() {
            let still = distance(&chosen(&others), wu, hu);
            let find = |seen| with_its_traces(&photo, &painted, seen, &from, &still, long);
            let (mut covered, mut past) = find(&plain);
            // A shadow, or the rest of what was brushed only in part: that is
            // hidden from the model as well and painted once more, with all of
            // it in view. Seen, it would show through.
            let count = |of: &[bool]| of.iter().filter(|p| **p).count();
            if count(&past) > count(&selection) * 3 / 2 {
                // No shadow is that large: the scene was painted differently.
                (covered, past) = find(&painted);
            }
            if again < 1 && count(&past) > 400 && count(&past) <= count(&selection) * 3 / 2 {
                let (rest, wide) = to_its_end(
                    &done.photo,
                    area,
                    turn,
                    &photo,
                    &plain,
                    &past,
                    count(&selection),
                );
                for (x, y, p) in rest.enumerate_pixels() {
                    let (x, y) = (wide.x + x, wide.y + y);
                    let label = &mut labels[(y * size.0 + x) as usize];
                    if p[0] > 127 && *label == 0 {
                        *label = part.ids[0];
                        let spot = Area { x, y, w: 1, h: 1 };
                        selected = Area::around(selected, spot);
                    }
                }
                again += 1;
                log::info!("[replace] what was removed goes on: painting that too");
                continue;
            }
            let covered = give_back(&photo, &painted, covered);
            even_out(&photo, &mut painted, &covered, &from);
            covered
        } else {
            let beyond = beyond(&photo, &painted, &from, long);
            let near = distance(&beyond, wu, hu);
            near.iter().map(|d| *d <= 6.).collect()
        };
        let cover: Vec<f32> = covered.iter().map(|c| *c as u8 as f32).collect();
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
            thing: None,
        };
        if texture {
            add_texture(done, &laid, seed);
        }
        progress((n + 1) as f32 / count);
        all.push(laid);
        part.ids.iter().for_each(|id| waiting[*id as usize] = false);
        again = 0;
        n += 1;
        if let Some(next) = areas.get(n) {
            selected = next.area;
        }
    }
    Ok(all)
}

/// The photograph's grain at each tone from black to white, in two sizes: the
/// detail of its plainest pieces. Film has far more in its middle tones than
/// in a bright sky, by which a sandcastle was left without any.
fn grain_of(done: &Filled, stretch: f32) -> Vec<[f32; 2]> {
    /// Most that the energy of grain rises over a tenth of the way from black
    /// to white. More of it is texture.
    const RISE: f32 = 1.82;
    const SIDE: u32 = 96;
    let (w, h) = done.photo.dimensions();
    let step = (w.max(h) / 24).max(SIDE);
    let places: Vec<(u32, u32)> = (0..(h.saturating_sub(SIDE) / step + 1))
        .flat_map(|y| (0..(w.saturating_sub(SIDE) / step + 1)).map(move |x| (x * step, y * step)))
        .collect();
    let all: Vec<(f32, [f32; 2])> = places
        .par_iter()
        .filter_map(|(x, y)| {
            let (x, y) = (*x, *y);
            let area = Area {
                x,
                y,
                w: SIDE.min(w),
                h: SIDE.min(h),
            };
            let new = |(x, y)| done.changed.get_pixel(x, y)[0] > 0;
            let mut at = (y..y + area.h).flat_map(|y| (x..x + area.w).map(move |x| (x, y)));
            if at.any(new) {
                return None;
            }
            let piece = to_picture(&cut(&done.photo, area));
            // Burnt out or black, it has none left to show.
            let n = (area.w * area.h) as f32;
            let lost = (piece.pixels()).filter(|p| p.0.iter().any(|v| *v < 0.02 || *v > 0.98));
            if lost.count() as f32 > n * 0.02 {
                return None;
            }
            let tone = piece.iter().sum::<f32>() / (n * 3.);
            let (w, h) = (area.w as usize, area.h as usize);
            let detail = crate::texture_copy::detail(&piece, w, h, stretch);
            Some((tone, detail))
        })
        .collect();
    let tones = crate::texture_copy::TONES;
    (0..tones)
        .map(|t| {
            let at = t as f32 / (tones - 1) as f32;
            std::array::from_fn(|n| {
                let seen = |(tone, detail): &(f32, [f32; 2])| {
                    detail[n] * RISE.powf((tone - at).abs() * 10.)
                };
                let mut some: Vec<f32> = all.iter().map(seen).collect();
                some.sort_unstable_by(f32::total_cmp);
                some.get(some.len() / 20).copied().unwrap_or(0.)
            })
        })
        .collect()
}

/// Gives what was laid the photograph's own fine texture and grain, and a new
/// thing only the grain. (Having
/// the model paint it again piece by piece was tried: it took twice as long
/// and turned gravel to beads and grass to specks.)
fn add_texture(done: &mut Filled, laid: &Laid, seed: u64) {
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
    let fresh = laid.thing.as_ref().map(|thing| {
        let share = (0..area.h)
            .flat_map(|y| (0..area.w).map(move |x| (area.x + x, area.y + y)))
            .map(|(x, y)| {
                let at = x.checked_sub(laid.area.x).zip(y.checked_sub(laid.area.y));
                at.and_then(|(x, y)| thing.get_pixel_checked(x, y))
                    .map_or(0., |t| t[0].clamp(0., 1.))
            })
            .collect();
        let grain = grain_of(done, laid.stretch);
        crate::texture_copy::Fresh { share, grain }
    });
    let fresh = fresh.as_ref();
    crate::texture_copy::add(&mut picture, w, h, &cover, fresh, laid.stretch, seed);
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
    /// Whether there is room for one model at a time only.
    alone: bool,
    asked: u64,
}

fn memory() -> u64 {
    static TOTAL: OnceLock<u64> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        system.total_memory()
    })
}

/// Bits a weight: a Mac with 16 GB holds the model only at half size.
fn bits() -> u32 {
    if memory() > 20 << 30 { 8 } else { 4 }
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
            alone: memory() < BOTH_FROM,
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
            "large": ask.large,
            "alone": self.alone,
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
                    "[replace] painted {}x{}{} in {}s, {:.1} GB at most",
                    ask.size.0,
                    ask.size.1,
                    if ask.large {
                        " with the larger model"
                    } else {
                        ""
                    },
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

/// The worker, and the app's Subject model to cut out what it paints.
struct Hand<'a> {
    worker: &'a mut Worker,
    app: &'a tauri::AppHandle,
}

impl Painter for Hand<'_> {
    fn paint(&mut self, ask: &Ask, step: &mut dyn FnMut(usize, usize)) -> Result<Picture> {
        self.worker.paint(ask, step)
    }

    fn reads(&self) -> bool {
        reads_prompts(self.app)
    }

    fn large(&self) -> bool {
        paints_large(self.app)
    }

    fn outline(&mut self, picture: &RgbImage, within: Area) -> Option<GrayImage> {
        let find = || -> Result<GrayImage> {
            let state = self.app.state::<crate::AppState>();
            let models =
                crate::model_registry::get_or_init_registry(self.app, &state.model_registry)?;
            let encoder = models.get_session("sam-vit-b", None)?;
            let decoder = models.get_session("sam-vit-b", Some("decoder"))?;
            let seen = crate::ai_processing::generate_image_embeddings(
                &DynamicImage::ImageRgb8(picture.clone()),
                &encoder,
            )?;
            let at = |x: u32, y: u32| (x as f64, y as f64);
            crate::ai_processing::run_sam_decoder(
                &decoder,
                &seen,
                at(within.x, within.y),
                at(within.x + within.w, within.y + within.h),
            )
        };
        find()
            .map_err(|e| log::info!("[replace] no outline: {e:#}"))
            .ok()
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

/// Whether the larger model is here and this Mac has room for it.
fn paints_large(app: &tauri::AppHandle) -> bool {
    // Dev override, to compare the two.
    std::env::var_os("RAPIDRAW_SMALL_FILL").is_none()
        && memory() >= LARGE_FROM
        && crate::comfy_engine::engine_dir(app)
            .is_ok_and(|d| LARGE_FILES.iter().all(|f| models(&d).join(f).is_file()))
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
        let mut hand = Hand {
            worker: running.as_mut().expect("just started"),
            app: &app,
        };
        let result = fill(job, &mut hand, &mut |at| tell(&app, "painting", at));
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
                large: ask.large,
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
    fn the_shadow_of_what_was_removed_goes_too_and_nothing_else() {
        let at = |x: u32, y: u32| (y * 400 + x) as usize;
        let shadow = |x: u32, y: u32| (60..200).contains(&x) && (200..212).contains(&y);
        let other = |x: u32, y: u32| (300..340).contains(&x) && (60..90).contains(&y);
        let photo = Picture::from_fn(400, 400, |x, y| {
            Rgb([if shadow(x, y) || other(x, y) {
                0.2
            } else {
                0.5
            }; 3])
        });
        // The model took both away, and painted the rest a shade darker.
        let painted = Picture::from_pixel(400, 400, Rgb([0.485; 3]));
        let selection: Vec<bool> = (0..400 * 400)
            .map(|i| (200..260).contains(&(i % 400)) && (100..220).contains(&(i / 400)))
            .collect();
        let from = distance(&selection, 400, 400);
        let (taken, past) = with_its_traces(
            &photo,
            &painted,
            &painted,
            &from,
            &[f32::MAX; 160_000],
            120.,
        );
        assert!(past[at(100, 206)] && !past[at(230, 150)] && !past[at(320, 75)]);
        assert!(taken[at(230, 150)], "the selection");
        assert!(taken[at(100, 206)], "its shadow");
        assert!(!taken[at(320, 75)], "something not joined to it");
        assert!(!taken[at(100, 150)] && !taken[at(230, 300)], "the scene");
    }

    /// Takes every shadow away, leaving some of what it was shown.
    struct Unshades(Vec<bool>);
    impl Painter for Unshades {
        fn paint(&mut self, ask: &Ask, _: &mut dyn FnMut(usize, usize)) -> Result<Picture> {
            let seen = &ask.references[0].0;
            self.0.push(seen.pixels().any(|p| p[0] < 80 && p[1] < 80));
            Ok(Picture::from_fn(ask.size.0, ask.size.1, |x, y| {
                let p = seen.get_pixel(x, y).0;
                Rgb([if p[0] < 80 && p[1] < 80 { 0.35 } else { 0.5 }; 3])
            }))
        }
    }

    #[test]
    fn a_shadow_that_leaves_the_view_is_hidden_and_painted_whole() {
        let shadow = |x: u32, y: u32| (450..1210).contains(&x) && (690..730).contains(&y);
        let photo = Deep::from_fn(2400, 1600, |x, y| {
            Rgb([if shadow(x, y) { 13000 } else { 32768 }; 3])
        });
        let spot = Area {
            x: 1200,
            y: 400,
            w: 200,
            h: 360,
        };
        let mut painter = Unshades(Vec::new());
        let done = fill(
            job(photo, boxed(2400, 1600, spot), ""),
            &mut painter,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(painter.0.first(), Some(&true));
        assert_eq!(painter.0.last(), Some(&false), "still in sight at the end");
        for x in (460..1200).step_by(10) {
            let v = done.photo.get_pixel(x, 710)[0];
            assert!(v > 31000, "{v} left at {x}");
        }
    }

    #[test]
    fn the_larger_model_is_told_of_the_ground_but_not_in_the_sky() {
        let told = |sky| add_prompt("a balloon", 1., sky, true);
        assert!(told(false).contains("touches what is already under it"));
        assert!(!told(true).contains("touches") && told(true).contains("without any shadow"));
        assert!(told(false).contains("only one, entirely inside the red outline"));
        assert!(!add_prompt("a balloon", 1., false, false).contains("touches"));
    }

    #[test]
    fn one_thing_is_asked_for_as_one() {
        assert_eq!(one_of(" A black dog. "), "one single black dog, only one,");
        assert_eq!(one_of("an old boat"), "one single old boat, only one,");
        for as_typed in [
            "green grass",
            "two dogs",
            "Ann",
            "a",
            "a patch of snow",
            "a thick layer of fog",
        ] {
            assert_eq!(one_of(as_typed), as_typed);
        }
        let fills =
            |wish, long| add_prompt(wish, long, false, false).contains("fills the red outline");
        assert!(fills("a gull", 1.5) && !fills("a gull", 5.) && !fills("two gulls", 1.5));
    }

    #[test]
    fn a_ragged_edge_stays_within_the_selection_and_off_the_frame() {
        let area = Area {
            x: 0,
            y: 100,
            w: 500,
            h: 400,
        };
        let whole = boxed(900, 700, area);
        let ragged = ragged(&whole, area, 7);
        let count = |m: &GrayImage| m.pixels().filter(|p| p[0] > 0).count();
        assert!(
            ragged
                .pixels()
                .zip(whole.pixels())
                .all(|(r, w)| r[0] <= w[0])
        );
        assert!(
            count(&ragged) * 10 > count(&whole) * 8,
            "{}",
            count(&ragged)
        );
        let edge = |x: u32| {
            (200..400)
                .filter(|y| ragged.get_pixel(x, *y)[0] > 0)
                .count()
        };
        assert_eq!(edge(0), 200, "the picture's own edge is not frayed");
        assert!((1..190).contains(&edge(497)), "{}", edge(497));
    }

    #[test]
    fn a_removal_changes_nothing_far_from_the_selection() {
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
            // What was painted differently next to it, and the join.
            let near = x + 60 > SPOT.x
                && y + 60 > SPOT.y
                && x < SPOT.x + SPOT.w + 60
                && y < SPOT.y + SPOT.h + 60;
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
    fn a_new_thing_is_cut_out_whole_and_its_shadow_falls_on_the_photograph() {
        // Stripes a pixel wide on the ground, and a cloud as pale as the sail.
        let ground = |x: u32, y: u32| 0.45 + 0.1 * ((x + y) % 2) as f32;
        let cloud = |x: u32, y: u32| x < 150 && y < 150;
        let photo = Picture::from_fn(400, 400, |x, y| {
            Rgb([if cloud(x, y) { 0.9 } else { ground(x, y) }; 3])
        });
        let sail = |x: u32, y: u32| (100..220).contains(&x) && (100..220).contains(&y);
        let shadow = |x: u32, y: u32| (100..300).contains(&x) && (220..240).contains(&y);
        let in_the_air = |x: u32, y: u32| (100..200).contains(&x) && (270..285).contains(&y);
        // Painted, the ground comes out smooth.
        let painted = Picture::from_fn(400, 400, |x, y| {
            Rgb(if sail(x, y) {
                [0.92, 0.9, 0.9]
            } else if cloud(x, y) {
                [0.9; 3]
            } else if shadow(x, y) || in_the_air(x, y) {
                [0.25; 3]
            } else {
                [0.5; 3]
            })
        });
        let selection: Vec<bool> = (0..400 * 400)
            .map(|i| (60..320).contains(&(i % 400)) && (60..320).contains(&(i / 400)))
            .collect();
        let outline = as_mask(400, 400, |i| sail(i as u32 % 400, i as u32 / 400));
        let New::Thing(found) = new_things(
            &photo,
            &painted,
            &selection,
            260.,
            Asked {
                single: false,
                ..ASKED
            },
            &mut |_| Some(outline.clone()),
        ) else {
            panic!("not taken for a thing");
        };
        let at = |x: usize, y: usize| y * 400 + x;
        assert!(found.thing[at(120, 120)] > 0.99, "before the cloud");
        assert!(found.thing[at(260, 230)] < 0.01, "its shadow");
        assert!(found.shade[at(260, 230)] > 0.9);
        assert!(found.shade[at(150, 277)] < 0.01, "a shadow in the air");

        let area = Area {
            x: 0,
            y: 0,
            w: 400,
            h: 400,
        };
        let mut done = Filled {
            photo: Deep::from_fn(400, 400, |x, y| {
                Rgb(photo.get_pixel(x, y).0.map(|v| (v * 65535.) as u16))
            }),
            changed: GrayImage::new(400, 400),
        };
        let tones = Extremes {
            black: [0.1; 3],
            white: [1.; 3],
        };
        relight(
            &mut done,
            area,
            Turn::default(),
            &photo,
            &painted,
            &found,
            tones,
        );
        let v = |x, y| done.photo.get_pixel(x, y)[0] as f32 / 65535.;
        let (dark, light) = (v(260, 230), v(261, 230));
        assert!(((dark + light) / 2. - 0.25).abs() < 0.03, "{dark} {light}");
        assert!((light / dark - 0.55 / 0.45).abs() < 0.02, "stripes kept");
        assert_eq!(done.changed.get_pixel(350, 350)[0], 0);
    }

    /// Fine unevenness, different for each `kind`, in specks of `size`.
    fn rough(x: u32, y: u32, kind: u32, size: u32) -> f32 {
        let v = (x / size * 73 + y / size * 151 + kind * 57).wrapping_mul(2_654_435_761);
        (v >> 16) as f32 / 65536. - 0.5
    }

    const ASKED: Asked = Asked {
        single: true,
        sky: false,
        past: 0.3,
    };

    fn new_in(
        photo: &Picture,
        painted: &Picture,
        outline: &mut dyn FnMut(Area) -> Option<GrayImage>,
    ) -> Found {
        let selection: Vec<bool> = (0..400 * 400)
            .map(|i| (60..340).contains(&(i % 400)) && (60..340).contains(&(i / 400)))
            .collect();
        match new_things(photo, painted, &selection, 280., ASKED, outline) {
            New::Thing(found) => found,
            _ => panic!("not taken for a thing"),
        }
    }

    #[test]
    fn grey_wings_before_a_grey_sky_are_no_shadow() {
        let body = |x: u32, y: u32| (180..220).contains(&x) && (150..240).contains(&y);
        let wings = |x: u32, y: u32| (80..320).contains(&x) && (170..210).contains(&y);
        let photo = Picture::from_pixel(400, 400, Rgb([0.6; 3]));
        let painted = Picture::from_fn(400, 400, |x, y| {
            Rgb(if body(x, y) {
                [0.95, 0.8, 0.3]
            } else if wings(x, y) {
                [0.35 + 0.15 * rough(x, y, 0, 3); 3]
            } else {
                [0.6; 3]
            })
        });
        let found = new_in(&photo, &painted, &mut |area| {
            let all = area.w > 100;
            Some(as_mask(400, 400, |i| {
                let (x, y) = (i as u32 % 400, i as u32 / 400);
                body(x, y) || (all && wings(x, y))
            }))
        });
        assert!(found.thing[190 * 400 + 110] > 0.99 && found.thing[190 * 400 + 300] > 0.99);
    }

    #[test]
    fn the_photograph_shows_through_a_wheel_and_new_ground_is_kept() {
        let from = |x: u32, y: u32| (x as f32 - 200.).hypot(y as f32 - 180.);
        let wheel = |x: u32, y: u32| (80. ..100.).contains(&from(x, y));
        let bank = |x: u32, y: u32| (140..260).contains(&x) && (285..320).contains(&y);
        let photo = Picture::from_fn(400, 400, |x, y| Rgb([0.5 + 0.2 * rough(x, y, 0, 3); 3]));
        let painted = Picture::from_fn(400, 400, |x, y| {
            Rgb(if wheel(x, y) {
                [0.9, 0.1, 0.1]
            } else if bank(x, y) {
                [0.3 + 0.2 * rough(x, y, 1, 3); 3]
            } else {
                [0.5 + 0.18 * rough(x, y, 0, 3); 3]
            })
        });
        // Its outline is that of the whole disc.
        let disc = as_mask(400, 400, |i| from(i as u32 % 400, i as u32 / 400) < 100.);
        let found = new_in(&photo, &painted, &mut |_| Some(disc.clone()));
        let at = |x: usize, y: usize| y * 400 + x;
        assert!(found.thing[at(200, 90)] > 0.99, "the wheel");
        assert!(found.thing[at(200, 180)] < 0.01, "seen through it");
        assert!(found.anew[at(200, 180)] < 0.01);
        assert!(found.anew[at(200, 302)] > 0.9, "painted anew");
    }

    #[test]
    fn grass_does_not_come_through_the_dark_side_of_a_basket() {
        let basket = |x: u32, y: u32| (100..300).contains(&x) && (100..300).contains(&y);
        let dark = |x: u32, y: u32| (170..200).contains(&x) && (100..240).contains(&y);
        let shadow = |x: u32, y: u32| (100..300).contains(&x) && (300..330).contains(&y);
        let grass = |x: u32, y: u32| 0.4 + 0.2 * rough(x, y, 0, 3);
        let photo = Picture::from_fn(400, 400, |x, y| Rgb([grass(x, y); 3]));
        let painted = Picture::from_fn(400, 400, |x, y| {
            Rgb(if dark(x, y) {
                [0.2 + 0.2 * rough(x, y, 1, 3); 3]
            } else if basket(x, y) {
                [0.9, 0.7, 0.4]
            } else if shadow(x, y) {
                [grass(x, y) * 0.5; 3]
            } else {
                [grass(x, y); 3]
            })
        });
        let found = new_in(&photo, &painted, &mut |_| {
            Some(as_mask(400, 400, |i| {
                let (x, y) = (i as u32 % 400, i as u32 / 400);
                basket(x, y) && !dark(x, y)
            }))
        });
        let at = |x: usize, y: usize| y * 400 + x;
        for y in (110..230).step_by(6) {
            assert!(found.thing[at(185, y)] > 0.9, "grass at {y}");
        }
        assert!(found.thing[at(200, 316)] < 0.1 && found.shade[at(200, 316)] > 0.9);
    }

    #[test]
    fn a_blue_shadow_across_a_road_has_no_holes() {
        let cone = |x: u32, y: u32| (150..250).contains(&x) && (100..240).contains(&y);
        let shadow = |x: u32, y: u32| (150..320).contains(&x) && (240..290).contains(&y);
        let photo = Picture::from_fn(400, 400, |x, y| {
            Rgb([0.45 + 0.1 * rough(x, y, 0, 3), 0.5, 0.52])
        });
        let painted = Picture::from_fn(400, 400, |x, y| {
            let road = photo.get_pixel(x, y).0;
            Rgb(if cone(x, y) {
                [0.95, 0.4, 0.1]
            } else if shadow(x, y) {
                [road[0] * 0.3, road[1] * 0.45, road[2] * 0.7]
            } else {
                road
            })
        });
        let found = new_in(&photo, &painted, &mut |_| None);
        for x in (170..300).step_by(5) {
            let i = 265 * 400 + x;
            assert!(
                found.shade[i] > 0.9 || found.thing[i] > 0.9,
                "a hole at {x}"
            );
        }
    }

    #[test]
    fn one_thing_that_fills_the_selection_is_no_ground_and_leaves_the_planks() {
        let bucket = |x: u32, y: u32| (100..300).contains(&x) && (100..300).contains(&y);
        let plank = |x: u32, y: u32| (120..150).contains(&x) && (300..350).contains(&y);
        let photo = Picture::from_fn(400, 400, |x, y| {
            let v = 0.3 + 0.15 * rough(x, y, 0, 3);
            Rgb([v, v, v])
        });
        let painted = Picture::from_fn(400, 400, |x, y| {
            let was = photo.get_pixel(x, y)[0];
            Rgb(if bucket(x, y) {
                [0.8, 0.05, 0.05]
            } else if plank(x, y) {
                [was * 1.4; 3]
            } else {
                [was; 3]
            })
        });
        let selection: Vec<bool> = (0..400 * 400u32)
            .map(|i| bucket(i % 400, i / 400))
            .collect();
        let outline = GrayImage::from_fn(400, 400, |x, y| Luma([bucket(x, y) as u8 * 255]));
        let found = |outline: Option<GrayImage>| {
            let mut ask = |_: Area| outline.clone();
            new_things(&photo, &painted, &selection, 200., ASKED, &mut ask)
        };
        assert!(matches!(found(None), New::Ground));
        let New::Thing(found) = found(Some(outline)) else {
            panic!("the bucket was taken for ground");
        };
        assert!(found.thing[200 * 400 + 200] > 0.9);
        assert!(found.thing[330 * 400 + 135] < 0.1, "a plank came with it");
        assert!(
            found.shade[330 * 400 + 135] < 0.1,
            "a lighter plank is no shadow"
        );
    }

    #[test]
    fn a_faint_shadow_on_smooth_sand_is_not_part_of_the_wood() {
        let wood = |x: u32, y: u32| (80..320).contains(&x) && (180..205).contains(&y);
        let shadow = |x: u32, y: u32| (80..320).contains(&x) && (205..260).contains(&y);
        let photo = Picture::from_pixel(400, 400, Rgb([0.95, 0.8, 0.6]));
        let painted = Picture::from_fn(400, 400, |x, y| {
            Rgb(if wood(x, y) {
                [0.3 + 0.2 * rough(x, y, 0, 3), 0.3, 0.28]
            } else if shadow(x, y) {
                // Lit by the sky alone: much less red, hardly less blue.
                [0.62, 0.62, 0.56]
            } else {
                [0.95, 0.8, 0.6]
            })
        });
        let found = new_in(&photo, &painted, &mut |_| {
            Some(GrayImage::from_fn(400, 400, |x, y| {
                Luma([wood(x, y) as u8 * 255])
            }))
        });
        for x in (110..290).step_by(6) {
            let i = 235 * 400 + x;
            assert!(found.thing[i] < 0.1 && found.shade[i] > 0.9, "at {x}");
        }
        assert!(found.thing[192 * 400 + 200] > 0.9);
    }

    #[test]
    fn the_sky_is_told_from_a_wall_and_from_the_ground() {
        let photo = |sky: [f32; 3]| {
            Deep::from_fn(600, 400, |x, y| {
                let v = if y < 200 {
                    sky
                } else {
                    [0.2 + 0.3 * rough(x, y, 0, 9); 3]
                };
                Rgb(v.map(|v| (v * 65535.) as u16))
            })
        };
        let at = |y0: u32| {
            GrayImage::from_fn(600, 400, |x, y| {
                Luma([((200..300).contains(&x) && (y0..y0 + 90).contains(&y)) as u8 * 255])
            })
        };
        let (blue, yellow) = (photo([0.5, 0.7, 0.9]), photo([0.8, 0.6, 0.1]));
        let up = Turn::default();
        assert!(in_the_sky(&blue, &at(60), up));
        assert!(!in_the_sky(&blue, &at(150), up), "it stands on the ground");
        assert!(!in_the_sky(&blue, &at(280), up));
        assert!(!in_the_sky(&yellow, &at(60), up), "a wall");
    }

    #[test]
    fn a_pilot_hangs_on_lines_too_thin_to_differ_much() {
        let wing = |x: u32, y: u32| (100..300).contains(&x) && (90..130).contains(&y);
        let pilot = |x: u32, y: u32| (190..206).contains(&x) && (260..290).contains(&y);
        let line = |x: u32, y: u32| (130..260).contains(&y) && (x == 192 || x == 203);
        let stray = |x: u32, y: u32| (320..332).contains(&x) && (300..312).contains(&y);
        let photo = Picture::from_pixel(400, 400, Rgb([0.7, 0.8, 0.9]));
        let painted = Picture::from_fn(400, 400, |x, y| {
            Rgb(if pilot(x, y) {
                [0.05, 0.06, 0.07]
            } else if wing(x, y) || stray(x, y) {
                [0.3 + 0.3 * rough(x, y, 0, 3), 0.2, 0.1]
            } else if line(x, y) {
                [0.55, 0.62, 0.7]
            } else {
                [0.7, 0.8, 0.9]
            })
        });
        let selection = vec![true; 400 * 400];
        let up = Asked { sky: true, ..ASKED };
        let found = new_things(&photo, &painted, &selection, 400., up, &mut |_| None);
        let New::Thing(found) = found else {
            panic!("not taken for a thing")
        };
        let at = |x: usize, y: usize| found.thing[y * 400 + x];
        assert!(at(200, 110) > 0.9 && at(198, 275) > 0.9, "wing and pilot");
        assert!(at(326, 306) < 0.1, "a stray one is dropped");
        let (mut laid, mut cover) = (painted.clone(), found.thing.clone());
        keep_lines(&photo, &mut laid, &found.thing, &mut cover);
        let shown = |x: usize, y: usize| {
            let a = cover[y * 400 + x];
            laid.get_pixel(x as u32, y as u32)[0] * a + 0.7 * (1. - a)
        };
        for x in [192, 203] {
            assert!(
                (shown(x, 200) - 0.55).abs() < 0.04,
                "a line: {}",
                shown(x, 200)
            );
        }
        assert!((shown(198, 200) - 0.7).abs() < 0.02, "the sky between them");
        assert!(cover[200 * 400 + 100] == 0., "the sky beside them");
    }

    #[test]
    fn a_tail_that_leaves_the_view_is_noticed_unless_the_photo_ends_there() {
        let mut thing = vec![0f32; 100 * 80];
        assert!(!runs_out(&thing, 100, 80, (true, true, true, true), 5));
        (30..42).for_each(|y| (0..50).for_each(|x| thing[y * 100 + x] = 1.));
        assert!(runs_out(&thing, 100, 80, (true, false, false, false), 5));
        assert!(!runs_out(&thing, 100, 80, (false, true, true, true), 5));
    }

    #[test]
    fn a_smooth_dark_pot_is_not_given_the_specks_of_dark_stone() {
        // All that is dark in the photograph is rough; the rest is plain.
        let (w, h) = (300usize, 300usize);
        let pot = |x: u32, y: u32| (110..190).contains(&x) && (180..270).contains(&y);
        let stone = |y: u32| y < 100;
        let mut picture = Picture::from_fn(300, 300, |x, y| {
            let fine = rough(x, y, 0, 1);
            Rgb([if pot(x, y) {
                0.2
            } else if stone(y) {
                0.2 + 0.3 * fine
            } else {
                0.5 + 0.02 * fine
            }; 3])
        });
        let cover: Vec<f32> = (0..w * h)
            .map(|i| pot((i % w) as u32, (i / w) as u32) as u8 as f32)
            .collect();
        crate::texture_copy::add(&mut picture, w, h, &cover, None, 1.5, 1);
        let mut uneven = 0f32;
        for (x, y) in (120..180).flat_map(|x| (190..260).map(move |y| (x, y))) {
            uneven += (picture.get_pixel(x, y)[0] - 0.2).powi(2);
        }
        let uneven = (uneven / (60. * 70.)).sqrt();
        assert!(uneven < 0.02, "specks of {uneven}");
    }

    #[test]
    fn a_road_painted_smooth_is_given_its_stones_and_a_flat_sky_none() {
        let (w, h) = (400usize, 400usize);
        let filled = |x: u32, y: u32| (140..260).contains(&x) && (140..260).contains(&y);
        // How uneven the fill is, by how much of the road's stones it has.
        let uneven = |painted: f32| {
            let mut picture = Picture::from_fn(400, 400, |x, y| {
                // The paint of a car stands on it, as smooth as can be.
                if y >= 300 {
                    return Rgb([0.5; 3]);
                }
                let much = if filled(x, y) { painted } else { 1. };
                Rgb([0.3 + 0.08 * much * (rough(x, y, 0, 3) - 0.5); 3])
            });
            let cover: Vec<f32> = (0..w * h)
                .map(|i| filled((i % w) as u32, (i / w) as u32) as u8 as f32)
                .collect();
            crate::texture_copy::add(&mut picture, w, h, &cover, None, 1.5, 1);
            let of = |from: u32, to: u32| {
                let all: Vec<f32> = (from..to)
                    .flat_map(|x| (from..to).map(move |y| (x, y)))
                    .map(|(x, y)| picture.get_pixel(x, y)[0])
                    .collect();
                let mean = all.iter().sum::<f32>() / all.len() as f32;
                (all.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / all.len() as f32).sqrt()
            };
            of(160, 240) / of(20, 100)
        };
        assert!(uneven(0.2) > 0.6, "the road: {}", uneven(0.2));
        assert!(uneven(0.) < 0.05, "the sky: {}", uneven(0.));
    }

    #[test]
    fn film_has_more_grain_in_its_middle_tones_than_in_a_bright_sky() {
        // The sky above, plain sand below, and rough grass as dark as a coat.
        let photo = Deep::from_fn(900, 900, |x, y| {
            let (tone, grain) = match y {
                0..300 => (0.85, 0.02),
                300..600 => (0.6, 0.06),
                _ => (0.4, 0.5),
            };
            let v = tone + grain * (rough(x, y, 0, 1) - 0.5);
            Rgb([(v * 65535.) as u16; 3])
        });
        let changed = GrayImage::new(900, 900);
        let grain = grain_of(&Filled { photo, changed }, 1.);
        let at = |tone: f32| grain[(tone * 31.) as usize][0].sqrt();
        assert!(at(0.6) > at(0.85) * 1.9, "{} {}", at(0.6), at(0.85));
        assert!(
            at(0.4) < at(0.6) * 2.5,
            "grass is no grain: {}",
            at(0.4) / at(0.6)
        );
    }

    #[test]
    fn new_cloth_gets_the_grain_of_the_photo_and_no_texture() {
        // All about it is rough, as dark as it is.
        let (w, h) = (300usize, 300usize);
        let cloth = |x: u32, y: u32| (100..200).contains(&x) && (100..200).contains(&y);
        let uneven = |grain: f32| {
            let mut picture = Picture::from_fn(300, 300, |x, y| {
                Rgb([0.3
                    + if cloth(x, y) {
                        0.
                    } else {
                        0.3 * rough(x, y, 0, 2)
                    }; 3])
            });
            let share: Vec<f32> = (0..w * h)
                .map(|i| cloth((i % w) as u32, (i / w) as u32) as u8 as f32)
                .collect();
            let cover = share.clone();
            let grain = vec![[grain * grain * 3.; 2]; crate::texture_copy::TONES];
            let fresh = crate::texture_copy::Fresh { share, grain };
            crate::texture_copy::add(&mut picture, w, h, &cover, Some(&fresh), 1.5, 1);
            let inside = (115..185).flat_map(|x| (115..185).map(move |y| (x, y)));
            let sum: f32 = inside
                .map(|(x, y)| (picture.get_pixel(x, y)[0] - 0.3).powi(2))
                .sum();
            (sum / (70. * 70.)).sqrt()
        };
        assert!(uneven(0.) < 0.001, "a clean photo leaves it clean");
        let film = uneven(0.02);
        assert!((0.01..0.045).contains(&film), "film grain: {film}");
    }

    #[test]
    fn a_shoe_the_selection_cuts_off_stays_and_the_rest_goes() {
        let (w, h) = (100, 100);
        let spots = |of: &dyn Fn(usize, usize) -> bool| -> Vec<bool> {
            (0..w * h).map(|i| of(i % w, i / w)).collect()
        };
        let chosen = spots(&|x, y| (20..80).contains(&x) && (20..80).contains(&y));
        let shoe = |x: usize, y: usize| (20..28).contains(&x) && (60..72).contains(&y);
        let man = |x: usize, y: usize| (45..60).contains(&x) && (20..70).contains(&y);
        let cut = cut_off(&spots(&|x, y| shoe(x, y) || man(x, y)), &chosen, w, h);
        assert!(cut[65 * w + 23] && !cut[40 * w + 50]);
        // An arm of someone who goes: next to the rest of them.
        let arm = |x: usize, y: usize| (62..70).contains(&x) && (20..34).contains(&y);
        let near = |x: usize, y: usize| arm(x + 1, y) || man(x, y);
        let cut = cut_off(&spots(&near), &chosen, w, h);
        assert!(!cut.contains(&true));
        // And a thing in the middle is what was meant.
        let ball = |x: usize, y: usize| (45..55).contains(&x) && (45..55).contains(&y);
        assert!(!cut_off(&spots(&ball), &chosen, w, h).contains(&true));
    }

    #[test]
    fn a_cream_balloon_keeps_its_colour_and_a_white_sail_takes_the_light() {
        let sky = Extremes {
            black: [0.05; 3],
            white: [0.67, 0.73, 0.82],
        };
        let held = |colour: [f32; 3]| {
            let mut picture =
                Picture::from_fn(100, 100, |x, _| Rgb(if x < 50 { colour } else { [0.1; 3] }));
            hold_to(sky, &mut picture, &vec![1.; 100 * 100]);
            picture.get_pixel(10, 10).0
        };
        let cream = held([0.8, 0.66, 0.47]);
        assert!(cream[0] > 0.78 && cream[2] < 0.5, "{cream:?}");
        let sail = held([0.97; 3]);
        assert!(sail[0] < 0.75 && sail[2] > sail[0] + 0.05, "{sail:?}");
    }

    #[test]
    fn the_scenes_tones_do_not_run_into_something_new() {
        // The scene comes back too light and purple.
        let coat = |x: u32, y: u32| (100..160).contains(&x) && (100..200).contains(&y);
        let sail = |x: u32, y: u32| (160..220).contains(&x) && (100..200).contains(&y);
        let photo = Picture::from_pixel(320, 320, Rgb([0.5, 0.6, 0.6]));
        let mut painted = Picture::from_fn(320, 320, |x, y| {
            Rgb(if coat(x, y) {
                [0.1, 0.06, 0.04]
            } else if sail(x, y) {
                [0.97; 3]
            } else {
                [0.62, 0.62, 0.72]
            })
        });
        let new: Vec<bool> = (0..320 * 320)
            .map(|i| (i % 320, i / 320))
            .map(|(x, y)| coat(x, y) || sail(x, y))
            .collect();
        match_tones_of(&photo, &mut painted, &distance(&new, 320, 320), true, true);
        let (coat, sail) = (painted.get_pixel(130, 150), painted.get_pixel(190, 150));
        assert!(coat[0] > 0.07 && coat[2] > 0.025, "black: {coat:?}");
        let tint = sail[1] - sail[0].min(sail[2]);
        assert!(tint < 0.03, "a tinted sail: {sail:?}");
        let ground = painted.get_pixel(30, 30);
        assert!((ground[0] - 0.5).abs() < 0.01, "{ground:?}");
    }

    #[test]
    fn haze_has_its_own_colour() {
        let tones = Extremes {
            black: [0.4, 0.28, 0.22],
            white: [1., 0.95, 0.9],
        };
        let mut new = Picture::from_fn(40, 40, |x, _| Rgb([(x >= 20) as u8 as f32; 3]));
        hold_to(tones, &mut new, &[1.; 1600]);
        let dark = new.get_pixel(5, 5);
        assert!(dark[0] > dark[1] && dark[1] > dark[2], "{dark:?}");
        assert!((dark[0] / dark[2] - 0.4 / 0.22).abs() < 0.1, "{dark:?}");
    }

    #[test]
    fn ground_brushed_over_stays_but_a_pole_goes() {
        // Uneven ground, a person and a thin pole, all in one loose stroke.
        let ground = |x: u32, y: u32| 0.5 + 0.03 * (((x * 7 + y * 13) % 11) as f32 / 11. - 0.5);
        let person = |x: u32, y: u32| (200..280).contains(&x) && (150..350).contains(&y);
        let pole = |x: u32, y: u32| (330..333).contains(&x) && (150..350).contains(&y);
        let photo = Picture::from_fn(500, 500, |x, y| {
            Rgb([if person(x, y) || pole(x, y) {
                0.1
            } else {
                ground(x, y)
            }; 3])
        });
        let painted = Picture::from_fn(500, 500, |x, y| Rgb([ground(x + 3, y + 5); 3]));
        let covered: Vec<bool> = (0..500 * 500)
            .map(|i| (80..420).contains(&(i % 500)) && (80..420).contains(&(i / 500)))
            .collect();
        let kept = give_back(&photo, &painted, covered);
        for (x, y) in (0..500).flat_map(|x| (0..500).map(move |y| (x, y))) {
            if person(x, y) || pole(x, y) {
                assert!(kept[(y * 500 + x) as usize], "left at {x},{y}");
            }
        }
        assert!(!kept[120 * 500 + 120] && !kept[250 * 500 + 400]);
    }

    #[test]
    fn a_faint_aerial_goes_from_the_sky_and_no_fly_comes() {
        let sky = |x: u32, y: u32| 0.6 + 0.004 * (((x * 7 + y * 13) % 11) as f32 / 11. - 0.5);
        let aerial = |x: u32, y: u32| x == 250 && (150..250).contains(&y);
        let fly = |x: u32, y: u32| (350..355).contains(&x) && (300..305).contains(&y);
        let photo = Picture::from_fn(500, 500, |x, y| {
            Rgb([sky(x, y) - if aerial(x, y) { 0.09 } else { 0. }; 3])
        });
        let painted = Picture::from_fn(500, 500, |x, y| {
            Rgb([if fly(x, y) { 0.1 } else { sky(x + 3, y + 5) }; 3])
        });
        let covered: Vec<bool> = (0..500 * 500)
            .map(|i| (80..420).contains(&(i % 500)) && (80..420).contains(&(i / 500)))
            .collect();
        let kept = give_back(&photo, &painted, covered);
        assert!((155..245).all(|y| kept[y * 500 + 250]));
        assert!(!kept[302 * 500 + 352]);
    }

    #[test]
    fn a_wire_dark_and_bright_side_by_side_goes_to_its_end() {
        let hill = |x: u32, y: u32| 0.25 + 0.004 * (((x * 7 + y * 13) % 11) as f32 / 11. - 0.5);
        // As dark on the one side as it is bright on the other, and less of
        // both towards the end.
        let wire = |x: u32, y: u32| {
            let much = if y < 240 { 1. } else { 0.45 };
            match x {
                _ if !(150..250).contains(&y) => 0.,
                250 => -0.12 * much,
                251 => 0.12 * much,
                _ => 0.,
            }
        };
        let photo = Picture::from_fn(500, 500, |x, y| Rgb([hill(x, y) + wire(x, y); 3]));
        let painted = Picture::from_fn(500, 500, |x, y| Rgb([hill(x + 3, y + 5); 3]));
        let covered: Vec<bool> = (0..500 * 500)
            .map(|i| (80..420).contains(&(i % 500)) && (80..420).contains(&(i / 500)))
            .collect();
        let kept = give_back(&photo, &painted, covered);
        assert!((150..250).all(|y| kept[y * 500 + 250] && kept[y * 500 + 251]));
        assert!(!kept[200 * 500 + 350]);
    }

    #[test]
    fn a_sky_painted_paler_leaves_no_patch_where_only_part_is_covered() {
        let (w, h) = (400, 400);
        let photo = Picture::from_pixel(w, h, Rgb([0.6, 0.5, 0.4]));
        let mut painted = Picture::from_pixel(w, h, Rgb([0.64, 0.53, 0.42]));
        // A loose box round a boat, of which only the boat is covered.
        let within = |i: u32, from: u32, to: u32| {
            (from..to).contains(&(i % w)) && (from..to).contains(&(i / w))
        };
        let selected: Vec<bool> = (0..w * h).map(|i| within(i, 80, 320)).collect();
        let covered: Vec<bool> = (0..w * h).map(|i| within(i, 160, 240)).collect();
        let from = distance(&selected, w as usize, h as usize);
        even_out(&photo, &mut painted, &covered, &from);
        for x in [162, 180, 200, 238] {
            let off = painted.get_pixel(x, 200)[0] - 0.6;
            assert!(off.abs() < 0.012, "{off} at {x}");
        }
    }

    #[test]
    fn a_pillar_gets_its_own_colour_all_across_and_the_shutter_keeps_its() {
        // Both reach far past the join; only the pillar was painted too red.
        let (w, h) = (600, 600);
        let scene = |x: u32| {
            if x < 300 {
                [0.7, 0.5, 0.15]
            } else {
                [0.2, 0.17, 0.13]
            }
        };
        let photo = Picture::from_fn(w, h, |x, _| Rgb(scene(x)));
        let mut painted = Picture::from_fn(w, h, |x, _| {
            let [r, g, b] = scene(x);
            Rgb(if x < 300 {
                [r + 0.03, g - 0.02, b]
            } else {
                [r, g, b]
            })
        });
        let covered: Vec<bool> = (0..w * h)
            .map(|i| (60..540).contains(&(i % w)) && (60..540).contains(&(i / w)))
            .collect();
        let from = distance(&covered, w as usize, h as usize);
        even_out(&photo, &mut painted, &covered, &from);
        for x in [200, 280, 320, 400] {
            let (is, was) = (painted.get_pixel(x, 300), scene(x));
            let off = (is[0] - was[0]).abs().max((is[1] - was[1]).abs());
            assert!(off < 0.01, "{off} at {x}");
        }
    }

    #[test]
    fn a_shadow_joined_to_rock_painted_lighter_is_found() {
        let (w, h) = (800u32, 512u32);
        let shadow = |x: u32, y: u32| (400..470).contains(&x) && (330..370).contains(&y);
        // Pale rock beside it, which the model made a little paler still.
        let rock = |x: u32, y: u32| (470..620).contains(&x) && (310..390).contains(&y);
        let ground = |x: u32, y: u32| if rock(x, y) { 0.55 } else { 0.35 };
        let photo = Picture::from_fn(w, h, |x, y| {
            Rgb([if shadow(x, y) { 0.1 } else { ground(x, y) }; 3])
        });
        let painted = Picture::from_fn(w, h, |x, y| {
            Rgb([ground(x, y) + if rock(x, y) { 0.05 } else { 0. }; 3])
        });
        let selection = (0..w * h)
            .map(|i| (380..460).contains(&(i % w)) && (120..325).contains(&(i / w)))
            .collect();
        let mut seen = Seen {
            full: (w, h),
            photo,
            painted,
            selection,
            long: 205.,
        };
        let found = traces(&mut seen, 0.4);
        assert!(found.get_pixel(435, 350)[0] > 127);
        assert_eq!(found.get_pixel(580, 350)[0], 0);
    }

    #[test]
    fn what_is_there_is_taken_away_first_but_empty_sky_is_not() {
        let spot = Area {
            x: 400,
            y: 300,
            w: 200,
            h: 200,
        };
        let sky = Deep::from_fn(1000, 800, |x, y| {
            let v = 30000 + (y * 12 + (x * 7 + y * 3) % 900) as u16;
            Rgb([v, v, v + 5000])
        });
        let mut car = sky.clone();
        for y in 340..460 {
            for x in 430..570 {
                car.put_pixel(x, y, Rgb([50000, 6000, 4000]));
            }
        }
        let selection = boxed(1000, 800, spot);
        let parts = Selected::of(&selection);
        assert!(holds_something(&sky, &parts[0]).is_none());
        assert!(holds_something(&car, &parts[0]).is_some());
    }

    /// Removes what is green, and in words the dark strip that was left.
    struct Sweeps(usize);

    impl Painter for Sweeps {
        fn paint(&mut self, ask: &Ask, _: &mut dyn FnMut(usize, usize)) -> Result<Picture> {
            let seen = &ask.references[0].0;
            let told = ask.prompt.is_some();
            self.0 += told as usize;
            Ok(Picture::from_fn(ask.size.0, ask.size.1, |x, y| {
                let p = seen.get_pixel(x, y).0;
                let grey = p[0] == p[1] && p[1] == p[2];
                Rgb([if !grey || (told && p[0] < 100) {
                    0.5
                } else {
                    p[0] as f32 / 255.
                }; 3])
            }))
        }
        fn reads(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_reflection_apart_from_what_was_removed_goes_too() {
        let reflection = |x: u32, y: u32| (520..580).contains(&x) && (640..720).contains(&y);
        let photo = Deep::from_fn(1200, 900, |x, y| {
            Rgb([if reflection(x, y) { 21000 } else { 32768 }; 3])
        });
        let person = Area {
            x: 500,
            y: 300,
            w: 100,
            h: 300,
        };
        let speck = Area {
            x: 300,
            y: 300,
            w: 25,
            h: 25,
        };
        let clean = Deep::from_pixel(1200, 900, Rgb([32768; 3]));
        // Seen at a glance, then painted; a glance when there is nothing.
        for (photo, spot, times) in [(&photo, person, 2), (&photo, speck, 0), (&clean, person, 1)] {
            let mut painter = Sweeps(0);
            let job = job(photo.clone(), boxed(1200, 900, spot), "");
            let done = fill(job, &mut painter, &mut |_| {}).unwrap();
            assert_eq!(painter.0, times);
            let left = done.photo.get_pixel(550, 680)[0];
            assert_eq!(left > 31000, times > 0, "{left}");
            assert_eq!(done.photo.get_pixel(900, 680)[0], 32768);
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

    /// A blown lamp in azure haze: painted a little lighter, the haze came
    /// back forty times bluer and no greener.
    #[test]
    fn haze_painted_beside_a_blown_lamp_comes_back_its_own_colour() {
        let picture = DynamicImage::ImageRgb32F(image::Rgb32FImage::from_fn(400, 300, |x, _| {
            Rgb(if (110..135).contains(&x) {
                [80. / 128.; 3]
            } else {
                [0.3, 1.2, 3.0].map(|v| v / 128.)
            })
        }));
        let selection = GrayImage::from_fn(400, 300, |x, y| {
            Luma([((150..250).contains(&x) && (100..200).contains(&y)) as u8 * 255])
        });
        let look = Exposure::of(&picture, 128., &selection);
        let shown = look.show([0.3, 1.2, 3.0].map(|v| v / 128.));
        for by in [0.98f32, 1.03, 2.0] {
            let painted = shown.map(|v| (v * by).min(1.));
            let light = look.light(painted).map(|v| v * 128.);
            assert!(light[2] <= 16.5, "brighter than white: {light:?}");
            assert!(light[2] / light[1] < 3.5, "turned blue: {light:?}");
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
    fn in_a_faded_photo_something_new_is_faded_too() {
        let extremes = |black, white| Extremes {
            black: [black; 3],
            white: [white, white, white * 0.85],
        };
        let new = Picture::from_fn(40, 40, |x, _| Rgb([(x >= 20) as u8 as f32; 3]));
        let mut faded = new.clone();
        hold_to(extremes(0.2, 0.9), &mut faded, &[1.; 1600]);
        let (dark, light) = (faded.get_pixel(5, 5), faded.get_pixel(30, 5));
        assert!((dark[0] - 0.2).abs() < 0.01 && (light[0] - 0.9).abs() < 0.01);
        assert!(
            (light[2] - 0.765).abs() < 0.01,
            "white is as warm: {light:?}"
        );
        let mut clear = new.clone();
        hold_to(extremes(0., 1.), &mut clear, &[1.; 1600]);
        assert!((clear.get_pixel(5, 5)[0]).abs() < 0.01);
        assert!((clear.get_pixel(30, 5)[0] - 1.).abs() < 0.01);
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
