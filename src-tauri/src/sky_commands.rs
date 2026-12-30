//! Sky Replace, as the app reaches it.
//!
//! `sky_replace.rs` is the compositor, `sky_light.rs` how the photograph's
//! stored light looks. This is what connects them to an edit: the plate
//! library, a fast preview while you choose, and a full-resolution result
//! delivered as a patch.
//!
//! **Why a patch.** Patches already composite in both engines, sit before
//! geometry and every adjustment, and already have visibility, opacity,
//! feather and undo. A replaced sky is exactly that kind of thing: pixels
//! produced once, then edited on like the rest of the photograph.
//!
//! **What it holds.** The new sky with its edges, as a JPEG at quality 95
//! with a lossless mask, and `light`: how the rest of the photograph is
//! relit, which the engines do on its own pixels. Patches made before that
//! carried the whole relit frame, and still render as they did.
//!
//! **The way up.** The sky is laid on the photograph as it is shown, turned
//! and flipped, and the patch turned back to the way the photo is stored.
//!
//! **What it is laid on** is the photograph with the edit's other patches
//! in: a wire removed from the old sky is not found again, and a repair at
//! the skyline is kept.

use crate::app_state::AppState;
use crate::color_engine::application::{SkyLight, sky_light};
use crate::model_registry::{TaskType, mask_subtype_filter, resolve_and_prepare};
use crate::scene_masks::{Orientation, orient};
use crate::sky_light::{CHART_SCALE, Look, Medium};
use crate::sky_replace::{
    Composite, Plate, Scene, SkyReplaceOptions, composite, flatten, photo_grain,
};
use base64::{Engine as _, engine::general_purpose};
use image::{DynamicImage, GrayImage, ImageFormat, RgbImage, imageops};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use tauri::Manager;

/// Long edge of the panel's small preview, and of what follows a drag.
const PREVIEW_EDGE: u32 = 1280;
/// Long edge of the sky shown on the photograph itself while choosing: about
/// what the editor's view shows, so switching skies stays quick. Apply makes
/// the full-size one.
const CANVAS_EDGE: u32 = 2560;
const THUMB_EDGE: u32 = 320;
/// Skies kept ready to lay: going back to the last one is instant.
const PLATES_HELD: usize = 2;

/// The photograph the sky is laid on, as it is seen, at each size, and the
/// light its colours stand for.
#[derive(Clone)]
struct Ground {
    full: Arc<RgbImage>,
    canvas: Arc<RgbImage>,
    quick: Arc<RgbImage>,
    medium: Arc<dyn Medium>,
    /// For a RAW, what puts the sky into its light.
    look: Option<Look>,
}

/// The sky to replace, for the same sizes.
#[derive(Clone)]
struct Sky {
    /// At full size, the way the photo is stored.
    alpha: Arc<GrayImage>,
    canvas: Arc<GrayImage>,
    quick: Arc<GrayImage>,
    scene: Arc<Scene>,
}

/// Everything a sky replacement needs about the current photograph, worked
/// out once — the sky mask is the slow part — and reused while you choose a
/// plate and move sliders.
pub struct SkySession {
    path: String,
    orientation: Orientation,
    /// The camera profile a RAW was developed through.
    profile: Option<crate::color_engine::camera_profile::ProfileId>,
    /// The edit's other patches the photograph has in it.
    patches: u64,
    ground: Ground,
    /// The sky as detected, before any brushing, as stored.
    detected: Arc<GrayImage>,
    sky: Sky,
    /// The strokes the sky has on it, so the next one paints on top.
    strokes: Vec<SkyStroke>,
    /// The newest brushing: a slower, older one finishing late never
    /// overwrites it.
    refine_seq: u64,
    /// Ids of the latest skies shown on the photo, newest last: older ones'
    /// pixels are dropped from the patch cache as more are tried.
    shown_on_photo: Vec<String>,
    plates: Vec<(String, Arc<Plate>)>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SkyPlate {
    file: String,
    look: String,
    title: String,
    author: String,
    licence: String,
    source: String,
    width: u32,
    height: u32,
    thumbnail: String,
}

#[derive(Deserialize)]
struct Library {
    plates: Vec<LibraryPlate>,
}

#[derive(Deserialize)]
struct LibraryPlate {
    file: String,
    look: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    author: String,
    #[serde(default)]
    licence: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SkyPreparation {
    /// Share of the frame the mask calls sky.
    coverage: f32,
    raw: bool,
    /// The sky mask, full size in the photo's stored orientation, as a PNG
    /// data URL: what an AI sky mask carries, so the editor can show it in
    /// red the same way.
    mask: String,
}

fn mask_data_url(mask: &GrayImage) -> Result<String, String> {
    use image::ImageEncoder;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    // Fast compression: it is sent again after every brush stroke, and a
    // mask is mostly flat, so it stays small either way.
    let mut buf = Cursor::new(Vec::new());
    PngEncoder::new_with_quality(&mut buf, CompressionType::Fast, FilterType::Sub)
        .write_image(
            mask.as_raw(),
            mask.width(),
            mask.height(),
            image::ExtendedColorType::L8,
        )
        .map_err(|e| e.to_string())?;
    Ok(format!(
        "data:image/png;base64,{}",
        general_purpose::STANDARD.encode(buf.get_ref())
    ))
}

fn skies_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    Ok(app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("skies"))
}

/// The plate library, with small thumbnails made on first use and kept.
#[tauri::command]
pub async fn list_sky_plates(app_handle: tauri::AppHandle) -> Result<Vec<SkyPlate>, String> {
    let dir = skies_dir(&app_handle)?;
    tauri::async_runtime::spawn_blocking(move || {
        let library: Library = serde_json::from_slice(
            &std::fs::read(dir.join("library.json"))
                .map_err(|e| format!("The sky library is not installed ({e})"))?,
        )
        .map_err(|e| format!("The sky library index is unreadable: {e}"))?;
        // Not a hidden folder: the web view may only load files outside
        // hidden folders (which keeps it out of the likes of ~/.ssh).
        let thumbs = dir.join("thumbnails");
        std::fs::create_dir_all(&thumbs).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(dir.join(".thumbs"));
        use rayon::prelude::*;
        let plates = library
            .plates
            .into_par_iter()
            .filter_map(|p| {
                let full = dir.join(&p.file);
                if !full.is_file() {
                    return None;
                }
                let thumb = thumbs.join(format!("{}.jpg", p.file));
                if !thumb.is_file() {
                    let image = image::open(&full).ok()?;
                    image
                        .thumbnail(THUMB_EDGE, THUMB_EDGE)
                        .to_rgb8()
                        .save(&thumb)
                        .ok()?;
                }
                Some(SkyPlate {
                    file: p.file,
                    look: p.look,
                    title: p.title,
                    author: p.author,
                    licence: p.licence,
                    source: p.source,
                    width: p.width,
                    height: p.height,
                    thumbnail: thumb.to_string_lossy().into_owned(),
                })
            })
            .collect();
        Ok(plates)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The edit's patches but for its sky, with their pixels.
fn other_patches(state: &tauri::State<'_, AppState>, edits: Option<Value>) -> Value {
    let mut edits = serde_json::json!({
        "aiPatches": edits
            .and_then(|mut e| e.get_mut("aiPatches").map(Value::take))
            .and_then(|p| match p {
                Value::Array(list) => Some(list),
                _ => None,
            })
            .unwrap_or_default()
            .into_iter()
            .filter(|p| p["patchType"] != "sky")
            .collect::<Vec<_>>()
    });
    crate::adjustment_utils::hydrate_adjustments(state, &mut edits);
    edits
}

fn patches_id(edits: &Value) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for patch in crate::color_engine::patches::visible(edits) {
        crate::color_engine::patches::content_identity(patch).hash(&mut hasher);
    }
    hasher.finish()
}

fn still_open(state: &AppState, path: &str) -> bool {
    let open = state.original_image.lock().unwrap();
    open.as_ref().is_some_and(|i| i.path == path)
}

/// The open photograph with its other patches, ready to lay a sky on.
fn ground(
    app: &tauri::AppHandle,
    path: &str,
    others: &Value,
    o: Orientation,
) -> Result<Ground, String> {
    let state = app.state::<AppState>();
    if !still_open(&state, path) {
        return Err("The photo is still opening. Try again in a moment.".into());
    }
    let (image, scales) = crate::get_full_image_for_processing(&state)?;
    let image = if crate::color_engine::patches::visible(others).is_empty() {
        image
    } else {
        crate::image_loader::composite_patches_on_image(&image, others, scales)
            .map_err(|e| format!("Could not put the edit's repairs in: {e:#}"))?
    };
    let context = crate::gpu_processing::get_or_init_gpu_context(&state, app)?;
    let light = sky_light(&context, &state, path)
        .map_err(|e| format!("Could not read how the photo is shown: {e:#}"))?;
    let (seen, medium, look): (_, Arc<dyn Medium>, _) = match (light, scales) {
        (SkyLight::Raw(raw), Some(scales)) => {
            let rgb = image.to_rgb32f();
            let (w, h) = rgb.dimensions();
            let data = rgb
                .as_raw()
                .par_chunks_exact(3)
                .flat_map_iter(|p| {
                    raw.shown([p[0], p[1], p[2]].map(|v| v * scales.now))
                        .map(|v| (v * 255.0).round() as u8)
                })
                .collect();
            let seen = RgbImage::from_raw(w, h, data).ok_or("the photo has no pixels")?;
            (seen, Arc::new(raw.look.clone()), Some(raw.look))
        }
        (SkyLight::Picture(medium), None) => (image.to_rgb8(), Arc::from(medium), None),
        _ => return Err("The photo changed. Try again.".into()),
    };
    drop(image);
    let full = orient(&DynamicImage::ImageRgb8(seen), o).to_rgb8();
    let small = |edge| {
        let (w, h) = fit(full.width(), full.height(), edge);
        imageops::resize(&full, w, h, imageops::FilterType::Triangle)
    };
    let canvas = small(CANVAS_EDGE);
    let quick = small(PREVIEW_EDGE);
    Ok(Ground {
        full: Arc::new(full),
        canvas: Arc::new(canvas),
        quick: Arc::new(quick),
        medium,
        look,
    })
}

fn orient_mask(mask: &GrayImage, o: Orientation) -> GrayImage {
    orient(&DynamicImage::ImageLuma8(mask.clone()), o).to_luma8()
}

fn unorient<P>(
    image: image::ImageBuffer<P, Vec<u8>>,
    o: Orientation,
) -> image::ImageBuffer<P, Vec<u8>>
where
    P: image::Pixel<Subpixel = u8> + 'static,
{
    let mut out = image;
    if o.flip_vertical {
        imageops::flip_vertical_in_place(&mut out);
    }
    if o.flip_horizontal {
        imageops::flip_horizontal_in_place(&mut out);
    }
    match o.steps % 4 {
        1 => imageops::rotate270(&out),
        2 => imageops::rotate180(&out),
        3 => imageops::rotate90(&out),
        _ => out,
    }
}

/// The sky `alpha` (as stored) on this ground. The scene is read at one
/// size, so every size is laid the same.
fn sky_on(ground: &Ground, alpha: GrayImage, o: Orientation) -> Sky {
    let shown = orient_mask(&alpha, o);
    let small = |like: &RgbImage| {
        let (w, h) = like.dimensions();
        imageops::resize(&shown, w, h, imageops::FilterType::Triangle)
    };
    let (canvas, quick) = rayon::join(|| small(&ground.canvas), || small(&ground.quick));
    let (scene, grain) = rayon::join(
        || Scene::read(&ground.canvas, &canvas),
        || photo_grain(&ground.full, &shown),
    );
    let long = ground.full.width().max(ground.full.height());
    Sky {
        alpha: Arc::new(alpha),
        canvas: Arc::new(canvas),
        quick: Arc::new(quick),
        scene: Arc::new(scene.with_grain(grain, long)),
    }
}

/// Find the sky in the current photograph and hold everything a replacement
/// needs. Slow the first time for a photograph; free after that. `edits`:
/// the edit as it is, for the repairs it has in it.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn prepare_sky_replacement(
    path: String,
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
    cached_only: Option<bool>,
    edits: Option<Value>,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<Option<SkyPreparation>, String> {
    let orientation = Orientation {
        steps: orientation_steps,
        flip_horizontal,
        flip_vertical,
    };
    let (source, _) = crate::file_management::parse_virtual_path(&path);
    let profile = state.v3.shown_profile(&source);
    let others = other_patches(&state, edits);
    let patches = patches_id(&others);
    let held = {
        let guard = state.sky_session.lock().unwrap();
        guard
            .as_ref()
            .filter(|s| s.path == path && s.orientation == orientation && s.profile == profile)
            .map(|s| (s.patches == patches, s.sky.clone(), s.ground.clone()))
    };
    if let Some((current, sky, _)) = held {
        let detected = if current {
            sky
        } else {
            // Repaired since: the same sky, on the photo as it is now.
            let (app, at) = (app_handle.clone(), path.clone());
            let (ground, sky) = tauri::async_runtime::spawn_blocking(move || {
                let ground = ground(&app, &at, &others, orientation)?;
                let sky = sky_on(&ground, (*sky.alpha).clone(), orientation);
                Ok::<_, String>((ground, sky))
            })
            .await
            .map_err(|e| e.to_string())??;
            let mut guard = state.sky_session.lock().unwrap();
            if let Some(s) = guard
                .as_mut()
                .filter(|s| s.path == path && s.orientation == orientation)
            {
                s.ground = ground;
                s.patches = patches;
                s.sky = sky.clone();
            }
            sky
        };
        return Ok(Some(preparation(
            &detected.alpha,
            crate::formats::is_raw_file(&path),
        )?));
    }
    // Reopening the panel: pick up a sky already found, never start looking.
    if cached_only == Some(true) {
        return Ok(None);
    }
    let (registry, model) = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_scene",
        mask_subtype_filter("scene"),
    )
    .await
    .map_err(|e| format!("Sky Replace needs the scene model: {e}"))?;
    let session = registry
        .get_session(&model.manifest.id, None)
        .map_err(|e| e.to_string())?;
    log::info!(
        "sky: detecting in {} (turns {orientation_steps}, flips {flip_horizontal}/{flip_vertical})",
        std::path::Path::new(&path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    );
    let (app, at) = (app_handle.clone(), path.clone());
    let (ground, detected, sky) = tauri::async_runtime::spawn_blocking(move || {
        let started = std::time::Instant::now();
        let ground = ground(&app, &at, &others, orientation)?;
        log::info!("sky: photo ready in {:.1?}", started.elapsed());
        crate::make_room_for_ai(&app.state::<AppState>());
        // Looked for in the picture as it is seen, the right way up.
        let shown = DynamicImage::ImageRgb8((*ground.full).clone());
        let found = crate::scene_masks::sky_mask_scene(&shown, &session, Orientation::default())
            .map_err(|e| e.to_string())?
            .ok_or(
                "No sky was found in this photograph. If the photo is sideways or upside down, \
                 straighten it first (Crop & Rotate): the sky has to be at the top.",
            )?;
        drop(shown);
        let alpha = unorient(found.mask, orientation);
        let sky = sky_on(&ground, alpha.clone(), orientation);
        log::info!("sky: found in {:.1?}", started.elapsed());
        Ok::<_, String>((ground, Arc::new(alpha), sky))
    })
    .await
    .map_err(|e| e.to_string())??;
    let result = preparation(&sky.alpha, crate::formats::is_raw_file(&path))?;
    // Another photo was opened meanwhile: this sky is not its sky.
    if !still_open(&state, &path) {
        return Ok(None);
    }
    *state.sky_session.lock().unwrap() = Some(SkySession {
        path,
        orientation,
        profile,
        patches,
        ground,
        detected,
        sky,
        strokes: Vec::new(),
        refine_seq: 0,
        shown_on_photo: Vec::new(),
        plates: Vec::new(),
    });
    Ok(Some(result))
}

fn preparation(alpha: &GrayImage, raw: bool) -> Result<SkyPreparation, String> {
    Ok(SkyPreparation {
        coverage: coverage(alpha),
        raw,
        mask: mask_data_url(alpha)?,
    })
}

/// One stroke of the sky brush.
#[derive(Deserialize, Clone, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SkyStroke {
    /// Takes sky away rather than adding it.
    #[serde(default)]
    erase: bool,
    /// Brush diameter, as a share of the photo's long edge.
    size: f32,
    /// 0 is a hard edge; 1 is soft all the way to the centre.
    #[serde(default)]
    feather: f32,
    /// Where it went, as fractions of the photo as it is shown — turned,
    /// flipped and straightened, before the crop — with the way up it was
    /// painted under, so turning the photo later keeps it in place.
    points: Vec<StrokePoint>,
    #[serde(default)]
    orientation_steps: u32,
    #[serde(default)]
    flip_horizontal: bool,
    #[serde(default)]
    flip_vertical: bool,
    #[serde(default)]
    rotation: f64,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
pub struct StrokePoint {
    x: f64,
    y: f64,
}

/// The detected sky with the brush strokes painted on, in order: adding
/// covers toward full sky, erasing takes coverage away, each as soft as its
/// feather. In the photo's stored orientation, as the mask is.
pub fn paint_strokes(detected: &GrayImage, strokes: &[SkyStroke]) -> GrayImage {
    let mut alpha = detected.clone();
    paint_onto(&mut alpha, strokes);
    alpha
}

fn paint_onto(alpha: &mut GrayImage, strokes: &[SkyStroke]) {
    let (w, h) = alpha.dimensions();
    let long = w.max(h) as f64;
    for stroke in strokes {
        let r = (stroke.size as f64 * long / 2.0).max(0.5);
        let core = r * (1.0 - stroke.feather.clamp(0.0, 1.0) as f64);
        let steps = stroke.orientation_steps;
        let (shown_w, shown_h) = if steps % 2 == 1 {
            (h as f64, w as f64)
        } else {
            (w as f64, h as f64)
        };
        let points: Vec<(f64, f64)> = stroke
            .points
            .iter()
            .map(|p| {
                crate::ai_commands::display_to_image_point(
                    p.x * shown_w,
                    p.y * shown_h,
                    w as f64,
                    h as f64,
                    steps,
                    stroke.flip_horizontal,
                    stroke.flip_vertical,
                    stroke.rotation,
                )
            })
            .collect();
        if points.is_empty() {
            continue;
        }
        // Dabs along the path, close enough that the edge stays smooth.
        let spacing = (r * 0.25).max(0.5);
        let mut dabs = vec![points[0]];
        for pair in points.windows(2) {
            let ((ax, ay), (bx, by)) = (pair[0], pair[1]);
            let n = ((bx - ax).hypot(by - ay) / spacing).ceil() as usize;
            for i in 1..=n {
                let t = i as f64 / n as f64;
                dabs.push((ax + (bx - ax) * t, ay + (by - ay) * t));
            }
        }
        let (mut lo_x, mut lo_y, mut hi_x, mut hi_y) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for &(x, y) in &dabs {
            (lo_x, lo_y, hi_x, hi_y) = (lo_x.min(x), lo_y.min(y), hi_x.max(x), hi_y.max(y));
        }
        let x0 = (lo_x - r).floor().max(0.0) as u32;
        let y0 = (lo_y - r).floor().max(0.0) as u32;
        let x1 = ((hi_x + r).ceil() as i64).min(w as i64 - 1);
        let y1 = ((hi_y + r).ceil() as i64).min(h as i64 - 1);
        if x1 < x0 as i64 || y1 < y0 as i64 {
            continue;
        }
        let (x1, y1) = (x1 as u32, y1 as u32);
        let bw = (x1 - x0 + 1) as usize;
        let mut cover = vec![0f32; bw * (y1 - y0 + 1) as usize];
        for &(cx, cy) in &dabs {
            let ya = ((cy - r).floor().max(y0 as f64) as u32).max(y0);
            let yb = ((cy + r).ceil().min(y1 as f64)) as u32;
            let xa = ((cx - r).floor().max(x0 as f64) as u32).max(x0);
            let xb = ((cx + r).ceil().min(x1 as f64)) as u32;
            for y in ya..=yb {
                for x in xa..=xb {
                    let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy);
                    if d >= r {
                        continue;
                    }
                    let v = if d <= core {
                        1.0
                    } else {
                        let t = (r - d) / (r - core);
                        t * t * (3.0 - 2.0 * t)
                    } as f32;
                    let c = &mut cover[(y - y0) as usize * bw + (x - x0) as usize];
                    *c = c.max(v);
                }
            }
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let c = cover[(y - y0) as usize * bw + (x - x0) as usize];
                if c <= 0.0 {
                    continue;
                }
                let p = alpha.get_pixel_mut(x, y);
                let a = p[0] as f32 / 255.0;
                let a = if stroke.erase {
                    a * (1.0 - c)
                } else {
                    a + (1.0 - a) * c
                };
                p[0] = (a * 255.0).round() as u8;
            }
        }
    }
}

/// The detected sky with the brush strokes on it, held as the sky to
/// replace. A list that only adds strokes paints just the new ones on the
/// last result; anything else (an undo, a clear) starts again from the
/// detection. Returns the new mask to show, or nothing
/// when a newer brushing (or a new detection) came first.
#[tauri::command]
pub async fn refine_sky_mask(
    strokes: Vec<SkyStroke>,
    seq: u64,
    state: tauri::State<'_, AppState>,
) -> Result<Option<SkyPreparation>, String> {
    let (detected, start, done, ground, orientation) = {
        let guard = state.sky_session.lock().unwrap();
        let s = guard.as_ref().ok_or("Detect the sky first.")?;
        let on_top = !s.strokes.is_empty() && strokes.starts_with(&s.strokes);
        let (start, done) = if on_top {
            (s.sky.alpha.clone(), s.strokes.len())
        } else {
            (s.detected.clone(), 0)
        };
        (
            s.detected.clone(),
            start,
            done,
            s.ground.clone(),
            s.orientation,
        )
    };
    let (sky, result, strokes) = tauri::async_runtime::spawn_blocking(move || {
        let mut alpha = (*start).clone();
        paint_onto(&mut alpha, &strokes[done..]);
        let sky = sky_on(&ground, alpha, orientation);
        let result = preparation(&sky.alpha, ground.look.is_some())?;
        Ok::<_, String>((sky, result, strokes))
    })
    .await
    .map_err(|e| e.to_string())??;
    let mut guard = state.sky_session.lock().unwrap();
    let Some(s) = guard.as_mut() else {
        return Ok(None);
    };
    if seq < s.refine_seq || !Arc::ptr_eq(&s.detected, &detected) {
        return Ok(None);
    }
    s.refine_seq = seq;
    s.sky = sky;
    s.strokes = strokes;
    Ok(Some(result))
}

/// A quick look at a plate in the photograph, for choosing. Returns a JPEG
/// data URL of the photograph as shot with the new sky — before any of the
/// edit's adjustments, which apply once the sky is in.
#[tauri::command]
pub async fn preview_sky_replacement(
    path: Option<String>,
    plate: String,
    options: SkyReplaceOptions,
    app_handle: tauri::AppHandle,
) -> Result<String, String> {
    log::info!("sky: preview with {plate}");
    tauri::async_runtime::spawn_blocking(move || {
        let work = work(&app_handle, path.as_deref(), &plate, Size::Quick)?;
        let made = work.lay(&options)?;
        let shown = flatten(&work.base, &made, &*work.medium);
        let mut bytes = Cursor::new(Vec::new());
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 85)
            .encode_image(&shown)
            .map_err(|e| e.to_string())?;
        Ok(format!(
            "data:image/jpeg;base64,{}",
            general_purpose::STANDARD.encode(bytes.get_ref())
        ))
    })
    .await
    .map_err(|e| e.to_string())?
    .inspect_err(|e: &String| log::warn!("sky: preview failed: {e}"))
}

/// The replacement at full resolution, as patch data for `aiPatches`.
#[tauri::command]
pub async fn apply_sky_replacement(
    path: Option<String>,
    plate: String,
    options: SkyReplaceOptions,
    app_handle: tauri::AppHandle,
) -> Result<Value, String> {
    log::info!("sky: applying {plate} at full size");
    sky_patch(path, plate, options, Size::Full, app_handle).await
}

/// The replacement at about screen size, as patch data, to show on the
/// photograph in the editor (through the whole edit) while choosing. The
/// engine scales a patch to the photograph, so it goes in like any other.
#[tauri::command]
pub async fn preview_sky_on_photo(
    path: Option<String>,
    plate: String,
    options: SkyReplaceOptions,
    id: String,
    quick: Option<bool>,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<Value, String> {
    // While the sky is dragged: small and quick, to follow the hand; the
    // sharp one follows when it is let go.
    let quick = quick == Some(true);
    // Keep the last few (one may still be on screen while the next renders).
    const KEEP: usize = 3;
    if let Some(session) = state.sky_session.lock().unwrap().as_mut() {
        session.shown_on_photo.push(id);
        let excess = session.shown_on_photo.len().saturating_sub(KEEP);
        let old: Vec<String> = session.shown_on_photo.drain(..excess).collect();
        let mut cache = state.patch_cache.lock().unwrap();
        for id in old {
            cache.remove(&id);
        }
    }
    let size = if quick { Size::Quick } else { Size::Canvas };
    sky_patch(path, plate, options, size, app_handle).await
}

async fn sky_patch(
    path: Option<String>,
    plate: String,
    options: SkyReplaceOptions,
    size: Size,
    app_handle: tauri::AppHandle,
) -> Result<Value, String> {
    let started = std::time::Instant::now();
    tauri::async_runtime::spawn_blocking(move || {
        let work = work(&app_handle, path.as_deref(), &plate, size)?;
        let ready = started.elapsed();
        let made = work.lay(&options)?;
        let laid = started.elapsed();
        let slide = made.slide;
        let mut patch = encode_patch(made, work.orientation, work.look.as_ref())?;
        // For the panel: how far the sky slides under a dragging hand.
        patch["slide"] = slide.into();
        log::info!(
            "sky: {size:?} patch in {:.0?} (ready {ready:.0?}, laid {laid:.0?}), {} KB",
            started.elapsed(),
            patch.to_string().len() / 1024
        );
        Ok(patch)
    })
    .await
    .map_err(|e| e.to_string())?
    .inspect_err(|e: &String| log::warn!("sky: patch failed: {e}"))
}

#[derive(Clone, Copy, Debug)]
enum Size {
    /// The panel's small preview, and while dragging.
    Quick,
    /// On the photograph in the editor, while choosing.
    Canvas,
    /// Applied.
    Full,
}

/// One sky to lay, at one size.
struct Work {
    base: Arc<RgbImage>,
    alpha: Arc<GrayImage>,
    scene: Arc<Scene>,
    medium: Arc<dyn Medium>,
    look: Option<Look>,
    orientation: Orientation,
    plate: Arc<Plate>,
}

impl Work {
    fn lay(&self, options: &SkyReplaceOptions) -> Result<Composite, String> {
        composite(
            &self.base,
            &self.alpha,
            &self.scene,
            &self.plate,
            options,
            &*self.medium,
        )
        .map_err(|e| e.to_string())
    }
}

fn work(
    app: &tauri::AppHandle,
    path: Option<&str>,
    plate: &str,
    size: Size,
) -> Result<Work, String> {
    // A plate name is a file in the library, never a path.
    if plate.contains('/') || plate.contains('\\') || plate.starts_with('.') {
        return Err("Not a sky plate".into());
    }
    let state = app.state::<AppState>();
    let with = |plate: Arc<Plate>| -> Result<Work, String> {
        let guard = state.sky_session.lock().unwrap();
        let s = guard
            .as_ref()
            .filter(|s| path.is_none_or(|p| p == s.path))
            .ok_or("Detect the sky first.")?;
        let (base, alpha) = match size {
            Size::Quick => (s.ground.quick.clone(), s.sky.quick.clone()),
            Size::Canvas => (s.ground.canvas.clone(), s.sky.canvas.clone()),
            Size::Full => (
                s.ground.full.clone(),
                Arc::new(orient_mask(&s.sky.alpha, s.orientation)),
            ),
        };
        Ok(Work {
            base,
            alpha,
            scene: s.sky.scene.clone(),
            medium: s.ground.medium.clone(),
            look: s.ground.look.clone(),
            orientation: s.orientation,
            plate,
        })
    };
    let held = {
        let guard = state.sky_session.lock().unwrap();
        let s = guard.as_ref().ok_or("Detect the sky first.")?;
        let plate = s.plates.iter().find(|(name, _)| name == plate);
        plate.map(|(_, p)| p.clone())
    };
    if let Some(ready) = held {
        return with(ready);
    }
    // Opened without holding the session: a big sky takes a moment, and
    // everything else about the panel goes on meanwhile.
    let image = image::open(skies_dir(app)?.join(plate))
        .map_err(|e| format!("Could not open {plate}: {e}"))?;
    let ready = Arc::new(Plate::new(&image));
    if let Some(s) = state.sky_session.lock().unwrap().as_mut() {
        s.plates.retain(|(name, _)| name != plate);
        s.plates.push((plate.to_string(), ready.clone()));
        let excess = s.plates.len().saturating_sub(PLATES_HELD);
        s.plates.drain(..excess);
    }
    with(ready)
}

/// Patch data in the shape the fill tool writes, the way up the photo is
/// stored. `look`: for a RAW, what puts the sky into its light.
pub fn encode_patch(made: Composite, o: Orientation, look: Option<&Look>) -> Result<Value, String> {
    let light = match made.relight {
        Some(mut light) => {
            if let Some(look) = look {
                light.haze = look.stored(light.haze);
            }
            light.map = unorient(light.map, o);
            Some(light.to_json()?)
        }
        None => None,
    };
    let (color, mask) = rayon::join(
        || {
            let mut bytes = Cursor::new(Vec::new());
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
                .encode_image(&unorient(made.color, o))
                .map(|_| general_purpose::STANDARD.encode(bytes.get_ref()))
                .map_err(|e| e.to_string())
        },
        || {
            let mut bytes = Cursor::new(Vec::new());
            unorient(made.mask, o)
                .write_to(&mut bytes, ImageFormat::Png)
                .map(|_| general_purpose::STANDARD.encode(bytes.get_ref()))
                .map_err(|e| e.to_string())
        },
    );
    let mut patch = serde_json::json!({
        "color": color?,
        "mask": mask?,
        "encoding": if look.is_some() { "gamma" } else { "linear" },
    });
    if let Some(look) = look {
        patch["rawScale"] = CHART_SCALE.into();
        patch["look"] = look.to_json()?;
    }
    if let Some(light) = light {
        patch["light"] = light;
    }
    Ok(patch)
}

fn coverage(alpha: &GrayImage) -> f32 {
    alpha.pixels().filter(|p| p[0] > 127).count() as f32 / alpha.pixels().len().max(1) as f32
}

fn fit(w: u32, h: u32, edge: u32) -> (u32, u32) {
    let s = (edge as f32 / w.max(h) as f32).min(1.0);
    (
        ((w as f32 * s).round() as u32).max(1),
        ((h as f32 * s).round() as u32).max(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn sky_photo() -> (RgbImage, GrayImage) {
        let photo = RgbImage::from_fn(64, 48, |_, y| {
            if y < 24 {
                Rgb([200, 210, 220])
            } else {
                Rgb([60, 80, 40])
            }
        });
        let alpha = GrayImage::from_fn(64, 48, |_, y| image::Luma([if y < 24 { 255 } else { 0 }]));
        (photo, alpha)
    }

    fn decode(v: &serde_json::Value, key: &str) -> DynamicImage {
        image::load_from_memory(
            &general_purpose::STANDARD
                .decode(v[key].as_str().unwrap())
                .unwrap(),
        )
        .unwrap()
    }

    fn stroke(erase: bool, points: &[(f64, f64)]) -> SkyStroke {
        SkyStroke {
            erase,
            size: 0.1,
            feather: 0.0,
            points: points.iter().map(|&(x, y)| StrokePoint { x, y }).collect(),
            orientation_steps: 0,
            flip_horizontal: false,
            flip_vertical: false,
            rotation: 0.0,
        }
    }

    #[test]
    fn brushing_adds_and_takes_away_sky_in_order() {
        let (_, detected) = sky_photo();
        // Add a patch of sky in the ground, then take some of the sky away.
        let add = stroke(false, &[(0.2, 0.8), (0.4, 0.8)]);
        let erase = stroke(true, &[(0.7, 0.2)]);
        let painted = paint_strokes(&detected, &[add.clone(), erase.clone()]);
        assert_eq!(painted.get_pixel(19, 38)[0], 255, "brushed ground is sky");
        assert_eq!(painted.get_pixel(5, 40)[0], 0, "unbrushed ground is not");
        assert_eq!(painted.get_pixel(44, 9)[0], 0, "erased sky is gone");
        assert_eq!(
            painted.get_pixel(10, 5)[0],
            255,
            "the rest of the sky stays"
        );
        // Order matters: adding back over an erase restores it.
        let again = paint_strokes(&detected, &[erase, stroke(false, &[(0.7, 0.2)])]);
        assert_eq!(again.get_pixel(44, 9)[0], 255);
    }

    #[test]
    fn a_feathered_brush_fades_out() {
        let (_, detected) = sky_photo();
        let mut soft = stroke(false, &[(0.5, 0.85)]);
        soft.size = 0.4;
        soft.feather = 1.0;
        let painted = paint_strokes(&detected, &[soft]);
        let centre = painted.get_pixel(32, 41)[0];
        let rim = painted.get_pixel(32 + 10, 41)[0];
        assert!(centre > 240, "centre {centre}");
        assert!(rim > 0 && rim < centre, "rim {rim} should be partial");
    }

    #[test]
    fn strokes_follow_the_way_the_photo_is_turned() {
        let (_, detected) = sky_photo();
        // Turned a quarter clockwise, the shown top-left is the stored
        // bottom-left: brushing there adds sky at the stored bottom-left.
        let mut turned = stroke(false, &[(0.05, 0.05)]);
        turned.orientation_steps = 1;
        let painted = paint_strokes(&detected, &[turned]);
        assert_eq!(painted.get_pixel(2, 46)[0], 255);
        assert_eq!(painted.get_pixel(61, 46)[0], 0);
    }

    #[test]
    fn a_patch_is_turned_back_to_the_way_the_photo_is_stored() {
        let (stored, alpha) = sky_photo();
        // The same photo lying on its side, shown upright.
        let o = Orientation {
            steps: 1,
            flip_horizontal: true,
            flip_vertical: false,
        };
        let lying = unorient(stored.clone(), o);
        let lying_alpha = unorient(alpha.clone(), o);
        assert_eq!(orient_mask(&lying_alpha, o), alpha);
        assert_eq!(
            orient(&DynamicImage::ImageRgb8(lying.clone()), o).to_rgb8(),
            stored
        );
        let plate = Plate::new(&DynamicImage::ImageRgb8(RgbImage::from_fn(
            96,
            64,
            |_, y| Rgb([20, 40, 120 + y as u8]),
        )));
        let scene = Scene::read(&stored, &alpha);
        let options = SkyReplaceOptions::auto_match();
        let lay = |o| {
            let made = composite(
                &stored,
                &alpha,
                &scene,
                &plate,
                &options,
                &crate::sky_light::AsShown,
            )
            .unwrap();
            encode_patch(made, o, None).unwrap()
        };
        let (upright, turned) = (lay(Orientation::default()), lay(o));
        let mask = decode(&turned, "mask").to_luma8();
        assert_eq!(mask.dimensions(), (48, 64), "as the photo is stored");
        assert_eq!(orient_mask(&mask, o), decode(&upright, "mask").to_luma8());
        assert_eq!(upright["encoding"], "linear");
        assert!(upright["light"]["map"].is_string(), "it is relit");
        // Nothing of the ground is stored.
        let mask = decode(&upright, "mask").to_luma8();
        assert_eq!(mask.get_pixel(10, 5)[0], 255, "sky must be covered");
        assert_eq!(mask.get_pixel(10, 45)[0], 0, "the ground must not be");
    }
}
