//! The one application entry point shared by v3 previews and file exports.
use super::{
    ColorEngine, RenderedFrame,
    config::*,
    controls::Controls,
    input::DecodedFrame,
    plan::{Look, LookSpace, RenderPlan},
    spaces,
};
use crate::{AppState, image_processing::GpuContext};
use anyhow::{Context, Result, ensure};
use image::{DynamicImage, GenericImageView};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::{
    sync::{Arc, Mutex, Weak},
    time::SystemTime,
};

/// What a decoded source is: the photo's file and version, the input
/// captures and RAW recovery it was developed with, and how fully.
#[derive(Clone, PartialEq)]
struct SourceKey {
    path: PathBuf,
    length: u64,
    modified: SystemTime,
    input_digest: Option<String>,
    source_digest: String,
    recovery: super::raw::Recovery,
    /// A RAW's camera profile; nothing for other photos.
    profile: Option<super::camera_profile::ProfileId>,
    quality: Quality,
}

pub struct SourceCache {
    key: SourceKey,
    pub frame: Arc<DecodedFrame>,
}

/// What a decoded picture costs to keep.
fn frame_bytes(frame: &DecodedFrame) -> usize {
    frame.pixels.as_raw().len() * 4
        + frame.unrecovered.as_ref().map_or(0, |u| {
            u.pixels.len() * std::mem::size_of::<(u32, [f32; 3])>()
        })
}

/// The decoded photos, most recently used last: the open one and, while they
/// fit the budget, the ones just before it, so going back to a photo just
/// seen does not decode it again. A 24-megapixel picture is about 384 MB.
#[derive(Default)]
pub struct Sources(Vec<SourceCache>);

impl Sources {
    const KEEP: usize = 3;
    /// Never more than this between them unless the newest alone is larger.
    const BUDGET: usize = 1 << 30;

    /// The picture `key` names, now the most recently used.
    fn find(&mut self, key: &SourceKey) -> Option<Arc<DecodedFrame>> {
        let i = self.0.iter().position(|c| c.key == *key)?;
        let entry = self.0.remove(i);
        let frame = entry.frame.clone();
        self.0.push(entry);
        Some(frame)
    }

    /// The picture `key` names, leaving the order alone: a look from a side
    /// job (saving the photo just left) must not push out the open one.
    fn peek(&self, key: &SourceKey) -> Option<Arc<DecodedFrame>> {
        self.0
            .iter()
            .find(|c| c.key == *key)
            .map(|c| c.frame.clone())
    }

    fn put(&mut self, entry: SourceCache) {
        self.0.retain(|c| c.key != entry.key);
        self.0.push(entry);
        let total = |v: &Vec<SourceCache>| v.iter().map(|c| frame_bytes(&c.frame)).sum::<usize>();
        while self.0.len() > Self::KEEP
            || (self.0.len() > 1 && total(&self.0) > crate::computer::room(Self::BUDGET))
        {
            self.0.remove(0);
        }
    }

    /// Whether any picture of the photo at `path` is decoded.
    fn holds(&self, path: &Path) -> bool {
        self.0.iter().any(|c| c.key.path == path)
    }

    /// Let go of every picture but those of `open`; what that came to.
    fn keep_only(&mut self, open: Option<&Path>) -> usize {
        let mut freed = 0;
        self.0.retain(|c| {
            let keep = open.is_some_and(|p| c.key.path == p);
            if !keep {
                freed += frame_bytes(&c.frame);
            }
            keep
        });
        freed
    }
}

/// What a decoded picture was found to be, kept after the picture itself is
/// let go: the sidecar's interpretation snapshot records it on every save,
/// and must not decode the photo again for that.
#[derive(Clone)]
struct Summary {
    color: SourceColor,
    provenance: super::input::InputProvenance,
    width: u32,
    height: u32,
}

impl Summary {
    fn of(frame: &DecodedFrame) -> Self {
        Self {
            color: frame.color.clone(),
            provenance: frame.provenance.clone(),
            width: frame.pixels.width(),
            height: frame.pixels.height(),
        }
    }
}

/// How much of the source to develop. Thumbnails never share a cache with
/// the editor, so this cannot leak a fast demosaic into an edit (the other
/// way round is fine: a thumbnail uses the editor's full decode when it
/// has one, see `V3Caches::aside`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    /// Full demosaic; what the editor and exports use.
    Full,
    /// Speed demosaic for RAW, for pictures that will be shown small.
    Thumbnail,
}

/// Everything a render remembers between calls, for one consumer. The
/// editor's set lives in `AppState`; thumbnails, size estimates and other
/// side jobs get a fresh set, so browsing the library cannot evict the
/// decoded photo the editor is working on.
/// A cache keeping its two most recently used entries. The editor alternates
/// sizes — a fast one while a slider moves, the full one when it stops, and
/// zoomed in, the size the visible region is shown at — and with one slot
/// each switch rebuilt the prepared image and its neighbourhood (a second at
/// full size).
/// What a cache entry costs to keep, so the caches can hold to a budget.
pub trait Weigh {
    fn bytes(&self) -> usize;
}

pub struct Slots<T>(Vec<T>);

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: Weigh> Slots<T> {
    /// Keep only the smallest entry (the picture on screen), letting go of
    /// a full-size one; what that came to.
    pub fn keep_smallest(&mut self) -> usize {
        let Some(smallest) = (0..self.0.len()).min_by_key(|&i| self.0[i].bytes()) else {
            return 0;
        };
        let keep = self.0.swap_remove(smallest);
        let freed = self.clear();
        self.0.push(keep);
        freed
    }

    /// A zoomed-in editor moves between up to five sizes of the same picture:
    /// the whole on screen, the whole while a slider moves (two sizes), the
    /// region at its zoom size and the region while a slider moves.
    const KEEP: usize = 5;
    /// Never more than this between them unless one alone is larger.
    const BUDGET: usize = 768 << 20;

    /// The entry `hit` accepts, now the most recently used.
    pub fn find(&mut self, hit: impl Fn(&T) -> bool) -> Option<&T> {
        let i = self.0.iter().position(hit)?;
        let entry = self.0.remove(i);
        self.0.push(entry);
        self.0.last()
    }

    pub fn put(&mut self, entry: T) {
        self.0.push(entry);
        let total = |v: &Vec<T>| v.iter().map(Weigh::bytes).sum::<usize>();
        while self.0.len() > Self::KEEP
            || (self.0.len() > 1 && total(&self.0) > crate::computer::room(Self::BUDGET))
        {
            self.0.remove(0);
        }
    }

    /// Let go of every entry; what that came to.
    pub fn clear(&mut self) -> usize {
        let freed = self.0.iter().map(Weigh::bytes).sum();
        self.0.clear();
        freed
    }
}

/// A cached stage's picture at half precision: half the memory of 32-bit
/// floats, and plenty for scene-linear light (about 0.05% steps). Every
/// render uses the rounded picture, cached or freshly made, so the two can
/// never differ.
pub struct HalfImage {
    width: u32,
    height: u32,
    data: Vec<half::f16>,
}

impl HalfImage {
    fn new(pixels: &image::Rgba32FImage) -> Self {
        use rayon::prelude::*;
        Self {
            width: pixels.width(),
            height: pixels.height(),
            data: pixels
                .as_raw()
                .par_iter()
                .map(|&v| half::f16::from_f32(v))
                .collect(),
        }
    }

    /// The part at pixel rectangle `(x, y, w, h)`, as 32-bit floats: a
    /// zoomed-in region needs no more of the picture than that.
    fn crop(&self, (x, y, w, h): (u32, u32, u32, u32)) -> Arc<DynamicImage> {
        use rayon::prelude::*;
        let stride = self.width as usize * 4;
        let data: Vec<f32> = (y as usize..(y + h) as usize)
            .into_par_iter()
            .flat_map_iter(|row| {
                let start = row * stride + x as usize * 4;
                self.data[start..start + w as usize * 4]
                    .iter()
                    .map(|v| v.to_f32())
            })
            .collect();
        Arc::new(DynamicImage::ImageRgba32F(
            image::Rgba32FImage::from_raw(w, h, data).expect("a crop keeps its own size"),
        ))
    }

    /// The haze colour of the whole picture (`detail::airlight`), read
    /// straight from the stored values.
    fn airlight(&self) -> [f32; 3] {
        super::detail::airlight_of(self.data.len() / 4, |i| {
            std::array::from_fn(|c| self.data[i * 4 + c].to_f32())
        })
    }

    fn picture(&self) -> Arc<DynamicImage> {
        use rayon::prelude::*;
        let data: Vec<f32> = self.data.par_iter().map(|v| v.to_f32()).collect();
        Arc::new(DynamicImage::ImageRgba32F(
            image::Rgba32FImage::from_raw(self.width, self.height, data)
                .expect("a cached picture keeps its own size"),
        ))
    }
}

impl Weigh for PreparedCache {
    fn bytes(&self) -> usize {
        self.image.data.len() * 2
    }
}
impl Weigh for DetailCache {
    fn bytes(&self) -> usize {
        self.image.data.len() * 2
    }
}
impl Weigh for NeighbourhoodCache {
    fn bytes(&self) -> usize {
        self.blurs.len() * 16
    }
}

/// A prepared picture, the haze colour its map was read against, and the map.
type KeptHaze = (Weak<HalfImage>, [f32; 3], Arc<super::detail::HazeMap>);

#[derive(Default)]
pub struct V3Caches {
    source: Mutex<Sources>,
    /// Kept for more photos than `Sources` ever holds: a few hundred bytes
    /// each.
    summaries: Mutex<std::collections::VecDeque<(SourceKey, Summary)>>,
    pub prepared: Mutex<Slots<PreparedCache>>,
    pub detail: Mutex<Slots<DetailCache>>,
    pub neighbourhood: Mutex<Slots<NeighbourhoodCache>>,
    pub sampling: Mutex<Option<(u64, Arc<DynamicImage>)>>,
    /// Held while that picture is made, so the highlight and the render that
    /// both want it when a mask is drawn make it once.
    sampling_made: Mutex<()>,
    pub masks: Mutex<std::collections::HashMap<u64, Arc<image::GrayImage>>>,
    /// The photograph's own colour noise (detail::photo_colour_noise),
    /// measured once so every render of it, preview, zoomed region or
    /// export, reduces it alike. Held by a weak reference: remembering the
    /// measurement must not keep a decoded picture of hundreds of megabytes
    /// alive after everything else has let it go.
    noise: Mutex<Option<(Weak<DecodedFrame>, f32)>>,
    /// Where the whole prepared picture's tones sit, for renders of part of
    /// it (the tone sliders adapt to the whole photo, not the part shown).
    tones: Mutex<Option<(std::sync::Weak<HalfImage>, super::plan::PhotoTones)>>,
    /// The whole photo's light (`PhotoLight`), measured once per photo.
    light: Mutex<Option<(Weak<DecodedFrame>, PhotoLight)>>,
    /// How hazy each part of the prepared picture shown is (`haze_map`).
    haze: Mutex<Option<KeptHaze>>,
    /// The RAW last developed for the editor, and through which profile:
    /// what its patches must be made from.
    shown: Mutex<Option<(PathBuf, super::camera_profile::ProfileId)>>,
}

impl V3Caches {
    const SUMMARIES: usize = 64;

    pub(crate) fn shown_profile(&self, path: &Path) -> Option<super::camera_profile::ProfileId> {
        self.shown
            .lock()
            .ok()?
            .as_ref()
            .filter(|(p, _)| p == path)
            .map(|(_, profile)| profile.clone())
    }

    /// A set of its own for a side job on `path` (an export, a thumbnail, a
    /// size estimate), so it never waits on the editor's caches or pushes
    /// the editor's pictures out of them (a full-size export's stages are
    /// half a gigabyte each), and is let go of when the job is done. It
    /// starts with what the editor has already decoded of that photo, and
    /// what the photo's range masks sample, so the job need not decode it
    /// again; borrowing them changes nothing of the editor's, not even the
    /// order its pictures are kept in.
    fn aside(editor: &V3Caches, path: &str) -> Self {
        let (path, _) = crate::file_management::parse_virtual_path(path);
        let frames: Vec<SourceCache> = editor
            .source
            .lock()
            .map(|c| {
                c.0.iter()
                    .filter(|c| c.key.path == path)
                    .map(|c| SourceCache {
                        key: c.key.clone(),
                        frame: c.frame.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        // Only with the picture: these were made from the editor's decode.
        let (sampling, noise) = if frames.is_empty() {
            (None, None)
        } else {
            (
                editor.sampling.lock().ok().and_then(|c| c.clone()),
                editor.noise.lock().ok().and_then(|c| c.clone()),
            )
        };
        Self {
            source: Mutex::new(Sources(frames)),
            sampling: Mutex::new(sampling),
            sampling_made: Mutex::new(()),
            noise: Mutex::new(noise),
            ..Self::default()
        }
    }

    /// Zoomed back out: the full-size stages behind the sharp region are no
    /// longer needed; the whole picture on screen keeps its own.
    pub fn release_full_size(&self) {
        if let Ok(mut c) = self.prepared.lock() {
            c.keep_smallest();
        }
        if let Ok(mut c) = self.detail.lock() {
            c.keep_smallest();
        }
        if let Ok(mut c) = self.neighbourhood.lock() {
            c.keep_smallest();
        }
    }

    /// The decoded picture used last: the open photo's.
    pub fn newest_source(&self) -> Option<Arc<DecodedFrame>> {
        self.source
            .lock()
            .ok()
            .and_then(|c| c.0.last().map(|c| c.frame.clone()))
    }

    /// Whether a picture of the photo at `path` (a virtual copy's too) is
    /// decoded, so opening it again will not decode it.
    pub fn holds_source(&self, path: &str) -> bool {
        let (path, _) = crate::file_management::parse_virtual_path(path);
        self.source.lock().is_ok_and(|c| c.holds(&path))
    }

    /// Let go of what can be rebuilt, when the system is short of memory,
    /// and say about how many bytes that was. Under a warning: every other
    /// photo's decoded picture, the full-size stages behind a zoomed view
    /// (the picture on screen keeps its own) and the masks' pictures.
    /// Under critical pressure: everything, the open photo's decoded
    /// picture too (decoded again on the next render).
    pub fn trim(&self, open: Option<&str>, critical: bool) -> usize {
        let open = open
            .filter(|_| !critical)
            .map(|p| crate::file_management::parse_virtual_path(p).0);
        let mut freed = 0;
        if let Ok(mut c) = self.source.lock() {
            freed += c.keep_only(open.as_deref());
        }
        if critical && let Ok(mut c) = self.noise.lock() {
            *c = None;
        }
        if let Ok(mut c) = self.prepared.lock() {
            freed += if critical {
                c.clear()
            } else {
                c.keep_smallest()
            };
        }
        if let Ok(mut c) = self.detail.lock() {
            freed += if critical {
                c.clear()
            } else {
                c.keep_smallest()
            };
        }
        if let Ok(mut c) = self.neighbourhood.lock() {
            freed += if critical {
                c.clear()
            } else {
                c.keep_smallest()
            };
        }
        if let Ok(mut c) = self.sampling.lock()
            && let Some((_, image)) = c.take()
        {
            freed += image.as_bytes().len();
        }
        if let Ok(mut c) = self.masks.lock() {
            freed += c.values().map(|m| m.as_raw().len()).sum::<usize>();
            c.clear();
        }
        freed += super::patches::clear_layers();
        freed
    }

    /// A different photo is being opened: forget everything made from the
    /// last one's picture, but keep the decoded pictures themselves (within
    /// their budget), so going back to it does not decode it again.
    pub fn open(&self) {
        super::patches::clear_layers();
        if let Ok(mut c) = self.noise.lock() {
            *c = None;
        }
        if let Ok(mut c) = self.tones.lock() {
            *c = None;
        }
        if let Ok(mut c) = self.light.lock() {
            *c = None;
        }
        if let Ok(mut c) = self.prepared.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.detail.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.neighbourhood.lock() {
            c.clear();
        }
        if let Ok(mut c) = self.sampling.lock() {
            *c = None;
        }
        if let Ok(mut c) = self.masks.lock() {
            c.clear();
        }
    }

    /// Forget everything, decoded pictures included.
    pub fn clear(&self) {
        self.open();
        if let Ok(mut c) = self.source.lock() {
            c.keep_only(None);
        }
        if let Ok(mut c) = self.summaries.lock() {
            c.clear();
        }
    }

    fn remember_summary(&self, key: &SourceKey, frame: &DecodedFrame) {
        if let Ok(mut c) = self.summaries.lock() {
            c.retain(|(k, _)| k != key);
            c.push_back((key.clone(), Summary::of(frame)));
            while c.len() > Self::SUMMARIES {
                c.pop_front();
            }
        }
    }

    /// What the picture `key` names was found to be, without decoding it.
    fn summary(&self, key: &SourceKey) -> Option<Summary> {
        if let Some(frame) = self.source.lock().ok().and_then(|c| c.peek(key)) {
            return Some(Summary::of(&frame));
        }
        self.summaries
            .lock()
            .ok()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, s)| s.clone())
    }
}
pub struct EngineCache {
    device: Arc<wgpu::Device>,
    engine: ColorEngine,
}

/// The app's one GPU renderer, locked for each pass it runs and no longer:
/// the CPU work between a render's passes (local detail, mask blends) must
/// not hold up thumbnails and exports rendering alongside.
struct SharedEngine<'a> {
    state: &'a AppState,
    context: &'a GpuContext,
}

impl SharedEngine<'_> {
    fn with<T>(&self, pass: impl FnOnce(&ColorEngine) -> Result<T>) -> Result<T> {
        let mut cache = self
            .state
            .v3_engine
            .lock()
            .map_err(|_| anyhow::anyhow!("V3 renderer unavailable"))?;
        if cache
            .as_ref()
            .is_none_or(|c| !Arc::ptr_eq(&c.device, &self.context.device))
        {
            *cache = Some(EngineCache {
                device: self.context.device.clone(),
                engine: ColorEngine::new(self.context.clone())?,
            });
        }
        pass(&cache.as_ref().unwrap().engine)
    }

    fn render(
        &self,
        input: &image::Rgba32FImage,
        plan: &RenderPlan,
        capture: bool,
    ) -> Result<RenderedFrame> {
        self.with(|engine| engine.render(input, plan, capture))
    }

    fn render_graded(
        &self,
        input: &image::Rgba32FImage,
        plan: &RenderPlan,
    ) -> Result<image::Rgba32FImage> {
        self.with(|engine| engine.render_graded(input, plan))
    }
}
pub struct DetailCache {
    source: Arc<DecodedFrame>,
    key: u64,
    /// The part of the picture this was made over (`part_to_make`); the
    /// whole when `None`.
    window: Option<super::renderer::Rect>,
    image: HalfImage,
}

/// A render of part of the picture: the part asked for, and the larger part
/// actually processed (the margin every filter in use needs, so the part
/// asked for comes out exactly as in a render of the whole), as pixel
/// rectangles `(x, y, w, h)` of the whole picture at this size.
#[derive(Clone, Copy)]
struct Window {
    rect: (u32, u32, u32, u32),
    ext: (u32, u32, u32, u32),
    /// The larger part the spatial stages are made over and cached for once
    /// the view pans (`kept_window`, `part_to_make`), so a pan nearby finds
    /// them made; cut to `ext` for the render.
    kept: (u32, u32, u32, u32),
    /// A band of an export: its detail is made (and `kept`) for the whole
    /// picture, once, in strips of its own.
    band: bool,
}

/// How much of the picture to render.
#[derive(Clone, Copy)]
enum Area {
    Whole,
    /// The part at normalised `(x, y, w, h)`.
    Region((f32, f32, f32, f32)),
    /// This band, counted from the top, of the `export_bands` a large
    /// picture is exported in; the whole when it is not, or cannot be.
    Band(u32),
}

/// How many bands a picture of this size is exported in. All in one go, a
/// 33-megapixel photo's stages came to 5 GB; in bands of about seven
/// megapixels they are under 1.5 GB, for a twentieth more time. Half that
/// size where memory is short.
fn export_bands((width, height): (u32, u32)) -> u32 {
    let pixels = u64::from(width) * u64::from(height);
    let band = crate::computer::room(7_000_000) as u64;
    pixels.div_ceil(band).clamp(1, 32) as u32
}

/// The rows of band `i` of `n`.
fn band_rect((width, height): (u32, u32), i: u32, n: u32) -> super::renderer::Rect {
    let row = |i: u32| (u64::from(height) * u64::from(i) / u64::from(n)) as u32;
    (0, row(i), width, row(i + 1) - row(i))
}

/// Whether a cache entry made over `held` (`None`: the whole picture) has
/// everything a render of `needed` reads. Any part containing the window
/// gives its pixels exactly: a larger part only puts its edges further away.
fn covers(held: Option<super::renderer::Rect>, needed: Option<super::renderer::Rect>) -> bool {
    match (held, needed) {
        (None, None) => true,
        (Some(h), Some(n)) => {
            h.0 <= n.0 && h.1 <= n.1 && n.0 + n.2 <= h.0 + h.2 && n.1 + n.3 <= h.1 + h.3
        }
        _ => false,
    }
}

/// `needed` as a rectangle within `held`, which contains it.
fn within(held: super::renderer::Rect, needed: super::renderer::Rect) -> super::renderer::Rect {
    (needed.0 - held.0, needed.1 - held.1, needed.2, needed.3)
}

pub struct NeighbourhoodCache {
    source: Arc<DecodedFrame>,
    key: u64,
    /// As `DetailCache::window`.
    window: Option<super::renderer::Rect>,
    blurs: Arc<Vec<[f32; 4]>>,
    tones: super::plan::PhotoTones,
}
pub struct PreparedCache {
    /// The photograph's size after geometry, before any preview downscale.
    full: (u32, u32),
    source: Arc<DecodedFrame>,
    transform: u64,
    patches: u64,
    dimension: Option<u32>,
    image: Arc<HalfImage>,
    offset: (f32, f32),
    scale: f32,
}

fn float_pixels(image: &DynamicImage) -> std::borrow::Cow<'_, image::Rgba32FImage> {
    match image.as_rgba32f() {
        Some(pixels) => std::borrow::Cow::Borrowed(pixels),
        None => std::borrow::Cow::Owned(image.to_rgba32f()),
    }
}

pub fn source(state: &AppState, path: &str) -> Result<Arc<DecodedFrame>> {
    source_with_edits(state, path, &serde_json::json!({}))
}

pub fn source_with_edits(state: &AppState, path: &str, edits: &Value) -> Result<Arc<DecodedFrame>> {
    source_for(
        &state.v3,
        path,
        &super::identity::resolve(state, edits)?,
        Quality::Full,
    )
}

/// The installed input captures for this render, if any.
fn captured_input(pair: &super::identity::Resolved) -> Result<Option<super::cube::CapturedInput>> {
    let Some(srgb) = &pair.input else {
        return Ok(None);
    };
    Ok(Some(super::cube::CapturedInput {
        srgb: super::cube::CubeLut::load(srgb)
            .context("Could not load the installed v3 input transform")?,
        p3: pair
            .input_p3
            .as_ref()
            .map(|p| super::cube::CubeLut::load(p))
            .transpose()
            .context("Could not load the installed v3 Display P3 input transform")?,
    }))
}

/// The picture v3 renders a photo from, before any edit: for a RAW, its own
/// development (RCD demosaic, calibration, its Lightroom default look),
/// linear in the source's primaries. Tools that make patches (heal, fill,
/// sky) must work from this, because v3 composites their pixels onto it:
/// patches made from any other development would not match the photo. So it
/// is the development the photo was last shown in: its edit's profile.
pub fn decoded_source(state: &AppState, path: &str) -> Result<Arc<DecodedFrame>> {
    // Patches are made at full size: never from a cloud photo's preview.
    let (source, _) = crate::file_management::parse_virtual_path(path);
    let _original = crate::smart_preview::need_original(&source);
    let mut pair = super::identity::resolve(state, &serde_json::json!({}))?;
    if let Some(profile) = state.v3.shown_profile(&source) {
        pair.profile = profile;
    }
    source_for(&state.v3, path, &pair, Quality::Full)
}

/// `edits` with the camera profile the photo open in the editor is shown
/// through, for pictures made of it with other settings (LUT swatches, what
/// Sky Replace matches a sky to).
pub fn in_shown_profile(state: &AppState, path: &str, mut edits: Value) -> Value {
    let (source, _) = crate::file_management::parse_virtual_path(path);
    if let Some(profile) = state.v3.shown_profile(&source) {
        edits[super::camera_profile::KEY] = profile.as_str().into();
    }
    edits
}

/// A RAW as patch-making tools must see it: v3's decoded picture, divided by
/// its `raw_patch_scale` so it fits the eight bits patches are stored in.
/// Patches made from it keep that scale (`patches::tag_raw_scale`).
pub fn raw_patch_base(
    state: &AppState,
    path: &str,
) -> Result<(DynamicImage, super::patches::RawScales)> {
    use rayon::prelude::*;
    let frame = decoded_source(state, path)?;
    let scales = super::patches::RawScales::of(&frame);
    let scale = scales.now;
    let (w, h) = frame.pixels.dimensions();
    let rgb: Vec<f32> = frame
        .pixels
        .as_raw()
        .par_chunks(4)
        .flat_map_iter(|p| [p[0] / scale, p[1] / scale, p[2] / scale])
        .collect();
    let base = image::Rgb32FImage::from_raw(w, h, rgb).context("raw patch base")?;
    Ok((DynamicImage::ImageRgb32F(base), scales))
}

/// The light the photo's colours stand for, for Sky Replace; for a RAW, how
/// its light comes out on screen: read from a chart rendered in it.
pub enum SkyLight {
    Picture(Box<dyn crate::sky_light::Medium>),
    Raw(crate::sky_light::RawLight),
}

pub fn sky_light(context: &GpuContext, state: &AppState, path: &str) -> Result<SkyLight> {
    use crate::sky_light::{AsShown, CHART_SCALE, Grid, LIGHT_GRID, RawLight, SceneLight, chart};
    use base64::Engine as _;
    let frame = decoded_source(state, path)?;
    if !crate::formats::is_raw_file(path) {
        let pair = super::identity::resolve(state, &serde_json::json!({}))?;
        let captured = captured_input(&pair)?.filter(|_| frame.rendered_origin);
        let Some(captured) = captured else {
            return Ok(SkyLight::Picture(Box::new(AsShown)));
        };
        let colours = Grid::points(LIGHT_GRID).collect();
        let light = super::patches::scene_light_of(&frame, &captured, colours)?;
        return Ok(SkyLight::Picture(Box::new(SceneLight::new(light))));
    }
    let size = frame.pixels.dimensions();
    let picture = chart(size);
    let long = picture.width().max(picture.height());
    let encode = |image: DynamicImage| -> Result<String> {
        let mut png = std::io::Cursor::new(Vec::new());
        image.write_to(&mut png, image::ImageFormat::Png)?;
        Ok(base64::engine::general_purpose::STANDARD.encode(png.get_ref()))
    };
    let everywhere = image::GrayImage::from_pixel(8, 8, image::Luma([255]));
    let edits = in_shown_profile(
        state,
        path,
        serde_json::json!({"processVersion": 3, "v3": {}, "aiPatches": [{
            "id": "sky-chart", "visible": true, "opacity": 100, "feather": 0,
            "patchData": {
                "color": encode(picture)?,
                "mask": encode(DynamicImage::ImageLuma8(everywhere))?,
                "encoding": "gamma",
                "rawScale": CHART_SCALE,
            },
        }]}),
    );
    let shown = render_file(context, state, path, &edits, Some(long))?;
    let shown = DynamicImage::ImageRgba8(shown.preview_rgba8()).to_rgb8();
    Ok(SkyLight::Raw(RawLight::read(&shown, size)))
}

/// What identifies a photo's decoded picture, and how it is to be read.
struct Located {
    key: SourceKey,
    /// The photo's bytes, when hashing them had to read them.
    bytes: Option<Vec<u8>>,
    /// Developed from its smart preview: the photo is only in the cloud.
    stands_in: bool,
    input: Option<super::cube::CapturedInput>,
}

/// Where the picture of `path` is developed from, and what identifies it,
/// without decoding anything. A photo only in the cloud is developed from
/// its smart preview, which stands in for it at its own size: reading the
/// photo would download it. The preview is identified by its file's version
/// (only its header is read), so a render that finds its picture cached,
/// and a range mask asking which picture it samples, never decode it.
fn locate(path: &Path, pair: &super::identity::Resolved, quality: Quality) -> Result<Located> {
    let meta = std::fs::metadata(path)?;
    let stands_in = crate::smart_preview::may_stand_in(path)
        && crate::cloud_files::is_cloud_only(path)
        && crate::smart_preview::is_current(path);
    let (source_digest, bytes) = if stands_in {
        let preview = super::file_version::version(&crate::smart_preview::path_for(path))?;
        (format!("preview:{preview:?}"), None)
    } else {
        super::file_version::digest(path, false)?
    };
    // Decode depends on the installed input transforms too, not just the
    // photo's filename. Do not silently keep old pixels after replacing one.
    let input = captured_input(pair)?;
    Ok(Located {
        key: SourceKey {
            path: path.to_path_buf(),
            length: meta.len(),
            modified: meta.modified()?,
            input_digest: input.as_ref().map(|c| c.digest()),
            source_digest,
            recovery: pair.recovery,
            profile: crate::formats::is_raw_file(path).then(|| pair.profile.clone()),
            quality,
        },
        bytes,
        stands_in,
        input,
    })
}

/// The RAW decoder panics on some malformed files instead of failing. Here
/// that would take the render (or the whole photo's opening) down with it:
/// make it an error the editor can show.
fn decode_raw_guarded(
    bytes: &[u8],
    fast: bool,
    cancel: &dyn Fn() -> Result<()>,
) -> Result<DecodedFrame> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::raw::decode_raw(bytes, fast, cancel)
    }))
    .unwrap_or_else(|_| {
        Err(anyhow::anyhow!(
            "This RAW file could not be decoded: the decoder failed on it (the file may be damaged, or from a camera it does not support)"
        ))
    })
}

fn source_for(
    caches: &V3Caches,
    path: &str,
    pair: &super::identity::Resolved,
    quality: Quality,
) -> Result<Arc<DecodedFrame>> {
    source_for_cancellable(caches, path, pair, quality, &|| Ok(()))
}

/// `source_for`, giving up between the decoder's stages once `cancel` says
/// so (another photo was opened meanwhile).
fn source_for_cancellable(
    caches: &V3Caches,
    path: &str,
    pair: &super::identity::Resolved,
    quality: Quality,
    cancel: &dyn Fn() -> Result<()>,
) -> Result<Arc<DecodedFrame>> {
    let (path, _) = crate::file_management::parse_virtual_path(path);
    let wants_previews =
        crate::smart_preview::mode_for(&path) == crate::smart_preview::Mode::Previews;
    let Located {
        key,
        bytes,
        stands_in,
        input,
    } = locate(&path, pair, quality)?;
    if quality == Quality::Full
        && pair.profile_given
        && let Some(profile) = &key.profile
        && let Ok(mut shown) = caches.shown.lock()
    {
        *shown = Some((path.clone(), profile.clone()));
    }
    // The lock is held only to look, never while decoding: a decode takes
    // hundreds of milliseconds and must not block another render. A
    // thumbnail takes the full development when it is there already (the
    // editor's, lent by `V3Caches::aside`): no decode at all, and the same
    // picture at least as well developed.
    if let Some(frame) = caches.source.lock().ok().and_then(|mut c| {
        c.find(&key).or_else(|| {
            (quality == Quality::Thumbnail)
                .then(|| {
                    c.find(&SourceKey {
                        quality: Quality::Full,
                        ..key.clone()
                    })
                })
                .flatten()
        })
    }) {
        return Ok(frame);
    }
    let preview = if stands_in {
        crate::smart_preview::read_frame(&path).unwrap_or_else(|e| {
            log::warn!(
                "[preview] could not read {}'s preview: {e:#}",
                path.display()
            );
            None
        })
    } else {
        None
    };
    // The preview could not be read after all: the photo itself, then.
    let (key, bytes) = if stands_in && preview.is_none() {
        let (source_digest, bytes) = super::file_version::digest(&path, false)?;
        (
            SourceKey {
                source_digest,
                ..key
            },
            bytes,
        )
    } else {
        (key, bytes)
    };
    cancel()?;
    let is_raw = crate::formats::is_raw_file(&path);
    let mut frame = match preview {
        Some(frame) => frame,
        None => {
            let bytes = match bytes {
                Some(bytes) => bytes,
                None => std::fs::read(&path)?,
            };
            let frame = if is_raw {
                decode_raw_guarded(&bytes, quality == Quality::Thumbnail, cancel)?
            } else {
                super::input::decode_profiled_photo(&bytes)?
            };
            // A photo in a cloud folder, here for now: keep its preview (from
            // this full decode, before recovery and look, as it is developed)
            // so it can be shown once it is back in the cloud. Written off
            // the render path.
            if quality == Quality::Full
                && wants_previews
                && crate::smart_preview::in_cloud_folder(&path)
                && (!crate::smart_preview::is_current(&path)
                    || (frame.provenance.calibration.is_some()
                        && crate::smart_preview::lacks_calibration(&path)))
            {
                let pending = crate::smart_preview::prepare(&path, &frame);
                let photo = path.clone();
                std::thread::spawn(move || {
                    let exif = crate::exif_processing::read_exif_sidecar(&photo);
                    if let Err(e) = crate::smart_preview::write_pending(pending, exif) {
                        log::warn!(
                            "[preview] could not write {}'s preview: {e:#}",
                            photo.display()
                        );
                    }
                });
            }
            frame
        }
    };
    pair.recovery.apply(&mut frame);
    // A RAW opens through its camera's profile, as Lightroom opens it
    // (camera_profile.rs); a rendered photograph has its look already. One
    // that cannot (edited before there were profiles, a camera without one,
    // no captured transforms to show its picture by) gets the classic look.
    if is_raw {
        let profiled = match (&input, &pair.output) {
            _ if pair.profile.is_classic() => false,
            (Some(captured), Some(_)) => {
                frame.classic_patch_scale =
                    Some(super::patches::classic_patch_scale(&frame.pixels));
                match super::camera_profile::apply(&mut frame, &pair.profile, captured) {
                    Ok(()) => true,
                    Err(e) => {
                        log::warn!(
                            "{}: opened with the classic look, not profile {}: {e:#}",
                            path.display(),
                            pair.profile.as_str()
                        );
                        frame.provenance.warnings.push(format!(
                            "Shown with the classic look: its camera profile could not be used ({e:#})."
                        ));
                        false
                    }
                }
            }
            _ => false,
        };
        if !profiled {
            frame.classic_patch_scale = None;
            super::raw_look::apply(&mut frame.pixels);
            frame
                .provenance
                .interpretation
                .push_str(" + raw_look_lightroom_default_1");
        }
    }
    // A captured input transform turns a rendered photograph into scene data,
    // undoing whatever rendering it already carries, exactly as Resolve does
    // on import. After it the source is indistinguishable from a RAW's, so
    // everything downstream — including the captured output transform — is
    // already right for it. Done once here rather than per render: the
    // decoded source is cached.
    if frame.color.reference == ReferenceDomain::Display
        && let Some(captured) = &input
    {
        ensure!(
            pair.output.is_some(),
            "A captured v3 input transform requires its matching output transform"
        );
        // The sRGB capture covers sRGB 0..1 only. A Display P3 photo can
        // legitimately lie outside it: it takes the P3 capture when one is
        // installed, and is otherwise compressed into sRGB first. Either
        // way it stays on Resolve's path; before, one saturated pixel sent
        // the whole photo to the built-in rendering instead.
        let domain = captured.domain_for(&frame.pixels);
        captured.apply_as(domain, &mut frame.pixels);
        frame.color = SourceColor {
            primaries: Primaries::DavinciWideGamut,
            transfer: Transfer::Linear,
            reference: ReferenceDomain::Scene,
        };
        frame.rendered_origin = true;
        frame.input_domain = Some(domain);
        frame.provenance.transform_decision = match domain {
            super::cube::InputDomain::Srgb => "captured_input_to_linear_dwg_scene",
            super::cube::InputDomain::DisplayP3 => "captured_p3_input_to_linear_dwg_scene",
            super::cube::InputDomain::SrgbCompressed => {
                "compressed_into_srgb_then_captured_input_to_linear_dwg_scene"
            }
        }
        .into();
        frame
            .provenance
            .interpretation
            .push_str(" + captured_input_transform");
        if domain == super::cube::InputDomain::SrgbCompressed {
            let warning = "This photo has colours beyond sRGB and only an sRGB input transform is installed: its most saturated colours were compressed into sRGB before the transform. A Display P3 capture (input-transform-p3.cube) would keep them.";
            log::warn!("{warning}");
            frame.provenance.warnings.push(warning.into());
        }
        frame.provenance.warnings.push(format!(
            "Captured input transform digest: {}",
            captured.digest()
        ));
    }
    let frame = Arc::new(frame);
    if quality == Quality::Full {
        caches.remember_summary(&key, &frame);
    }
    if let Ok(mut cache) = caches.source.lock() {
        cache.put(SourceCache {
            key,
            frame: frame.clone(),
        });
    }
    Ok(frame)
}

/// Develop `path` for the editor before its first render asks, exactly as
/// that render will (the same saved edits, so the same captures and RAW
/// recovery): opening a photo then decodes it once, and the render finds it
/// ready. `cancel` is checked between the decoder's stages.
pub fn open_source(
    state: &AppState,
    path: &str,
    edits: &Value,
    cancel: &dyn Fn() -> Result<()>,
) -> Result<Arc<DecodedFrame>> {
    let normalized = super::migration::normalize(edits)?;
    let pair = super::identity::resolve(state, normalized.as_ref())?;
    source_for_cancellable(&state.v3, path, &pair, Quality::Full, cancel)
}

/// The shared settings of the previous engine that v3 reads as controls.
/// Clearing these, with `v3`, masks and the LUT, gives the picture before
/// any grading: what range masks and auto adjustment measure.
const SHARED_CONTROLS: &[&str] = &[
    "exposure",
    "brightness",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
];

pub(crate) fn ungraded(edits: &Value) -> Value {
    let mut neutral = edits.clone();
    neutral["v3"] = serde_json::json!({});
    neutral["masks"] = serde_json::json!([]);
    neutral["lutPath"] = Value::Null;
    for key in SHARED_CONTROLS {
        neutral[*key] = serde_json::json!(0);
    }
    neutral
}

pub fn controls(edits: &Value) -> Result<Controls> {
    controls_for(edits, false)
}

/// V3's own settings from the `v3` namespace, plus the controls it shares
/// with the previous engine, read by that engine's own parser so they are
/// scaled exactly as there. A mask's settings are parsed as a mask's.
fn controls_for(edits: &Value, mask: bool) -> Result<Controls> {
    let mut controls: Controls = if edits["v3"].is_null() {
        Controls::default()
    } else {
        serde_json::from_value(edits["v3"].clone()).context("Invalid v3 settings")?
    };
    // Beside `brightness` itself, which is not one of v3's own.
    controls.brightness_shown |= edits["brightnessShown"] == true;
    controls.tone = if mask {
        let m = crate::image_processing::get_mask_adjustments_from_json(edits);
        super::controls::Tone {
            exposure: m.exposure,
            brightness: m.brightness,
            contrast: m.contrast,
            // A mask's pivot is stored relative to the classic centre.
            pivot: 0.5 + m.contrast_pivot,
            highlights: m.highlights,
            shadows: m.shadows,
            whites: m.whites,
            blacks: m.blacks,
        }
    } else {
        let g = crate::image_processing::get_global_adjustments_from_json(edits, true, None);
        super::controls::Tone {
            exposure: g.exposure,
            brightness: g.brightness,
            contrast: g.contrast,
            pivot: g.contrast_pivot,
            highlights: g.highlights,
            shadows: g.shadows,
            whites: g.whites,
            blacks: g.blacks,
        }
    };
    controls.validate()?;
    Ok(controls)
}

pub fn validate_features(_edits: &Value) -> Result<()> {
    // Every feature the previous engine applies to the whole picture now has
    // a v3 definition; kept as the one place a future refusal would go.
    Ok(())
}

/// The creative LUT the edits ask for, with the input space it was made for.
/// The same settings the previous engine reads, so film simulations, presets
/// and copy/paste carry over; what is new is that the space decides where in
/// the pipeline the LUT goes (see `LookSpace`).
fn look(state: &AppState, edits: &Value) -> Result<Option<Look>> {
    let Some(path) = edits["lutPath"].as_str().filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    // Hiding the effects section hides its LUT, as it always has.
    if edits["sectionVisibility"]["effects"].as_bool() == Some(false) {
        return Ok(None);
    }
    // The legacy parser ignores cube domains. V3 must refuse unsupported
    // domains instead of silently rendering the wrong colours, and must
    // notice when a LUT is replaced at the same path.
    let strict_cube = std::path::Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cube"));
    let cached = state
        .lut_cache
        .lock()
        .ok()
        .and_then(|c| c.get(path).cloned());
    let lut = if strict_cube {
        let cube = super::cube::CubeLut::load(std::path::Path::new(path)).with_context(|| {
            let name = std::path::Path::new(path)
                .file_name()
                .map_or(path.into(), |n| n.to_string_lossy());
            format!("Could not read this photo's LUT, {name}. Reconnect the drive it is on, or choose another")
        })?;
        // Converted once per cube version, not per render.
        Arc::new(crate::lut_processing::Lut {
            size: cube.size,
            data: cube
                .entries
                .iter()
                .flat_map(|p| p[..3].iter().copied())
                .collect(),
        })
    } else {
        match cached {
            Some(lut) => lut,
            None => {
                let lut = Arc::new(
                    crate::lut_processing::parse_lut_file(path)
                        .with_context(|| format!("Could not load the LUT {path}"))?,
                );
                if let Ok(mut cache) = state.lut_cache.lock() {
                    cache.insert(path.to_string(), lut.clone());
                }
                lut
            }
        }
    };
    Ok(Some(Look {
        lut,
        space: LookSpace::from_setting(edits["lutInputSpace"].as_str()),
        intensity: edits["lutIntensity"].as_f64().unwrap_or(100.) as f32 / 100.,
        exposure: edits["lutSimExposure"].as_f64().unwrap_or(0.) as f32,
    }))
}

/// The rendering step, and where a captured transform displaces it.
///
/// `output_transform` is the cube captured from this machine's Resolve, when
/// one has been installed. It replaces the built-in rendering entirely rather
/// than running after it — two rendering transforms in series is the mistake
/// the whole pipeline is arranged to avoid.
/// The rendering is always v3's own: the captured Resolve transform when
/// one is installed, the built-in rendering otherwise. The previous
/// engine's tone mappers (Basic, AgX, Filmic) are no longer offered; a
/// photo that saved one of them renders with v3 like every other.
fn tone_mapper(_edits: &Value) -> Option<OutputRendering> {
    None
}

fn plan(
    color: SourceColor,
    controls: Controls,
    output_transform: Option<PathBuf>,
    previous: Option<OutputRendering>,
) -> Result<RenderPlan> {
    if let Some(output_rendering) = previous {
        return RenderPlan::build(PipelineConfig {
            process_version: 3,
            source: color,
            working_space: Primaries::DavinciWideGamut,
            output_rendering,
            output_lut: None,
            controls,
        });
    }
    // A captured output transform maps *scene* values to a display, so it
    // belongs only on scene-referred sources. A rendered photograph has
    // already been through someone's rendering: putting it through a second
    // one tone-maps it twice and darkens everything — measured at mid grey,
    // sRGB 0.461 in, 0.351 out. `source` fixes that at the other end, by
    // running an installed input transform over rendered photographs so they
    // arrive here as scene data. What is still Display-referred by this point
    // has no input transform installed, and keeps the built-in rendering.
    let captured = match color.reference {
        ReferenceDomain::Scene => output_transform,
        ReferenceDomain::Display => None,
    };
    let output_rendering = match (&captured, color.reference) {
        (Some(_), _) => OutputRendering::ResolveCubeV1,
        (None, ReferenceDomain::Scene) => OutputRendering::SceneLuminanceV2,
        (None, ReferenceDomain::Display) => OutputRendering::DisplayGamutV2,
    };
    RenderPlan::build(PipelineConfig {
        process_version: 3,
        source: color,
        working_space: Primaries::DavinciWideGamut,
        output_rendering,
        output_lut: captured,
        controls,
    })
}

/// The captured transforms, when a rendered picture needs its controls run
/// on display values (see `RenderPlan::set_display_domain`).
fn display_domain(
    pair: &super::identity::Resolved,
    source: &DecodedFrame,
) -> Result<Option<(Arc<super::cube::CubeLut>, Arc<super::cube::CubeLut>)>> {
    if !source.rendered_origin {
        return Ok(None);
    }
    match (&pair.input, &pair.output) {
        (Some(input), Some(output)) => Ok(Some((
            super::cube::CubeLut::load(input)?,
            super::cube::CubeLut::load(output)?,
        ))),
        _ => anyhow::bail!("The captured input/output transform pair is incomplete"),
    }
}

/// The captured transform this session renders through, if any.
pub fn output_transform(state: &AppState) -> Option<PathBuf> {
    state.output_transform.lock().unwrap().clone()
}

/// The captured transform that brings rendered photographs into scene data.
pub fn input_transform(state: &AppState) -> Option<PathBuf> {
    state.input_transform.lock().unwrap().clone()
}

/// A mask's bitmap, cached. The key is the mask's own definition — minus its
/// adjustments, which change what the mask *does* but not where it is — the
/// output size and framing, and the picture a range mask samples.
#[allow(clippy::too_many_arguments)]
fn mask_bitmap(
    caches: &V3Caches,
    mask: &crate::mask_generation::MaskDefinition,
    width: u32,
    height: u32,
    scale: f32,
    offset: (f32, f32),
    sampled: Option<&Arc<DynamicImage>>,
    picture: (&str, u64, u64, Option<u64>),
    photo: crate::mask_generation::Orientation,
    photo_size: (u32, u32),
) -> Result<Arc<image::GrayImage>> {
    use std::hash::{Hash, Hasher};
    let mut shape = serde_json::to_value(mask)?;
    shape["adjustments"] = Value::Null;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    shape.to_string().hash(&mut hasher);
    (
        width,
        height,
        scale.to_bits(),
        offset.0.to_bits(),
        offset.1.to_bits(),
        photo.key(),
    )
        .hash(&mut hasher);
    // Range masks depend on the picture too; shape masks do not.
    if mask.requires_warped_image() {
        picture.hash(&mut hasher);
    }
    let key = hasher.finish();
    if let Some(hit) = caches.masks.lock().ok().and_then(|c| c.get(&key).cloned()) {
        return Ok(hit);
    }
    let bitmap = Arc::new(
        crate::mask_generation::generate_photo_mask_bitmap(
            mask,
            width,
            height,
            scale,
            offset,
            sampled.map(|s| s.as_ref()),
            photo,
            Some(photo_size),
        )
        .context("Could not generate v3 mask")?,
    );
    if let Ok(mut cache) = caches.masks.lock() {
        // A handful of masks at one or two preview sizes is all an edit uses;
        // anything beyond that is stale.
        if cache.len() >= 24 {
            cache.clear();
        }
        cache.insert(key, bitmap.clone());
    }
    Ok(bitmap)
}

/// The prepared image with the spatial stages applied — chromatic
/// aberration correction, detail, then glow, halation and flare — cached
/// against everything that determines them, so dragging any other slider does
/// not redo a spatial pass.
#[allow(clippy::too_many_arguments)]
/// `picture`: the prepared picture's key (geometry, patches, size).
/// `image`: the prepared picture, or when only part is rendered, the part
/// of it given (`part_to_make`); the result is of the window's `ext` part.
fn spatial(
    caches: &V3Caches,
    source: &Arc<DecodedFrame>,
    image: &dyn Fn(Option<super::renderer::Rect>) -> Arc<DynamicImage>,
    controls: &Controls,
    picture: (u64, u64, Option<u32>),
    window: Option<Window>,
    scale: f32,
    whole_airlight: Option<[f32; 3]>,
    haze: Option<&super::detail::HazeMap>,
) -> Result<Arc<DynamicImage>> {
    use std::hash::{Hash, Hasher};
    let effects = &controls.effects;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    serde_json::to_string(&controls.detail)?.hash(&mut hasher);
    [effects.ca_red_cyan, effects.ca_blue_yellow, effects.centre]
        .map(f32::to_bits)
        .hash(&mut hasher);
    // The light effects' thresholds follow exposure; nothing else here does,
    // so exposure is only part of the key when they are on.
    if !super::optics::light_is_neutral(effects) {
        [
            effects.glow_amount,
            effects.halation_amount,
            effects.flare_amount,
            controls.tone.exposure,
        ]
        .map(f32::to_bits)
        .hash(&mut hasher);
    }
    picture.hash(&mut hasher);
    scale.to_bits().hash(&mut hasher);
    let key = hasher.finish();
    let needed = window.map(|w| w.ext);
    let cut = |image: &HalfImage, held: Option<super::renderer::Rect>| match (held, needed) {
        (Some(held), Some(needed)) => image.crop(within(held, needed)),
        _ => image.picture(),
    };
    let mut panning = false;
    if let Ok(mut cache) = caches.detail.lock() {
        if let Some(c) = cache
            .find(|c| Arc::ptr_eq(&c.source, source) && c.key == key && covers(c.window, needed))
        {
            return Ok(cut(&c.image, c.window));
        }
        panning = cache
            .0
            .iter()
            .any(|c| Arc::ptr_eq(&c.source, source) && c.key == key && c.window.is_some());
    }
    let held = part_to_make(window, panning || window.is_some_and(|w| w.band));
    let image = image(held);
    // Luminance in the source's own primaries: the prepared image has not
    // been converted to the working space yet.
    let y = super::spaces::rgb_to_xyz(source.color.primaries).row(1);
    let weights = [y.x as f32, y.y as f32, y.z as f32];
    let noise = (controls.detail.color_noise > 0.).then(|| photo_noise(caches, source));
    let whole = super::detail::Whole {
        noise,
        airlight: whole_airlight,
        haze: haze.map(|map| {
            let (x, y) = held.map_or((0, 0), |r| (r.0, r.1));
            super::detail::Haze::Map(map, (x, y))
        }),
        full_colour: super::detail::full_colour(source),
    };
    let mut pixels = image.to_rgba32f();
    drop(image);
    super::optics::correct_chromatic_aberration(&mut pixels, effects);
    super::detail::apply(&mut pixels, &controls.detail, weights, scale, whole);
    if let Some(clarity) = super::optics::centre_clarity(effects) {
        let mut clarified = pixels.clone();
        super::detail::apply(&mut clarified, &clarity, weights, scale, whole);
        super::optics::blend_centre(&mut pixels, &clarified);
    }
    super::optics::add_light(
        &mut pixels,
        effects,
        controls.tone.exposure,
        source.color.primaries,
        source.is_finished(),
    );
    let stored = HalfImage::new(&pixels);
    let result = cut(&stored, held);
    if let Ok(mut cache) = caches.detail.lock() {
        cache.put(DetailCache {
            source: source.clone(),
            key,
            window: held,
            image: stored,
        });
    }
    Ok(result)
}

/// The photograph's colour noise, measured once on the decoded source.
fn photo_noise(caches: &V3Caches, source: &Arc<DecodedFrame>) -> f32 {
    // The weak reference keeps its allocation, so no later picture can come
    // to sit at the same address: comparing addresses is exact.
    if let Ok(cache) = caches.noise.lock()
        && let Some((frame, noise)) = cache.as_ref()
        && std::ptr::eq(frame.as_ptr(), Arc::as_ptr(source))
    {
        return *noise;
    }
    let full_colour = super::detail::full_colour(source);
    let noise = super::detail::photo_colour_noise(&source.pixels, full_colour);
    if let Ok(mut cache) = caches.noise.lock() {
        *cache = Some((Arc::downgrade(source), noise));
    }
    noise
}

/// The previous engine's tonal and structure blurs of the unedited picture,
/// which its local tone controls — contrast, shadows, whites, blacks,
/// highlights — read. Same radii (3.5 and 40 pixels, scaled by the short edge
/// over 1080, sigma half the radius), in the encoding it blurred in: linear
/// light for scene data, which it saw from RAW files, and sRGB code values
/// for display-referred pictures. Values are in linear sRGB primaries, where
/// those functions work. Two entries per pixel, tonal then structure.
/// `image` and `window` as for `spatial`.
fn neighbourhood(
    caches: &V3Caches,
    source: &Arc<DecodedFrame>,
    image: &dyn Fn(Option<super::renderer::Rect>) -> Arc<DynamicImage>,
    key: u64,
    window: Option<Window>,
    display: Option<&super::cube::CubeLut>,
    short_edge: usize,
) -> (Arc<Vec<[f32; 4]>>, super::plan::PhotoTones) {
    let needed = window.map(|w| w.ext);
    let cut = |blurs: &Arc<Vec<[f32; 4]>>, held: Option<super::renderer::Rect>| {
        use rayon::prelude::*;
        match (held, needed) {
            (Some(held), Some(needed)) if held != needed => {
                let (x, y, w, h) = within(held, needed);
                let stride = held.2 as usize * 2;
                Arc::new(
                    (y as usize..(y + h) as usize)
                        .into_par_iter()
                        .flat_map_iter(|row| {
                            let start = row * stride + x as usize * 2;
                            blurs[start..start + w as usize * 2].iter().copied()
                        })
                        .collect(),
                )
            }
            _ => blurs.clone(),
        }
    };
    let mut panning = false;
    if let Ok(mut cache) = caches.neighbourhood.lock() {
        if let Some(c) = cache
            .find(|c| Arc::ptr_eq(&c.source, source) && c.key == key && covers(c.window, needed))
        {
            return (cut(&c.blurs, c.window), c.tones);
        }
        panning = cache
            .0
            .iter()
            .any(|c| Arc::ptr_eq(&c.source, source) && c.key == key && c.window.is_some());
    }
    let held = part_to_make(window, panning);
    let image = image(held);
    let pixels = float_pixels(&image);
    let (w, h) = (pixels.width() as usize, pixels.height() as usize);
    let m = spaces::conversion(source.color.primaries, Primaries::Srgb)
        .transpose()
        .to_cols_array_2d()
        .map(|r| r.map(|v| v as f32));
    let scene = source.color.reference == ReferenceDomain::Scene;
    let encode = |v: f32| {
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    };
    // The tone zones' key: the working values' brightness in DaVinci
    // Intermediate, whatever the previous engine's planes are encoded as.
    let to_working = spaces::conversion(source.color.primaries, Primaries::DavinciWideGamut)
        .transpose()
        .to_cols_array_2d()
        .map(|r| r.map(|v| v as f32));
    let rec709 = [0.2126f32, 0.7152, 0.0722];
    let mut planes = vec![vec![0f32; w * h]; 3];
    let mut zone_key = vec![0f32; w * h];
    // The detail a Shadows lift brings out is measured against the Rec.709
    // luma of the working values in Intermediate, blurred at its own radius
    // (see `shadows_finish` in the shader).
    let mut detail = vec![0f32; w * h];
    // Every pixel on its own, so in parallel, in chunks of the same range of
    // each output.
    {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 14;
        let raw = pixels.as_raw();
        let [p0, p1, p2] = &mut planes[..] else {
            unreachable!()
        };
        p0.par_chunks_mut(CHUNK)
            .zip(p1.par_chunks_mut(CHUNK))
            .zip(p2.par_chunks_mut(CHUNK))
            .zip(zone_key.par_chunks_mut(CHUNK))
            .zip(detail.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(chunk, ((((o0, o1), o2), keys), details))| {
                for j in 0..o0.len() {
                    let i = chunk * CHUNK + j;
                    let p = &raw[i * 4..i * 4 + 3];
                    let working: [f32; 3] = std::array::from_fn(|c| {
                        to_working[c][0] * p[0] + to_working[c][1] * p[1] + to_working[c][2] * p[2]
                    });
                    keys[j] = zone_key_of(working);
                    details[j] = (0..3)
                        .map(|c| {
                            rec709[c]
                                * spaces::encode_intermediate(working[c].max(0.) as f64) as f32
                        })
                        .sum();
                    // A rendered picture's controls see its display values:
                    // the code values Resolve's rendering gives the scene
                    // data, already encoded.
                    let values: [f32; 3] = if let Some(output) = display {
                        let logged = [p[0], p[1], p[2]]
                            .map(|v| spaces::encode_intermediate(v as f64) as f32);
                        output.sample(logged).map(|v| v.clamp(0., 1.))
                    } else {
                        std::array::from_fn(|c| {
                            let v = (m[c][0] * p[0] + m[c][1] * p[1] + m[c][2] * p[2])
                                .clamp(0., 65504.);
                            if scene { v } else { encode(v) }
                        })
                    };
                    o0[j] = values[0];
                    o1[j] = values[1];
                    o2[j] = values[2];
                }
            });
    }
    drop(pixels);
    drop(image);
    // Sized by the whole picture, also when this is only part of it.
    let scale = short_edge as f32 / 1080.;
    // Its exact truncated kernel where that is affordable — at small radii
    // the three-box approximation rounds to no blur at all — and the
    // approximation for the wide one, where it is indistinguishable and the
    // exact kernel would cost hundreds of taps per pixel.
    let blurred = |plane: &[f32], base: f32| {
        let radius = (base * scale).ceil().max(1.) as usize;
        if radius <= 24 {
            exact_gaussian(plane, w, h, radius)
        } else {
            let g = super::detail::Gaussian::new(radius as f32 / 2.);
            super::detail::blur(plane, w, h, g)
        }
    };
    // Each blur goes into the result as it is made, and each plane is let
    // go once blurred: together they were most of an export's memory.
    let mut blurs = vec![[0f32; 4]; w * h * 2];
    let put = |blurs: &mut Vec<[f32; 4]>, which: usize, c: usize, values: &[f32]| {
        use rayon::prelude::*;
        blurs
            .par_chunks_mut(2)
            .zip(values.par_iter())
            .for_each(|(out, v)| out[which][c] = *v);
    };
    for (c, plane) in planes.into_iter().enumerate() {
        put(&mut blurs, 0, c, &blurred(&plane, 3.5));
        put(&mut blurs, 1, c, &blurred(&plane, 40.));
    }
    // Where the photo's tones sit, for the sliders that adapt to it as
    // Lightroom's do (Highlights to its middle, Whites to its brightest).
    let tones = super::plan::PhotoTones::of(&zone_key);
    // Sigma 0.8% of the short edge, fitted on Resolve's Shadows exports.
    let detail = blurred(&detail, DETAIL_BLUR_BASE);
    // The tone zones judge a region, not a pixel, so texture inside a
    // shadow lifts with it; an edge-aware average, so a dark subject against
    // a bright sky is its own region and lifts without a halo. Differences
    // under about 1.4 stops count as texture (eps), stronger ones as edges.
    let zone_key = guided_filter(
        &zone_key,
        w,
        h,
        (ZONE_KEY_RADIUS * short_edge as f32).round().max(1.) as usize,
        ZONE_KEY_EPS,
    );
    {
        use rayon::prelude::*;
        blurs
            .par_chunks_mut(2)
            .zip(zone_key.par_iter().zip(detail.par_iter()))
            .for_each(|(out, (key, detail))| out[1][3] = pack_keys(*key, *detail));
    }
    let blurs = Arc::new(blurs);
    let result = cut(&blurs, held);
    if let Ok(mut cache) = caches.neighbourhood.lock() {
        cache.put(NeighbourhoodCache {
            source: source.clone(),
            key,
            window: held,
            blurs,
            tones,
        });
    }
    (result, tones)
}

/// The tone zones' key of a pixel's working values: their brightness by
/// positive weights (see `shadow_key` in the shader: the working space's
/// luminance reads deep blues as nearly black), in DaVinci Intermediate.
fn zone_key_of(working: [f32; 3]) -> f32 {
    let luminance = [0.2126f32, 0.7152, 0.0722];
    let y: f32 = (0..3)
        .map(|c| luminance[c] * working[c].max(0.))
        .sum::<f32>()
        .max(0.);
    spaces::encode_intermediate(y as f64) as f32
}

/// What the lighting sliders and Dehaze adapt to: measured on the whole
/// photo as it was taken, so cropping, turning or straightening it never
/// changes its light, as in Lightroom, and a preview and an export agree.
#[derive(Clone, Copy)]
struct PhotoLight {
    tones: super::plan::PhotoTones,
    airlight: [f32; 3],
}

/// Settings key: "crop" on edits made while the light was measured inside
/// the crop, which keep it (`camera_profile::stamp`); the whole photo's
/// otherwise.
pub(crate) const LIGHT_FROM: &str = "v3LightFrom";

fn photo_light(caches: &V3Caches, source: &Arc<DecodedFrame>) -> PhotoLight {
    if let Ok(cache) = caches.light.lock()
        && let Some((photo, light)) = cache.as_ref()
        && photo.upgrade().is_some_and(|p| Arc::ptr_eq(&p, source))
    {
        return *light;
    }
    let small = block_means(&source.pixels, 1024);
    let to_working = spaces::conversion(source.color.primaries, Primaries::DavinciWideGamut)
        .transpose()
        .to_cols_array_2d()
        .map(|r| r.map(|v| v as f32));
    let keys: Vec<f32> = small
        .iter()
        .map(|p| {
            zone_key_of(std::array::from_fn(|c| {
                to_working[c][0] * p[0] + to_working[c][1] * p[1] + to_working[c][2] * p[2]
            }))
        })
        .collect();
    let light = PhotoLight {
        tones: super::plan::PhotoTones::of(&keys),
        airlight: super::detail::airlight_of(small.len(), |i| small[i]),
    };
    if let Ok(mut cache) = caches.light.lock() {
        *cache = Some((Arc::downgrade(source), light));
    }
    light
}

/// How hazy each part of a prepared picture is, kept until another picture
/// is shown: it does not depend on the slider.
fn haze_map(
    caches: &V3Caches,
    picture: &Arc<HalfImage>,
    scale: f32,
    airlight: [f32; 3],
    weights: [f32; 3],
) -> Arc<super::detail::HazeMap> {
    if let Ok(cache) = caches.haze.lock()
        && let Some((of, light, map)) = cache.as_ref()
        && std::ptr::eq(of.as_ptr(), Arc::as_ptr(picture))
        && *light == airlight
    {
        return map.clone();
    }
    let map = Arc::new(super::detail::HazeMap::of(
        (picture.width, picture.height),
        scale,
        airlight,
        weights,
        |i| std::array::from_fn(|c| picture.data[i * 4 + c].to_f32()),
    ));
    if let Ok(mut cache) = caches.haze.lock() {
        *cache = Some((Arc::downgrade(picture), airlight, map.clone()));
    }
    map
}

/// The picture as the means of square blocks, about `side` along its longer
/// edge: enough for a statistic of it, without the noise of single pixels.
fn block_means(image: &image::Rgba32FImage, side: usize) -> Vec<[f32; 3]> {
    use rayon::prelude::*;
    let (w, h) = (image.width() as usize, image.height() as usize);
    let block = w.max(h).div_ceil(side).max(1);
    // Every other pixel each way of a large block is plenty.
    let step = if block >= 4 { 2 } else { 1 };
    let data = image.as_raw();
    (0..h.div_ceil(block))
        .into_par_iter()
        .flat_map_iter(|by| {
            (0..w.div_ceil(block)).map(move |bx| {
                let (mut sum, mut n) = ([0f32; 3], 0f32);
                for y in (by * block..((by + 1) * block).min(h)).step_by(step) {
                    for x in (bx * block..((bx + 1) * block).min(w)).step_by(step) {
                        let i = (y * w + x) * 4;
                        for c in 0..3 {
                            sum[c] += data[i + c];
                        }
                        n += 1.;
                    }
                }
                sum.map(|v| v / n)
            })
        })
        .collect()
}

/// The same light in other primaries.
fn convert(image: &mut image::Rgba32FImage, from: Primaries, to: Primaries) {
    use rayon::prelude::*;
    let m = spaces::conversion(from, to).as_mat3();
    image.as_mut().par_chunks_mut(4).for_each(|p| {
        let v = m * glam::Vec3::new(p[0], p[1], p[2]);
        p[..3].copy_from_slice(&v.to_array());
    });
}

/// Where the whole prepared picture's tones sit (`PhotoTones`), from the
/// stored values, for a render of only part of it: exactly what a render of
/// the whole computes.
fn whole_tones(
    caches: &V3Caches,
    source: &Arc<DecodedFrame>,
    stored: &Arc<HalfImage>,
) -> super::plan::PhotoTones {
    use rayon::prelude::*;
    if let Ok(cache) = caches.tones.lock()
        && let Some((picture, tones)) = cache.as_ref()
        && picture.upgrade().is_some_and(|p| Arc::ptr_eq(&p, stored))
    {
        return *tones;
    }
    let to_working = spaces::conversion(source.color.primaries, Primaries::DavinciWideGamut)
        .transpose()
        .to_cols_array_2d()
        .map(|r| r.map(|v| v as f32));
    let keys: Vec<f32> = stored
        .data
        .par_chunks(4)
        .map(|p| {
            let p = [p[0].to_f32(), p[1].to_f32(), p[2].to_f32()];
            zone_key_of(std::array::from_fn(|c| {
                to_working[c][0] * p[0] + to_working[c][1] * p[1] + to_working[c][2] * p[2]
            }))
        })
        .collect();
    let tones = super::plan::PhotoTones::of(&keys);
    if let Ok(mut cache) = caches.tones.lock() {
        *cache = Some((Arc::downgrade(stored), tones));
    }
    tones
}

/// How far the tone controls' neighbourhood reaches, in pixels, for a
/// picture whose short edge is `short_edge`: its widest blur or its zone
/// key's guided filter (which reads twice its radius).
fn neighbourhood_reach(short_edge: usize) -> usize {
    let scale = short_edge as f32 / 1080.;
    let blur = |base: f32| {
        let radius = (base * scale).ceil().max(1.) as usize;
        if radius <= 24 {
            radius
        } else {
            super::detail::Gaussian::new(radius as f32 / 2.).support()
        }
    };
    let zone = 2 * (ZONE_KEY_RADIUS * short_edge as f32).round().max(1.) as usize;
    blur(3.5)
        .max(blur(40.))
        .max(blur(DETAIL_BLUR_BASE))
        .max(zone)
}

/// Whether, and how, to render only part of the picture: the pixels of
/// `rect` with the margin every filter in use needs. `None` when
/// something in use is a statistic of the whole frame that a part cannot
/// reproduce (glow, halation and flare; chromatic aberration and Centre,
/// which work from the frame's centre; Dehaze inside a mask), or when the
/// region with its margin is most of the picture anyway.
fn region_window(
    rect: super::renderer::Rect,
    band: bool,
    canvas: (u32, u32),
    controls: &Controls,
    active: &[&crate::mask_generation::MaskDefinition],
    scale: f32,
    capture: bool,
) -> Result<Option<Window>> {
    if capture || !super::optics::is_neutral(&controls.effects) {
        return Ok(None);
    }
    let mut local_reach = 0;
    let mut local_tone = false;
    for mask in active {
        let local = controls_for(&mask.adjustments, true)?;
        if local.detail.dehaze != 0. || !super::optics::light_is_neutral(&local.effects) {
            return Ok(None);
        }
        local_reach = local_reach.max(super::detail::reach(&local.detail, scale));
        local_tone |= !local.tone.is_neutral();
    }
    let neighbourhood = if !controls.tone.is_neutral() || local_tone {
        neighbourhood_reach(canvas.0.min(canvas.1) as usize)
    } else {
        0
    };
    // The global detail's output is what a mask's detail reads, so their
    // reaches add; the neighbourhood is of the unedited picture.
    let detail = if band {
        0
    } else {
        super::detail::reach(&controls.detail, scale)
    };
    let margin = neighbourhood.max(detail + local_reach) as u32 + 2;
    let (x0, y0) = (rect.0.saturating_sub(margin), rect.1.saturating_sub(margin));
    let x1 = (rect.0 + rect.2 + margin).min(canvas.0);
    let y1 = (rect.1 + rect.3 + margin).min(canvas.1);
    let area = |w: u32, h: u32| w as u64 * h as u64;
    let covered = if band {
        // The same answer for every band of a picture: an outer band has a
        // margin on one side only, and must not be cut out where the ones
        // between are not.
        let n = export_bands(canvas);
        area(canvas.0, canvas.1.div_ceil(n) + margin * (n - 1).min(2))
    } else {
        area(x1 - x0, y1 - y0)
    };
    if covered * 10 > area(canvas.0, canvas.1) * 8 {
        return Ok(None);
    }
    let ext = (x0, y0, x1 - x0, y1 - y0);
    Ok(Some(Window {
        rect,
        ext,
        kept: if band {
            (0, 0, canvas.0, canvas.1)
        } else {
            kept_window(rect, ext, canvas)
        },
        band,
    }))
}

/// What a spatial stage not found cached is made over: the whole picture,
/// or for a window, the window — unless one made for another window at this
/// size and setting is cached (the view has been panned), when it is the
/// window's larger `kept` part, so the pans after this one find it made. A
/// first zoomed-in view, or a slider moving, costs no more than its window.
fn part_to_make(window: Option<Window>, panning: bool) -> Option<super::renderer::Rect> {
    window.map(|w| if panning { w.kept } else { w.ext })
}

/// The part of the picture a window's spatial stages (detail, the tone
/// controls' neighbourhood) are made over and cached for once the view
/// pans: its `ext` with a quarter of the region's size more on every side,
/// out to a grid, so the window a short pan asks for next lies inside it
/// and finds them made (they are most of a zoomed-in render's cost). The
/// pixels the window needs come out the same: a larger part only puts its
/// edges further from them. Just `ext` when the larger part would be most
/// of the picture.
fn kept_window(
    rect: super::renderer::Rect,
    ext: super::renderer::Rect,
    canvas: (u32, u32),
) -> super::renderer::Rect {
    const GRID: u32 = 256;
    let (sx, sy) = (rect.2 / 4, rect.3 / 4);
    let x0 = ext.0.saturating_sub(sx) / GRID * GRID;
    let y0 = ext.1.saturating_sub(sy) / GRID * GRID;
    let x1 = ((ext.0 + ext.2 + sx).div_ceil(GRID) * GRID).min(canvas.0);
    let y1 = ((ext.1 + ext.3 + sy).div_ceil(GRID) * GRID).min(canvas.1);
    if (x1 - x0) as u64 * (y1 - y0) as u64 * 10 > canvas.0 as u64 * canvas.1 as u64 * 8 {
        return ext;
    }
    (x0, y0, x1 - x0, y1 - y0)
}

/// Cut a render down to the region asked for: from the window processed
/// (its margin trimmed) or, when the whole was rendered, from the whole.
fn place(frame: &mut RenderedFrame, window: Option<Window>, area: Area, canvas: (u32, u32)) {
    match (window, area) {
        (Some(w), _) => {
            let (x, y, width, height) = w.rect;
            frame.encoded_srgb = image::imageops::crop_imm(
                &frame.encoded_srgb,
                x - w.ext.0,
                y - w.ext.1,
                width,
                height,
            )
            .to_image();
            frame.stages = None;
            frame.region = Some((w.rect, canvas));
        }
        (None, Area::Region(roi)) => {
            frame.crop_to_region(roi);
        }
        (None, _) => {}
    }
}

/// The zone key's region size, as a fraction of the short edge, and how big a
/// difference in Intermediate (squared) counts as an edge rather than texture.
const ZONE_KEY_RADIUS: f32 = 0.02;
const ZONE_KEY_EPS: f32 = 0.01;

/// He, Sun and Tang's guided filter, guided by the image itself: an
/// edge-preserving average. Flat and textured areas are averaged; edges
/// whose variance exceeds `eps` are kept.
fn guided_filter(plane: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    use rayon::prelude::*;
    let squares: Vec<f32> = plane.par_iter().map(|v| v * v).collect();
    let (mean, mean_sq) = rayon::join(|| box_mean(plane, w, h, r), || box_mean(&squares, w, h, r));
    let (a, b): (Vec<f32>, Vec<f32>) = mean
        .par_iter()
        .zip(mean_sq.par_iter())
        .map(|(&m, &m2)| {
            let variance = (m2 - m * m).max(0.);
            let a = variance / (variance + eps);
            (a, m - a * m)
        })
        .unzip();
    let (mean_a, mean_b) = rayon::join(|| box_mean(&a, w, h, r), || box_mean(&b, w, h, r));
    plane
        .par_iter()
        .zip(mean_a.par_iter().zip(mean_b.par_iter()))
        .map(|(&i, (&ma, &mb))| ma * i + mb)
        .collect()
}

/// Mean over a (2r+1)-square window, clamped at the borders (divided by
/// the pixels actually inside), in time proportional to the pixel count
/// whatever the radius.
fn box_mean(plane: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut rows = vec![0f32; w * h];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let src = &plane[y * w..(y + 1) * w];
        let mut prefix = vec![0f64; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + src[x] as f64;
        }
        for (x, o) in out.iter_mut().enumerate() {
            let (lo, hi) = (x.saturating_sub(r), (x + r + 1).min(w));
            *o = ((prefix[hi] - prefix[lo]) / (hi - lo) as f64) as f32;
        }
    });
    // Columns: a running window of rows, contiguous across a band of the
    // width; bands run in parallel and are written back row by row.
    const BAND: usize = 256;
    let bands: Vec<(usize, Vec<f32>)> = (0..w.div_ceil(BAND))
        .into_par_iter()
        .map(|band| {
            let (x0, x1) = (band * BAND, ((band + 1) * BAND).min(w));
            let bw = x1 - x0;
            let mut out = vec![0f32; bw * h];
            let mut sum = vec![0f64; bw];
            let mut count = 0usize;
            let (mut lo, mut hi) = (0usize, 0usize);
            for y in 0..h {
                let (want_lo, want_hi) = (y.saturating_sub(r), (y + r + 1).min(h));
                while hi < want_hi {
                    for (s, v) in sum.iter_mut().zip(&rows[hi * w + x0..hi * w + x1]) {
                        *s += *v as f64;
                    }
                    hi += 1;
                    count += 1;
                }
                while lo < want_lo {
                    for (s, v) in sum.iter_mut().zip(&rows[lo * w + x0..lo * w + x1]) {
                        *s -= *v as f64;
                    }
                    lo += 1;
                    count -= 1;
                }
                for (o, s) in out[y * bw..(y + 1) * bw].iter_mut().zip(&sum) {
                    *o = (*s / count as f64) as f32;
                }
            }
            (x0, out)
        })
        .collect();
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x0, band) in &bands {
            let bw = band.len() / h;
            row[*x0..x0 + bw].copy_from_slice(&band[y * bw..(y + 1) * bw]);
        }
    });
    out
}

/// The Shadows detail blur, in the neighbourhood's units (radius at a 1080
/// pixel short edge; sigma is half the radius): sigma = 0.8% of the short edge.
const DETAIL_BLUR_BASE: f32 = 17.28;

/// Two keys in one slot at half precision (0.0005 in Intermediate, under a
/// hundredth of a stop): the structure entry's fourth component carries the
/// Shadows key and the detail base, unpacked by `unpack2x16float` in WGSL.
fn pack_keys(key: f32, detail: f32) -> f32 {
    let lo = half::f16::from_f32(key).to_bits() as u32;
    let hi = half::f16::from_f32(detail).to_bits() as u32;
    f32::from_bits(lo | (hi << 16))
}

/// The previous engine's blur: a Gaussian of sigma radius/2 truncated at
/// `radius`, edges repeated, rows then columns.
fn exact_gaussian(plane: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let sigma = radius as f32 / 2.;
    let kernel: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let x = i as f32 - radius as f32;
            (-(x * x) / (2. * sigma * sigma)).exp()
        })
        .collect();
    let total: f32 = kernel.iter().sum();
    let r = radius as isize;
    let mut rows = vec![0f32; w * h];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let src = &plane[y * w..(y + 1) * w];
        for (x, o) in out.iter_mut().enumerate() {
            let mut sum = 0.;
            for (k, weight) in kernel.iter().enumerate() {
                let sx = (x as isize + k as isize - r).clamp(0, w as isize - 1) as usize;
                sum += src[sx] * weight;
            }
            *o = sum / total;
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        for (x, o) in dst.iter_mut().enumerate() {
            let mut sum = 0.;
            for (k, weight) in kernel.iter().enumerate() {
                let sy = (y as isize + k as isize - r).clamp(0, h as isize - 1) as usize;
                sum += rows[sy * w + x] * weight;
            }
            *o = sum / total;
        }
    });
    out
}

/// Saved settings the picture a range mask samples does not depend on:
/// those `sampling_edits` clears or replaces, the patches (`patches` stands for
/// them), and those that only take effect with a control `ungraded` has
/// cleared — the creative LUT's (no LUT), Contrast's pivot (no Contrast or
/// Brightness) — or not in a render at all (the clipping warning). Everything
/// else the photo saves is part of the key, so a setting added later
/// invalidates the sample until it is listed here.
const NOT_SAMPLED: &[&str] = &[
    "v3",
    "masks",
    "lutPath",
    "lutData",
    "lutName",
    "lutSize",
    "lutIntensity",
    "lutSimExposure",
    "lutInputSpace",
    "contrastPivot",
    "showClipping",
    "aiPatches",
    "crop",
    "rotation",
    "flipHorizontal",
    "flipVertical",
    "orientationSteps",
];

/// The edits a range mask samples the picture with: before grading, and
/// before the crop, rotation, flips and quarter turns — the warped source
/// the editor's overlay samples too, in whose frame the mask maps its points
/// and pixels with the photo's orientation.
fn sampling_edits(edits: &Value) -> Value {
    let mut neutral = ungraded(edits);
    neutral["crop"] = Value::Null;
    neutral["rotation"] = serde_json::json!(0);
    neutral["flipHorizontal"] = serde_json::json!(false);
    neutral["flipVertical"] = serde_json::json!(false);
    neutral["orientationSteps"] = serde_json::json!(0);
    neutral
}

fn patches_key(edits: &Value) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for patch in super::patches::visible(edits) {
        super::patches::content_identity(patch).hash(&mut hasher);
    }
    hasher.finish()
}

/// What the colour, luminance and clipped masks of a render with these edits
/// sample, for the editor's highlight and for fills selected that way: the
/// very picture, so what is shown is what is changed.
pub fn picture_for_masks(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
) -> Result<Arc<DynamicImage>> {
    let normalized = super::migration::normalize(edits)?;
    let edits = normalized.as_ref();
    sampling_image(
        context,
        state,
        &state.v3,
        Quality::Full,
        path,
        edits,
        patches_key(edits),
    )
    .map(|(_, image)| image)
}

/// What a colour, luminance or clipped range mask samples: the picture as it
/// stands before grading, in the warped source's frame, at full resolution.
#[allow(clippy::too_many_arguments)]
fn sampling_image(
    context: &GpuContext,
    state: &AppState,
    caches: &V3Caches,
    quality: Quality,
    path: &str,
    edits: &Value,
    patches: u64,
) -> Result<(u64, Arc<DynamicImage>)> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hasher);
    patches.hash(&mut hasher);
    let (real_path, _) = crate::file_management::parse_virtual_path(path);
    // Keyed without building the neutral edits: on a photo with fills those
    // are tens of megabytes to copy and print on every render.
    if let Some(settings) = edits.as_object() {
        for (key, value) in settings {
            if !NOT_SAMPLED.contains(&key.as_str()) && !SHARED_CONTROLS.contains(&key.as_str()) {
                key.hash(&mut hasher);
                value.to_string().hash(&mut hasher);
            }
        }
    }
    let pair = super::identity::resolve(state, edits)?;
    // The picture sampled is the one the render develops, identified the
    // same way: for a photo only in the cloud, its smart preview. Hashing
    // the photo itself would download it (and fail offline).
    let source = locate(&real_path, &pair, quality)?.key;
    source.length.hash(&mut hasher);
    source.modified.hash(&mut hasher);
    source.source_digest.hash(&mut hasher);
    source.input_digest.hash(&mut hasher);
    format!(
        "{:?} {:?} {:?}",
        source.recovery, source.profile, source.quality
    )
    .hash(&mut hasher);
    for transform in [pair.input, pair.input_p3, pair.output] {
        transform
            .map(|p| super::cube::CubeLut::load(&p).map(|c| c.digest.clone()))
            .transpose()?
            .hash(&mut hasher);
    }
    let key = hasher.finish();
    let made = || {
        let cache = caches.sampling.lock().ok()?;
        let (cached, image) = cache.as_ref()?;
        (*cached == key).then(|| (key, image.clone()))
    };
    if let Some(found) = made() {
        return Ok(found);
    }
    let _making = caches.sampling_made.lock();
    if let Some(found) = made() {
        return Ok(found);
    }
    // Neutral: the same engine, the same transforms, no controls.
    // The sampling render goes through the same caches as the preview. Put
    // the preview's entries back afterwards, or the next slider move pays to
    // rebuild them from the full-resolution source.
    fn set_aside<T: Default>(cache: &Mutex<T>) -> Option<T> {
        cache.lock().ok().map(|mut c| std::mem::take(&mut *c))
    }
    let preview = (
        set_aside(&caches.prepared),
        set_aside(&caches.detail),
        set_aside(&caches.neighbourhood),
    );
    // Masks sample colours in sRGB, whatever the output space.
    let neutral = sampling_edits(edits);
    let part = |i| {
        render(
            context,
            state,
            caches,
            quality,
            path,
            &neutral,
            None,
            false,
            OutputSpace::Srgb,
            Area::Band(i),
        )
    };
    let made = in_bands(caches, part, |frame| frame.preview_rgba8().into_raw())
        .map(|(whole, frame)| whole.unwrap_or_else(|| frame.preview_rgba8()));
    fn put_back<T>(cache: &Mutex<T>, entries: Option<T>) {
        if let (Some(entries), Ok(mut cache)) = (entries, cache.lock()) {
            *cache = entries;
        }
    }
    put_back(&caches.prepared, preview.0);
    put_back(&caches.detail, preview.1);
    put_back(&caches.neighbourhood, preview.2);
    let image = Arc::new(DynamicImage::ImageRgba8(made?));
    if let Ok(mut cache) = caches.sampling.lock() {
        *cache = Some((key, image.clone()));
    }
    Ok((key, image))
}

/// `max_dimension` only changes spatial sampling; source decode and all color
/// operators are identical for interactive, settled and full-size export.
pub fn render_file(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
) -> Result<RenderedFrame> {
    render(
        context,
        state,
        &state.v3,
        Quality::Full,
        path,
        edits,
        max_dimension,
        false,
        OutputSpace::Srgb,
        Area::Whole,
    )
}

/// A library thumbnail: speed demosaic, and a cache set of its own so it
/// never evicts what the editor is working on. The photo open in the
/// editor (saving an edit makes its thumbnail again) is drawn from the
/// editor's decoded picture instead of being decoded once more.
pub fn render_thumbnail(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    max_dimension: u32,
) -> Result<RenderedFrame> {
    let caches = V3Caches::aside(&state.v3, path);
    render(
        context,
        state,
        &caches,
        Quality::Thumbnail,
        path,
        edits,
        Some(max_dimension),
        false,
        OutputSpace::Srgb,
        Area::Whole,
    )
}

/// A render that must not disturb the editor's caches (size estimates,
/// previews of other photos), at full quality.
pub fn render_aside(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
) -> Result<RenderedFrame> {
    let caches = V3Caches::aside(&state.v3, path);
    render(
        context,
        state,
        &caches,
        Quality::Full,
        path,
        edits,
        max_dimension,
        false,
        OutputSpace::Srgb,
        Area::Whole,
    )
}

/// A file export: the whole photo at full size in `space`, exactly as
/// `render_for_output` makes it, with a cache set of its own
/// (`V3Caches::aside`), so a batch's exports neither wait on each other
/// and the editor at the shared caches nor push the open photo's pictures
/// out of them.
pub fn render_for_export(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    space: OutputSpace,
) -> Result<RenderedFrame> {
    let caches = V3Caches::aside(&state.v3, path);
    let part = |i| {
        render(
            context,
            state,
            &caches,
            Quality::Full,
            path,
            edits,
            None,
            false,
            space,
            Area::Band(i),
        )
    };
    let (whole, mut frame) = in_bands(&caches, part, |frame| frame.encoded_srgb.as_raw().clone())?;
    if let Some(whole) = whole {
        frame.encoded_srgb = whole;
        frame.region = None;
    }
    Ok(frame)
}

/// A large picture rendered in bands (`part`): each is exactly that part of
/// the whole, and only one band's stages are in memory at a time. Gives the
/// whole, as `take` reads each band, and the last band's frame; or no whole
/// when the picture was rendered in one, which that frame then is.
#[allow(clippy::type_complexity)]
fn in_bands<T: image::Primitive>(
    caches: &V3Caches,
    part: impl Fn(u32) -> Result<RenderedFrame>,
    take: impl Fn(&RenderedFrame) -> Vec<T>,
) -> Result<(
    Option<image::ImageBuffer<image::Rgba<T>, Vec<T>>>,
    RenderedFrame,
)>
where
    image::Rgba<T>: image::Pixel<Subpixel = T>,
{
    let mut frame = part(0)?;
    let Some((_, canvas)) = frame.region else {
        return Ok((None, frame));
    };
    let row = canvas.0 as usize * 4;
    let mut whole = image::ImageBuffer::new(canvas.0, canvas.1);
    for i in 0..export_bands(canvas) {
        if i > 0 {
            // The last band's neighbourhood is no use to this one.
            if let Ok(mut c) = caches.neighbourhood.lock() {
                c.clear();
            }
            frame = part(i)?;
        }
        // Rendered whole after all.
        let Some(((_, y, _, h), _)) = frame.region else {
            return Ok((None, frame));
        };
        whole.as_mut()[y as usize * row..(y + h) as usize * row].copy_from_slice(&take(&frame));
    }
    Ok((Some(whole), frame))
}

/// When the last render started or ended, in milliseconds since the first.
static LAST_RENDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn render_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Whether nothing has been rendered for a moment.
pub fn resting() -> bool {
    render_clock().saturating_sub(LAST_RENDER.load(std::sync::atomic::Ordering::Relaxed)) > 1500
}

/// Held by a render while it runs.
struct Rendering;
impl Rendering {
    fn mark() {
        LAST_RENDER.store(render_clock(), std::sync::atomic::Ordering::Relaxed);
    }
    fn begin() -> Self {
        Self::mark();
        Self
    }
}
impl Drop for Rendering {
    fn drop(&mut self) {
        Self::mark();
    }
}

/// The memory the system counts against this process now, in bytes.
fn footprint() -> u64 {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: an all-zero `rusage_info_v4` is valid, and the call fills
        // in the one it is given.
        unsafe {
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            let ok = libc::proc_pid_rusage(
                std::process::id() as i32,
                libc::RUSAGE_INFO_V4,
                (&mut info as *mut libc::rusage_info_v4).cast(),
            );
            if ok == 0 { info.ri_phys_footprint } else { 0 }
        }
    }
    #[cfg(not(target_os = "macos"))]
    0
}

/// Stage timings on stderr when `RAPIDRAW_V3_PROFILE` is set. Costs nothing
/// otherwise; kept because guessing where interactive time goes has been
/// wrong more than once.
struct Stopwatch(Option<std::time::Instant>);
impl Stopwatch {
    fn start() -> Self {
        Self(std::env::var_os("RAPIDRAW_V3_PROFILE").map(|_| std::time::Instant::now()))
    }
    fn lap(&mut self, stage: &str) {
        if let Some(t) = &mut self.0 {
            eprintln!(
                "  v3 {stage:24} {:>6.1} ms {:>6} MB",
                t.elapsed().as_secs_f64() * 1000.0,
                footprint() >> 20
            );
            *t = std::time::Instant::now();
        }
    }
}

/// Diagnostic variant of the shared render path. With capture enabled,
/// `working` is the initial working-space image and `graded` includes masks.
/// A frame rendered through the sRGB path, stored in Display P3 when that is
/// the requested space; a frame rendered through the P3 capture is P3 already.
fn finish_space(frame: &mut RenderedFrame, space: OutputSpace, native: bool) {
    if space == OutputSpace::DisplayP3 && !native {
        super::cube::srgb_encoded_to_p3(&mut frame.encoded_srgb);
    }
    frame.space = space;
}

/// The colour space the editor preview and exports use (the app setting).
pub fn output_space(state: &AppState) -> OutputSpace {
    state.output_space.lock().map(|s| *s).unwrap_or_default()
}

/// As `render_file`, in the chosen output space: for what a person looks at
/// in the editor and for exported files, which must always agree.
pub fn render_for_output(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
) -> Result<RenderedFrame> {
    render(
        context,
        state,
        &state.v3,
        Quality::Full,
        path,
        edits,
        max_dimension,
        false,
        output_space(state),
        Area::Whole,
    )
}

/// The part of the picture at normalised `roi`, at the size the whole would
/// be rendered at, exactly as it is in that whole: a zoomed-in editor's view.
/// `frame.region` says where it sits.
pub fn render_region_for_output(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
    roi: (f32, f32, f32, f32),
) -> Result<RenderedFrame> {
    render(
        context,
        state,
        &state.v3,
        Quality::Full,
        path,
        edits,
        max_dimension,
        false,
        output_space(state),
        Area::Region(roi),
    )
}

pub fn render_file_with_capture(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
    capture: bool,
) -> Result<RenderedFrame> {
    render(
        context,
        state,
        &state.v3,
        Quality::Full,
        path,
        edits,
        max_dimension,
        capture,
        OutputSpace::Srgb,
        Area::Whole,
    )
}

/// A prepared picture, the crop's offset, and the size after geometry.
type Prepared = (DynamicImage, (f32, f32), (u32, u32));

/// x, y, width, height.
type Rect = (u32, u32, u32, u32);

/// The prepared picture made from a copy of the decoded one: patches
/// composited in, flat-field divided out, then geometry and the preview's
/// downscale. Returns the picture, the crop's offset and the size after
/// geometry.
fn prepare_copy(
    source: &DecodedFrame,
    pair: &super::identity::Resolved,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
) -> Result<Prepared> {
    // Patches join at the decoded-source stage, before geometry, because
    // the mask stored with a patch is in those coordinates.
    let mut patched = source.pixels.clone();
    if !super::patches::visible(edits).is_empty() {
        // Only rendered sources went through this transform. Native RAW
        // is scene-linear sRGB, not transformed DWG: do not reinterpret
        // a display-encoded patch as DWG and blend it into sRGB there.
        let captured = if source.rendered_origin {
            captured_input(pair)?
        } else {
            None
        };
        let scales =
            crate::formats::is_raw_file(path).then(|| super::patches::RawScales::of(source));
        super::patches::composite(
            &mut patched,
            edits,
            &source.color,
            source.source_profile.as_deref(),
            captured.as_ref().zip(source.input_domain),
            scales,
        )?;
    }
    // Flat-field correction divides linear light in the unwarped frame,
    // before geometry, as the previous engine's does — but on linear
    // values, so the shared geometry step is handed edits without it.
    let to_srgb = spaces::conversion(source.color.primaries, Primaries::Srgb);
    let rows = |m: glam::DMat3| {
        m.transpose()
            .to_cols_array_2d()
            .map(|r| r.map(|v| v as f32))
    };
    let flattened = crate::flat_field::apply_flat_field_linear(
        &mut patched,
        edits,
        rows(to_srgb),
        rows(to_srgb.inverse()),
    )?;
    let geometry_edits;
    let geometry_edits = if flattened || !edits["flatFieldProfile"].is_null() {
        // Geometry reads neither patches nor masks: leave their pictures
        // out of the copy.
        let mut e = match edits.as_object() {
            Some(map) => Value::Object(
                map.iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "aiPatches" | "masks"))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ),
            None => edits.clone(),
        };
        e["flatFieldProfile"] = Value::Null;
        geometry_edits = e;
        &geometry_edits
    } else {
        edits
    };
    // Handed over whole, so a frame with no geometry is not copied again.
    let (transformed, offset) =
        crate::apply_all_transformations(DynamicImage::ImageRgba32F(patched), geometry_edits);
    let full = transformed.dimensions();
    let resampled = max_dimension.and_then(|dim| {
        crate::image_processing::resample_rgba32f(
            transformed.as_rgba32f()?,
            dim,
            dim,
            source.color.primaries,
        )
    });
    let image = match resampled {
        Some(small) => DynamicImage::ImageRgba32F(small),
        None => match max_dimension {
            // Not float RGBA (never, in practice), or already small enough.
            Some(dim) if transformed.as_rgba32f().is_none() => {
                crate::image_processing::resample_f32_image(
                    &transformed,
                    dim,
                    dim,
                    source.color.primaries,
                )
            }
            _ => transformed.into_owned(),
        },
    };
    Ok((image, offset, full))
}

/// Where the prepared picture lies in the decoded one when geometry would
/// do nothing to it but (perhaps) crop it, exactly as `apply_crop` would:
/// the rectangle and the crop's offset. `None` when anything else applies.
fn crop_in_place(pixels: &image::Rgba32FImage, edits: &Value) -> Option<(Rect, (f32, f32))> {
    use crate::image_processing::{Crop, get_geometry_params_from_json, is_geometry_identity};
    if !is_geometry_identity(&get_geometry_params_from_json(edits)) {
        return None;
    }
    let steps = edits["orientationSteps"].as_u64().unwrap_or(0) as u8;
    let rotation = edits["rotation"].as_f64().unwrap_or(0.0) as f32;
    if matches!(steps, 1..=3)
        || edits["flipHorizontal"].as_bool().unwrap_or(false)
        || edits["flipVertical"].as_bool().unwrap_or(false)
        || rotation % 360.0 != 0.0
    {
        return None;
    }
    let (img_w, img_h) = pixels.dimensions();
    let crop: Option<Crop> = serde_json::from_value(edits["crop"].clone()).ok();
    let offset = crop.map_or((0.0, 0.0), |c| (c.x as f32, c.y as f32));
    let mut rect = (0, 0, img_w, img_h);
    if let Some(c) = crop {
        let (x, y) = (c.x.round() as u32, c.y.round() as u32);
        let (width, height) = (c.width.round() as u32, c.height.round() as u32);
        if width > 0 && height > 0 && x < img_w && y < img_h {
            let (w, h) = ((img_w - x).min(width), (img_h - y).min(height));
            if w > 0 && h > 0 {
                rect = (x, y, w, h);
            }
        }
    }
    Some((rect, offset))
}

#[allow(clippy::too_many_arguments)]
fn render(
    context: &GpuContext,
    state: &AppState,
    caches: &V3Caches,
    quality: Quality,
    path: &str,
    edits: &Value,
    max_dimension: Option<u32>,
    capture: bool,
    space: OutputSpace,
    area: Area,
) -> Result<RenderedFrame> {
    let normalized = super::migration::normalize(edits)?;
    let edits = normalized.as_ref();
    validate_features(edits)?;
    let _rendering = Rendering::begin();
    let mut watch = Stopwatch::start();
    let mut controls = controls(edits)?;
    if crate::formats::is_raw_file(path) {
        controls.detail = controls.detail.with_raw_defaults(&edits["v3"]["detail"]);
    }
    let pair = super::identity::resolve(state, edits)?;
    let source = source_for(caches, path, &pair, quality)?;
    watch.lap("source");
    let transform = crate::cache_utils::calculate_transform_hash(edits);
    // Patches are part of what the prepared image *is*, so they belong in its
    // key. Without this, hiding a patch would leave the old composite on
    // screen until some unrelated edit happened to invalidate the cache.
    let patches = patches_key(edits);
    let same = |p: &PreparedCache| {
        Arc::ptr_eq(&p.source, &source)
            && p.transform == transform
            && p.patches == patches
            && p.dimension == max_dimension
    };
    // The lock is held only to look and to store, never while the picture
    // is made: at full size that takes seconds, and the editor's other
    // renders must not wait for it.
    let found = caches
        .prepared
        .lock()
        .map_err(|_| anyhow::anyhow!("V3 preview cache unavailable"))?
        .find(same)
        .map(|p| (p.image.clone(), p.offset, p.scale, p.full));
    let (stored, offset, scale, full) = if let Some(found) = found {
        found
    } else {
        if let Some(dim) = max_dimension {
            ensure!((16..=16384).contains(&dim), "Invalid v3 preview dimensions");
        }
        // Nothing to paint into the decoded picture and nothing but a crop
        // to do to it: read it where it is. Copying it first cost 384 MB
        // and tens of milliseconds for a 24-megapixel frame.
        let in_place = (super::patches::visible(edits).is_empty()
            && edits["flatFieldProfile"].is_null())
        .then(|| crop_in_place(&source.pixels, edits))
        .flatten();
        let (image, offset, full) = if let Some(((x, y, w, h), offset)) = in_place {
            let whole = (x, y, w, h) == (0, 0, source.pixels.width(), source.pixels.height());
            let cropped =
                (!whole).then(|| image::imageops::crop_imm(&source.pixels, x, y, w, h).to_image());
            let pixels = cropped.as_ref().unwrap_or(&source.pixels);
            let resampled = max_dimension.and_then(|dim| {
                crate::image_processing::resample_rgba32f(pixels, dim, dim, source.color.primaries)
            });
            (
                HalfImage::new(resampled.as_ref().unwrap_or(pixels)),
                offset,
                (w, h),
            )
        } else {
            let (image, offset, full) = prepare_copy(&source, &pair, path, edits, max_dimension)?;
            (HalfImage::new(&float_pixels(&image)), offset, full)
        };
        let scale = image.width as f32 / full.0 as f32;
        let stored = Arc::new(image);
        // Unless a render alongside made the same meanwhile.
        if let Ok(mut prepared) = caches.prepared.lock()
            && prepared.find(same).is_none()
        {
            prepared.put(PreparedCache {
                full,
                source: source.clone(),
                transform,
                patches,
                dimension: max_dimension,
                image: stored.clone(),
                offset,
                scale,
            });
        }
        (stored, offset, scale, full)
    };
    let canvas = (stored.width, stored.height);
    let masks: Vec<crate::mask_generation::MaskDefinition> =
        serde_json::from_value(edits.get("masks").cloned().unwrap_or(serde_json::json!([])))
            .context("Invalid mask definitions")?;
    // A mask whose adjustments change nothing is left out here, not only
    // skipped in the mask loop: kept, it would send the render down the
    // two-pass path, and a range mask would have the photo sampled, for an
    // identical picture. (Frame effects in a mask stay in, so the loop still
    // refuses them.)
    let mut active = Vec::new();
    for m in &masks {
        if !m.visible || m.opacity <= 0. || m.sub_masks.is_empty() {
            continue;
        }
        let local = controls_for(&m.adjustments, true)?;
        if !(local.is_neutral() && local.detail.is_neutral() && local.effects.is_neutral()) {
            active.push(m);
        }
    }
    // Part of the picture (a zoomed-in editor's view): only that part, with
    // the margin its filters need, when that gives exactly what the whole
    // would; otherwise the whole, cut down at the end.
    let window = {
        let part =
            |rect, band| region_window(rect, band, canvas, &controls, &active, scale, capture);
        match area {
            Area::Whole => None,
            Area::Region(roi) => part(super::renderer::region_rect(roi, canvas), false)?,
            Area::Band(i) => match export_bands(canvas) {
                1 => None,
                n => part(band_rect(canvas, i, n), true)?,
            },
        }
    };
    let image = match &window {
        Some(w) => stored.crop(w.ext),
        None => stored.picture(),
    };
    // Statistics of the whole photo, which a part cannot give.
    let from_crop = edits[LIGHT_FROM] == "crop";
    let light = (!from_crop).then(|| photo_light(caches, &source));
    let whole_airlight = match light {
        Some(light) => Some(light.airlight),
        None => window
            .filter(|_| controls.detail.dehaze != 0.)
            .map(|_| stored.airlight()),
    };
    let whole_tones = match light {
        Some(light) => Some(light.tones),
        None => window.map(|_| whole_tones(caches, &source, &stored)),
    };
    // Built lazily: only a pass whose tone controls move needs it.
    let domain = display_domain(&pair, &source)?;
    // The window's part is in each entry (`covers`), not in the key.
    let neighbourhood_key = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (transform, patches, max_dimension, canvas).hash(&mut hasher);
        domain
            .as_ref()
            .map(|(_, output)| &output.digest)
            .hash(&mut hasher);
        hasher.finish()
    };
    let unedited = image.clone();
    let own_luminance = spaces::rgb_to_xyz(source.color.primaries)
        .row(1)
        .as_vec3()
        .to_array();
    // How hazy each part of the picture is, for Dehaze anywhere in the edit.
    let removes_haze = controls.detail.dehaze > 0. || {
        let mut any = false;
        for m in active.iter().filter(|m| m.is_steady()) {
            any |= controls_for(&m.adjustments, true)?.detail.dehaze > 0.;
        }
        any
    };
    let haze_map = removes_haze.then(|| {
        haze_map(
            caches,
            &stored,
            scale,
            whole_airlight.unwrap_or_else(|| stored.airlight()),
            own_luminance,
        )
    });
    // What the spatial stages are made from when not cached: the part of
    // the picture they ask for (`part_to_make`), or the whole.
    let kept = |part: Option<super::renderer::Rect>| match part {
        Some(part) if Some(part) != window.map(|w| w.ext) => stored.crop(part),
        _ => unedited.clone(),
    };
    let neighbourhood_for = |tone: &super::controls::Tone| {
        (!tone.is_neutral()).then(|| {
            let (blurs, tones) = neighbourhood(
                caches,
                &source,
                &kept,
                neighbourhood_key,
                window,
                domain.as_ref().map(|(_, output)| output.as_ref()),
                canvas.0.min(canvas.1) as usize,
            );
            (blurs, whole_tones.unwrap_or(tones))
        })
    };
    // A RAW on a camera profile has lighting sliders fitted on that
    // rendering. One on the classic look was edited with the earlier ones,
    // and keeps them.
    let raw_tones = crate::formats::is_raw_file(path) && !pair.profile.is_classic();
    let through = match (raw_tones, &pair.input, &pair.output) {
        (true, Some(input), Some(output)) => Some((
            super::cube::CubeLut::load(input)?,
            super::cube::CubeLut::load(output)?,
        )),
        _ => None,
    };
    let in_domain = |plan: &mut RenderPlan| {
        if raw_tones {
            plan.use_raw_tones();
        }
        if let Some((input, output)) = &through {
            plan.set_shown_through(input, output);
        }
        if let Some((input, output)) = &domain {
            plan.set_shared_display_domain(input, output);
        }
    };
    let image = if controls.detail.is_neutral() && super::optics::is_neutral(&controls.effects) {
        image
    } else {
        drop(image);
        spatial(
            caches,
            &source,
            &kept,
            &controls,
            // Dehaze reads the haze of the photo or of the crop.
            (transform ^ u64::from(from_crop), patches, max_dimension),
            window,
            scale,
            whole_airlight,
            haze_map.as_deref(),
        )?
    };
    if window.is_some_and(|w| w.band) {
        // What the detail stage worked in would otherwise be held while the
        // band's own stages take as much again.
        crate::return_free_memory();
    }
    watch.lap("prepare + detail");
    // Colour and luminance range masks need something to sample. The
    // previous engine hands them the geometrically-warped source before any
    // adjustment, so the mask does not move as you grade; v3 honours the same
    // contract, rendered through its own pipeline at neutral so what the mask
    // measures is what the picture is before grading — not a second opinion
    // about colour from a different set of transforms.
    //
    // Full resolution and before the crop and orientation — the same warped
    // source the overlay samples — because the mask generator maps the
    // clicked points and every pixel into it with the photo's orientation.
    // It is cached against everything that changes the picture before
    // grading, so it is built once per lens, transform or patch change, not
    // per render (nor per crop or turn).
    let sampled = if active.iter().any(|m| m.requires_warped_image()) {
        Some(sampling_image(
            context, state, caches, quality, path, edits, patches,
        )?)
    } else {
        None
    };
    watch.lap("mask sampling");
    let engine = SharedEngine { state, context };
    let grain = super::controls::Effects {
        grain_amount: controls.effects.grain_amount,
        grain_size: controls.effects.grain_size,
        grain_roughness: controls.effects.grain_roughness,
        ..Default::default()
    };
    let look = look(state, edits)?;
    // Display P3 straight from Resolve's P3 output capture when the picture
    // ends in that capture: not through the previous engine's tone mappers,
    // and not into a creative LUT made for display sRGB. Otherwise the sRGB
    // rendering is stored as P3 at the end (`finish_space`), which looks the
    // same and keeps every other path exactly as it was.
    let native_p3 = space == OutputSpace::DisplayP3
        && pair.output_p3.is_some()
        && tone_mapper(edits).is_none()
        && !look
            .as_ref()
            .is_some_and(|l| l.space == super::plan::LookSpace::Display);
    let output = if native_p3 {
        pair.output_p3.clone()
    } else {
        pair.output.clone()
    };
    let controls_dehaze = controls.detail.dehaze;
    let initial_blurs = neighbourhood_for(&controls.tone);
    let initial_native = native_p3 && source.color.reference == ReferenceDomain::Scene;
    let exposed = controls.tone.exposure.exp2();
    let mut initial_plan = plan(
        source.color.clone(),
        controls,
        output.clone(),
        tone_mapper(edits),
    )?;
    initial_plan.set_render_scale(scale);
    // Edits whose light was measured inside the crop keep its grain too.
    let photo_edge = if from_crop {
        1.
    } else {
        let short = |(w, h): (u32, u32)| w.min(h) as f32;
        short(source.pixels.dimensions()) / short(full)
    };
    initial_plan.set_photo_edge(photo_edge);
    if let Some(w) = &window {
        initial_plan.set_region(w.ext.0, w.ext.1, canvas.0, canvas.1);
    }
    in_domain(&mut initial_plan);
    let photo_tones = initial_blurs.as_ref().map(|(_, tones)| *tones);
    watch.lap("neighbourhood");
    if let Some((blurs, tones)) = initial_blurs {
        initial_plan.set_neighbourhood(blurs, tones);
    }
    // Negative Dehaze's veil takes the photo's haze colour, a statistic of
    // the whole unedited picture.
    if controls_dehaze < 0.0 {
        initial_plan.set_haze(
            whole_airlight
                .unwrap_or_else(|| super::detail::airlight(float_pixels(&unedited).as_raw())),
        );
    }
    if active.is_empty() {
        if let Some(look) = &look {
            initial_plan.set_look(look)?;
        }
        let mut frame = engine.render(&float_pixels(&image), &initial_plan, capture)?;
        watch.lap("only pass");
        frame.full_size = full;
        frame.tones = photo_tones;
        place(&mut frame, window, area, canvas);
        finish_space(&mut frame, space, initial_native);
        return Ok(frame);
    }
    // With masks, the first pass only feeds the local adjustments, which read
    // the graded stage alone.
    let mut original_working = None;
    let mut working = if capture {
        let stages = engine
            .render(&float_pixels(&image), &initial_plan, true)?
            .stages
            .context("Missing local-adjustment stage")?;
        original_working = Some(stages.working);
        stages.graded
    } else {
        engine.render_graded(&float_pixels(&image), &initial_plan)?
    };
    watch.lap("first pass");
    let working_color = SourceColor {
        primaries: Primaries::DavinciWideGamut,
        transfer: Transfer::Linear,
        reference: source.color.reference,
    };
    let working_luminance = spaces::rgb_to_xyz(Primaries::DavinciWideGamut)
        .row(1)
        .as_vec3()
        .to_array();
    for mask in active {
        let local = controls_for(&mask.adjustments, true)?;
        // Vignette, grain and the lens effects describe the whole frame; a
        // mask carrying them would be applying a frame effect to part of a
        // frame.
        // Glow and halation are the exception, as they were in the previous
        // engine: light spilling from one part of the picture is a local
        // idea, and they run on the working image like local detail.
        let local_light = super::controls::Effects {
            glow_amount: local.effects.glow_amount,
            halation_amount: local.effects.halation_amount,
            ..Default::default()
        };
        ensure!(
            super::controls::Effects {
                glow_amount: 0.,
                halation_amount: 0.,
                ..local.effects.clone()
            }
            .is_neutral(),
            "Vignette, grain, flare, Centre and lens corrections apply to the whole photo, not inside a mask."
        );
        let light_is_neutral = super::optics::light_is_neutral(&local_light);
        // `is_neutral` is about the pointwise pass; detail is its own stage.
        if local.is_neutral() && local.detail.is_neutral() && light_is_neutral {
            continue;
        }
        let bitmap = mask_bitmap(
            caches,
            mask,
            canvas.0,
            canvas.1,
            scale,
            (offset.0 * scale, offset.1 * scale),
            sampled.as_ref().map(|(_, image)| image),
            (
                path,
                transform,
                patches,
                sampled.as_ref().map(|(key, _)| *key),
            ),
            crate::mask_generation::Orientation::of_photo(edits),
            source.pixels.dimensions(),
        )?;
        let bitmap = match &window {
            Some(w) => Arc::new(
                image::imageops::crop_imm(bitmap.as_ref(), w.ext.0, w.ext.1, w.ext.2, w.ext.3)
                    .to_image(),
            ),
            None => bitmap,
        };
        watch.lap("mask bitmap");
        // Local detail runs on the working image as it stands at this mask —
        // after the global grade and any earlier masks — like every other
        // local control. Luminance is the same physical quantity whichever
        // primaries it is measured in, so this does to the picture what the
        // global stage would: a full-coverage mask matches global detail.
        let detailed;
        let mut haze = None;
        let input = if local.detail.is_neutral() && light_is_neutral {
            &working
        } else {
            let mut copy = working.clone();
            let noise = (local.detail.color_noise > 0.).then(|| photo_noise(caches, &source));
            // In the photo's own channels, as the global stage is: haze is
            // read channel by channel, and the working space's hold twice
            // as much of it as a RAW's.
            let own = mask.is_steady() && source.color.primaries != working_color.primaries;
            if own {
                convert(&mut copy, working_color.primaries, source.color.primaries);
            }
            if mask.is_steady() && local.detail.dehaze != 0. {
                let seen = super::detail::airlight(copy.as_raw());
                haze = Some(match light {
                    // The whole photo's, moved as the edit moved it in the
                    // part shown, so a crop does not change it.
                    Some(light) => {
                        let was = super::detail::airlight(float_pixels(&unedited).as_raw());
                        std::array::from_fn(|c| light.airlight[c] * seen[c] / was[c].max(1e-6))
                    }
                    None => seen,
                });
            }
            // The photo's own haze, as the global Dehaze reads it, whatever
            // the edit has done to the light since.
            let hazy = haze_map
                .as_ref()
                .filter(|_| mask.is_steady() && local.detail.dehaze > 0.)
                .map(|map| {
                    let from = window.map_or((0, 0), |w| (w.ext.0, w.ext.1));
                    map.read(
                        float_pixels(&unedited).as_raw(),
                        copy.width() as usize,
                        from,
                    )
                });
            let done = (controls_dehaze / 100.).clamp(0., 1.);
            let colour = hazy.as_ref().zip(light).map(|(plane, light)| {
                super::detail::HazeColour::of(
                    float_pixels(&unedited).as_raw(),
                    copy.as_raw(),
                    copy.width() as usize,
                    plane,
                    light.airlight,
                    done,
                    scale,
                )
            });
            let whole = super::detail::Whole {
                noise,
                airlight: haze,
                haze: hazy
                    .as_ref()
                    .zip(colour.as_ref())
                    .map(|(plane, colour)| super::detail::Haze::Read(plane, done, colour, 0)),
                // In the photo's own channels only, as above.
                full_colour: own && super::detail::full_colour(&source),
            };
            let luminance = if own {
                own_luminance
            } else {
                working_luminance
            };
            super::detail::apply(&mut copy, &local.detail, luminance, scale, whole);
            if own {
                convert(&mut copy, source.color.primaries, working_color.primaries);
            }
            // The working image is already exposed, so no further gain.
            super::optics::add_light(
                &mut copy,
                &local_light,
                0.,
                Primaries::DavinciWideGamut,
                source.is_finished(),
            );
            detailed = copy;
            &detailed
        };
        let adjusted = if local.is_neutral() {
            input.clone()
        } else {
            let blurs = neighbourhood_for(&local.tone);
            let adds_haze = local.detail.dehaze < 0.;
            let mut local_plan = plan(
                working_color.clone(),
                local,
                output.clone(),
                tone_mapper(edits),
            )?;
            if mask.is_steady() {
                local_plan.set_exposed(exposed);
            }
            if let Some(w) = &window {
                local_plan.set_region(w.ext.0, w.ext.1, canvas.0, canvas.1);
            }
            in_domain(&mut local_plan);
            if let Some(haze) = haze.filter(|_| adds_haze) {
                let working =
                    spaces::conversion(source.color.primaries, Primaries::DavinciWideGamut)
                        .as_mat3()
                        * glam::Vec3::from_array(haze);
                local_plan.set_haze(working.to_array());
            }
            if let Some((blurs, tones)) = blurs {
                local_plan.set_neighbourhood(blurs, tones);
            }
            engine.render_graded(input, &local_plan)?
        };
        watch.lap("mask pass");
        {
            use rayon::prelude::*;
            working
                .par_chunks_mut(4)
                .zip(adjusted.par_chunks(4))
                .zip(bitmap.par_iter())
                .for_each(|((base, edited), alpha)| {
                    let a = *alpha as f32 / 255.;
                    for c in 0..3 {
                        base[c] += (edited[c] - base[c]) * a;
                    }
                });
        }
    }
    watch.lap("mask blends");
    // Only this last pass produces output, so only it renders through the
    // captured transform.
    // The vignette is already in `working`; grain belongs on the finished
    // image, which is this pass's, so it carries the grain settings.
    let final_native = native_p3 && working_color.reference == ReferenceDomain::Scene;
    let mut final_plan = plan(
        working_color,
        Controls {
            effects: grain,
            ..Controls::default()
        },
        output.clone(),
        tone_mapper(edits),
    )?;
    final_plan.set_render_scale(scale);
    final_plan.set_photo_edge(photo_edge);
    if let Some(w) = &window {
        final_plan.set_region(w.ext.0, w.ext.1, canvas.0, canvas.1);
    }
    in_domain(&mut final_plan);
    if let Some(look) = &look {
        final_plan.set_look(look)?;
    }
    let mut frame = engine.render(&working, &final_plan, capture)?;
    frame.full_size = full;
    frame.tones = photo_tones;
    place(&mut frame, window, area, canvas);
    finish_space(&mut frame, space, final_native);
    if let (Some(stages), Some(original)) = (&mut frame.stages, original_working) {
        stages.working = original;
    }
    watch.lap("final pass");
    Ok(frame)
}

/// Machine-readable interpretation of this source with these exact edits.
/// This is an audit snapshot, not a portable preset or a second color policy.
pub fn input_report(state: &AppState, path: &str, edits: &Value) -> Result<Value> {
    interpretation_report(state, path, edits, true)
}

/// Routine sidecar diagnostics validate file versions but reuse content hashes.
/// Reference intake uses input_report instead, which explicitly rereads bytes.
pub(crate) fn input_snapshot(state: &AppState, path: &str, edits: &Value) -> Result<Value> {
    interpretation_report(state, path, edits, false)
}

/// What the picture of `path` was found to be when it was last decoded,
/// for saving. Saving runs on the app's main thread and often for the photo
/// just left: it must neither decode that photo again (seconds, for a RAW)
/// nor put its picture in place of the open one's. Only a photo never
/// decoded in this session is decoded, aside from the editor's caches.
fn remembered_summary(
    state: &AppState,
    path: &str,
    pair: &super::identity::Resolved,
) -> Result<Summary> {
    let (real_path, _) = crate::file_management::parse_virtual_path(path);
    let key = locate(&real_path, pair, Quality::Full)?.key;
    if let Some(summary) = state.v3.summary(&key) {
        return Ok(summary);
    }
    let frame = source_for(&V3Caches::default(), path, pair, Quality::Full)?;
    state.v3.remember_summary(&key, &frame);
    Ok(Summary::of(&frame))
}

fn interpretation_report(
    state: &AppState,
    path: &str,
    edits: &Value,
    fresh: bool,
) -> Result<Value> {
    let normalized = super::migration::normalize(edits)?;
    let edits = normalized.as_ref();
    if fresh {
        let (real_path, _) = crate::file_management::parse_virtual_path(path);
        // Recheck bytes before source_for, so a fresh hash cannot certify stale pixels.
        super::file_version::digest(&real_path, true)?;
    }
    let pair = super::identity::resolve(state, edits)?;
    let frame = if fresh {
        Summary::of(source_for(&state.v3, path, &pair, Quality::Full)?.as_ref())
    } else {
        remembered_summary(state, path, &pair)?
    };
    let digest = |p: &Option<PathBuf>| -> Result<Option<String>> {
        p.as_ref()
            .map(|p| Ok(super::file_version::digest(p, fresh)?.0))
            .transpose()
    };
    Ok(serde_json::json!({
        "schema": 1, "source": frame.color, "provenance": frame.provenance,
        "effective_input_policy": super::identity::INPUT_POLICY,
        "saved_input_policy": edits["v3Pipeline"]["input_policy"],
        "input_policy_mismatch": edits["v3Pipeline"]["input_policy"].as_str().is_some_and(|p| p != super::identity::INPUT_POLICY),
        "width": frame.width, "height": frame.height,
        "input_transform_hash": digest(&pair.input)?,
        "input_transform_p3_hash": digest(&pair.input_p3)?,
        "output_transform_hash": digest(&pair.output)?,
        "raw_recovery": pair.recovery,
        "stage_revision": super::contract::REVISION,
        "implementation_digest": super::contract::implementation_digest(),
        "stage_order": super::contract::ORDER,
        "output_encoding": "srgb_d65_full_range",
        "preview_policy": "downsample_before_spatial_and_grade_v1",
        "pipeline": edits.get("v3Pipeline"),
    }))
}

fn luminance_weights() -> [f32; 3] {
    let y = spaces::rgb_to_xyz(Primaries::DavinciWideGamut).row(1);
    [y.x as f32, y.y as f32, y.z as f32]
}

/// Reinhard's key of graded scene data: the log-average luminance over the
/// 1st–99th percentiles, so a lamp or a black border does not decide it.
fn scene_key(graded: &image::Rgba32FImage) -> Result<f32> {
    let weights = luminance_weights();
    let mut lum: Vec<f32> = graded
        .pixels()
        .map(|p| (p[0] * weights[0] + p[1] * weights[1] + p[2] * weights[2]).max(1e-6))
        .collect();
    ensure!(!lum.is_empty(), "Nothing to analyse");
    lum.sort_by(f32::total_cmp);
    let (lo, hi) = (lum[lum.len() / 100], lum[lum.len() * 99 / 100]);
    let body: Vec<f32> = lum
        .iter()
        .copied()
        .filter(|v| (lo..=hi).contains(v))
        .collect();
    Ok((body.iter().map(|v| v.ln()).sum::<f32>() / body.len().max(1) as f32).exp())
}

/// The brightest light a picture's key counts: a little under paper white. A
/// finished picture's white is stored some eighty times brighter, and a blown
/// sky at that weight took a canyon down by a stop to no avail.
const METERED_WHITE: f32 = 1.;

/// The picture as `auto_controls` meters it, no light past `METERED_WHITE`.
fn as_metered(graded: &image::Rgba32FImage) -> image::Rgba32FImage {
    let weights = luminance_weights();
    let mut metered = graded.clone();
    for p in metered.pixels_mut() {
        let l = p[0] * weights[0] + p[1] * weights[1] + p[2] * weights[2];
        if l > METERED_WHITE {
            p.0 = [METERED_WHITE; 4];
        }
    }
    metered
}

/// Auto's Warmth and Tint: a third of the way to taking out the cast on what
/// looks like it should be grey, within 25.
///
/// The cast is read from the midtones, each counting by how near grey it is
/// already: a sunset's orange street or yellow sand says nothing about the
/// light, and averaged in as a cast it was turned blue. With little near grey
/// to go by, little is done.
fn auto_white_balance(graded: &image::Rgba32FImage) -> (f32, f32) {
    /// How far from grey, in stops between channels, still counts by half
    /// (1/e, to be exact).
    const NEAR_GREY: f64 = 0.35;
    /// The share of the midtones near grey that is enough to go by.
    const ENOUGH: f64 = 0.25;
    let weights = luminance_weights();
    let light = |p: &image::Rgba<f32>| p[0] * weights[0] + p[1] * weights[1] + p[2] * weights[2];
    let Ok(key) = scene_key(&as_metered(graded)) else {
        return (0., 0.);
    };
    let (mut sum, mut near, mut n) = ([0f64; 2], 0f64, 0usize);
    for p in graded.pixels() {
        let l = light(p);
        if l > key / 4. && l < (key * 4.).min(METERED_WHITE) && p.0[..3].iter().all(|v| *v > 0.) {
            let [r, g, b] = [p[0], p[1], p[2]].map(|v| (v as f64).log2());
            // How warm, and how green.
            let (warm, green) = (r - b, g - (r + b) / 2.);
            let weight = (-(warm * warm + 4. * green * green) / (NEAR_GREY * NEAR_GREY)).exp();
            sum[0] += weight * warm;
            sum[1] += weight * green;
            near += weight;
            n += 1;
        }
    }
    if n < 100 || near < 1. {
        return (0., 0.);
    }
    let sure = (near / n as f64 / ENOUGH).min(1.);
    let [warm, green] = sum.map(|v| v / near * sure);
    let cast = [warm / 2., green, -warm / 2.].map(|v| (v * 0.35).exp2());
    let (warmth, tint) = super::plan::warmth_and_tint_for(cast, Primaries::DavinciWideGamut);
    (warmth.clamp(-25., 25.), tint.clamp(-25., 25.))
}

/// High-key and low-key pictures are usually meant that way: within half
/// a stop of mid grey nothing moves, and beyond it only part of the way.
fn exposure_toward_grey(key: f32) -> f32 {
    let error = (0.18 / key).log2();
    (error.signum() * (error.abs() - 0.5).max(0.) * 0.6).clamp(-2., 2.)
}

/// Where an HDR merge's bright end is brought to (the 99.9th percentile of
/// each pixel's brightest channel, display-encoded): just under white, so
/// only the sun and its like still clip.
const HDR_BRIGHT_END: f32 = 0.95;
/// Where its darkest tenth is lifted to (display-encoded luminance): out of
/// black, where shadows read as places rather than holes.
const HDR_SHADOW_FLOOR: f32 = 0.10;

/// Lightroom's "Auto Settings" for an HDR merge. A merge opens at its
/// middle frame's exposure, so with nothing set it looks just like that
/// frame; this brings the range the other frames added into view:
///
/// - exposure as the Auto button sets it ([`auto_controls`]), so a sunset
///   stays a sunset;
/// - Highlights pulled just far enough to bring the bright end under white
///   ([`HDR_BRIGHT_END`]);
/// - Shadows lifted just far enough to bring the darkest tenth out of black
///   ([`HDR_SHADOW_FLOOR`]).
///
/// Each slider is found by bisection on small renders, so it holds whatever
/// the tone controls' calibration does. White balance is left as shot, as
/// Lightroom's merge leaves it.
pub fn auto_hdr_controls(context: &GpuContext, state: &AppState, path: &str) -> Result<Value> {
    // One set of caches for every render here: the merge is decoded once,
    // and the editor's own are not disturbed.
    let caches = V3Caches::aside(&state.v3, path);
    let show = |edits: &Value, capture: bool| {
        render(
            context,
            state,
            &caches,
            Quality::Full,
            path,
            edits,
            Some(384),
            capture,
            OutputSpace::Srgb,
            Area::Whole,
        )
    };
    let neutral = ungraded(&Value::Null);
    let graded = show(&neutral, true)?
        .stages
        .context("Missing analysis stage")?
        .graded;
    let exposure = exposure_toward_grey(scene_key(&graded)?);

    let quantile = |mut values: Vec<f32>, q: f32| {
        let i = ((values.len().saturating_sub(1)) as f32 * q) as usize;
        *values.select_nth_unstable_by(i, f32::total_cmp).1
    };
    let bright_end = |edits: &Value| -> Result<f32> {
        let shown = show(edits, false)?.encoded_srgb;
        Ok(quantile(
            shown.pixels().map(|p| p[0].max(p[1]).max(p[2])).collect(),
            0.999,
        ))
    };
    let dark_tenth = |edits: &Value| -> Result<f32> {
        let shown = show(edits, false)?.encoded_srgb;
        Ok(quantile(
            shown
                .pixels()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .collect(),
            0.1,
        ))
    };
    // The least slider travel (0..=100, in whole steps) that meets `ok`;
    // 100 when even that does not.
    let least = |ok: &dyn Fn(f32) -> Result<bool>| -> Result<f32> {
        if ok(0.)? {
            return Ok(0.);
        }
        let (mut lo, mut hi) = (0f32, 100f32);
        if !ok(hi)? {
            return Ok(hi);
        }
        while hi - lo > 4. {
            let mid = ((lo + hi) / 2.).round();
            if ok(mid)? {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(hi)
    };
    let with = |exposure: f32, highlights: f32, shadows: f32| {
        let mut edits = neutral.clone();
        edits["exposure"] = serde_json::json!(exposure);
        edits["highlights"] = serde_json::json!(highlights);
        edits["shadows"] = serde_json::json!(shadows);
        edits
    };
    let pull = least(&|h| Ok(bright_end(&with(exposure, -h, 0.))? <= HDR_BRIGHT_END))?;
    let lift = least(&|s| Ok(dark_tenth(&with(exposure, -pull, s))? >= HDR_SHADOW_FLOOR))?;
    // Saved as the sliders show them (hundredths of a stop, whole steps).
    Ok(serde_json::json!({
        "exposure": (exposure as f64 * 100.).round() / 100. + 0.,
        "highlights": -pull as f64 + 0.,
        "shadows": lift as f64,
    }))
}

/// Automatic exposure, white balance, highlights and shadows for v3,
/// measured on the picture's scene data rather than its display pixels:
///
/// - exposure brings the log-average luminance (Reinhard's key, over the
///   1st–99th percentiles so a lamp or a black border does not decide it, and
///   no light past white) toward mid grey — nothing within half a stop, 60% of the rest, within
///   ±2 stops, because most high- and low-key pictures are meant that way;
/// - white balance goes a third of the way to taking the cast off whatever is
///   nearly grey already ([`auto_white_balance`]), because a sunset or a bar
///   is not supposed to be grey;
/// - highlights and shadows pull in what still clips or crushes once that
///   exposure is applied.
///
/// These are corrections, not a look: nothing creative is touched.
pub fn auto_controls(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
) -> Result<Value> {
    let neutral = ungraded(edits);
    let frame = render_file_with_capture(context, state, path, &neutral, Some(512), true)?;
    let graded = frame.stages.context("Missing analysis stage")?.graded;
    let exposure = exposure_toward_grey(scene_key(&as_metered(&graded))?);
    let (temperature, tint) = auto_white_balance(&graded);

    // What clips or crushes once exposed. The Exposure slider reads in stops.
    let ev_shift = exposure;
    let mut exposed = neutral.clone();
    exposed["exposure"] = serde_json::json!(ev_shift);
    exposed["v3"] = serde_json::json!({"temperature": temperature, "tint": tint});
    let shown = render_file(context, state, path, &exposed, Some(512))?.encoded_srgb;
    let total = (shown.width() * shown.height()).max(1) as f32;
    let clipped = shown
        .pixels()
        .filter(|p| p.0[..3].iter().any(|v| *v > 0.99))
        .count() as f32
        / total;
    let crushed = shown
        .pixels()
        .filter(|p| p.0[..3].iter().all(|v| *v < 0.02))
        .count() as f32
        / total;
    let highlights = -(clipped * 1500.).clamp(0., 60.);
    let shadows = (crushed * 1000.).clamp(0., 50.);
    let round = |v: f32, places: i32| {
        let k = 10f64.powi(places);
        (v as f64 * k).round() / k + 0.0
    };
    // Shared controls at the top level, v3's own under `v3`, as saved.
    Ok(serde_json::json!({
        "exposure": round(ev_shift, 2),
        "highlights": round(highlights, 0),
        "shadows": round(shadows, 0),
        "v3": {
            "temperature": round(temperature, 0),
            "tint": round(tint, 0),
        },
    }))
}

#[tauri::command]
pub async fn auto_color_v3(
    path: String,
    edits: Value,
    app_handle: tauri::AppHandle,
) -> Result<Value, String> {
    use tauri::Manager;
    tauri::async_runtime::spawn_blocking(move || {
        let state = app_handle.state::<AppState>();
        let context = crate::gpu_processing::get_or_init_gpu_context(&state, &app_handle)?;
        auto_controls(&context, &state, &path, &edits).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Explicit adoption of this build, not an automatic migration on load/save.
/// The profiles a RAW can be developed through, to offer in its panel.
#[tauri::command]
pub async fn raw_profiles(
    path: String,
    edits: Value,
    app_handle: tauri::AppHandle,
) -> Result<Vec<super::camera_profile::Choice>, String> {
    use tauri::Manager;
    tauri::async_runtime::spawn_blocking(move || {
        let state = app_handle.state::<AppState>();
        // The editor has it decoded: this only reads which camera it is.
        let frame = source_with_edits(&state, &path, &edits).map_err(|e| format!("{e:#}"))?;
        Ok(super::camera_profile::camera_of(&frame)
            .map(|(make, model)| {
                let film = super::camera_profile::is_film(&frame);
                super::camera_profile::choices(&make, &model, film)
            })
            .unwrap_or_default())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn pin_color_v3(
    path: String,
    edits: Value,
    app_handle: tauri::AppHandle,
) -> Result<Value, String> {
    use tauri::Manager;
    tauri::async_runtime::spawn_blocking(move || -> Result<Value, String> {
        let state = app_handle.state::<AppState>();
        let root = app_handle.path().app_data_dir().map_err(|e| e.to_string())?.join("color-v3-assets");
        *state.v3_asset_dir.lock().map_err(|_| "V3 asset store unavailable")? = Some(root);
        let mut pipeline = super::identity::pin(&state, &edits).map_err(|e| format!("{e:#}"))?;
        // Explicit UI adoption. Revision 2 preserves revision 1's default
        // pixels and adds a reversible RAW recovery choice. Keep its assets.
        pipeline.engine = super::identity::ENGINE_REVISION.into();
        let mut pinned = serde_json::json!({"v3Pipeline":pipeline});
        if let Some(profile) = edits.get(super::camera_profile::KEY) {
            pinned[super::camera_profile::KEY] = profile.clone();
        }
        let pair = super::identity::resolve(&state, &pinned).map_err(|e| format!("{e:#}"))?;
        let frame = source_for(&state.v3, &path, &pair, Quality::Full).map_err(|e| format!("{e:#}"))?;
        Ok(serde_json::json!({"pipeline":pipeline,"source":frame.color,"provenance":frame.provenance}))
    }).await.map_err(|e| e.to_string())?
}

pub fn preview_bytes(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    dimension: u32,
) -> Result<Vec<u8>, String> {
    preview_bytes_sized(context, state, path, edits, Some(dimension))
}

/// `preview_bytes` at any size: `None` is the whole picture.
pub fn preview_bytes_sized(
    context: &GpuContext,
    state: &AppState,
    path: &str,
    edits: &Value,
    dimension: Option<u32>,
) -> Result<Vec<u8>, String> {
    let frame =
        render_for_output(context, state, path, edits, dimension).map_err(|e| e.to_string())?;
    // Every caller shows it on screen (before/after, the crop view, preset
    // and LUT previews): the on-screen encoding, quick to make.
    let mut bytes = Vec::new();
    frame
        .write_display_png(&mut bytes)
        .map_err(|e| e.to_string())?;
    Ok(bytes)
}

#[cfg(test)]
mod zone_key_tests {
    use super::*;

    /// 60 by 60, by a function of the row and column, each 0..1.
    fn picture(f: impl Fn(f32, f32) -> [f32; 3]) -> image::Rgba32FImage {
        image::ImageBuffer::from_fn(60, 60, |x, y| {
            let [r, g, b] = f(x as f32 / 59., y as f32 / 59.);
            image::Rgba([r, g, b, 1.])
        })
    }

    #[test]
    fn auto_takes_out_a_cast_and_leaves_a_sunset() {
        // Greys and some colour under a blue light, then under a warm one.
        let room = |cast: [f32; 3]| {
            picture(move |x, y| {
                let l = 0.05 + 0.4 * x;
                let own = if y > 0.7 { [1.5, 0.9, 0.5] } else { [1.; 3] };
                std::array::from_fn(|c| l * own[c] * cast[c])
            })
        };
        // About a third of what would take the whole cast out.
        for (cast, name) in [
            ([0.9, 1., 1.12], "blue"),
            ([1.12, 1., 0.9], "warm"),
            ([1., 1.12, 1.], "green"),
            ([1., 0.9, 1.], "magenta"),
        ] {
            let (warmth, tint) = auto_white_balance(&room(cast));
            let all = super::super::plan::warmth_and_tint_for(
                cast.map(f64::from),
                Primaries::DavinciWideGamut,
            );
            let share = (warmth * all.0 + tint * all.1) / (all.0 * all.0 + all.1 * all.1);
            assert!(
                (0.2..0.45).contains(&share),
                "a {name} cast got {warmth}, {tint} of {all:?}"
            );
        }
        let (blue, _) = auto_white_balance(&room([0.9, 1., 1.12]));
        let (_, green) = auto_white_balance(&room([1., 1.12, 1.]));
        assert!(blue > 1. && green > 1., "{blue} {green}");
        let (warmth, tint) = auto_white_balance(&room([1.; 3]));
        assert!(warmth.abs() < 1.5 && tint.abs() < 1.5, "{warmth} {tint}");
        // Sand and orange walls: their own colour, not the light's.
        let sunset = picture(|x, y| [0.3 + 0.5 * x, 0.12 + 0.2 * x, 0.02 + 0.06 * y]);
        let (warmth, tint) = auto_white_balance(&sunset);
        assert!(warmth.abs() < 3. && tint.abs() < 3., "{warmth} {tint}");
    }

    #[test]
    fn a_blown_sky_does_not_darken_the_ground() {
        let under = |sky: f32| {
            let photo = picture(move |x, y| [if y < 0.4 { sky } else { 0.05 + 0.2 * x }; 3]);
            exposure_toward_grey(scene_key(&as_metered(&photo)).unwrap())
        };
        // White, and white as a finished picture stores it.
        assert_eq!(under(1.), under(80.));
        assert!(under(80.) > -0.5, "{}", under(80.));
        let night = picture(|x, _| [0.002 + 0.02 * x; 3]);
        assert!(exposure_toward_grey(scene_key(&as_metered(&night)).unwrap()) > 1.);
    }
    #[test]
    fn box_mean_matches_a_direct_average() {
        let (w, h, r) = (13usize, 9usize, 3usize);
        let plane: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 11) as f32).collect();
        let fast = box_mean(&plane, w, h, r);
        for y in 0..h {
            for x in 0..w {
                let (mut sum, mut n) = (0f64, 0f64);
                for yy in y.saturating_sub(r)..(y + r + 1).min(h) {
                    for xx in x.saturating_sub(r)..(x + r + 1).min(w) {
                        sum += plane[yy * w + xx] as f64;
                        n += 1.;
                    }
                }
                assert!((fast[y * w + x] as f64 - sum / n).abs() < 1e-4);
            }
        }
    }
    #[test]
    fn guided_filter_keeps_edges_and_averages_texture() {
        // Left half dark with fine texture, right half bright and flat.
        let (w, h) = (80usize, 20usize);
        let plane: Vec<f32> = (0..w * h)
            .map(|i| {
                let x = i % w;
                if x < w / 2 {
                    0.2 + if (i / w + x) % 2 == 0 { 0.02 } else { -0.02 }
                } else {
                    0.7
                }
            })
            .collect();
        let out = guided_filter(&plane, w, h, 6, ZONE_KEY_EPS);
        let row = &out[10 * w..11 * w];
        // Texture averaged away on the dark side, the edge kept sharp: a
        // plain blur would put 0.45 at the edge. Within the radius each side
        // leans a little toward the other (the guided filter's known, mild
        // bleed), and not at all beyond twice the radius.
        assert!(
            row[10..30].iter().all(|v| (v - 0.2).abs() < 0.006),
            "{:?}",
            &row[10..30]
        );
        assert!(
            row[w / 2] - row[w / 2 - 1] > 0.35,
            "edge blurred: {:?}",
            &row[36..44]
        );
        assert!(row[w / 2..].iter().all(|v| (v - 0.7).abs() < 0.06));
        // Two averaging passes: the reach is twice the radius.
        assert!(row[w / 2 + 13..].iter().all(|v| (v - 0.7).abs() < 0.002));
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;

    fn cube_text(value: f32) -> String {
        format!(
            "LUT_3D_SIZE 2\n{}",
            format!("{value} {value} {value}\n").repeat(8)
        )
    }

    #[test]
    fn source_follows_transform_replacement_and_reports_broken_transforms() {
        let dir = tempfile::tempdir().unwrap();
        let photo = dir.path().join("photo.png");
        image::ImageBuffer::from_pixel(16, 16, image::Rgba([80u8, 90, 100, 255]))
            .save(&photo)
            .unwrap();
        let lut = dir.path().join("input.cube");
        std::fs::write(&lut, cube_text(0.2)).unwrap();
        let state = AppState::default();
        *state.input_transform.lock().unwrap() = Some(lut.clone());
        *state.output_transform.lock().unwrap() = Some(lut.clone());
        let path = photo.to_str().unwrap();
        let before = source(&state, path).unwrap();
        assert!(before.rendered_origin);
        std::fs::write(&lut, cube_text(0.35)).unwrap(); // distinct length, not dependent on timestamp precision
        let after = source(&state, path).unwrap();
        assert!(!Arc::ptr_eq(&before, &after));
        assert_ne!(before.pixels.get_pixel(0, 0), after.pixels.get_pixel(0, 0));
        std::fs::write(&lut, "invalid cube").unwrap();
        assert!(
            source(&state, path).is_err(),
            "must not silently render with stale or fallback data"
        );
    }

    fn p3_red(dir: &std::path::Path) -> std::path::PathBuf {
        use image::ImageEncoder;
        let photo = dir.join("p3.png");
        let mut encoder =
            image::codecs::png::PngEncoder::new(std::fs::File::create(&photo).unwrap());
        encoder
            .set_icc_profile(moxcms::ColorProfile::new_display_p3().encode().unwrap())
            .unwrap();
        encoder
            .write_image(
                &[255, 0, 0, 255, 128, 128, 128, 255],
                2,
                1,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        photo
    }

    #[test]
    fn wide_gamut_source_stays_on_the_captured_path_by_compression() {
        // Only an sRGB capture installed: the P3 red is compressed into sRGB
        // and still goes through the transform; the grey is untouched by the
        // compression and lands exactly where an sRGB photo's grey would.
        let dir = tempfile::tempdir().unwrap();
        let photo = p3_red(dir.path());
        let lut = dir.path().join("input.cube");
        std::fs::write(&lut, cube_text(0.2)).unwrap();
        let state = AppState::default();
        *state.input_transform.lock().unwrap() = Some(lut.clone());
        *state.output_transform.lock().unwrap() = Some(lut);
        let decoded = source(&state, photo.to_str().unwrap()).unwrap();
        assert!(decoded.rendered_origin);
        assert_eq!(decoded.color.reference, ReferenceDomain::Scene);
        assert_eq!(
            decoded.input_domain,
            Some(super::super::cube::InputDomain::SrgbCompressed)
        );
        assert!(
            decoded
                .provenance
                .warnings
                .iter()
                .any(|w| w.contains("compressed into sRGB"))
        );
    }

    #[test]
    fn reports_adopt_current_policy_without_changing_current_rendering() {
        let dir = tempfile::tempdir().unwrap();
        let photo = p3_red(dir.path());
        let lut = dir.path().join("input.cube");
        std::fs::write(&lut, cube_text(0.2)).unwrap();
        let state = AppState::default();
        *state.input_transform.lock().unwrap() = Some(lut.clone());
        *state.output_transform.lock().unwrap() = Some(lut);
        *state.v3_asset_dir.lock().unwrap() = Some(dir.path().join("assets"));
        let mut identity = super::super::identity::pin(&state, &serde_json::json!({})).unwrap();
        let current = serde_json::json!({"processVersion":3,"v3Pipeline":identity});
        let before = source_with_edits(&state, photo.to_str().unwrap(), &current).unwrap();
        assert_eq!(
            input_snapshot(&state, photo.to_str().unwrap(), &current).unwrap()["input_policy_mismatch"],
            false
        );
        identity.input_policy = "profiled-display-cube-or-wide-gamut-bypass-1".into();
        let legacy = serde_json::json!({"processVersion":3,"v3Pipeline":identity});
        let snapshot = input_snapshot(&state, photo.to_str().unwrap(), &legacy).unwrap();
        let audit = input_report(&state, photo.to_str().unwrap(), &legacy).unwrap();
        assert_eq!(snapshot, audit);
        assert_eq!(audit["input_policy_mismatch"], false);
        assert_eq!(
            audit["pipeline"]["input_policy"],
            super::super::identity::INPUT_POLICY
        );
        let after = source_with_edits(&state, photo.to_str().unwrap(), &legacy).unwrap();
        assert_eq!(before.pixels, after.pixels);
    }

    #[test]
    fn wide_gamut_source_takes_the_p3_capture_when_installed() {
        let dir = tempfile::tempdir().unwrap();
        let photo = p3_red(dir.path());
        let srgb = dir.path().join("input.cube");
        let p3 = dir.path().join("input-p3.cube");
        std::fs::write(&srgb, cube_text(0.2)).unwrap();
        std::fs::write(&p3, cube_text(0.2)).unwrap();
        let state = AppState::default();
        *state.input_transform.lock().unwrap() = Some(srgb.clone());
        *state.input_transform_p3.lock().unwrap() = Some(p3);
        *state.output_transform.lock().unwrap() = Some(srgb);
        let decoded = source(&state, photo.to_str().unwrap()).unwrap();
        assert_eq!(
            decoded.input_domain,
            Some(super::super::cube::InputDomain::DisplayP3)
        );
        assert!(
            !decoded
                .provenance
                .warnings
                .iter()
                .any(|w| w.contains("compressed"))
        );
        // And pinning records the P3 capture too.
        *state.v3_asset_dir.lock().unwrap() = Some(dir.path().join("assets"));
        let identity = super::super::identity::pin(&state, &serde_json::json!({})).unwrap();
        assert!(identity.input_transform_p3.is_some());
    }

    fn grey_photo(dir: &std::path::Path, name: &str, value: u8) -> String {
        let photo = dir.join(name);
        image::ImageBuffer::from_pixel(8, 8, image::Rgba([value, value, value, 255]))
            .save(&photo)
            .unwrap();
        photo.to_str().unwrap().to_string()
    }

    #[test]
    fn decoded_photos_are_kept_by_recency_and_let_go_under_pressure() {
        let dir = tempfile::tempdir().unwrap();
        let photos: Vec<String> = (0..4)
            .map(|i| grey_photo(dir.path(), &format!("p{i}.png"), 40 + i as u8 * 30))
            .collect();
        let state = AppState::default();
        let first = source(&state, &photos[0]).unwrap();
        for photo in &photos[1..] {
            source(&state, photo).unwrap();
        }
        // Three kept: the oldest went.
        assert!(!state.v3.holds_source(&photos[0]));
        assert!(photos[1..].iter().all(|p| state.v3.holds_source(p)));
        // Going back to one kept is the same picture, not a new decode.
        let again = source(&state, &photos[2]).unwrap();
        assert!(Arc::ptr_eq(&again, &source(&state, &photos[2]).unwrap()));
        assert!(!Arc::ptr_eq(&first, &again));
        // A warning lets go of every photo but the open one; critical, of it too.
        assert!(state.v3.trim(Some(&photos[3]), false) > 0);
        assert!(state.v3.holds_source(&photos[3]));
        assert!(!state.v3.holds_source(&photos[1]) && !state.v3.holds_source(&photos[2]));
        state.v3.trim(Some(&photos[3]), true);
        assert!(!state.v3.holds_source(&photos[3]));
    }

    #[test]
    fn a_side_job_borrows_the_editors_picture_without_disturbing_it() {
        let dir = tempfile::tempdir().unwrap();
        let photos: Vec<String> = (0..3)
            .map(|i| grey_photo(dir.path(), &format!("a{i}.png"), 50 + i as u8 * 40))
            .collect();
        let state = AppState::default();
        let first = source(&state, &photos[0]).unwrap();
        let open = source(&state, &photos[1]).unwrap();
        // An export of the photo decoded earlier uses the editor's picture
        // of it, and the open photo stays the newest.
        let aside = V3Caches::aside(&state.v3, &photos[0]);
        let pair = super::super::identity::resolve(&state, &serde_json::json!({})).unwrap();
        let borrowed = source_for(&aside, &photos[0], &pair, Quality::Full).unwrap();
        assert!(Arc::ptr_eq(&borrowed, &first));
        assert!(Arc::ptr_eq(&state.v3.newest_source().unwrap(), &open));
        // A thumbnail takes the full development too.
        let thumb = source_for(&aside, &photos[0], &pair, Quality::Thumbnail).unwrap();
        assert!(Arc::ptr_eq(&thumb, &first));
        // One the editor never decoded is decoded aside, and never joins the
        // editor's pictures.
        let other = V3Caches::aside(&state.v3, &photos[2]);
        source_for(&other, &photos[2], &pair, Quality::Full).unwrap();
        assert!(!state.v3.holds_source(&photos[2]));
    }

    #[test]
    fn a_kept_window_contains_the_window_on_a_grid() {
        let canvas = (7008, 4672);
        let rect = (2102, 1401, 1753, 1169);
        let ext = (1800, 1100, 2357, 1771);
        let kept = kept_window(rect, ext, canvas);
        assert!(covers(Some(kept), Some(ext)));
        assert_eq!((kept.0 % 256, kept.1 % 256), (0, 0));
        assert!(kept.0 + kept.2 <= canvas.0 && kept.1 + kept.3 <= canvas.1);
        // A short pan's window lies inside it.
        let panned = (ext.0 + rect.2 / 5, ext.1, ext.2, ext.3);
        assert!(covers(Some(kept), Some(panned)));
        // At an edge it stops at the picture's.
        let edge = kept_window((6000, 4000, 1000, 672), (5700, 3700, 1308, 972), canvas);
        assert_eq!((edge.0 + edge.2, edge.1 + edge.3), canvas);
        // Most of the picture: no larger than the window.
        let big = (100, 100, 6800, 4400);
        assert_eq!(kept_window((400, 400, 6200, 3800), big, canvas), big);
        assert!(!covers(Some(kept), None) && !covers(None, Some(ext)) && covers(None, None));
    }

    #[test]
    fn saving_the_photo_left_neither_decodes_it_nor_displaces_the_open_one() {
        let dir = tempfile::tempdir().unwrap();
        let left = grey_photo(dir.path(), "left.png", 60);
        let open = grey_photo(dir.path(), "open.png", 120);
        let state = AppState::default();
        let edits = serde_json::json!({});
        let audit = input_report(&state, &left, &edits).unwrap();
        let open_frame = source(&state, &open).unwrap();
        // Memory pressure let go of the photo left; its save still records
        // what it is, from what was found when it was decoded.
        state.v3.trim(Some(&open), false);
        assert!(!state.v3.holds_source(&left));
        let snapshot = input_snapshot(&state, &left, &edits).unwrap();
        assert_eq!(snapshot, audit);
        assert!(!state.v3.holds_source(&left), "saving decoded it again");
        assert!(Arc::ptr_eq(&open_frame, &source(&state, &open).unwrap()));
    }

    #[test]
    fn remembering_the_noise_does_not_keep_the_picture() {
        let dir = tempfile::tempdir().unwrap();
        let photo = grey_photo(dir.path(), "noise.png", 90);
        let caches = V3Caches::default();
        let frame = Arc::new(
            super::super::input::decode_profiled_photo(&std::fs::read(photo).unwrap()).unwrap(),
        );
        let noise = photo_noise(&caches, &frame);
        assert_eq!(Arc::strong_count(&frame), 1);
        assert_eq!(photo_noise(&caches, &frame), noise);
    }

    #[test]
    fn a_raw_the_decoder_cannot_read_is_an_error() {
        let garbage = vec![0x49u8, 0x49, 0x2a, 0x00, 0xff, 0xff, 0xff, 0xff, 1, 2, 3];
        assert!(decode_raw_guarded(&garbage, false, &|| Ok(())).is_err());
    }

    #[test]
    fn creative_cubes_do_not_inherit_legacy_domain_or_stale_cache_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("look.cube");
        std::fs::write(&path, cube_text(0.2)).unwrap();
        let state = AppState::default();
        let edits = serde_json::json!({"lutPath":path});
        assert_eq!(look(&state, &edits).unwrap().unwrap().lut.data[0], 0.2);
        std::fs::write(&path, cube_text(0.35)).unwrap();
        assert_eq!(look(&state, &edits).unwrap().unwrap().lut.data[0], 0.35);
        std::fs::write(&path, format!("DOMAIN_MAX 2 2 2\n{}", cube_text(0.35))).unwrap();
        assert!(look(&state, &edits).is_err());
    }

    #[test]
    fn centre_cache_matches_a_fresh_render_after_every_change() {
        let pixels = image::ImageBuffer::from_fn(48, 32, |x, y| {
            let v = if (x / 5 + y / 5) % 2 == 0 { 0.08 } else { 0.3 };
            image::Rgba([v, v * 0.8, v * 0.6, 1.])
        });
        let mut bytes = std::io::Cursor::new(Vec::new());
        DynamicImage::ImageRgba32F(pixels.clone())
            .to_rgba8()
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let source = Arc::new(super::super::input::decode_profiled_photo(bytes.get_ref()).unwrap());
        let image = Arc::new(DynamicImage::ImageRgba32F(pixels));
        let warm = AppState::default();
        for amount in [20., 80., -40., 0.] {
            let mut controls = Controls::default();
            controls.detail.texture = 10.; // spatial stage stays active at Centre=0
            controls.effects.centre = amount;
            let cached = spatial(
                &warm.v3,
                &source,
                &|_| image.clone(),
                &controls,
                (0, 0, None),
                None,
                1.,
                None,
                None,
            )
            .unwrap();
            let fresh = spatial(
                &V3Caches::default(),
                &source,
                &|_| image.clone(),
                &controls,
                (0, 0, None),
                None,
                1.,
                None,
                None,
            )
            .unwrap();
            assert!(
                cached.as_rgba32f() == fresh.as_rgba32f(),
                "stale Centre at {amount}"
            );
        }
    }
}

#[cfg(test)]
mod adobe_import_tests {
    /// An edit from the Lightroom importer (src/utils/adobeImport.ts) goes
    /// through the same conversion every render uses. Run with
    /// ADOBE_CONVERTED=path/to/converted.json cargo test -- --ignored.
    #[test]
    #[ignore]
    fn converted_lightroom_edit_converts_for_rendering() {
        let Ok(path) = std::env::var("ADOBE_CONVERTED") else {
            return;
        };
        let edits: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let controls = super::controls_for(&edits, false).expect("renders");
        println!("tone {:?}", controls.tone);
        assert!(
            controls.tone.exposure > 0.0,
            "Lightroom's +2.5 EV arrives as brighter"
        );
        assert!(controls.tone.highlights < 0.0 && controls.tone.shadows > 0.0);
    }
}
