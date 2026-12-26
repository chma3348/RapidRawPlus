use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};

use image::{DynamicImage, RgbaImage};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex as TokioMutex;
use tokio::task::JoinHandle;
#[cfg(any(test, feature = "legacy-reference"))]
use wgpu::{Texture, TextureView};

use crate::ai_processing::AiState;
use crate::app_settings::AppSettings;
use crate::cache_utils::DecodedImageCache;
#[cfg(any(test, feature = "legacy-reference"))]
use crate::gpu_processing::GpuProcessor;
use crate::image_processing::GpuContext;
use crate::lens_correction::LensDatabase;
use crate::lut_processing::Lut;
use crate::model_registry::ModelRegistry;

#[derive(Serialize, Deserialize)]
pub struct WindowState {
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
    pub maximized: bool,
    pub fullscreen: bool,
}

#[derive(Clone)]
pub struct LoadedImage {
    pub path: String,
    /// The previous engine's decode of the photo, which only some tools read
    /// (patches and masks of a rendered photo, negative conversion, the
    /// previous automatic adjustment). A RAW's is made only when one asks
    /// (`pixels`): the editor renders from v3's own development, and
    /// decoding every RAW twice cost seconds and hundreds of megabytes per
    /// photo opened. Shared by every copy of this value.
    pixels: Arc<Mutex<Option<Arc<DynamicImage>>>>,
    /// The settings the photo was opened with, which that decode follows.
    settings: Arc<AppSettings>,
    pub is_raw: bool,
    /// Made from the photo's smart preview: the photo is in the cloud.
    pub from_preview: bool,
}

impl LoadedImage {
    pub fn new(
        path: String,
        pixels: Option<Arc<DynamicImage>>,
        settings: AppSettings,
        is_raw: bool,
        from_preview: bool,
    ) -> Self {
        Self {
            path,
            pixels: Arc::new(Mutex::new(pixels)),
            settings: Arc::new(settings),
            is_raw,
            from_preview,
        }
    }

    /// The previous engine's picture of the photo, decoded now if it has
    /// not been (or was let go under memory pressure). That can take
    /// seconds: call it without holding `AppState::original_image`.
    pub fn pixels(&self) -> Result<Arc<DynamicImage>, String> {
        let mut slot = self.pixels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(image) = slot.as_ref() {
            return Ok(image.clone());
        }
        let image = Arc::new(crate::image_loader::legacy_pixels(
            &self.path,
            self.from_preview,
            &self.settings,
        )?);
        *slot = Some(image.clone());
        Ok(image)
    }

    pub fn set_pixels(&self, image: Arc<DynamicImage>) {
        *self.pixels.lock().unwrap_or_else(|e| e.into_inner()) = Some(image);
    }

    /// Let go of the picture, which `pixels` makes again from the file (or
    /// the smart preview) when next asked; about how many bytes that was.
    pub fn release_pixels(&self) -> usize {
        self.pixels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map_or(0, |image| image.as_bytes().len())
    }
}

#[cfg(any(test, feature = "legacy-reference"))]
pub struct GpuImageCache {
    pub texture: Texture,
    pub texture_view: TextureView,
    pub width: u32,
    pub height: u32,
    pub transform_hash: u64,
}

#[cfg(any(test, feature = "legacy-reference"))]
pub struct GpuProcessorState {
    pub processor: GpuProcessor,
    pub width: u32,
    pub height: u32,
}

pub struct PreviewJob {
    /// The photo the editor asked about. The worker drops a job for a photo
    /// that is no longer the one loaded (the editor has moved on), instead
    /// of rendering the wrong photo or failing.
    pub path: Option<String>,
    pub adjustments: serde_json::Value,
    pub is_interactive: bool,
    pub target_resolution: Option<u32>,
    pub roi: Option<(f32, f32, f32, f32)>,
    pub compute_waveform: bool,
    pub active_waveform_channel: Option<String>,
    pub responder: tokio::sync::oneshot::Sender<Vec<u8>>,
}

pub struct AnalyticsJob {
    pub path: String,
    pub image: Arc<DynamicImage>,
    pub compute_waveform: bool,
    pub active_waveform_channel: Option<String>,
}

pub struct AnalyticsConfig {
    pub path: String,
    pub compute_waveform: bool,
    pub active_waveform_channel: Option<String>,
    pub sender: Sender<AnalyticsJob>,
}

pub struct ThumbnailProgressTracker {
    pub total: usize,
    pub completed: usize,
}

pub struct ThumbnailManager {
    pub queue: Mutex<VecDeque<String>>,
    pub cvar: Condvar,
    pub processing_now: Mutex<HashSet<String>>,
}

impl ThumbnailManager {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(VecDeque::new()),
            cvar: Condvar::new(),
            processing_now: Mutex::new(HashSet::new()),
        })
    }
}

pub type TransformedImageCache = (u64, Arc<DynamicImage>, (f32, f32));

pub struct EnhancementRaw {
    pub key: String,
    pub raw: image::Rgb32FImage,
    pub original: image::Rgb32FImage,
    pub native_scale: u32,
}

/// Raw model output for the last PREVIEW crop, so moving the strength /
/// texture / grain sliders re-blends the crop in milliseconds instead of
/// re-running the model on it.
pub struct PreviewRaw {
    pub key: String,
    pub raw: image::Rgb32FImage,
    pub original: image::Rgb32FImage,
}

/// Raw region output of the last SPOT ENHANCE, so its strength / texture /
/// grain can be re-edited after rendering without re-running the model.
pub struct SpotRaw {
    pub patch_id: String,
    /// Model output at crop dims (f32 [0,1], display-referred).
    pub raw: image::Rgb32FImage,
    /// Untouched crop pixels at the same dims.
    pub original: image::Rgb32FImage,
    /// Full encoded image WITHOUT the patch composited.
    pub encoded_full: image::RgbaImage,
    pub crop_mask: image::GrayImage,
    pub crop_origin: (u32, u32),
    pub full_mask: image::GrayImage,
    pub is_linear: bool,
    /// The light a RAW's pixels here are scaled to.
    pub raw_scales: Option<crate::color_engine::patches::RawScales>,
}

pub struct AppState {
    pub window_setup_complete: AtomicBool,
    pub gpu_crash_flag_path: Mutex<Option<PathBuf>>,
    pub original_image: Mutex<Option<LoadedImage>>,
    /// A rendering transform captured from this machine's Resolve, when one
    /// has been installed. Resolved once at startup, not per render.
    pub output_transform: Mutex<Option<PathBuf>>,
    /// The current photograph's sky, found once and reused while a plate is
    /// chosen and adjusted.
    pub sky_session: Mutex<Option<crate::sky_commands::SkySession>>,
    /// The matching input transform, which undoes the rendering a photograph
    /// already carries. Without it, rendered sources keep the built-in path.
    pub input_transform: Mutex<Option<PathBuf>>,
    /// A second input transform captured with the lattice tagged Display P3,
    /// for photographs whose colours exceed sRGB (iPhone photos, mostly).
    pub input_transform_p3: Mutex<Option<PathBuf>>,
    /// Resolve's output transform captured with the output set to Display
    /// P3: renders straight into P3 when that is the chosen output space.
    pub output_transform_p3: Mutex<Option<PathBuf>>,
    /// The colour space of the editor preview and exports. sRGB until the
    /// app reads its settings (Display P3 by default there), so tools and
    /// tests that build their own state keep rendering sRGB.
    pub output_space: Mutex<crate::color_engine::config::OutputSpace>,
    pub v3_asset_dir: Mutex<Option<PathBuf>>,
    /// The geometry-warped full picture the AI tools (masks, patches, sky)
    /// read, keyed by the geometry hash.
    pub full_warped_cache: Mutex<Option<(u64, Arc<DynamicImage>)>>,
    /// The editor's render caches. Side jobs (thumbnails, size estimates)
    /// use their own set, so they never evict the photo being edited.
    pub v3: crate::color_engine::application::V3Caches,
    pub v3_engine: Mutex<Option<crate::color_engine::application::EngineCache>>,
    pub gpu_context: Mutex<Option<GpuContext>>,
    #[cfg(any(test, feature = "legacy-reference"))]
    pub gpu_image_cache: Mutex<Option<GpuImageCache>>,
    #[cfg(any(test, feature = "legacy-reference"))]
    pub gpu_processor: Mutex<Option<GpuProcessorState>>,
    pub ai_state: Mutex<Option<AiState>>,
    pub ai_init_lock: TokioMutex<()>,
    pub export_task_handle: Mutex<Option<JoinHandle<()>>>,
    /// A merge made and previewed, waiting to be saved (hdr_output).
    pub hdr_result: Arc<Mutex<Option<crate::hdr_output::HdrResult>>>,
    /// A panorama made and previewed, waiting to be saved (hdr_output).
    pub panorama_result: Arc<Mutex<Option<crate::hdr_output::HdrResult>>>,
    pub denoise_result: Arc<Mutex<Option<DynamicImage>>>,
    pub enhancement_result: Arc<Mutex<Option<DynamicImage>>>,
    /// Raw (un-blended, native-scale) model output of the last enhancement
    /// run plus its input, keyed by what produced it — lets retries with a
    /// different strength/output size re-blend instantly instead of
    /// re-running the model.
    pub enhancement_raw: Arc<Mutex<Option<EnhancementRaw>>>,
    pub enhancement_preview_raw: Arc<Mutex<Option<PreviewRaw>>>,
    pub spot_raw: Arc<Mutex<Option<SpotRaw>>>,
    /// Input image pinned per chain step: retries within a step must feed
    /// on the PREVIOUS step's result, not the step's own output (which has
    /// already replaced `enhancement_result` by then).
    pub enhancement_chain_input: Arc<Mutex<Option<(u32, image::Rgb32FImage)>>>,
    pub expansion_results: Arc<Mutex<Vec<RgbaImage>>>,
    pub indexing_task_handle: Mutex<Option<JoinHandle<()>>>,
    pub lut_cache: Mutex<HashMap<String, Arc<Lut>>>,
    pub initial_file_path: Mutex<Option<String>>,
    pub thumbnail_cancellation_token: Arc<AtomicBool>,
    pub thumbnail_progress: Mutex<ThumbnailProgressTracker>,
    pub preview_worker_tx: Mutex<Option<Sender<PreviewJob>>>,
    pub analytics_worker_tx: Mutex<Option<Sender<AnalyticsJob>>>,
    pub patch_cache: Mutex<HashMap<String, serde_json::Value>>,
    pub geometry_cache: Mutex<HashMap<u64, DynamicImage>>,
    pub thumbnail_geometry_cache: Mutex<HashMap<String, (u64, DynamicImage, f32)>>,
    pub lens_db: Mutex<Option<Arc<LensDatabase>>>,
    pub load_image_generation: Arc<AtomicUsize>,
    pub full_transformed_cache: Mutex<Option<TransformedImageCache>>,
    pub decoded_image_cache: Mutex<DecodedImageCache>,
    pub thumbnail_manager: Arc<ThumbnailManager>,
    pub model_registry: Mutex<Option<Arc<ModelRegistry>>>,
    pub comfy_process: Mutex<Option<std::process::Child>>,
}

impl Default for AppState {
    /// Every field is an empty cache, handle or lock, so a default instance is
    /// a perfectly usable state -- which is what lets the render pipeline be
    /// driven from a test instead of only from a live Tauri app.
    fn default() -> Self {
        AppState {
            window_setup_complete: AtomicBool::new(false),
            gpu_crash_flag_path: Mutex::new(None),
            original_image: Mutex::new(None),
            v3: Default::default(),
            v3_engine: Mutex::new(None),
            gpu_context: Mutex::new(None),
            #[cfg(any(test, feature = "legacy-reference"))]
            gpu_image_cache: Mutex::new(None),
            #[cfg(any(test, feature = "legacy-reference"))]
            gpu_processor: Mutex::new(None),
            ai_state: Mutex::new(None),
            ai_init_lock: TokioMutex::new(()),
            export_task_handle: Mutex::new(None),
            hdr_result: Arc::new(Mutex::new(None)),
            panorama_result: Arc::new(Mutex::new(None)),
            denoise_result: Arc::new(Mutex::new(None)),
            enhancement_result: Arc::new(Mutex::new(None)),
            enhancement_raw: Arc::new(Mutex::new(None)),
            enhancement_preview_raw: Arc::new(Mutex::new(None)),
            spot_raw: Arc::new(Mutex::new(None)),
            enhancement_chain_input: Arc::new(Mutex::new(None)),
            expansion_results: Arc::new(Mutex::new(Vec::new())),
            indexing_task_handle: Mutex::new(None),
            lut_cache: Mutex::new(HashMap::new()),
            initial_file_path: Mutex::new(None),
            thumbnail_cancellation_token: Arc::new(AtomicBool::new(false)),
            thumbnail_progress: Mutex::new(ThumbnailProgressTracker {
                total: 0,
                completed: 0,
            }),
            preview_worker_tx: Mutex::new(None),
            analytics_worker_tx: Mutex::new(None),
            patch_cache: Mutex::new(HashMap::new()),
            geometry_cache: Mutex::new(HashMap::new()),
            thumbnail_geometry_cache: Mutex::new(HashMap::new()),
            lens_db: Mutex::new(None),
            load_image_generation: Arc::new(AtomicUsize::new(0)),
            full_transformed_cache: Mutex::new(None),
            decoded_image_cache: Mutex::new(DecodedImageCache::new(5)),
            thumbnail_manager: ThumbnailManager::new(),
            output_transform: Mutex::new(None),
            sky_session: Mutex::new(None),
            input_transform: Mutex::new(None),
            input_transform_p3: Mutex::new(None),
            output_transform_p3: Mutex::new(None),
            output_space: Mutex::new(Default::default()),
            v3_asset_dir: Mutex::new(None),
            full_warped_cache: Mutex::new(None),
            model_registry: Mutex::new(None),
            comfy_process: Mutex::new(None),
        }
    }
}
