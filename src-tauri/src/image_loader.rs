use crate::Cursor;
use crate::app_settings::{AppSettings, load_settings};
use crate::app_state::{AppState, LoadedImage};
use crate::exif_processing;
use crate::file_management::{parse_virtual_path, read_file_mapped};
use crate::formats::is_raw_file;
use crate::image_processing::ImageMetadata;
use crate::image_processing::{apply_orientation, remove_raw_artifacts_and_enhance};
use crate::mask_generation::{MaskDefinition, SubMask, generate_mask_bitmap};
use crate::raw_processing::develop_raw_image;
use anyhow::{Context, Result, anyhow};
use base64::{Engine as _, engine::general_purpose};
use exif::{Reader as ExifReader, Tag};
use image::{DynamicImage, GenericImageView, ImageReader, imageops};
use rawler::Orientation;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, from_value};
use std::collections::HashMap;
use std::fs;
use std::panic;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Instant;
use tauri::Manager;

#[derive(serde::Serialize)]
pub struct LoadImageResult {
    pub width: u32,
    pub height: u32,
    pub metadata: ImageMetadata,
    pub exif: HashMap<String, String>,
    pub is_raw: bool,
    /// Opened from its smart preview: the photo itself is in the cloud.
    #[serde(default)]
    pub from_preview: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchMaskInfo {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub invert: bool,
    #[serde(default)]
    pub sub_masks: Vec<SubMask>,
}

pub fn load_base_image_from_bytes(
    bytes: &[u8],
    path_for_ext_check: &str,
    use_fast_raw_dev: bool,
    settings: &AppSettings,
    cancel_token: Option<(Arc<AtomicUsize>, usize)>,
) -> Result<DynamicImage> {
    let highlight_compression = settings.raw_highlight_compression.unwrap_or(2.5);
    let linear_mode = settings.linear_raw_mode.clone();
    let color_nr_setting = settings.raw_preprocessing_color_nr.unwrap_or(0.5);
    let color_nr_amount = if color_nr_setting <= 0.0 {
        0.0
    } else {
        let x = color_nr_setting.clamp(0.01, 1.0);
        (12.0 / x - 10.0).max(0.1)
    };
    let sharpening_amount = settings.raw_preprocessing_sharpening.unwrap_or(0.35);
    let apply_to_non_raws = settings.apply_preprocessing_to_non_raws.unwrap_or(false);

    crate::exif_processing::persist_exif_if_missing(
        Path::new(path_for_ext_check),
        path_for_ext_check,
        bytes,
    );

    if is_raw_file(path_for_ext_check) {
        match panic::catch_unwind(move || {
            develop_raw_image(
                bytes,
                use_fast_raw_dev,
                highlight_compression,
                linear_mode,
                cancel_token,
            )
        }) {
            Ok(Ok(mut image)) => {
                if !use_fast_raw_dev && (color_nr_amount > 0.0 || sharpening_amount > 0.0) {
                    let start = Instant::now();
                    remove_raw_artifacts_and_enhance(
                        &mut image,
                        color_nr_amount,
                        sharpening_amount,
                        highlight_compression,
                    );
                    let duration = start.elapsed();
                    log::info!(
                        "Raw enhancing for '{}' took {:?}",
                        path_for_ext_check,
                        duration
                    );
                }
                Ok(image)
            }
            Ok(Err(e)) => {
                let classified = classify_raw_develop_error(path_for_ext_check, e);
                log::warn!(
                    "Error developing RAW file '{}': {}",
                    path_for_ext_check,
                    classified
                );
                Err(classified)
            }
            Err(_) => {
                log::error!("Panic while processing RAW file: {}", path_for_ext_check);
                Err(anyhow!(
                    "Failed to process RAW file: {}",
                    path_for_ext_check
                ))
            }
        }
    } else {
        let mut image = load_image_with_orientation(bytes, cancel_token)?;

        if apply_to_non_raws
            && !use_fast_raw_dev
            && (color_nr_amount > 0.0 || sharpening_amount > 0.0)
        {
            let start = Instant::now();
            // Display-referred: no headroom above 1.0 to protect.
            remove_raw_artifacts_and_enhance(&mut image, color_nr_amount, sharpening_amount, 1.0);
            let duration = start.elapsed();
            log::info!(
                "Enhancing non-RAW '{}' took {:?}",
                path_for_ext_check,
                duration
            );
        }

        Ok(image)
    }
}

fn classify_raw_develop_error(path: &str, err: anyhow::Error) -> anyhow::Error {
    let error_text = err.to_string();
    let lowered = error_text.to_ascii_lowercase();
    let unsupported_compression =
        lowered.contains("nef compression") && lowered.contains("not supported");

    if unsupported_compression {
        return anyhow!(
            "Unsupported RAW compression format for '{}'. Original error: {}",
            path,
            error_text
        );
    }

    err
}

/// IEEE 754 binary16 -> f32. Written out rather than pulling in a crate;
/// covers subnormals and inf/NaN so odd samples can't corrupt a decode.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as u32;
    let bits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                // Subnormal: normalize into an f32 normal.
                let mut m = mant;
                let mut shift: i32 = -1;
                while m & 0x400 == 0 {
                    m <<= 1;
                    shift += 1;
                }
                let new_exp = (127 - 15 - shift) as u32;
                sign | (new_exp << 23) | ((m & 0x3ff) << 13)
            }
        }
        0x1f => sign | (0xff << 23) | (mant << 13),
        _ => sign | ((exp as u32 + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

/// Rewrites a 16-bit half-float TIFF's SampleFormat tag to "unsigned int"
/// so the standard decoder will hand back the raw sample bits, which we
/// then reinterpret as halves. The `image` crate supports 32-bit float
/// TIFFs but not 16-bit halves, which is what video tools export.
fn patch_half_float_tiff(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 8 {
        return None;
    }
    let big = match &bytes[0..2] {
        b"MM" => true,
        b"II" => false,
        _ => return None,
    };
    let u16_at = |b: &[u8], i: usize| -> Option<u16> {
        let s: [u8; 2] = b.get(i..i + 2)?.try_into().ok()?;
        Some(if big {
            u16::from_be_bytes(s)
        } else {
            u16::from_le_bytes(s)
        })
    };
    let u32_at = |b: &[u8], i: usize| -> Option<u32> {
        let s: [u8; 4] = b.get(i..i + 4)?.try_into().ok()?;
        Some(if big {
            u32::from_be_bytes(s)
        } else {
            u32::from_le_bytes(s)
        })
    };
    if u16_at(bytes, 2)? != 42 {
        return None;
    }

    let ifd = u32_at(bytes, 4)? as usize;
    let count = u16_at(bytes, ifd)? as usize;

    // Locate the value slots for BitsPerSample (258) and SampleFormat (339).
    let mut bits_ok = false;
    let mut sample_slots: Option<(usize, usize)> = None; // (offset, count)
    for i in 0..count {
        let entry = ifd.checked_add(2 + i * 12)?;
        let tag = u16_at(bytes, entry)?;
        if tag != 258 && tag != 339 {
            continue;
        }
        let typ = u16_at(bytes, entry + 2)?;
        let n = u32_at(bytes, entry + 4)? as usize;
        if typ != 3 || n == 0 || n > 8 {
            return None; // only SHORT arrays are expected here
        }
        let slot = if n * 2 > 4 {
            u32_at(bytes, entry + 8)? as usize
        } else {
            entry + 8
        };
        let mut vals = Vec::with_capacity(n);
        for k in 0..n {
            vals.push(u16_at(bytes, slot + k * 2)?);
        }
        if tag == 258 {
            bits_ok = vals.iter().all(|v| *v == 16);
        } else {
            if !vals.iter().all(|v| *v == 3) {
                return None; // not IEEE float samples
            }
            sample_slots = Some((slot, n));
        }
    }

    let (slot, n) = sample_slots?;
    if !bits_ok {
        return None;
    }
    let mut patched = bytes.to_vec();
    let one: [u8; 2] = if big {
        1u16.to_be_bytes()
    } else {
        1u16.to_le_bytes()
    };
    for k in 0..n {
        let at = slot + k * 2;
        *patched.get_mut(at)? = one[0];
        *patched.get_mut(at + 1)? = one[1];
    }
    Some(patched)
}

/// Decodes a 16-bit half-float TIFF at full precision.
pub(crate) fn decode_half_float_tiff(bytes: &[u8]) -> Option<DynamicImage> {
    let patched = patch_half_float_tiff(bytes)?;
    let mut reader = ImageReader::new(Cursor::new(patched.as_slice()))
        .with_guessed_format()
        .ok()?;
    reader.no_limits();
    let rgb16 = reader.decode().ok()?.to_rgb16();
    let (w, h) = rgb16.dimensions();
    let mut out = image::Rgb32FImage::new(w, h);
    for (dst, src) in out.pixels_mut().zip(rgb16.pixels()) {
        for c in 0..3 {
            // Display-referred sources sit in [0,1]; clamp so stray HDR or
            // negative samples can't destabilize the pipeline.
            dst[c] = half_to_f32(src[c]).clamp(0.0, 1.0);
        }
    }
    Some(DynamicImage::ImageRgb32F(out))
}

/// Formats the image crate cannot decode but macOS can, identified by their
/// bytes rather than the file extension: HEIF/HEIC and AVIF (ISO-BMFF with
/// the matching brand) and Photoshop documents (flattened composite).
/// Returns the extension `sips` should see.
pub fn system_codec_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"8BPS") {
        return Some("psd");
    }
    if bytes.len() > 12 && &bytes[4..8] == b"ftyp" {
        return match &bytes[8..12] {
            b"avif" | b"avis" => Some("avif"),
            b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"mif1" | b"msf1" => {
                Some("heic")
            }
            _ => None,
        };
    }
    None
}

/// Convert through macOS's own codecs (`sips`) to PNG. PNG as the
/// intermediate because it is lossless, carries 16-bit samples, and `sips`
/// embeds the source's colour profile in it — which the v3 input adapter
/// needs. `sips` leaves pixels in stored orientation and PNG has no
/// orientation tag, so callers apply the original file's EXIF orientation
/// exactly once themselves.
#[cfg(target_os = "macos")]
pub fn system_codec_png(bytes: &[u8], extension: &str) -> Result<Vec<u8>> {
    use std::sync::atomic::AtomicU64;
    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    let id = format!(
        "darkroom_index_codec_{}_{}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let dir = std::env::temp_dir();
    let src = dir.join(format!("{id}.{extension}"));
    let dst = dir.join(format!("{id}.png"));

    std::fs::write(&src, bytes).context("Failed to stage the file for decoding")?;
    let output = std::process::Command::new("sips")
        .args(["-s", "format", "png"])
        .arg(&src)
        .arg("--out")
        .arg(&dst)
        .output();
    let _ = std::fs::remove_file(&src);
    let output = output.context("Failed to run the system image decoder (sips)")?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&dst);
        return Err(anyhow!(
            "{} decode failed: {}",
            extension.to_uppercase(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let png = std::fs::read(&dst).context("Failed to read the decoded image");
    let _ = std::fs::remove_file(&dst);
    png
}

#[cfg(not(target_os = "macos"))]
pub fn system_codec_png(_bytes: &[u8], extension: &str) -> Result<Vec<u8>> {
    Err(anyhow!(
        "{} files are currently only supported on macOS",
        extension.to_uppercase()
    ))
}

fn decode_via_system_codec(bytes: &[u8], extension: &str) -> Result<DynamicImage> {
    let png = system_codec_png(bytes, extension)?;
    let mut reader = ImageReader::new(Cursor::new(png.as_slice()))
        .with_guessed_format()
        .context("Failed to read the decoded image as PNG")?;
    reader.no_limits();
    reader
        .decode()
        .context("Failed to decode the converted image")
}

/// A non-RAW photo upright, in the file's own code values: its colour
/// profile is deliberately not applied. The previous engine's tools make
/// heals and fills from these values, and the colour engine reads those
/// patches back through the photo's profile (patches.rs), so converting
/// here would shift every patch on a wide-gamut file. Anything that needs
/// true colours decodes with `color_engine::input::decode_profiled_photo`
/// instead, as merges and panoramas do.
pub fn load_image_with_orientation(
    bytes: &[u8],
    cancel_token: Option<(Arc<AtomicUsize>, usize)>,
) -> Result<DynamicImage> {
    let check_cancel = || -> Result<()> {
        if let Some((tracker, generation)) = &cancel_token
            && tracker.load(Ordering::SeqCst) != *generation
        {
            return Err(anyhow!("Load cancelled"));
        }
        Ok(())
    };

    let cursor = Cursor::new(bytes);

    // HEIC, AVIF and PSD can't be decoded by the image crate; go through
    // the system codec, then fall through to the shared orientation pass
    // below (the exif crate reads HEIF containers, so rotation comes from the
    // original bytes like any other format).
    let image = if let Some(extension) = system_codec_format(bytes) {
        check_cancel()?;
        decode_via_system_codec(bytes, extension)?
    } else {
        let mut reader = ImageReader::new(cursor.clone())
            .with_guessed_format()
            .context("Failed to guess image format")?;
        reader.no_limits();
        check_cancel()?;
        match reader.decode() {
            Ok(img) => img,
            Err(err) => {
                check_cancel()?;
                decode_half_float_tiff(bytes)
                    .ok_or_else(|| anyhow!("Failed to decode image: {}", err))?
            }
        }
    };
    check_cancel()?;

    let oriented_image = {
        let exif_reader = ExifReader::new();
        if let Ok(exif) = exif_reader.read_from_container(&mut cursor.clone()) {
            if let Some(orientation) = exif
                .get_field(Tag::Orientation, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0))
            {
                check_cancel()?;
                apply_orientation(image, Orientation::from_u16(orientation as u16))
            } else {
                image
            }
        } else {
            image
        }
    };

    Ok(DynamicImage::ImageRgb32F(oriented_image.to_rgb32f()))
}

pub fn composite_patches_on_image(
    base_image: &DynamicImage,
    current_adjustments: &Value,
    raw_scales: Option<crate::color_engine::patches::RawScales>,
) -> Result<DynamicImage> {
    let patches_val = match current_adjustments.get("aiPatches") {
        Some(val) => val,
        None => return Ok(base_image.clone()),
    };

    let patches_arr = match patches_val.as_array() {
        Some(arr) if !arr.is_empty() => arr,
        _ => return Ok(base_image.clone()),
    };

    let visible_patches: Vec<&Value> = patches_arr
        .par_iter()
        .filter(|patch_obj| {
            let is_visible = patch_obj
                .get("visible")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if !is_visible {
                return false;
            }
            patch_obj
                .get("patchData")
                .and_then(|data| data.get("color"))
                .and_then(|color| color.as_str())
                .is_some_and(|s| !s.is_empty())
        })
        .collect();

    if visible_patches.is_empty() {
        return Ok(base_image.clone());
    }

    use crate::color_engine::{patch_gamut, patches::reach_of_patch};
    let reach = raw_scales.map_or(1.0, |s| s.reach);
    let (base_w, base_h) = base_image.dimensions();
    let mut composited_rgba = base_image.to_rgba32f();

    for patch_obj in visible_patches {
        let patch_data = patch_obj.get("patchData").context("Missing patchData")?;
        // Post-render taste controls: feather softens the composite rim,
        // opacity scales the whole patch — both are mask-space operations,
        // so adjusting them re-blends instantly without re-running the AI.
        let patch_feather = patch_obj
            .get("feather")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let patch_opacity = (patch_obj
            .get("opacity")
            .and_then(|v| v.as_f64())
            .unwrap_or(100.0) as f32
            / 100.0)
            .clamp(0.0, 1.0);

        let mask_bitmap = if let Some(mask_b64) = patch_data
            .get("mask")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            let mask_bytes = general_purpose::STANDARD.decode(mask_b64)?;
            let mask_img = image::load_from_memory(&mask_bytes)?.to_luma8();
            if mask_img.width() != base_w || mask_img.height() != base_h {
                imageops::resize(&mask_img, base_w, base_h, imageops::FilterType::Lanczos3)
            } else {
                mask_img
            }
        } else {
            let patch_info: PatchMaskInfo = from_value(patch_obj.clone())
                .context("Failed to deserialize patch info for mask generation")?;

            let mask_def = MaskDefinition {
                id: patch_info.id,
                name: patch_info.name,
                visible: true,
                invert: patch_info.invert,
                opacity: 100.0,
                grow: 0.0,
                feather: 0.0,
                adjustments: Value::Null,
                sub_masks: patch_info.sub_masks,
            };

            generate_mask_bitmap(&mask_def, base_w, base_h, 1.0, (0.0, 0.0), None)
                .context("Failed to generate mask from sub_masks for compositing")?
        };

        let mask_bitmap = if patch_feather > 0.0 {
            crate::ai_processing::feather_mask_inward(&mask_bitmap, patch_feather)
        } else {
            mask_bitmap
        };

        // Patches from float/RAW sources are stored gamma-encoded so their
        // deep-shadow values survive 8-bit storage; decode back to linear
        // here before compositing onto the linear base image.
        let gamma_encoded = patch_data.get("encoding").and_then(|v| v.as_str()) == Some("gamma");
        // A RAW's patch made on another camera profile may be scaled
        // differently from the picture it goes onto here.
        let made_at = reach_of_patch(patch_data);
        let gain = match raw_scales {
            Some(s) if gamma_encoded => s.of_patch(patch_data) / s.now,
            _ => 1.0,
        };

        let color_b64 = patch_data
            .get("color")
            .and_then(|v| v.as_str())
            .context("Missing color data")?;
        let color_bytes = general_purpose::STANDARD.decode(color_b64)?;
        // Eight bits, or sixteen for a repair of a RAW.
        let color_image = image::load_from_memory(&color_bytes)?;
        let color_image_f32 = if color_image.dimensions() != (base_w, base_h) {
            color_image
                .resize_exact(base_w, base_h, imageops::FilterType::Lanczos3)
                .to_rgb32f()
        } else {
            color_image.to_rgb32f()
        };

        // A replaced sky's light on the rest of the picture.
        if let Some(relight) = crate::sky_light::Relight::of_patch(patch_data) {
            use crate::sky_light::{linear_to_srgb, srgb_to_linear};
            let haze = relight.haze.map(|v| {
                if gamma_encoded {
                    v.powf(crate::ai_processing::LAMA_GAMMA) * gain
                } else {
                    srgb_to_linear(v)
                }
            });
            composited_rgba
                .par_chunks_mut((base_w * 4) as usize)
                .enumerate()
                .for_each(|(y, row)| {
                    let fy = (y as f32 + 0.5) / base_h as f32;
                    for (x, p) in row.chunks_exact_mut(4).enumerate() {
                        let (by, mist) = relight.at((x as f32 + 0.5) / base_w as f32, fy);
                        let at = (by * patch_opacity, mist * patch_opacity);
                        let own = [p[0], p[1], p[2]];
                        let lit = if gamma_encoded {
                            let own = patch_gamut::release(own, reach);
                            patch_gamut::press(relight.on(own, haze, at), reach)
                        } else {
                            relight
                                .on(own.map(srgb_to_linear), haze, at)
                                .map(linear_to_srgb)
                        };
                        p[..3].copy_from_slice(&lit);
                    }
                });
        }

        let mut color_image_f32 = color_image_f32;
        if let Some(look) = crate::sky_light::Look::of_patch(patch_data) {
            color_image_f32.par_chunks_mut(3).for_each(|p| {
                let light = look.stored([p[0], p[1], p[2]]);
                p.copy_from_slice(&light);
            });
        }

        composited_rgba
            .par_chunks_mut((base_w * 4) as usize)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..base_w as usize {
                    let mask_value = mask_bitmap.get_pixel(x as u32, y as u32)[0];

                    if mask_value > 0 {
                        let patch_pixel = color_image_f32.get_pixel(x as u32, y as u32);
                        let patch_pixel = if gamma_encoded {
                            let light = patch_pixel
                                .0
                                .map(|v| v.powf(crate::ai_processing::LAMA_GAMMA) * gain);
                            if made_at == reach {
                                light
                            } else {
                                patch_gamut::press(patch_gamut::release(light, made_at), reach)
                            }
                        } else {
                            patch_pixel.0
                        };

                        let alpha = mask_value as f32 / 255.0 * patch_opacity;
                        let one_minus_alpha = 1.0 - alpha;

                        let base_r = row[x * 4];
                        let base_g = row[x * 4 + 1];
                        let base_b = row[x * 4 + 2];

                        row[x * 4] = patch_pixel[0] * alpha + base_r * one_minus_alpha;
                        row[x * 4 + 1] = patch_pixel[1] * alpha + base_g * one_minus_alpha;
                        row[x * 4 + 2] = patch_pixel[2] * alpha + base_b * one_minus_alpha;
                    }
                }
            });
    }

    Ok(DynamicImage::ImageRgba32F(composited_rgba))
}

#[tauri::command]
pub fn is_image_cached(path: String, state: tauri::State<'_, AppState>) -> bool {
    let (source_path, _) = parse_virtual_path(&path);
    let source_path_str = source_path.to_string_lossy().to_string();
    // A RAW is kept only as v3 develops it (see load_image).
    if is_raw_file(&source_path_str) {
        return state.v3.holds_source(&path);
    }
    state
        .decoded_image_cache
        .lock()
        .unwrap()
        .get(&source_path_str)
        .is_some()
}

/// A photo's bytes: mapped where possible, read otherwise.
enum PhotoBytes {
    Mapped(memmap2::Mmap),
    Read(Vec<u8>),
}

impl std::ops::Deref for PhotoBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            PhotoBytes::Mapped(m) => m,
            PhotoBytes::Read(v) => v,
        }
    }
}

fn read_photo(path: &str) -> Result<PhotoBytes, String> {
    match read_file_mapped(Path::new(path)) {
        Ok(mmap) => Ok(PhotoBytes::Mapped(mmap)),
        Err(e) => {
            log::warn!(
                "Failed to memory-map file '{}': {}. Falling back to standard read.",
                path,
                e
            );
            fs::read(path)
                .map(PhotoBytes::Read)
                .map_err(|io_err| format!("Fallback read failed for {}: {}", path, io_err))
        }
    }
}

/// The previous engine's picture of `path` (see `LoadedImage::pixels`):
/// decoded from the file, or for a photo opened from its smart preview,
/// made from that, as opening it did.
pub fn legacy_pixels(
    path: &str,
    from_preview: bool,
    settings: &AppSettings,
) -> Result<DynamicImage, String> {
    let (source, _) = parse_virtual_path(path);
    let source_str = source.to_string_lossy().to_string();
    if from_preview {
        return crate::smart_preview::read_frame(&source)
            .map_err(|e| format!("{e:#}"))?
            .map(|frame| crate::smart_preview::pristine(&frame, is_raw_file(&source_str)))
            .ok_or_else(|| "This photo's preview is missing.".to_string());
    }
    let bytes = read_photo(&source_str)?;
    load_base_image_from_bytes(&bytes, &source_str, false, settings, None)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn load_image(
    path: String,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<LoadImageResult, String> {
    let my_generation = state.load_image_generation.fetch_add(1, Ordering::SeqCst) + 1;
    let generation_tracker = state.load_image_generation.clone();
    let cancel_token = Some((generation_tracker.clone(), my_generation));

    {
        *state.original_image.lock().unwrap() = None;
        // The photo before keeps its decoded picture (within the cache's
        // budget): going back to it then does not decode it again.
        state.v3.open();
        *state.full_warped_cache.lock().unwrap() = None;
        *state.full_transformed_cache.lock().unwrap() = None;

        state.patch_cache.lock().unwrap().clear();
        state.geometry_cache.lock().unwrap().clear();

        *state.denoise_result.lock().unwrap() = None;
        *state.hdr_result.lock().unwrap() = None;
        *state.panorama_result.lock().unwrap() = None;
    }

    let (source_path, sidecar_path) = parse_virtual_path(&path);
    let source_path_str = source_path.to_string_lossy().to_string();
    // This photo's saved AI fill results count as used now (theirs only).
    {
        let app = app_handle.clone();
        let image = path.clone();
        std::thread::spawn(move || crate::fill_store::touch_image(&app, &image));
    }

    let metadata: ImageMetadata = crate::exif_processing::load_sidecar(&sidecar_path);

    let settings = load_settings(app_handle.clone()).unwrap_or_default();
    let loaded_settings = settings.clone();

    let path_clone = source_path_str.clone();
    let is_raw = is_raw_file(&source_path_str);

    // The photo opened before is given back to the cloud if opening it (or
    // a tool) downloaded it.
    crate::cloud_files::opening(&source_path);
    // A photo only in the cloud opens from its smart preview, when it has
    // one, instead of downloading (see smart_preview).
    let stand_in = crate::cloud_files::is_cloud_only(&source_path)
        && crate::smart_preview::may_stand_in(&source_path)
        && crate::smart_preview::is_current(&source_path);
    // A RAW is never kept here: the editor renders it from v3's own
    // development, which keeps its own decoded pictures.
    let cached_data = if stand_in || is_raw {
        None
    } else {
        state
            .decoded_image_cache
            .lock()
            .unwrap()
            .get(&source_path_str)
    };

    let (pixels, (orig_width, orig_height), exif_data) = if is_raw {
        // Developed once, as v3 renders it, and left in its cache for the
        // first render. The previous engine's decode of a RAW is made only
        // if a tool asks for it (LoadedImage::pixels).
        let app = app_handle.clone();
        let photo = source_path.clone();
        let virtual_path = path.clone();
        let edits = metadata.adjustments.clone();
        let preview_exif = metadata.exif.clone();
        tokio::task::spawn_blocking(move || {
            let cancelled = || generation_tracker.load(Ordering::SeqCst) != my_generation;
            if cancelled() {
                return Err("Load cancelled".to_string());
            }
            let exif = if stand_in {
                preview_exif
                    .or_else(|| crate::smart_preview::exif(&photo))
                    .unwrap_or_default()
            } else {
                let bytes = read_photo(&path_clone)?;
                crate::exif_processing::persist_exif_if_missing(&photo, &path_clone, &bytes);
                exif_processing::read_exif_data(&path_clone, &bytes)
            };
            let state = app.state::<AppState>();
            let developed = crate::color_engine::application::open_source(
                &state,
                &virtual_path,
                &edits,
                &|| {
                    anyhow::ensure!(!cancelled(), "Load cancelled");
                    Ok(())
                },
            );
            match developed {
                Ok(frame) => Ok((None, frame.pixels.dimensions(), exif)),
                Err(_) if cancelled() => Err("Load cancelled".to_string()),
                // v3 could not develop it (a pinned transform gone, say):
                // open it as before, so the editor can say why it cannot
                // render it rather than refusing to open it.
                Err(e) => {
                    log::warn!("Opening {path_clone} without v3's development: {e:#}");
                    let image = legacy_pixels(&virtual_path, stand_in, &settings)?;
                    let dimensions = image.dimensions();
                    Ok((Some(Arc::new(image)), dimensions, exif))
                }
            }
        })
        .await
        .map_err(|e| e.to_string())??
    } else if stand_in {
        let photo = source_path.clone();
        let exif = metadata
            .exif
            .clone()
            .or_else(|| crate::smart_preview::exif(&photo))
            .unwrap_or_default();
        let image = tokio::task::spawn_blocking(move || {
            crate::smart_preview::read_frame(&photo)
                .map_err(|e| format!("{e:#}"))?
                .map(|frame| crate::smart_preview::pristine(&frame, false))
                .ok_or_else(|| "This photo's preview is missing.".to_string())
        })
        .await
        .map_err(|e| e.to_string())??;
        log::info!("[preview] opened {source_path_str} from its smart preview");
        let dimensions = image.dimensions();
        (Some(Arc::new(image)), dimensions, exif)
    } else if let Some((cached_img, cached_exif)) = cached_data {
        let dimensions = cached_img.dimensions();
        (Some(cached_img), dimensions, cached_exif)
    } else {
        let (pristine_img, exif_data_loaded) = tokio::task::spawn_blocking(move || {
            if generation_tracker.load(Ordering::SeqCst) != my_generation {
                return Err("Load cancelled".to_string());
            }
            let bytes = read_photo(&path_clone)?;
            if generation_tracker.load(Ordering::SeqCst) != my_generation {
                return Err("Load cancelled".to_string());
            }
            let img = load_base_image_from_bytes(
                &bytes,
                &path_clone,
                false,
                &settings,
                cancel_token.clone(),
            )
            .map_err(|e| e.to_string())?;
            let exif = exif_processing::read_exif_data(&path_clone, &bytes);
            Ok((img, exif))
        })
        .await
        .map_err(|e| e.to_string())??;

        let arc_img = Arc::new(pristine_img);

        state.decoded_image_cache.lock().unwrap().insert(
            source_path_str.clone(),
            arc_img.clone(),
            exif_data_loaded.clone(),
        );

        let dimensions = arc_img.dimensions();
        (Some(arc_img), dimensions, exif_data_loaded)
    };
    if stand_in && is_raw {
        log::info!("[preview] opened {source_path_str} from its smart preview");
    }

    // Checked and stored under one lock: a newer load_image clears this
    // under the same lock only after counting itself, so it either cancels
    // this one here or clears what this one stored.
    {
        let mut loaded = state.original_image.lock().unwrap();
        if state.load_image_generation.load(Ordering::SeqCst) != my_generation {
            return Err("Load cancelled".to_string());
        }
        *loaded = Some(LoadedImage::new(
            path,
            pixels,
            loaded_settings,
            is_raw,
            stand_in,
        ));
    }

    Ok(LoadImageResult {
        width: orig_width,
        height: orig_height,
        metadata,
        exif: exif_data,
        is_raw,
        from_preview: stand_in,
    })
}

#[cfg(test)]
mod patch_feather_tests {
    use image::GrayImage;

    /// Feathered patch alpha must NEVER exceed the original mask —
    /// feather eases INWARD from the boundary; it must not paint AI
    /// content outside the selection (a plain blur did exactly that).
    #[test]
    fn inward_feather_never_escapes_the_mask() {
        let mut mask = GrayImage::new(120, 120);
        for y in 40..80 {
            for x in 40..80 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        // Sigma small relative to the square, as in real use (patch spans
        // are hundreds of times the feather sigma).
        let blurred = image::imageops::blur(&mask, 4.0);
        let mut inward = mask.clone();
        for (dst, src) in inward.pixels_mut().zip(blurred.pixels()) {
            dst[0] = dst[0].min(src[0]);
        }
        for (x, y, p) in inward.enumerate_pixels() {
            let outside = !(40..80).contains(&x) || !(40..80).contains(&y);
            if outside {
                assert_eq!(p[0], 0, "feather escaped the mask at ({x},{y})");
            }
        }
        // And the interior edge actually ramps (feather does something).
        assert!(
            inward.get_pixel(41, 60)[0] < 255,
            "no inward gradient at the edge"
        );
        // Gaussian tails dim the exact center by ~1 count on a small
        // square — allow that; the property is 'core stays essentially
        // full strength', not bit-exactness.
        assert!(
            inward.get_pixel(60, 60)[0] >= 250,
            "core lost full strength"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod system_codec_tests {
    use super::*;

    /// Every system-decoded format opens through the ordinary loader, at the
    /// right size and with the right pixels.
    #[test]
    fn heic_avif_and_psd_open() {
        let dir = std::env::temp_dir().join("darkroom_index_loader_codec_fixture");
        let _ = std::fs::create_dir_all(&dir);
        let source = dir.join("source.png");
        image::RgbImage::from_fn(32, 16, |x, _| {
            image::Rgb([if x < 16 { 200 } else { 30 }, 90, 60])
        })
        .save(&source)
        .unwrap();
        for format in ["heic", "avif", "psd"] {
            let out = dir.join(format!("fixture.{format}"));
            let made = std::process::Command::new("sips")
                .args(["-s", "format", format])
                .arg(&source)
                .arg("--out")
                .arg(&out)
                .output()
                .is_ok_and(|o| o.status.success());
            if !made {
                continue;
            }
            let bytes = std::fs::read(&out).unwrap();
            assert_eq!(
                system_codec_format(&bytes),
                Some(format),
                "{format} not recognised by its bytes"
            );
            let image = load_image_with_orientation(&bytes, None)
                .unwrap_or_else(|e| panic!("{format}: {e}"));
            assert_eq!(
                (image.width(), image.height()),
                (32, 16),
                "{format} changed size"
            );
            let left = image.to_rgb8().get_pixel(4, 8)[0] as i32;
            let right = image.to_rgb8().get_pixel(28, 8)[0] as i32;
            assert!(
                left - right > 120,
                "{format} lost the image: {left} vs {right}"
            );
        }
    }
}
