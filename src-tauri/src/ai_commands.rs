use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::path::PathBuf;

use base64::{Engine as _, engine::general_purpose};
use image::{
    DynamicImage, GenericImageView, GrayImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage,
};
use serde_json::Value;

use crate::ai_connector;
use crate::ai_processing::{
    self, AiDepthMaskParameters, AiForegroundMaskParameters, AiSkyMaskParameters,
    AiSubjectMaskParameters, CachedDepthMap, ensure_ai_state, generate_image_embeddings,
    run_depth_anything_model, run_sky_seg_model,
};
use crate::app_settings::load_settings;
use crate::app_state::AppState;
use crate::cache_utils::GEOMETRY_KEYS;
use crate::image_loader::composite_patches_on_image;
use crate::image_processing::{apply_flip, apply_unwarp_geometry};
use crate::mask_generation::{
    AiPatchDefinition, MaskDefinition, SubMask, SubMaskMode, generate_mask_bitmap, picture_for_fill,
};
use crate::model_registry::{TaskType, mask_subtype_filter, resolve_and_prepare};
use crate::{get_cached_full_warped_image, get_full_image_for_processing, picture_for_ai};

fn encode_to_base64_png(image: &GrayImage) -> Result<String, String> {
    let mut buf = Cursor::new(Vec::new());
    image
        .write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    let base64_str = general_purpose::STANDARD.encode(buf.get_ref());
    Ok(format!("data:image/png;base64,{}", base64_str))
}

/// Decode a stored mask (`data:image/png;base64,...` or bare base64).
fn decode_mask_data_url(data: &str) -> Option<GrayImage> {
    let b64 = data.split_once(',').map_or(data, |(_, b)| b);
    let bytes = general_purpose::STANDARD.decode(b64).ok()?;
    Some(image::load_from_memory(&bytes).ok()?.to_luma8())
}

/// Foreground = everything nearer the camera than the subject (photography's
/// foreground → subject → background). The subject is the caller's existing
/// Subject mask when it matches the photo, otherwise the automatic subject.
#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn generate_ai_foreground_mask(
    js_adjustments: serde_json::Value,
    path: String,
    subject_mask_base64: Option<String>,
    rotation: f32,
    flip_horizontal: bool,
    flip_vertical: bool,
    orientation_steps: u8,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<AiForegroundMaskParameters, String> {
    ensure_photo_loaded(&state, &path, "selection")?;
    let (registry, model) = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_depth",
        mask_subtype_filter("depth"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let session = registry
        .get_session(&model.manifest.id, None)
        .map_err(|e| e.to_string())?;

    let warped_image = picture_for_ai(&state, &js_adjustments)?;
    let orientation = crate::scene_masks::Orientation {
        steps: orientation_steps,
        flip_horizontal,
        flip_vertical,
    };
    let dims = (warped_image.width(), warped_image.height());
    let supplied = subject_mask_base64
        .as_deref()
        .and_then(decode_mask_data_url)
        .filter(|m| m.dimensions() == dims);
    let subject = match supplied {
        Some(mask) => {
            log::info!("foreground: measuring against the user's subject mask");
            Some(mask)
        }
        None => {
            let (auto, _) =
                compute_auto_subject(&js_adjustments, &path, orientation, &state, &app_handle)
                    .await?;
            auto.map(|a| a.scene.mask)
        }
    };

    let outcome = match subject {
        None => Err(crate::scene_masks::ForegroundDecline::NoSubject),
        Some(subject) => tokio::task::spawn_blocking(move || {
            crate::scene_masks::foreground_mask(
                warped_image.as_ref(),
                &session,
                &subject,
                orientation,
            )
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?,
    };

    let (mask_data_base64, coverage, declined) = match outcome {
        Ok(scene) => (
            Some(encode_to_base64_png(&scene.mask)?),
            scene.coverage,
            None,
        ),
        Err(reason) => (None, 0.0, Some(reason.message().to_string())),
    };
    Ok(AiForegroundMaskParameters {
        mask_data_base64,
        coverage: Some(coverage),
        declined,
        rotation: Some(rotation),
        flip_horizontal: Some(flip_horizontal),
        flip_vertical: Some(flip_vertical),
        orientation_steps: Some(orientation_steps),
    })
}

#[tauri::command]
pub async fn generate_ai_sky_mask(
    js_adjustments: serde_json::Value,
    rotation: f32,
    flip_horizontal: bool,
    flip_vertical: bool,
    orientation_steps: u8,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<AiSkyMaskParameters, String> {
    let warped_image = picture_for_ai(&state, &js_adjustments)?;
    let orientation = crate::scene_masks::Orientation {
        steps: orientation_steps,
        flip_horizontal,
        flip_vertical,
    };
    // Scene labelling is the primary path; the older U-2-Net sky model is
    // the fallback when it is not installed.
    let scene = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_scene",
        mask_subtype_filter("scene"),
    )
    .await;
    let result = match scene {
        Ok((registry, model)) => {
            let session = registry
                .get_session(&model.manifest.id, None)
                .map_err(|e| e.to_string())?;
            tokio::task::spawn_blocking(move || {
                crate::scene_masks::sky_mask_scene(warped_image.as_ref(), &session, orientation)
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?
        }
        Err(e) => {
            log::warn!("sky: scene-label model unavailable ({e}); using U-2-Net");
            let (registry, model) = resolve_and_prepare(
                &app_handle,
                &state.model_registry,
                TaskType::Mask,
                "mask_sky",
                mask_subtype_filter("sky"),
            )
            .await
            .map_err(|e| e.to_string())?;
            let session = registry
                .get_session(&model.manifest.id, None)
                .map_err(|e| e.to_string())?;
            tokio::task::spawn_blocking(move || {
                crate::scene_masks::sky_mask(warped_image.as_ref(), &session, orientation)
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?
        }
    };

    let (mask_data_base64, coverage) = match result {
        Some(scene) => (Some(encode_to_base64_png(&scene.mask)?), scene.coverage),
        None => (None, 0.0),
    };
    Ok(AiSkyMaskParameters {
        mask_data_base64,
        coverage: Some(coverage),
        rotation: Some(rotation),
        flip_horizontal: Some(flip_horizontal),
        flip_vertical: Some(flip_vertical),
        orientation_steps: Some(orientation_steps),
    })
}

/// Result of the one-click subject selection.
#[derive(serde::Serialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct AiAutoSubjectResult {
    pub parameters: AiSubjectMaskParameters,
    /// Prompts in display space that reproduce the selection; later clicks
    /// extend them.
    pub subject_points: Vec<crate::subject_selection::SubjectPoint>,
    pub coverage: f32,
    pub found: bool,
}

/// Saliency proposes, SAM delineates: the automatic subject for the
/// current photo and geometry. Shared by the Subject and Foreground masks.
async fn compute_auto_subject(
    js_adjustments: &serde_json::Value,
    path: &str,
    orientation: crate::scene_masks::Orientation,
    state: &tauri::State<'_, AppState>,
    app_handle: &tauri::AppHandle,
) -> Result<(Option<crate::scene_masks::AutoSubject>, (u32, u32)), String> {
    ensure_photo_loaded(state, path, "selection")?;
    // BiRefNet is the primary path; the saliency + SAM path below remains
    // as the fallback when it cannot be installed (offline first run).
    // BiRefNet takes over 9 GB for the seconds it runs. Where the computer
    // has no such room, saliency and SAM (4 GB) find the subject instead.
    let best = if crate::computer::is_small() {
        Err(anyhow::anyhow!(
            "it needs more memory than this computer has"
        ))
    } else {
        resolve_and_prepare(
            app_handle,
            &state.model_registry,
            TaskType::Mask,
            "mask_subject_auto",
            mask_subtype_filter("subject_auto"),
        )
        .await
    };
    match best {
        Ok((registry, model)) => {
            let session = registry
                .get_session(&model.manifest.id, None)
                .map_err(|e| e.to_string())?;
            let warped_image = picture_for_ai(state, js_adjustments)?;
            let image_size = (warped_image.width(), warped_image.height());
            let result = tokio::task::spawn_blocking(move || {
                crate::scene_masks::auto_subject_birefnet(
                    warped_image.as_ref(),
                    &session,
                    orientation,
                )
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
            return Ok((result, image_size));
        }
        Err(e) => log::warn!("auto subject: BiRefNet unavailable ({e}); using saliency + SAM"),
    }
    let (registry, sam) = resolve_and_prepare(
        app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_subject",
        mask_subtype_filter("subject"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let (saliency_registry, saliency) = resolve_and_prepare(
        app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_foreground",
        mask_subtype_filter("foreground"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let encoder_session = registry
        .get_session(&sam.manifest.id, None)
        .map_err(|e| e.to_string())?;
    let decoder_session = registry
        .get_session(&sam.manifest.id, Some("decoder"))
        .map_err(|e| e.to_string())?;
    let saliency_session = saliency_registry
        .get_session(&saliency.manifest.id, None)
        .map_err(|e| e.to_string())?;

    let path_hash = {
        let mut hasher = blake3::Hasher::new();
        hasher.update(path.as_bytes());
        hasher.update(sam.manifest.id.as_bytes());
        let mut geo_hasher = DefaultHasher::new();
        for key in GEOMETRY_KEYS {
            if let Some(val) = js_adjustments.get(key) {
                key.hash(&mut geo_hasher);
                val.to_string().hash(&mut geo_hasher);
            }
        }
        hasher.update(&geo_hasher.finish().to_le_bytes());
        hasher.finalize().to_hex().to_string()
    };

    let warped_image = picture_for_ai(state, js_adjustments)?;
    ensure_ai_state(&state.ai_state);
    let embeddings = {
        let mut ai_state_lock = state.ai_state.lock().unwrap();
        let ai_state = ai_state_lock.as_mut().unwrap();
        match &ai_state.embeddings {
            Some(cached) if cached.path_hash == path_hash => cached.clone(),
            _ => {
                let mut fresh = generate_image_embeddings(warped_image.as_ref(), &encoder_session)
                    .map_err(|e| e.to_string())?;
                fresh.path_hash = path_hash.clone();
                ai_state.embeddings = Some(fresh.clone());
                fresh
            }
        }
    };

    let image_size = (warped_image.width(), warped_image.height());
    let result = tokio::task::spawn_blocking(move || {
        crate::scene_masks::auto_subject(
            warped_image.as_ref(),
            &saliency_session,
            &decoder_session,
            &embeddings,
            orientation,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    Ok((result, image_size))
}

/// One-click subject: saliency proposes, SAM delineates. See scene_masks.
#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn generate_ai_auto_subject_mask(
    js_adjustments: serde_json::Value,
    path: String,
    rotation: f32,
    flip_horizontal: bool,
    flip_vertical: bool,
    orientation_steps: u8,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<AiAutoSubjectResult, String> {
    let orientation = crate::scene_masks::Orientation {
        steps: orientation_steps,
        flip_horizontal,
        flip_vertical,
    };
    let (result, image_size) =
        compute_auto_subject(&js_adjustments, &path, orientation, &state, &app_handle).await?;

    let (mask_data_base64, coverage, points, found) = match result {
        Some(auto) => {
            log::info!(
                "auto subject: {:.1}% of frame, {} prompt(s), from_sam={}",
                auto.scene.coverage * 100.0,
                auto.points.len(),
                auto.from_sam
            );
            let points = auto
                .points
                .iter()
                .map(|p| {
                    let (x, y) = crate::scene_masks::to_display_space(
                        (p.x, p.y),
                        image_size,
                        orientation,
                        rotation,
                    );
                    crate::subject_selection::SubjectPoint {
                        x,
                        y,
                        label: p.label,
                    }
                })
                .collect();
            (
                Some(encode_to_base64_png(&auto.scene.mask)?),
                auto.scene.coverage,
                points,
                true,
            )
        }
        None => (None, 0.0, Vec::new(), false),
    };
    let (start, end) = match (points.first(), points.last()) {
        (Some(a), Some(b)) => ((a.x, a.y), (b.x, b.y)),
        _ => ((0.0, 0.0), (0.0, 0.0)),
    };
    Ok(AiAutoSubjectResult {
        parameters: AiSubjectMaskParameters {
            start_x: start.0,
            start_y: start.1,
            end_x: end.0,
            end_y: end.1,
            mask_data_base64,
            rotation: Some(rotation),
            flip_horizontal: Some(flip_horizontal),
            flip_vertical: Some(flip_vertical),
            orientation_steps: Some(orientation_steps),
        },
        subject_points: points,
        coverage,
        found,
    })
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn generate_ai_depth_mask(
    js_adjustments: serde_json::Value,
    path: String,
    min_depth: f32,
    max_depth: f32,
    min_fade: f32,
    max_fade: f32,
    feather: f32,
    rotation: f32,
    flip_horizontal: bool,
    flip_vertical: bool,
    orientation_steps: u8,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<AiDepthMaskParameters, String> {
    ensure_photo_loaded(&state, &path, "selection")?;
    let (registry, model) = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_depth",
        mask_subtype_filter("depth"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let session = registry
        .get_session(&model.manifest.id, None)
        .map_err(|e| e.to_string())?;

    let path_hash = {
        let mut hasher = blake3::Hasher::new();
        hasher.update(path.as_bytes());
        hasher.update(model.manifest.id.as_bytes());
        let mut geo_hasher = DefaultHasher::new();
        for key in GEOMETRY_KEYS {
            if let Some(val) = js_adjustments.get(key) {
                key.hash(&mut geo_hasher);
                val.to_string().hash(&mut geo_hasher);
            }
        }
        hasher.update(&geo_hasher.finish().to_le_bytes());
        hasher.finalize().to_hex().to_string()
    };

    ensure_ai_state(&state.ai_state);
    let cached_depth = {
        let mut ai_state_lock = state.ai_state.lock().unwrap();
        let ai_state = ai_state_lock.as_mut().unwrap();

        if let Some(cached) = &ai_state.depth_map {
            if cached.path_hash == path_hash {
                cached.clone()
            } else {
                let warped_image = picture_for_ai(&state, &js_adjustments)?;
                let depth_img = run_depth_anything_model(warped_image.as_ref(), &session)
                    .map_err(|e| e.to_string())?;
                let new_cache = CachedDepthMap {
                    path_hash: path_hash.clone(),
                    depth_image: depth_img,
                    original_size: (warped_image.width(), warped_image.height()),
                };
                ai_state.depth_map = Some(new_cache.clone());
                new_cache
            }
        } else {
            let warped_image = picture_for_ai(&state, &js_adjustments)?;
            let depth_img = run_depth_anything_model(warped_image.as_ref(), &session)
                .map_err(|e| e.to_string())?;
            let new_cache = CachedDepthMap {
                path_hash: path_hash.clone(),
                depth_image: depth_img,
                original_size: (warped_image.width(), warped_image.height()),
            };
            ai_state.depth_map = Some(new_cache.clone());
            new_cache
        }
    };

    let raw_depth_fullres = image::imageops::resize(
        &cached_depth.depth_image,
        cached_depth.original_size.0,
        cached_depth.original_size.1,
        image::imageops::FilterType::Triangle,
    );

    let base64_data = encode_to_base64_png(&raw_depth_fullres)?;

    Ok(AiDepthMaskParameters {
        min_depth,
        max_depth,
        min_fade,
        max_fade,
        feather,
        mask_data_base64: Some(base64_data),
        rotation: Some(rotation),
        flip_horizontal: Some(flip_horizontal),
        flip_vertical: Some(flip_vertical),
        orientation_steps: Some(orientation_steps),
    })
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn generate_ai_subject_mask(
    js_adjustments: serde_json::Value,
    path: String,
    start_point: (f64, f64),
    end_point: (f64, f64),
    rotation: f32,
    flip_horizontal: bool,
    flip_vertical: bool,
    orientation_steps: u8,
    points: Option<Vec<crate::subject_selection::SubjectPoint>>,
    selection_id: Option<String>,
    whole_subject: Option<bool>,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<AiSubjectMaskParameters, String> {
    ensure_photo_loaded(&state, &path, "selection")?;
    let (registry, model) = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_subject",
        mask_subtype_filter("subject"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let encoder_session = registry
        .get_session(&model.manifest.id, None)
        .map_err(|e| e.to_string())?;
    let decoder_session = registry
        .get_session(&model.manifest.id, Some("decoder"))
        .map_err(|e| e.to_string())?;

    let embeddings = subject_embeddings(
        &app_handle,
        &state,
        &js_adjustments,
        &path,
        &model.manifest.id,
        encoder_session,
    )
    .await?;

    let (img_w, img_h) = embeddings.original_size;

    let (coarse_rotated_w, coarse_rotated_h) = if orientation_steps % 2 == 1 {
        (img_h as f64, img_w as f64)
    } else {
        (img_w as f64, img_h as f64)
    };

    let center = (coarse_rotated_w / 2.0, coarse_rotated_h / 2.0);

    let p1 = start_point;
    let p2 = (start_point.0, end_point.1);
    let p3 = end_point;
    let p4 = (end_point.0, start_point.1);

    let angle_rad = (rotation as f64).to_radians();
    let cos_a = angle_rad.cos();
    let sin_a = angle_rad.sin();

    let unrotate = |p: (f64, f64)| {
        let px = p.0 - center.0;
        let py = p.1 - center.1;
        let new_px = px * cos_a + py * sin_a + center.0;
        let new_py = -px * sin_a + py * cos_a + center.1;
        (new_px, new_py)
    };

    let up1 = unrotate(p1);
    let up2 = unrotate(p2);
    let up3 = unrotate(p3);
    let up4 = unrotate(p4);

    let unflip = |p: (f64, f64)| {
        let mut new_px = p.0;
        let mut new_py = p.1;
        if flip_horizontal {
            new_px = coarse_rotated_w - p.0;
        }
        if flip_vertical {
            new_py = coarse_rotated_h - p.1;
        }
        (new_px, new_py)
    };

    let ufp1 = unflip(up1);
    let ufp2 = unflip(up2);
    let ufp3 = unflip(up3);
    let ufp4 = unflip(up4);

    let un_coarse_rotate = |p: (f64, f64)| -> (f64, f64) {
        match orientation_steps {
            0 => p,
            1 => (p.1, img_h as f64 - p.0),
            2 => (img_w as f64 - p.0, img_h as f64 - p.1),
            3 => (img_w as f64 - p.1, p.0),
            _ => p,
        }
    };

    let ucrp1 = un_coarse_rotate(ufp1);
    let ucrp2 = un_coarse_rotate(ufp2);
    let ucrp3 = un_coarse_rotate(ufp3);
    let ucrp4 = un_coarse_rotate(ufp4);

    let min_x = ucrp1.0.min(ucrp2.0).min(ucrp3.0).min(ucrp4.0);
    let min_y = ucrp1.1.min(ucrp2.1).min(ucrp3.1).min(ucrp4.1);
    let max_x = ucrp1.0.max(ucrp2.0).max(ucrp3.0).max(ucrp4.0);
    let max_y = ucrp1.1.max(ucrp2.1).max(ucrp3.1).max(ucrp4.1);

    let unrotated_start_point = (min_x, min_y);
    let unrotated_end_point = (max_x, max_y);

    let input_points = if let Some(points) = points {
        let transform = |x, y| un_coarse_rotate(unflip(unrotate((x, y))));
        let mut transformed = Vec::with_capacity(points.len());
        let mut i = 0;
        while i < points.len() {
            let p = &points[i];
            if p.label == 2 && points.get(i + 1).is_some_and(|p| p.label == 3) {
                let q = &points[i + 1];
                let corners = [
                    transform(p.x, p.y),
                    transform(p.x, q.y),
                    transform(q.x, p.y),
                    transform(q.x, q.y),
                ];
                let min = corners.iter().fold((f64::INFINITY, f64::INFINITY), |a, p| {
                    (a.0.min(p.0), a.1.min(p.1))
                });
                let max = corners
                    .iter()
                    .fold((f64::NEG_INFINITY, f64::NEG_INFINITY), |a, p| {
                        (a.0.max(p.0), a.1.max(p.1))
                    });
                transformed.extend(crate::subject_selection::box_or_point(min, max));
                i += 2;
            } else {
                let (x, y) = transform(p.x, p.y);
                transformed.push(crate::subject_selection::SubjectPoint {
                    x,
                    y,
                    label: p.label,
                });
                i += 1;
            }
        }
        // Rotated boxes can straddle the photo; clip them to its valid domain.
        for p in &mut transformed {
            p.x = p.x.clamp(0.0, img_w as f64 - 1.0);
            p.y = p.y.clamp(0.0, img_h as f64 - 1.0);
        }
        transformed
    } else {
        crate::subject_selection::box_or_point(unrotated_start_point, unrotated_end_point)
    };
    let mask_bitmap = crate::subject_selection::select(
        &decoder_session,
        &embeddings,
        &input_points,
        selection_id.as_deref(),
        whole_subject.unwrap_or(true),
    )
    .map_err(|e| e.to_string())?;
    let base64_data = encode_to_base64_png(&mask_bitmap)?;

    Ok(AiSubjectMaskParameters {
        start_x: start_point.0,
        start_y: start_point.1,
        end_x: end_point.0,
        end_y: end_point.1,
        mask_data_base64: Some(base64_data),
        rotation: Some(rotation),
        flip_horizontal: Some(flip_horizontal),
        flip_vertical: Some(flip_vertical),
        orientation_steps: Some(orientation_steps),
    })
}

/// Paint-to-select: the user's rough brush strokes (display space) are
/// un-transformed to image space, rasterized, and handed to SAM as a
/// positive and negative multi-point prompt held to the painted area.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn generate_ai_paint_mask(
    js_adjustments: serde_json::Value,
    path: String,
    lines: serde_json::Value,
    rotation: f32,
    flip_horizontal: bool,
    flip_vertical: bool,
    orientation_steps: u8,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<AiSubjectMaskParameters, String> {
    ensure_photo_loaded(&state, &path, "selection")?;
    let (registry, model) = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_subject",
        mask_subtype_filter("subject"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let encoder_session = registry
        .get_session(&model.manifest.id, None)
        .map_err(|e| e.to_string())?;
    let decoder_session = registry
        .get_session(&model.manifest.id, Some("decoder"))
        .map_err(|e| e.to_string())?;

    let embeddings = subject_embeddings(
        &app_handle,
        &state,
        &js_adjustments,
        &path,
        &model.manifest.id,
        encoder_session,
    )
    .await?;

    let (img_w, img_h) = embeddings.original_size;
    let (coarse_rotated_w, coarse_rotated_h) = if orientation_steps % 2 == 1 {
        (img_h as f64, img_w as f64)
    } else {
        (img_w as f64, img_h as f64)
    };
    let center = (coarse_rotated_w / 2.0, coarse_rotated_h / 2.0);
    let angle_rad = (rotation as f64).to_radians();
    let cos_a = angle_rad.cos();
    let sin_a = angle_rad.sin();

    // Same un-transform chain the click prompt uses, applied per point.
    let to_image_space = |p: (f64, f64)| -> (f64, f64) {
        let px = p.0 - center.0;
        let py = p.1 - center.1;
        let mut x = px * cos_a + py * sin_a + center.0;
        let mut y = -px * sin_a + py * cos_a + center.1;
        if flip_horizontal {
            x = coarse_rotated_w - x;
        }
        if flip_vertical {
            y = coarse_rotated_h - y;
        }
        match orientation_steps {
            1 => (y, img_h as f64 - x),
            2 => (img_w as f64 - x, img_h as f64 - y),
            3 => (img_w as f64 - y, x),
            _ => (x, y),
        }
    };

    // Rasterize the strokes as filled discs along each segment.
    let mut paint = GrayImage::new(img_w, img_h);
    let mut excluded = GrayImage::new(img_w, img_h);
    let empty = Vec::new();
    let lines_arr = lines.as_array().unwrap_or(&empty);
    let mut stamped = 0u32;
    let mut paint_radius = 0.0f64;
    for line in lines_arr {
        let erase = line["tool"].as_str() == Some("eraser");
        let radius = (line["brushSize"].as_f64().unwrap_or(50.0) / 2.0).max(4.0);
        if !erase {
            paint_radius = paint_radius.max(radius);
        }
        let pts: Vec<(f64, f64)> = line["points"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|p| Some((p["x"].as_f64()?, p["y"].as_f64()?)))
                    .map(&to_image_space)
                    .collect()
            })
            .unwrap_or_default();
        let stamp = |paint: &mut GrayImage, excluded: &mut GrayImage, cx: f64, cy: f64| {
            let r = radius as i64;
            for dy in -r..=r {
                for dx in -r..=r {
                    if (dx * dx + dy * dy) as f64 <= radius * radius {
                        let x = cx as i64 + dx;
                        let y = cy as i64 + dy;
                        if x >= 0 && y >= 0 && (x as u32) < img_w && (y as u32) < img_h {
                            paint.put_pixel(
                                x as u32,
                                y as u32,
                                image::Luma([if erase { 0 } else { 255 }]),
                            );
                            excluded.put_pixel(
                                x as u32,
                                y as u32,
                                image::Luma([if erase { 255 } else { 0 }]),
                            );
                        }
                    }
                }
            }
        };
        if pts.len() == 1 {
            stamp(&mut paint, &mut excluded, pts[0].0, pts[0].1);
            stamped += 1;
        }
        for pair in pts.windows(2) {
            let (x1, y1) = pair[0];
            let (x2, y2) = pair[1];
            let dist = ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt();
            let steps = ((dist / (radius / 2.0)).ceil() as usize).max(1);
            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                stamp(
                    &mut paint,
                    &mut excluded,
                    x1 + (x2 - x1) * t,
                    y1 + (y2 - y1) * t,
                );
            }
            stamped += 1;
        }
    }
    if stamped == 0 {
        return Err("Paint over the subject first, then release.".to_string());
    }

    let mask_bitmap = crate::subject_selection::select_painted(
        &decoder_session,
        &embeddings,
        &paint,
        &excluded,
        paint_radius,
    )
    .map_err(|e| e.to_string())?;
    let base64_data = encode_to_base64_png(&mask_bitmap)?;

    Ok(AiSubjectMaskParameters {
        start_x: 0.0,
        start_y: 0.0,
        end_x: img_w as f64,
        end_y: img_h as f64,
        mask_data_base64: Some(base64_data),
        rotation: Some(rotation),
        flip_horizontal: Some(flip_horizontal),
        flip_vertical: Some(flip_vertical),
        orientation_steps: Some(orientation_steps),
    })
}

/// What the subject model's embeddings of a photo are cached under: the
/// photo, the model and the geometry it is warped by.
fn subject_embedding_key(path: &str, model_id: &str, js_adjustments: &Value) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(path.as_bytes());
    hasher.update(model_id.as_bytes());
    let mut geo_hasher = DefaultHasher::new();
    for key in GEOMETRY_KEYS {
        if let Some(val) = js_adjustments.get(key) {
            key.hash(&mut geo_hasher);
            val.to_string().hash(&mut geo_hasher);
        }
    }
    hasher.update(&geo_hasher.finish().to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

/// The subject model's embeddings of the open photo as `js_adjustments`
/// warps it: the cached ones when they are of this photo, geometry and
/// model; otherwise encoded on a blocking thread. No lock is held while the
/// encoder runs (seconds, on the CPU), so other AI commands are not kept
/// waiting and no async worker is tied up.
async fn subject_embeddings(
    app_handle: &tauri::AppHandle,
    state: &tauri::State<'_, AppState>,
    js_adjustments: &Value,
    path: &str,
    model_id: &str,
    encoder_session: std::sync::Arc<std::sync::Mutex<ort::session::Session>>,
) -> Result<crate::ai_processing::ImageEmbeddings, String> {
    let key = subject_embedding_key(path, model_id, js_adjustments);
    let cached = || {
        ensure_ai_state(&state.ai_state);
        let lock = state.ai_state.lock().unwrap();
        lock.as_ref()
            .and_then(|s| s.embeddings.as_ref())
            .filter(|e| e.path_hash == key)
            .cloned()
    };
    if let Some(hit) = cached() {
        return Ok(hit);
    }
    // One encode at a time: a second request for the same picture (the
    // precompute and the first click) waits for the first, then finds it.
    static ENCODING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _turn = ENCODING.lock().await;
    if let Some(hit) = cached() {
        return Ok(hit);
    }
    let app = app_handle.clone();
    let adjustments = js_adjustments.clone();
    let mut embeddings = tokio::task::spawn_blocking(move || {
        let state = tauri::Manager::state::<AppState>(&app);
        let warped_image = picture_for_ai(&state, &adjustments)?;
        generate_image_embeddings(warped_image.as_ref(), &encoder_session)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Subject selection stopped unexpectedly: {e}"))??;
    // Another photo may have opened while this one was encoded: its
    // embeddings must never be kept, or used, under this one's name.
    ensure_photo_loaded(state, path, "selection")?;
    embeddings.path_hash = key;
    ensure_ai_state(&state.ai_state);
    if let Some(ai_state) = state.ai_state.lock().unwrap().as_mut() {
        ai_state.embeddings = Some(embeddings.clone());
    }
    Ok(embeddings)
}

#[tauri::command]
pub async fn precompute_ai_subject_mask(
    js_adjustments: serde_json::Value,
    path: String,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    ensure_photo_loaded(&state, &path, "selection")?;
    let (registry, model) = resolve_and_prepare(
        &app_handle,
        &state.model_registry,
        TaskType::Mask,
        "mask_subject",
        mask_subtype_filter("subject"),
    )
    .await
    .map_err(|e| e.to_string())?;
    let encoder_session = registry
        .get_session(&model.manifest.id, None)
        .map_err(|e| e.to_string())?;

    subject_embeddings(
        &app_handle,
        &state,
        &js_adjustments,
        &path,
        &model.manifest.id,
        encoder_session,
    )
    .await?;
    Ok(())
}

#[tauri::command]
pub async fn check_ai_connector_status(app_handle: tauri::AppHandle) {
    let settings = load_settings(app_handle.clone()).unwrap_or_default();
    let is_connected = if let Some(address) = settings.ai_connector_address {
        ai_connector::check_status(&address).await.unwrap_or(false)
    } else {
        false
    };
    use tauri::Emitter;
    let _ = app_handle.emit(
        "ai-connector-status-update",
        serde_json::json!({ "connected": is_connected }),
    );
}

#[tauri::command]
pub async fn test_ai_connector_connection(address: String) -> Result<(), String> {
    match ai_connector::check_status(&address).await {
        Ok(true) => Ok(()),
        Ok(false) => Err("Server reachable but returned bad health status".to_string()),
        Err(e) => Err(e.to_string()),
    }
}

/// Morphological dilation (separable box max) — grows the removal mask so
/// near-miss brush edges swallow the object's outline.
fn dilate_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let r = radius as i64;
    let mut tmp = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut m = 0u8;
            for dx in -r..=r {
                let xx = x as i64 + dx;
                if xx >= 0 && xx < w as i64 {
                    m = m.max(mask.get_pixel(xx as u32, y)[0]);
                }
            }
            tmp.put_pixel(x, y, image::Luma([m]));
        }
    }
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut m = 0u8;
            for dy in -r..=r {
                let yy = y as i64 + dy;
                if yy >= 0 && yy < h as i64 {
                    m = m.max(tmp.get_pixel(x, yy as u32)[0]);
                }
            }
            out.put_pixel(x, y, image::Luma([m]));
        }
    }
    out
}

/// Lists .cube LUTs from the managed folder
/// (~/Documents/Darkroom Index/Models/luts/**), grouped by pack. Input space is
/// inferred from the filename: Fujifilm's official film-sim cubes are
/// named `FLog2C_to_*` and expect F-Log2C-encoded input (see each pack's
/// SOURCES.md for provenance).
#[tauri::command]
pub async fn list_managed_luts() -> Result<Vec<serde_json::Value>, String> {
    let home = std::env::var("HOME").map_err(|e| e.to_string())?;
    let root = std::path::PathBuf::from(home).join("Documents/Darkroom Index/Models/luts");
    let mut out = Vec::new();
    if !root.is_dir() {
        return Ok(out);
    }
    let packs = std::fs::read_dir(&root).map_err(|e| e.to_string())?;
    for pack in packs.flatten() {
        let pack_path = pack.path();
        if !pack_path.is_dir() {
            continue;
        }
        let pack_name = pack.file_name().to_string_lossy().to_string();
        let Ok(files) = std::fs::read_dir(&pack_path) else {
            continue;
        };
        let mut entries: Vec<_> = files
            .flatten()
            .filter(|f| {
                f.path()
                    .extension()
                    .map(|e| e.eq_ignore_ascii_case("cube"))
                    .unwrap_or(false)
            })
            .collect();
        entries.sort_by_key(|f| f.file_name());
        for f in entries {
            let file_name = f.file_name().to_string_lossy().to_string();
            let is_flog2c = file_name.to_ascii_lowercase().starts_with("flog2c_to_");
            // Display name: strip the transform prefix and grid suffix.
            let name = file_name
                .trim_end_matches(".cube")
                .trim_start_matches("FLog2C_to_")
                .split("_65grid")
                .next()
                .unwrap_or(&file_name)
                .replace(['-', '_'], " ");
            out.push(serde_json::json!({
                "name": name,
                "path": f.path().to_string_lossy(),
                "pack": pack_name,
                "inputSpace": if is_flog2c { "flog2c" } else { "display" },
            }));
        }
    }
    Ok(out)
}

/// Samples the displayed photo's color at image coordinates (5x5 mean),
/// backend-side — the frontend preview is stale or empty under the WGPU
/// renderer, which made preview-based eyedroppers silently sample garbage.
/// Returns (hue_deg, saturation, value).
/// Two-sample white balance for composited content: sample a patch inside
/// the inserted pixels and a patch of the real photo that should match it,
/// and return the temperature/tint change that lines them up.
///
/// Both samples are medians over a small square rather than single pixels,
/// so noise and JPEG blocking do not decide the result.
#[tauri::command]
pub async fn match_white_balance(
    sample: (f64, f64),
    reference: (f64, f64),
    radius: Option<u32>,
    js_adjustments: serde_json::Value,
    state: tauri::State<'_, AppState>,
) -> Result<crate::white_balance::WhiteBalanceMatch, String> {
    let img = get_cached_full_warped_image(&state, &js_adjustments)?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err("No image loaded".into());
    }
    let radius = radius.unwrap_or(5).min(64) as i64;
    let median_at = |p: (f64, f64)| -> [f32; 3] {
        let cx = (p.0.round() as i64).clamp(0, w as i64 - 1);
        let cy = (p.1.round() as i64).clamp(0, h as i64 - 1);
        let mut channels: [Vec<f32>; 3] = Default::default();
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let sx = (cx + dx).clamp(0, w as i64 - 1) as u32;
                let sy = (cy + dy).clamp(0, h as i64 - 1) as u32;
                let px = img.get_pixel(sx, sy);
                for c in 0..3 {
                    channels[c].push(px[c] as f32 / 255.0);
                }
            }
        }
        std::array::from_fn(|c| {
            channels[c].sort_by(f32::total_cmp);
            channels[c][channels[c].len() / 2]
        })
    };
    crate::white_balance::match_samples(median_at(sample), median_at(reference))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn sample_image_color(
    x: f64,
    y: f64,
    js_adjustments: serde_json::Value,
    state: tauri::State<'_, AppState>,
) -> Result<(f32, f32, f32), String> {
    let img = get_cached_full_warped_image(&state, &js_adjustments)?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err("No image loaded".into());
    }
    let cx = (x.round() as i64).clamp(0, w as i64 - 1) as u32;
    let cy = (y.round() as i64).clamp(0, h as i64 - 1) as u32;
    let (mut r, mut g, mut b, mut n) = (0f64, 0f64, 0f64, 0f64);
    for dy in -2i64..=2 {
        for dx in -2i64..=2 {
            let sx = (cx as i64 + dx).clamp(0, w as i64 - 1) as u32;
            let sy = (cy as i64 + dy).clamp(0, h as i64 - 1) as u32;
            let p = img.get_pixel(sx, sy);
            r += p[0] as f64;
            g += p[1] as f64;
            b += p[2] as f64;
            n += 1.0;
        }
    }
    let (hh, ss, vv) = crate::mask_generation::rgb_to_hsv_f(
        (r / n / 255.0) as f32,
        (g / n / 255.0) as f32,
        (b / n / 255.0) as f32,
    );
    Ok((hh, ss, vv))
}

/// A connected blob of mask pixels with its bounding box.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MaskComponent {
    pub id: u32,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub area: u32,
}

impl MaskComponent {
    pub fn span(&self) -> u32 {
        (self.max_x - self.min_x + 1).max(self.max_y - self.min_y + 1)
    }
}

/// Labels 8-connected components of mask pixels above `threshold`.
/// Returns the label map (0 = background, component ids start at 1) and
/// the component list.
pub(crate) fn mask_components(mask: &GrayImage, threshold: u8) -> (Vec<u32>, Vec<MaskComponent>) {
    let (w, h) = mask.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let mut labels = vec![0u32; wu * hu];
    let mut comps: Vec<MaskComponent> = Vec::new();
    let mut stack: Vec<(u32, u32)> = Vec::new();
    let raw = mask.as_raw();

    for sy in 0..h {
        for sx in 0..w {
            let idx = sy as usize * wu + sx as usize;
            if raw[idx] <= threshold || labels[idx] != 0 {
                continue;
            }
            let id = comps.len() as u32 + 1;
            let mut comp = MaskComponent {
                id,
                min_x: sx,
                min_y: sy,
                max_x: sx,
                max_y: sy,
                area: 0,
            };
            labels[idx] = id;
            stack.push((sx, sy));
            while let Some((x, y)) = stack.pop() {
                comp.area += 1;
                comp.min_x = comp.min_x.min(x);
                comp.min_y = comp.min_y.min(y);
                comp.max_x = comp.max_x.max(x);
                comp.max_y = comp.max_y.max(y);
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                            continue;
                        }
                        let nidx = ny as usize * wu + nx as usize;
                        if raw[nidx] > threshold && labels[nidx] == 0 {
                            labels[nidx] = id;
                            stack.push((nx as u32, ny as u32));
                        }
                    }
                }
            }
            comps.push(comp);
        }
    }
    (labels, comps)
}

const ENGINE_SPOT_SPAN: u32 = 96;
const MIN_SOLID_DENSITY: f32 = 0.35;
const MAX_DIFFUSION_BLOBS: usize = 6;
const MAX_RECONSTRUCT_DIFFUSION_BLOBS: usize = 10;
const RECONSTRUCT_MIN_DIFFUSION_AREA: u32 = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReconstructAutoHint {
    HighlightSky,
    Highlight,
    Shadow,
    Generic,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReconstructStrategy {
    HighlightSky,
    HighlightSurface,
    ShadowTexture,
    GenericContext,
    PromptedSemantic,
}

impl ReconstructStrategy {
    fn from_prompt_and_stats(
        prompt: &str,
        promptless_reconstruct: bool,
        original_crop: &RgbaImage,
        mask: &GrayImage,
    ) -> Self {
        if !promptless_reconstruct && !prompt.trim().is_empty() {
            return ReconstructStrategy::PromptedSemantic;
        }

        let prompt_lower = prompt.to_ascii_lowercase();
        if prompt_lower.contains("sky") || prompt_lower.contains("cloud") {
            return ReconstructStrategy::HighlightSky;
        }
        if prompt_lower.contains("shadow") || prompt_lower.contains("dark") {
            return ReconstructStrategy::ShadowTexture;
        }
        if prompt_lower.contains("highlight") || prompt_lower.contains("overexposed") {
            return ReconstructStrategy::HighlightSurface;
        }

        let Some(stats) = reconstruct_region_stats(original_crop, mask) else {
            return ReconstructStrategy::GenericContext;
        };
        if stats.mean_luma <= 48.0 {
            ReconstructStrategy::ShadowTexture
        } else if stats.mean_luma >= 210.0 {
            ReconstructStrategy::HighlightSurface
        } else {
            ReconstructStrategy::GenericContext
        }
    }

    fn is_sky_like(self) -> bool {
        matches!(self, ReconstructStrategy::HighlightSky)
    }

    fn is_highlight(self) -> bool {
        matches!(
            self,
            ReconstructStrategy::HighlightSky | ReconstructStrategy::HighlightSurface
        )
    }
}

/// One row of the per-blob diagnostic table. Every generative fill blob is
/// an INDEPENDENT engine run with its own crop, canvas scale and mask
/// coverage — which is why one region of a selection can follow the prompt
/// while its neighbour returns flat mush. These numbers name the mechanism
/// for each region instead of leaving it to impression.
#[derive(Debug, Clone)]
struct BlobReport {
    index: usize,
    span: u32,
    area: u32,
    density: f32,
    coverage: f32,
    canvas_long_edge: u32,
    blob_px_on_canvas: u32,
    src_std: f64,
    ai_std: f64,
    final_std: f64,
    used_fallback: bool,
}

/// Pre-flight assessment of whether generative fill can succeed on a
/// region, from measurements taken BEFORE the engine runs.
///
/// Measured across three real cases (2026-08-31): success needs a mask
/// compact enough to survive downscaling to the engine canvas AND
/// surroundings that imply the wanted content. A sky gap framed by
/// buildings satisfied both and produced convincing clouds; a blown
/// region ringed by more blown wash continued the flatness; lacy ribs
/// spanning the frame dissolved at canvas resolution and filled flat.
pub(crate) fn fill_warning_for(
    density: f32,
    span: u32,
    blob_px_on_canvas: u32,
    region_mean_luma: f32,
    ring_std: f32,
    has_prompt: bool,
) -> Option<String> {
    if density < 0.30 && span > 1200 {
        return Some(format!(
            "This selection is fine detail spread across the frame ({:.0}% dense over {span}px). \
             Generative fill downscales it for the model, so thin structure will be lost — \
             highlight recovery or the clone tool will preserve it better.",
            density * 100.0
        ));
    }
    if blob_px_on_canvas < 200 {
        return Some(format!(
            "This region renders at only ~{blob_px_on_canvas}px on the model's canvas, \
             too small to carry detail. Zoom the selection or fill it as part of a larger area."
        ));
    }
    if ring_std < 12.0 && region_mean_luma > 200.0 && !has_prompt {
        return Some(
            "The area around this selection is featureless, so a prompt-less fill will simply \
             continue that flatness. Add a prompt describing what belongs here, or use a \
             flat-field profile to recover the real detail."
                .to_string(),
        );
    }
    if ring_std < 8.0 {
        return Some(
            "The surroundings of this selection carry almost no texture for the model to \
             continue, so the fill is likely to come back flat."
                .to_string(),
        );
    }
    None
}

fn component_density(c: &MaskComponent) -> f32 {
    let bbox = ((c.max_x - c.min_x + 1) * (c.max_y - c.min_y + 1)).max(1);
    c.area as f32 / bbox as f32
}

fn component_goes_to_diffusion(c: &MaskComponent, lama_only: bool, reconstruct_fill: bool) -> bool {
    if lama_only {
        return false;
    }
    if reconstruct_fill {
        // Clipped Reconstruct masks are often lacy by nature: the selected
        // pixels are the missing highlight/shadow evidence. Do not treat
        // that lacy shape as a reason to bypass prompt-conditioned fill.
        return c.area >= RECONSTRUCT_MIN_DIFFUSION_AREA || c.span() > ENGINE_SPOT_SPAN;
    }
    c.span() > ENGINE_SPOT_SPAN && component_density(c) >= MIN_SOLID_DENSITY
}

fn patch_uses_clipped_reconstruct(patch: &AiPatchDefinition) -> bool {
    patch
        .sub_masks
        .iter()
        .any(|sm| sm.visible && sm.mask_type == "clipped")
}

fn submask_has_eraser_refine(sm: &SubMask) -> bool {
    sm.parameters
        .get("lines")
        .and_then(Value::as_array)
        .is_some_and(|lines| {
            lines
                .iter()
                .any(|line| line.get("tool").and_then(Value::as_str) == Some("eraser"))
        })
}

fn patch_has_negative_refinement(patch: &AiPatchDefinition) -> bool {
    patch.invert
        || patch.sub_masks.iter().any(|sm| {
            sm.invert
                || matches!(sm.mode, SubMaskMode::Subtractive | SubMaskMode::Intersect)
                || submask_has_eraser_refine(sm)
        })
}

fn consolidate_reconstruct_mask(mask: &mut GrayImage, preserve_negative_refinements: bool) {
    let (_, before) = mask_components(mask, 127);
    if before.is_empty() {
        return;
    }

    let largest_density = before
        .iter()
        .max_by_key(|c| c.area)
        .map(component_density)
        .unwrap_or(1.0);
    let needs_consolidation = before.len() > 12 || largest_density < MIN_SOLID_DENSITY;
    if !needs_consolidation {
        return;
    }

    if preserve_negative_refinements {
        log::info!(
            "[fill] reconstruct mask left unconsolidated to preserve eraser/subtractive refinements ({} regions, max density {:.2})",
            before.len(),
            largest_density
        );
        return;
    }

    let scale = (mask.width().max(mask.height()) as f32 / 2000.0).max(1.0);
    crate::mask_generation::apply_solidify_public(mask, 45.0, scale);
    *mask = ai_processing::round_mask_geometry(mask, 6.0 * scale);

    let (labels, after) = mask_components(mask, 127);
    let min_area = (180.0 * scale * scale).round().max(64.0) as u32;
    let mut drop = vec![false; after.len() + 1];
    for c in &after {
        if c.area < min_area {
            drop[c.id as usize] = true;
        }
    }
    let w = mask.width() as usize;
    for (i, p) in mask.pixels_mut().enumerate() {
        let label = labels[(i / w) * w + (i % w)];
        if label != 0 && drop[label as usize] {
            p[0] = 0;
        }
    }

    let (_, final_components) = mask_components(mask, 127);
    log::info!(
        "[fill] reconstruct mask consolidated: {} regions -> {} regions (solidify + dust drop)",
        before.len(),
        final_components.len()
    );
}

fn materialize_reconstruct_mask(mask: &mut GrayImage) -> (usize, usize) {
    let mut selected = 0usize;
    for p in mask.pixels_mut() {
        if p[0] > 0 {
            selected += 1;
            p[0] = 255;
        }
    }
    let strong = mask.pixels().filter(|p| p[0] > 127).count();
    (selected, strong)
}

fn reconstruct_composite_mask(mask: &GrayImage, preserve_negative_refinements: bool) -> GrayImage {
    let base = if preserve_negative_refinements {
        mask.clone()
    } else {
        let radius = (mask.width().max(mask.height()) / 500).clamp(8, 18);
        let expanded = dilate_mask(mask, radius);
        ai_processing::round_mask_geometry(&expanded, (radius as f32 / 2.0).max(4.0))
    };
    ai_processing::feather_mask_inward(
        &base,
        if preserve_negative_refinements {
            45.0
        } else {
            70.0
        },
    )
}

fn infer_reconstruct_auto_hint(
    source_image: &DynamicImage,
    mask: &GrayImage,
) -> ReconstructAutoHint {
    let source = source_image.to_rgba8();
    infer_reconstruct_auto_hint_rgba(&source, mask)
}

fn infer_reconstruct_auto_hint_rgba(source: &RgbaImage, mask: &GrayImage) -> ReconstructAutoHint {
    if source.dimensions() != mask.dimensions() {
        return ReconstructAutoHint::Generic;
    }

    let (w, h) = source.dimensions();
    let mut count = 0u64;
    let mut luma_sum = 0.0f64;
    let mut y_sum = 0u64;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for (x, y, m) in mask.enumerate_pixels() {
        if m[0] <= 127 {
            continue;
        }
        let p = source.get_pixel(x, y);
        luma_sum += 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
        y_sum += y as u64;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        count += 1;
    }

    if count < 64 {
        return ReconstructAutoHint::Generic;
    }

    let mean_luma = luma_sum / count as f64;
    if mean_luma <= 42.0 {
        return ReconstructAutoHint::Shadow;
    }
    if mean_luma < 215.0 {
        return ReconstructAutoHint::Generic;
    }

    let centroid_y = y_sum as f64 / count as f64 / h.max(1) as f64;
    let selected_ratio = count as f64 / (w as f64 * h as f64).max(1.0);
    let upper_frame = centroid_y < 0.72 || min_y < h / 2;

    let margin = (w.max(h) / 32).clamp(96, 360);
    let x0 = min_x.saturating_sub(margin);
    let y0 = min_y.saturating_sub(margin);
    let x1 = (max_x + margin).min(w.saturating_sub(1));
    let y1 = (max_y + margin).min(h.saturating_sub(1));
    let stride = (w.max(h) / 1200).max(1) as usize;
    let mut context_count = 0u64;
    let mut context_sum = [0.0f64; 3];

    for y in (y0..=y1).step_by(stride) {
        for x in (x0..=x1).step_by(stride) {
            if mask.get_pixel(x, y)[0] > 127 {
                continue;
            }
            let p = source.get_pixel(x, y);
            for c in 0..3 {
                context_sum[c] += p[c] as f64;
            }
            context_count += 1;
        }
    }

    let sky_like_context = if context_count < 32 {
        upper_frame
    } else {
        let r = context_sum[0] / context_count as f64;
        let g = context_sum[1] / context_count as f64;
        let b = context_sum[2] / context_count as f64;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma > 115.0 && b + g * 0.35 >= r * 1.02
    };

    if upper_frame && selected_ratio >= 0.002 && sky_like_context {
        ReconstructAutoHint::HighlightSky
    } else {
        ReconstructAutoHint::Highlight
    }
}

fn reconstruct_tone_strength(reconstruct_fill: bool, promptless_reconstruct: bool) -> f32 {
    if promptless_reconstruct {
        0.35
    } else if reconstruct_fill {
        0.0
    } else {
        0.15
    }
}

fn coarse_rotate_rgba(image: DynamicImage, orientation_steps: u8) -> DynamicImage {
    match orientation_steps % 4 {
        1 => image.rotate90(),
        2 => image.rotate180(),
        3 => image.rotate270(),
        _ => image,
    }
}

fn inverse_coarse_rotate_rgba(image: DynamicImage, orientation_steps: u8) -> DynamicImage {
    match orientation_steps % 4 {
        1 => image.rotate270(),
        2 => image.rotate180(),
        3 => image.rotate90(),
        _ => image,
    }
}

fn orient_rgba_for_engine(
    image: &RgbaImage,
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> RgbaImage {
    let rotated = coarse_rotate_rgba(DynamicImage::ImageRgba8(image.clone()), orientation_steps);
    apply_flip(Cow::Owned(rotated), flip_horizontal, flip_vertical)
        .into_owned()
        .to_rgba8()
}

fn orient_gray_for_engine(
    image: &GrayImage,
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> GrayImage {
    let rotated = coarse_rotate_rgba(DynamicImage::ImageLuma8(image.clone()), orientation_steps);
    apply_flip(Cow::Owned(rotated), flip_horizontal, flip_vertical)
        .into_owned()
        .to_luma8()
}

fn deorient_rgba_from_engine(
    image: &RgbaImage,
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> RgbaImage {
    let unflipped = apply_flip(
        Cow::Owned(DynamicImage::ImageRgba8(image.clone())),
        flip_horizontal,
        flip_vertical,
    )
    .into_owned();
    inverse_coarse_rotate_rgba(unflipped, orientation_steps).to_rgba8()
}

fn engine_orientation_active(
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> bool {
    !orientation_steps.is_multiple_of(4) || flip_horizontal || flip_vertical
}

fn ai_fill_orientation_from_adjustments(adjustments: &Value) -> (u8, bool, bool) {
    let orientation_steps = adjustments
        .get("orientationSteps")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u8;
    let flip_horizontal = adjustments
        .get("flipHorizontal")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let flip_vertical = adjustments
        .get("flipVertical")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    (orientation_steps % 4, flip_horizontal, flip_vertical)
}

fn prefill_reconstruct_conditioning(crop_img: &mut RgbaImage, engine_mask: &GrayImage) -> usize {
    let (w, h) = crop_img.dimensions();
    if engine_mask.dimensions() != (w, h) {
        return 0;
    }

    let ring = dilate_mask(engine_mask, 24);
    let mut bbox = (w, h, 0u32, 0u32);
    let mut masked = 0usize;

    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] > 127 {
                bbox.0 = bbox.0.min(x);
                bbox.1 = bbox.1.min(y);
                bbox.2 = bbox.2.max(x);
                bbox.3 = bbox.3.max(y);
                masked += 1;
            }
        }
    }
    if masked == 0 {
        return 0;
    }

    #[derive(Clone, Copy)]
    struct Accum {
        sum: [f32; 3],
        count: f32,
    }

    impl Accum {
        fn add(&mut self, p: &Rgba<u8>) {
            self.sum[0] += p[0] as f32;
            self.sum[1] += p[1] as f32;
            self.sum[2] += p[2] as f32;
            self.count += 1.0;
        }

        fn mean_or(&self, fallback: [f32; 3]) -> [f32; 3] {
            if self.count > 0.0 {
                [
                    self.sum[0] / self.count,
                    self.sum[1] / self.count,
                    self.sum[2] / self.count,
                ]
            } else {
                fallback
            }
        }
    }

    let mut all = Accum {
        sum: [0.0; 3],
        count: 0.0,
    };
    let mut top = all;
    let mut bottom = all;
    let mut left = all;
    let mut right = all;
    let center_x = (bbox.0 + bbox.2) as f32 * 0.5;
    let center_y = (bbox.1 + bbox.3) as f32 * 0.5;

    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] > 127 || ring.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let p = crop_img.get_pixel(x, y);
            all.add(p);
            if (y as f32) <= center_y {
                top.add(p);
            } else {
                bottom.add(p);
            }
            if (x as f32) <= center_x {
                left.add(p);
            } else {
                right.add(p);
            }
        }
    }

    let all_mean = all.mean_or([128.0, 128.0, 128.0]);
    let top_mean = top.mean_or(all_mean);
    let bottom_mean = bottom.mean_or(all_mean);
    let left_mean = left.mean_or(all_mean);
    let right_mean = right.mean_or(all_mean);
    let lerp = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let bbox_w = (bbox.2.saturating_sub(bbox.0)).max(1) as f32;
    let bbox_h = (bbox.3.saturating_sub(bbox.1)).max(1) as f32;
    let mut filled = 0usize;
    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let tx = ((x.saturating_sub(bbox.0)) as f32 / bbox_w).clamp(0.0, 1.0);
            let ty = ((y.saturating_sub(bbox.1)) as f32 / bbox_h).clamp(0.0, 1.0);
            let horizontal = lerp(left_mean, right_mean, tx);
            let vertical = lerp(top_mean, bottom_mean, ty);
            let mut color = [
                vertical[0] * 0.55 + horizontal[0] * 0.35 + all_mean[0] * 0.10,
                vertical[1] * 0.55 + horizontal[1] * 0.35 + all_mean[1] * 0.10,
                vertical[2] * 0.55 + horizontal[2] * 0.35 + all_mean[2] * 0.10,
            ];
            let grain = crate::enhancement::grain_noise(y.saturating_mul(w).saturating_add(x));
            for channel in &mut color {
                *channel = (*channel + grain * 5.0).clamp(0.0, 255.0);
            }
            crop_img.put_pixel(
                x,
                y,
                Rgba([
                    color[0].round() as u8,
                    color[1].round() as u8,
                    color[2].round() as u8,
                    255,
                ]),
            );
            filled += 1;
        }
    }

    for _ in 0..4 {
        let prev = crop_img.clone();
        for y in 0..h {
            for x in 0..w {
                if engine_mask.get_pixel(x, y)[0] <= 127 {
                    continue;
                }
                let mut sum = [0u32; 4];
                let mut count = 0u32;
                for yy in y.saturating_sub(1)..=(y + 1).min(h.saturating_sub(1)) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w.saturating_sub(1)) {
                        let p = prev.get_pixel(xx, yy);
                        for c in 0..4 {
                            sum[c] += p[c] as u32;
                        }
                        count += 1;
                    }
                }
                crop_img.put_pixel(
                    x,
                    y,
                    Rgba([
                        (sum[0] / count) as u8,
                        (sum[1] / count) as u8,
                        (sum[2] / count) as u8,
                        255,
                    ]),
                );
            }
        }
    }

    filled
}

fn seed_reconstruct_engine_canvas(
    crop_img: &mut RgbaImage,
    engine_mask: &GrayImage,
    prompt: &str,
) -> usize {
    let (w, h) = crop_img.dimensions();
    if engine_mask.dimensions() != (w, h) {
        return 0;
    }

    let mut bbox = (w, h, 0u32, 0u32);
    let mut masked = 0usize;
    let mut ring_sum = [0.0f32; 3];
    let mut ring_count = 0.0f32;
    let ring = dilate_mask(engine_mask, 56);

    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] > 127 {
                bbox.0 = bbox.0.min(x);
                bbox.1 = bbox.1.min(y);
                bbox.2 = bbox.2.max(x);
                bbox.3 = bbox.3.max(y);
                masked += 1;
            } else if ring.get_pixel(x, y)[0] > 127 {
                let p = crop_img.get_pixel(x, y);
                ring_sum[0] += p[0] as f32;
                ring_sum[1] += p[1] as f32;
                ring_sum[2] += p[2] as f32;
                ring_count += 1.0;
            }
        }
    }
    if masked == 0 {
        return 0;
    }

    let context = if ring_count > 0.0 {
        [
            ring_sum[0] / ring_count,
            ring_sum[1] / ring_count,
            ring_sum[2] / ring_count,
        ]
    } else {
        [160.0, 175.0, 185.0]
    };

    let prompt_lower = prompt.to_ascii_lowercase();
    let sky_requested = prompt_lower.contains("sky")
        || prompt_lower.contains("cloud")
        || prompt_lower.contains("bright")
        || prompt_lower.contains("backlit");
    let blue_requested = prompt_lower.contains("blue");
    let prompt_seed = if blue_requested && sky_requested {
        [95.0, 165.0, 225.0]
    } else if sky_requested {
        [175.0, 205.0, 220.0]
    } else {
        context
    };

    let bbox_w = (bbox.2.saturating_sub(bbox.0)).max(1) as f32;
    let bbox_h = (bbox.3.saturating_sub(bbox.1)).max(1) as f32;
    let prompt_weight = if sky_requested { 0.78 } else { 0.35 };
    let mut changed = 0usize;

    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let tx = ((x.saturating_sub(bbox.0)) as f32 / bbox_w).clamp(0.0, 1.0);
            let ty = ((y.saturating_sub(bbox.1)) as f32 / bbox_h).clamp(0.0, 1.0);
            let shade = 1.05 - ty * 0.18 + (tx - 0.5).abs() * 0.05;
            let grain = crate::enhancement::grain_noise(y.saturating_mul(w).saturating_add(x));
            let mut color = [0u8; 3];
            for c in 0..3 {
                let base = context[c] * (1.0 - prompt_weight) + prompt_seed[c] * prompt_weight;
                color[c] = (base * shade + grain * 4.0).clamp(0.0, 255.0).round() as u8;
            }
            crop_img.put_pixel(x, y, Rgba([color[0], color[1], color[2], 255]));
            changed += 1;
        }
    }

    changed
}

fn should_seed_reconstruct_engine_canvas(
    component_span: u32,
    strategy: ReconstructStrategy,
    blob_kind: crate::comfy_engine::FillKind,
) -> bool {
    if blob_kind == crate::comfy_engine::FillKind::Flux
        && component_span >= 220
        && matches!(
            strategy,
            ReconstructStrategy::HighlightSky | ReconstructStrategy::PromptedSemantic
        )
    {
        return false;
    }
    true
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn soft_reconstruct_noise(x: u32, y: u32, w: u32, h: u32) -> f32 {
    let sx = x as f32 / w.max(1) as f32;
    let sy = y as f32 / h.max(1) as f32;
    let n1 = (sx * 17.13 + sy * 9.71).sin();
    let n2 = (sx * 37.91 - sy * 21.47 + 1.7).sin();
    let n3 = ((sx + sy) * 61.37 + (sx - sy) * 11.3).sin();
    (n1 * 0.52 + n2 * 0.31 + n3 * 0.17).clamp(-1.0, 1.0)
}

struct ReconstructTextureField {
    width: usize,
    height: usize,
    energy: f32,
    values: Vec<[f32; 3]>,
}

impl ReconstructTextureField {
    fn sample(&self, x: u32, y: u32, image_w: u32, image_h: u32) -> [f32; 3] {
        let gx = (x as f32 / image_w.max(1) as f32 * (self.width.saturating_sub(1)) as f32)
            .clamp(0.0, self.width.saturating_sub(1) as f32);
        let gy = (y as f32 / image_h.max(1) as f32 * (self.height.saturating_sub(1)) as f32)
            .clamp(0.0, self.height.saturating_sub(1) as f32);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(self.width.saturating_sub(1));
        let y1 = (y0 + 1).min(self.height.saturating_sub(1));
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let idx = |xx: usize, yy: usize| yy * self.width + xx;
        std::array::from_fn(|c| {
            let a = self.values[idx(x0, y0)][c] * (1.0 - tx) + self.values[idx(x1, y0)][c] * tx;
            let b = self.values[idx(x0, y1)][c] * (1.0 - tx) + self.values[idx(x1, y1)][c] * tx;
            a * (1.0 - ty) + b * ty
        })
    }
}

fn reconstruct_texture_candidate(
    p: &Rgba<u8>,
    context: [f32; 3],
    strategy: ReconstructStrategy,
) -> Option<[f32; 3]> {
    let rgb = [p[0] as f32, p[1] as f32, p[2] as f32];
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    let sat = if max_c > 1.0 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };

    let eligible = match strategy {
        ReconstructStrategy::HighlightSky => {
            luma > 135.0 && sat < 0.42 && rgb[2] + rgb[1] * 0.25 >= rgb[0] * 0.92
        }
        ReconstructStrategy::HighlightSurface => luma > 120.0 && sat < 0.55,
        ReconstructStrategy::ShadowTexture => luma < 110.0,
        ReconstructStrategy::GenericContext | ReconstructStrategy::PromptedSemantic => true,
    };
    if !eligible {
        return None;
    }

    Some([
        (rgb[0] - context[0]).clamp(-42.0, 42.0),
        (rgb[1] - context[1]).clamp(-42.0, 42.0),
        (rgb[2] - context[2]).clamp(-42.0, 42.0),
    ])
}

fn build_reconstruct_texture_field(
    seeded_crop: &RgbaImage,
    engine_mask: &GrayImage,
    context: [f32; 3],
    strategy: ReconstructStrategy,
) -> Option<ReconstructTextureField> {
    let (w, h) = seeded_crop.dimensions();
    if engine_mask.dimensions() != (w, h) {
        return None;
    }

    let grid_w = ((w / 28).clamp(24, 128)) as usize;
    let grid_h = ((h / 28).clamp(24, 128)) as usize;
    let len = grid_w * grid_h;
    let mut values = vec![[0.0f32; 3]; len];
    let mut known = vec![false; len];
    let mut known_count = 0usize;
    let mut luma_delta_sum = 0.0f32;
    let mut luma_delta_sq_sum = 0.0f32;

    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let x0 = (gx as u32 * w) / grid_w as u32;
            let y0 = (gy as u32 * h) / grid_h as u32;
            let x1 = (((gx + 1) as u32 * w) / grid_w as u32).min(w);
            let y1 = (((gy + 1) as u32 * h) / grid_h as u32).min(h);
            let step = ((x1.saturating_sub(x0)).max(y1.saturating_sub(y0)) / 6).max(1) as usize;
            let mut sum = [0.0f32; 3];
            let mut count = 0.0f32;
            for y in (y0..y1).step_by(step) {
                for x in (x0..x1).step_by(step) {
                    if engine_mask.get_pixel(x, y)[0] > 127 {
                        continue;
                    }
                    if let Some(delta) = reconstruct_texture_candidate(
                        seeded_crop.get_pixel(x, y),
                        context,
                        strategy,
                    ) {
                        for c in 0..3 {
                            sum[c] += delta[c];
                        }
                        count += 1.0;
                    }
                }
            }
            if count > 0.0 {
                let idx = gy * grid_w + gx;
                for c in 0..3 {
                    values[idx][c] = sum[c] / count;
                }
                let luma_delta =
                    0.2126 * values[idx][0] + 0.7152 * values[idx][1] + 0.0722 * values[idx][2];
                luma_delta_sum += luma_delta;
                luma_delta_sq_sum += luma_delta * luma_delta;
                known[idx] = true;
                known_count += 1;
            }
        }
    }

    if known_count < 8 {
        return None;
    }

    let mut current = values;
    for _ in 0..96 {
        let prev = current.clone();
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                let idx = gy * grid_w + gx;
                if known[idx] {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut weight = 0.0f32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = gx as i32 + dx;
                        let ny = gy as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= grid_w as i32 || ny >= grid_h as i32 {
                            continue;
                        }
                        let nidx = ny as usize * grid_w + nx as usize;
                        let wgt = if dx == 0 || dy == 0 { 1.0 } else { 0.62 };
                        for c in 0..3 {
                            sum[c] += prev[nidx][c] * wgt;
                        }
                        weight += wgt;
                    }
                }
                if weight > 0.0 {
                    for c in 0..3 {
                        current[idx][c] = sum[c] / weight * 0.996;
                    }
                }
            }
        }
    }

    let mean_luma_delta = luma_delta_sum / known_count as f32;
    let energy =
        (luma_delta_sq_sum / known_count as f32 - mean_luma_delta * mean_luma_delta).sqrt();

    Some(ReconstructTextureField {
        width: grid_w,
        height: grid_h,
        energy: energy.clamp(2.0, 24.0),
        values: current,
    })
}

fn build_reconstruct_row_texture(
    seeded_crop: &RgbaImage,
    engine_mask: &GrayImage,
    context: [f32; 3],
    strategy: ReconstructStrategy,
) -> Option<Vec<[f32; 3]>> {
    let (w, h) = seeded_crop.dimensions();
    if engine_mask.dimensions() != (w, h) {
        return None;
    }

    let mut rows = vec![[0.0f32; 3]; h as usize];
    let mut known = vec![false; h as usize];
    let mut known_count = 0usize;
    for y in 0..h {
        let mut sum = [0.0f32; 3];
        let mut count = 0.0f32;
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] > 127 {
                continue;
            }
            if let Some(delta) =
                reconstruct_texture_candidate(seeded_crop.get_pixel(x, y), context, strategy)
            {
                for c in 0..3 {
                    sum[c] += delta[c];
                }
                count += 1.0;
            }
        }
        if count >= 3.0 {
            for c in 0..3 {
                rows[y as usize][c] = sum[c] / count;
            }
            known[y as usize] = true;
            known_count += 1;
        }
    }
    if known_count < 4 {
        return None;
    }

    let mut current = rows;
    for _ in 0..48 {
        let prev = current.clone();
        for y in 0..h as usize {
            if known[y] {
                continue;
            }
            let mut sum = [0.0f32; 3];
            let mut weight = 0.0f32;
            if y > 0 {
                for c in 0..3 {
                    sum[c] += prev[y - 1][c];
                }
                weight += 1.0;
            }
            if y + 1 < h as usize {
                for c in 0..3 {
                    sum[c] += prev[y + 1][c];
                }
                weight += 1.0;
            }
            if weight > 0.0 {
                for c in 0..3 {
                    current[y][c] = sum[c] / weight * 0.998;
                }
            }
        }
    }

    Some(current)
}

fn render_reconstruct_fallback_crop(
    seeded_crop: &RgbaImage,
    engine_mask: &GrayImage,
    prompt: &str,
    strategy: ReconstructStrategy,
) -> RgbaImage {
    let (w, h) = seeded_crop.dimensions();
    if engine_mask.dimensions() != (w, h) {
        return seeded_crop.clone();
    }

    #[derive(Clone, Copy)]
    struct Accum {
        sum: [f32; 3],
        count: f32,
    }
    impl Accum {
        fn add(&mut self, p: &Rgba<u8>) {
            self.sum[0] += p[0] as f32;
            self.sum[1] += p[1] as f32;
            self.sum[2] += p[2] as f32;
            self.count += 1.0;
        }
        fn mean_or(&self, fallback: [f32; 3]) -> [f32; 3] {
            if self.count > 0.0 {
                [
                    self.sum[0] / self.count,
                    self.sum[1] / self.count,
                    self.sum[2] / self.count,
                ]
            } else {
                fallback
            }
        }
    }

    let ring = dilate_mask(engine_mask, (w.max(h) / 38).clamp(32, 96));
    let mut all = Accum {
        sum: [0.0; 3],
        count: 0.0,
    };
    let mut top = all;
    let mut bottom = all;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut masked = 0u32;

    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] > 127 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                masked += 1;
            } else if ring.get_pixel(x, y)[0] > 127 {
                let p = seeded_crop.get_pixel(x, y);
                all.add(p);
            }
        }
    }
    if masked == 0 {
        return seeded_crop.clone();
    }

    let center_y = (min_y + max_y) as f32 * 0.5;
    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] > 127 || ring.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let p = seeded_crop.get_pixel(x, y);
            if y as f32 <= center_y {
                top.add(p);
            } else {
                bottom.add(p);
            }
        }
    }

    let context = all.mean_or([190.0, 205.0, 212.0]);
    let top_mean = top.mean_or(context);
    let bottom_mean = bottom.mean_or(context);
    let blue_requested = reconstruct_prompt_requests_blue_sky(prompt);
    let prompt_lower = prompt.to_ascii_lowercase();
    let prompt_mentions_sky =
        blue_requested || prompt_lower.contains("sky") || prompt_lower.contains("cloud");
    let prompt_color = if blue_requested {
        [112.0, 174.0, 224.0]
    } else if strategy == ReconstructStrategy::HighlightSky || prompt_mentions_sky {
        [205.0, 220.0, 226.0]
    } else if strategy == ReconstructStrategy::HighlightSurface {
        [
            (context[0] * 0.65 + 235.0 * 0.35).clamp(0.0, 255.0),
            (context[1] * 0.65 + 235.0 * 0.35).clamp(0.0, 255.0),
            (context[2] * 0.65 + 232.0 * 0.35).clamp(0.0, 255.0),
        ]
    } else if strategy == ReconstructStrategy::ShadowTexture {
        [
            (context[0] * 0.82).clamp(0.0, 255.0),
            (context[1] * 0.82).clamp(0.0, 255.0),
            (context[2] * 0.82).clamp(0.0, 255.0),
        ]
    } else {
        context
    };
    let prompt_strength = match strategy {
        ReconstructStrategy::PromptedSemantic if blue_requested => 0.78,
        ReconstructStrategy::PromptedSemantic if prompt_mentions_sky => 0.56,
        ReconstructStrategy::PromptedSemantic => 0.32,
        ReconstructStrategy::HighlightSky => 0.22,
        ReconstructStrategy::HighlightSurface => 0.12,
        ReconstructStrategy::ShadowTexture => 0.18,
        ReconstructStrategy::GenericContext => 0.10,
    };
    let texture_field =
        build_reconstruct_texture_field(seeded_crop, engine_mask, context, strategy);
    let row_texture = build_reconstruct_row_texture(seeded_crop, engine_mask, context, strategy);

    let edge_sigma = (w.max(h) as f32 / 55.0).clamp(22.0, 72.0);
    let soft_mask = image::imageops::blur(engine_mask, edge_sigma);
    let bbox_w = (max_x.saturating_sub(min_x)).max(1) as f32;
    let bbox_h = (max_y.saturating_sub(min_y)).max(1) as f32;
    let mut out = seeded_crop.clone();

    for y in 0..h {
        for x in 0..w {
            if engine_mask.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let tx = ((x.saturating_sub(min_x)) as f32 / bbox_w).clamp(0.0, 1.0);
            let ty = ((y.saturating_sub(min_y)) as f32 / bbox_h).clamp(0.0, 1.0);
            let edge = soft_mask.get_pixel(x, y)[0] as f32 / 255.0;
            let interior = smoothstep(0.30, 0.98, edge);
            let vertical_context = [
                top_mean[0] + (bottom_mean[0] - top_mean[0]) * ty,
                top_mean[1] + (bottom_mean[1] - top_mean[1]) * ty,
                top_mean[2] + (bottom_mean[2] - top_mean[2]) * ty,
            ];
            let seeded = seeded_crop.get_pixel(x, y);
            let seeded_rgb = [seeded[0] as f32, seeded[1] as f32, seeded[2] as f32];
            let n = soft_reconstruct_noise(x, y, w, h);
            let cloud = smoothstep(-0.12, 0.82, n);
            let shade = match strategy {
                ReconstructStrategy::HighlightSky => 1.09 - ty * 0.04 + (tx - 0.5).abs() * 0.015,
                ReconstructStrategy::HighlightSurface => 1.04 - ty * 0.02,
                ReconstructStrategy::ShadowTexture => 0.96 - ty * 0.06 + (tx - 0.5).abs() * 0.025,
                _ => 1.02 - ty * 0.06 + (tx - 0.5).abs() * 0.02,
            };
            let mut color = [0.0f32; 3];
            for c in 0..3 {
                let prompt_mix = vertical_context[c] * (1.0 - prompt_strength)
                    + prompt_color[c] * prompt_strength;
                let interior_base =
                    seeded_rgb[c] * 0.55 + prompt_mix * 0.35 + vertical_context[c] * 0.10;
                color[c] = vertical_context[c] * (1.0 - interior) + interior_base * interior;
            }
            let white_haze = [242.0, 245.0, 243.0];
            let haze_strength = match strategy {
                ReconstructStrategy::HighlightSky => 0.20,
                ReconstructStrategy::HighlightSurface => 0.12,
                ReconstructStrategy::ShadowTexture => 0.0,
                ReconstructStrategy::PromptedSemantic if prompt_mentions_sky => 0.10,
                _ => 0.04,
            };
            for c in 0..3 {
                color[c] = color[c] * (1.0 - cloud * haze_strength)
                    + white_haze[c] * (cloud * haze_strength);
                color[c] *= shade;
            }
            if strategy.is_sky_like() || prompt_mentions_sky {
                color[0] *= if blue_requested { 0.985 } else { 0.995 };
                color[2] = (color[2]
                    + interior
                        * if strategy == ReconstructStrategy::HighlightSky && !blue_requested {
                            1.5
                        } else if blue_requested {
                            8.0
                        } else {
                            3.0
                        })
                .clamp(0.0, 255.0);
            }
            if strategy.is_highlight() {
                let highlight_floor = if strategy == ReconstructStrategy::HighlightSky {
                    [205.0, 216.0, 218.0]
                } else {
                    [210.0, 210.0, 207.0]
                };
                for c in 0..3 {
                    color[c] = color[c].max(highlight_floor[c] * interior * 0.72);
                }
            }
            if let Some(field) = texture_field.as_ref() {
                let texture = field.sample(x, y, w, h);
                let texture_weight = smoothstep(0.40, 1.0, edge)
                    * match strategy {
                        ReconstructStrategy::HighlightSky => 0.95,
                        ReconstructStrategy::HighlightSurface => 0.54,
                        ReconstructStrategy::ShadowTexture => 0.62,
                        ReconstructStrategy::PromptedSemantic => 0.36,
                        ReconstructStrategy::GenericContext => 0.42,
                    };
                let contextual_detail = soft_reconstruct_noise(
                    x.wrapping_mul(3).wrapping_add(19),
                    y.wrapping_mul(2).wrapping_add(31),
                    w,
                    h,
                ) * field.energy
                    * match strategy {
                        ReconstructStrategy::HighlightSky => 0.48,
                        ReconstructStrategy::HighlightSurface => 0.32,
                        ReconstructStrategy::ShadowTexture => 0.34,
                        ReconstructStrategy::PromptedSemantic => 0.24,
                        ReconstructStrategy::GenericContext => 0.26,
                    };
                let luma_delta = 0.2126 * texture[0]
                    + 0.7152 * texture[1]
                    + 0.0722 * texture[2]
                    + contextual_detail;
                for c in 0..3 {
                    color[c] +=
                        texture[c] * texture_weight * 0.54 + luma_delta * texture_weight * 0.68;
                }
            }
            if let Some(rows) = row_texture.as_ref() {
                let texture = rows[y as usize];
                let texture_weight = interior
                    * match strategy {
                        ReconstructStrategy::HighlightSky => 0.42,
                        ReconstructStrategy::HighlightSurface => 0.26,
                        ReconstructStrategy::ShadowTexture => 0.30,
                        ReconstructStrategy::PromptedSemantic => 0.20,
                        ReconstructStrategy::GenericContext => 0.22,
                    };
                let luma_delta = 0.2126 * texture[0] + 0.7152 * texture[1] + 0.0722 * texture[2];
                for c in 0..3 {
                    color[c] +=
                        texture[c] * texture_weight * 0.38 + luma_delta * texture_weight * 0.58;
                }
            }
            let fine = crate::enhancement::grain_noise(y.wrapping_mul(w).wrapping_add(x));
            for v in color.iter_mut() {
                *v = (*v + n * 5.0 * interior + fine * 2.2).clamp(0.0, 255.0);
            }
            out.put_pixel(
                x,
                y,
                Rgba([
                    color[0].round() as u8,
                    color[1].round() as u8,
                    color[2].round() as u8,
                    255,
                ]),
            );
        }
    }

    out
}

fn reconstruct_prompt_requests_blue_sky(prompt: &str) -> bool {
    let prompt_lower = prompt.to_ascii_lowercase();
    prompt_lower.contains("blue")
        && (prompt_lower.contains("sky")
            || prompt_lower.contains("cloud")
            || prompt_lower.contains("backlit")
            || prompt_lower.contains("bright"))
}

#[derive(Clone, Copy, Debug)]
struct ReconstructRegionStats {
    mean_rgb: [f64; 3],
    mean_luma: f64,
    luma_std: f64,
    mean_sat: f64,
    count: f64,
}

impl ReconstructRegionStats {
    fn blue_minus_red(&self) -> f64 {
        self.mean_rgb[2] - self.mean_rgb[0]
    }
}

fn reconstruct_region_stats(
    crop: &RgbaImage,
    crop_mask: &GrayImage,
) -> Option<ReconstructRegionStats> {
    if crop.dimensions() != crop_mask.dimensions() {
        return None;
    }

    let mut count = 0f64;
    let mut sum = [0.0f64; 3];
    let mut luma_sum = 0.0f64;
    let mut luma_sq_sum = 0.0f64;
    let mut sat_sum = 0.0f64;

    for (x, y, m) in crop_mask.enumerate_pixels() {
        if m[0] <= 127 {
            continue;
        }
        let p = crop.get_pixel(x, y);
        let rgb = [p[0] as f64, p[1] as f64, p[2] as f64];
        for c in 0..3 {
            sum[c] += rgb[c];
        }
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        luma_sum += luma;
        luma_sq_sum += luma * luma;
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        if max_c > 1.0 {
            sat_sum += (max_c - min_c) / max_c;
        }
        count += 1.0;
    }

    if count < 1024.0 {
        return None;
    }

    let mean_luma = luma_sum / count;
    let variance = (luma_sq_sum / count - mean_luma * mean_luma).max(0.0);
    Some(ReconstructRegionStats {
        mean_rgb: [sum[0] / count, sum[1] / count, sum[2] / count],
        mean_luma,
        luma_std: variance.sqrt(),
        mean_sat: sat_sum / count,
        count,
    })
}

fn reconstruct_output_looks_collapsed(
    filled_crop: &RgbaImage,
    crop_mask: &GrayImage,
    prompt: &str,
) -> bool {
    let Some(stats) = reconstruct_region_stats(filled_crop, crop_mask) else {
        return false;
    };

    let flat_gray = stats.luma_std < 10.0 && stats.mean_sat < 0.075;
    let blue_prompt_missed = reconstruct_prompt_requests_blue_sky(prompt)
        && stats.blue_minus_red() < 12.0
        && stats.mean_sat < 0.16;

    flat_gray || blue_prompt_missed
}

fn reconstruct_ai_result_lost_to_fallback(
    ai_crop: &RgbaImage,
    fallback_crop: &RgbaImage,
    crop_mask: &GrayImage,
    prompt: &str,
    strategy: ReconstructStrategy,
) -> bool {
    let (Some(ai), Some(fallback)) = (
        reconstruct_region_stats(ai_crop, crop_mask),
        reconstruct_region_stats(fallback_crop, crop_mask),
    ) else {
        return false;
    };

    let sky_like = strategy.is_sky_like()
        || prompt.to_ascii_lowercase().contains("sky")
        || prompt.to_ascii_lowercase().contains("cloud")
        || prompt.to_ascii_lowercase().contains("backlit")
        || prompt.to_ascii_lowercase().contains("bright");
    let washed_out = ai.mean_luma > 224.0
        && ai.mean_luma > fallback.mean_luma + 14.0
        && ai.mean_sat < fallback.mean_sat * 0.65
        && ai.mean_sat < 0.08;
    let lost_sky_color = sky_like
        && fallback.blue_minus_red() > 12.0
        && ai.blue_minus_red() < fallback.blue_minus_red() - 14.0
        && ai.mean_sat < fallback.mean_sat * 0.72;
    let low_color_large_sky = sky_like
        && ai.count > 20_000.0
        && ai.mean_luma > 218.0
        && ai.mean_sat < 0.045
        && fallback.mean_sat > 0.06;

    let lost_highlight = strategy == ReconstructStrategy::HighlightSurface
        && ai.mean_luma > 228.0
        && ai.mean_sat < fallback.mean_sat * 0.7
        && ai.luma_std < fallback.luma_std * 0.8;

    washed_out || lost_sky_color || low_color_large_sky || lost_highlight
}

fn safe_debug_id(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    for ch in id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "patch".to_string()
    } else {
        out
    }
}

/// A fill's saved-results folder (see fill_store: kept for re-blending,
/// tidied by age and size).
fn ai_fill_debug_dir(app_handle: &tauri::AppHandle, debug_run_id: &str) -> Option<PathBuf> {
    if debug_run_id.is_empty() {
        return None;
    }
    crate::fill_store::run_dir(app_handle, &safe_debug_id(debug_run_id))
}

fn save_debug_rgba(app_handle: &tauri::AppHandle, debug_run_id: &str, name: &str, img: &RgbaImage) {
    // Only what re-blending needs, unless diagnostics are on.
    if debug_run_id.is_empty() || !crate::fill_store::keeps(app_handle, name) {
        return;
    }
    let Some(dir) = ai_fill_debug_dir(app_handle, debug_run_id) else {
        return;
    };
    let path = dir.join(format!("{name}.png"));
    // Opaque (a photo crop, nearly always): saved without its alpha, a
    // quarter smaller. Readers convert back to RGBA, alpha 255 again.
    let saved = if img.pixels().all(|p| p[3] == 255) {
        image::buffer::ConvertBuffer::<RgbImage>::convert(img).save(&path)
    } else {
        img.save(&path)
    };
    if let Err(e) = saved {
        log::warn!("[fill] failed to save debug artifact {:?}: {}", path, e);
    }
}

fn save_debug_gray(app_handle: &tauri::AppHandle, debug_run_id: &str, name: &str, img: &GrayImage) {
    // Only what re-blending needs, unless diagnostics are on.
    if debug_run_id.is_empty() || !crate::fill_store::keeps(app_handle, name) {
        return;
    }
    let Some(dir) = ai_fill_debug_dir(app_handle, debug_run_id) else {
        return;
    };
    let path = dir.join(format!("{name}.png"));
    if let Err(e) = DynamicImage::ImageLuma8(img.clone()).save(&path) {
        log::warn!("[fill] failed to save debug artifact {:?}: {}", path, e);
    }
}

fn save_debug_bytes(app_handle: &tauri::AppHandle, debug_run_id: &str, name: &str, bytes: &[u8]) {
    // Only what re-blending needs, unless diagnostics are on.
    if debug_run_id.is_empty() || !crate::fill_store::keeps(app_handle, name) {
        return;
    }
    let Some(dir) = ai_fill_debug_dir(app_handle, debug_run_id) else {
        return;
    };
    let path = dir.join(format!("{name}.png"));
    if let Err(e) = fs::write(&path, bytes) {
        log::warn!("[fill] failed to save debug artifact {:?}: {}", path, e);
    }
}

fn save_debug_json(app_handle: &tauri::AppHandle, debug_run_id: &str, name: &str, value: &Value) {
    // Only what re-blending needs, unless diagnostics are on.
    if debug_run_id.is_empty() || !crate::fill_store::keeps(app_handle, name) {
        return;
    }
    let Some(dir) = ai_fill_debug_dir(app_handle, debug_run_id) else {
        return;
    };
    let path = dir.join(format!("{name}.json"));
    let data = match serde_json::to_vec_pretty(value) {
        Ok(data) => data,
        Err(e) => {
            log::warn!("[fill] failed to serialize debug json {:?}: {}", path, e);
            return;
        }
    };
    if let Err(e) = fs::write(&path, data) {
        log::warn!("[fill] failed to save debug json {:?}: {}", path, e);
    }
}

/// Extracts one component's mask values for a crop window: pixels keep
/// their mask value only where the label map says they belong to `comp`.
fn component_crop_mask(
    mask: &GrayImage,
    labels: &[u32],
    comp_id: u32,
    x0: u32,
    y0: u32,
    crop_w: u32,
    crop_h: u32,
) -> GrayImage {
    let w = mask.width() as usize;
    let mut out = GrayImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            let idx = (y0 + y) as usize * w + (x0 + x) as usize;
            if labels[idx] == comp_id {
                out.put_pixel(x, y, image::Luma([mask.get_pixel(x0 + x, y0 + y)[0]]));
            }
        }
    }
    out
}

fn crop_mask_window(mask: &GrayImage, x0: u32, y0: u32, crop_w: u32, crop_h: u32) -> GrayImage {
    let mut out = GrayImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            out.put_pixel(x, y, image::Luma([mask.get_pixel(x0 + x, y0 + y)[0]]));
        }
    }
    out
}

/// Median |4-neighbor Laplacian| of luma over pixels where `region` is
/// true — the fill-patch counterpart of the enhance dialog's fine-noise
/// estimator, restricted to a masked region.
fn region_fine_noise(img: &RgbaImage, region: &GrayImage, want_inside: bool) -> f32 {
    let (w, h) = img.dimensions();
    if w < 4 || h < 4 {
        return 0.0;
    }
    let luma = |x: u32, y: u32| {
        let p = img.get_pixel(x, y);
        (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
    };
    let mut vals: Vec<f32> = Vec::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let inside = region.get_pixel(x, y)[0] > 127;
            if inside != want_inside {
                continue;
            }
            let lap = luma(x, y)
                - (luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1)) * 0.25;
            vals.push(lap.abs());
        }
    }
    if vals.len() < 32 {
        return 0.0;
    }
    let mid = vals.len() / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    vals[mid] * 1.4826 / 1.118
}

/// Mean RGB over pixels where `region` matches `want_inside`.
fn region_mean(img: &RgbaImage, region: &GrayImage, want_inside: bool) -> Option<[f32; 3]> {
    let mut sum = [0f64; 3];
    let mut count = 0u64;
    for (x, y, p) in img.enumerate_pixels() {
        let inside = region.get_pixel(x, y)[0] > 127;
        if inside != want_inside {
            continue;
        }
        for c in 0..3 {
            sum[c] += p[c] as f64;
        }
        count += 1;
    }
    if count < 32 {
        return None;
    }
    Some([
        (sum[0] / count as f64) as f32,
        (sum[1] / count as f64) as f32,
        (sum[2] / count as f64) as f32,
    ])
}

/// Makes a fill patch carry its surroundings' FINISH: aligns the patch's
/// tone to the ring of original pixels just outside the mask, then closes
/// the fine-noise gap with neutral grain. Inpainted content is otherwise
/// smoother and slightly off-tone versus its neighborhood — the eye reads
/// that as a blotch "placed in" even when the content is plausible.
/// `tone_strength` is 1.0 for prompt-less fills (pure removal/reconstruct)
/// and gentle for prompted ones, where the new content is INTENDED to
/// differ from its surroundings.
fn harmonize_patch(
    original_crop: &RgbaImage,
    filled_crop: &mut RgbaImage,
    crop_mask: &GrayImage,
    tone_strength: f32,
) {
    // Ring: just outside the mask. Inner band: just inside its edge.
    let ring_zone = dilate_mask(crop_mask, 16);
    let mut ring = GrayImage::new(crop_mask.width(), crop_mask.height());
    for (x, y, p) in ring_zone.enumerate_pixels() {
        if p[0] > 127 && crop_mask.get_pixel(x, y)[0] <= 127 {
            ring.put_pixel(x, y, image::Luma([255]));
        }
    }

    // Tone: shift the filled area so its mean matches the ring's, capped
    // so a legitimately different fill can't be washed out.
    if tone_strength > 0.0
        && let (Some(ring_mean), Some(fill_mean)) = (
            region_mean(original_crop, &ring, true),
            region_mean(filled_crop, crop_mask, true),
        )
    {
        const MAX_SHIFT: f32 = 14.0;
        let shift: Vec<f32> = (0..3)
            .map(|c| ((ring_mean[c] - fill_mean[c]) * tone_strength).clamp(-MAX_SHIFT, MAX_SHIFT))
            .collect();
        for (x, y, p) in filled_crop.enumerate_pixels_mut() {
            if crop_mask.get_pixel(x, y)[0] > 0 {
                for c in 0..3 {
                    p[c] = (p[c] as f32 + shift[c]).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    // Grain: measure the surroundings' fine noise on the ORIGINAL pixels
    // and the fill's on the FILLED pixels; add the deficit inside the
    // mask (deterministic hash noise, same generator as the enhance
    // dialog's grain match).
    let sigma_ring = region_fine_noise(original_crop, &ring, true);
    let sigma_fill = region_fine_noise(filled_crop, crop_mask, true);
    let deficit = (sigma_ring * sigma_ring - sigma_fill * sigma_fill)
        .max(0.0)
        .sqrt();
    let sigma_add = deficit.min(0.05);
    if sigma_add > 1e-3 {
        let amplitude = sigma_add / 0.408 * 255.0;
        let w = filled_crop.width();
        for (x, y, p) in filled_crop.enumerate_pixels_mut() {
            if crop_mask.get_pixel(x, y)[0] > 0 {
                let n =
                    crate::enhancement::grain_noise(y.wrapping_mul(w).wrapping_add(x)) * amplitude;
                for c in 0..3 {
                    p[c] = (p[c] as f32 + n).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// Soft-blends a filled crop back into the full image.
fn blend_patch_into(
    encoded_full: &mut RgbaImage,
    filled_crop: &RgbaImage,
    crop_mask: &GrayImage,
    x0: u32,
    y0: u32,
) {
    // Feather scales with the patch: a fixed 4px on a full-res image is
    // a razor edge that reads as a pasted silhouette with a halo rim.
    let sigma = (crop_mask.width().max(crop_mask.height()) as f32 / 90.0).clamp(4.0, 26.0);
    // Inward-only soft edge: blurring alone also spills the fill OUTSIDE
    // the mask boundary onto untouched image (the halo box).
    let blurred = image::imageops::blur(crop_mask, sigma);
    let mut soft_mask = crop_mask.clone();
    for (dst, src) in soft_mask.pixels_mut().zip(blurred.pixels()) {
        dst[0] = dst[0].min(src[0]);
    }
    for y in 0..filled_crop.height() {
        for x in 0..filled_crop.width() {
            let m = soft_mask.get_pixel(x, y)[0];
            if m > 0 {
                let alpha = m as f32 / 255.0;
                let p = filled_crop.get_pixel(x, y);
                let dst = encoded_full.get_pixel_mut(x0 + x, y0 + y);
                for c in 0..3 {
                    dst[c] = (p[c] as f32 * alpha + dst[c] as f32 * (1.0 - alpha)) as u8;
                }
            }
        }
    }
}

struct EngineInpaintResult {
    image: RgbaImage,
    is_linear: bool,
    active_kind: Option<&'static str>,
}

/// Engine-backed removal/replace: splits the mask into connected blobs and
/// fills each in its own tight patch — small blobs heal via LaMa (ideal
/// for speckle selections), large ones via the generative engine — then
/// composites back, mirroring the LaMa patch contract including the gamma
/// flag for float sources. One whole-mask bounding box would balloon to
/// the entire image for scattered selections (e.g. color keys) and force
/// the model to repaint everything at reduced resolution.
/// Per-channel mean plus luma standard deviation over the selected pixels.
#[cfg(test)]
pub(crate) fn tone_stats(
    image: &RgbaImage,
    bounds: (u32, u32, u32, u32),
    select: impl Fn(u32, u32) -> bool,
) -> Option<([f32; 3], f32)> {
    let (x0, y0, x1, y1) = bounds;
    let (mut sum, mut n) = ([0.0f64; 3], 0u64);
    let (mut lsum, mut lsq) = (0.0f64, 0.0f64);
    for y in y0..=y1.min(image.height().saturating_sub(1)) {
        for x in x0..=x1.min(image.width().saturating_sub(1)) {
            if !select(x, y) {
                continue;
            }
            let p = image.get_pixel(x, y);
            let l = (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0;
            for c in 0..3 {
                sum[c] += p[c] as f64;
            }
            lsum += l;
            lsq += l * l;
            n += 1;
        }
    }
    if n < 256 {
        return None;
    }
    let mean = [
        (sum[0] / n as f64) as f32,
        (sum[1] / n as f64) as f32,
        (sum[2] / n as f64) as f32,
    ];
    let lmean = lsum / n as f64;
    let std = ((lsq / n as f64) - lmean * lmean).max(0.0).sqrt() as f32;
    Some((mean, std))
}

/// Moves generated content toward the photograph's tone.
///
/// Per-channel means are matched, which carries both exposure and colour
/// cast; contrast is scaled by a single factor taken from luma, so colour
/// relationships inside the content survive. `strength` runs 0 (leave the
/// generated tone alone) to 1 (go all the way to the target).
///
/// Measured on DSC08212: generated sky sat at mean 109.6 against real sky
/// beside it at 226.3, which is why it read as a hole punched in the photo,
/// and why the seam solver produced a bright halo reconciling a 135-level
/// step across 56px.
#[cfg(test)]
pub(crate) fn match_tone(
    generated: &mut RgbaImage,
    bounds: (u32, u32, u32, u32),
    from: ([f32; 3], f32),
    to: ([f32; 3], f32),
    strength: f32,
) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.0 {
        return;
    }
    let (from_mean, from_std) = from;
    let (to_mean, to_std) = to;
    if from_std <= 0.001 {
        return;
    }
    let target_std = from_std + (to_std - from_std) * s;
    let gain = (target_std / from_std).clamp(0.15, 4.0);
    let new_mean = [
        from_mean[0] + (to_mean[0] - from_mean[0]) * s,
        from_mean[1] + (to_mean[1] - from_mean[1]) * s,
        from_mean[2] + (to_mean[2] - from_mean[2]) * s,
    ];
    let (x0, y0, x1, y1) = bounds;
    for y in y0..=y1.min(generated.height().saturating_sub(1)) {
        for x in x0..=x1.min(generated.width().saturating_sub(1)) {
            let p = generated.get_pixel_mut(x, y);
            for c in 0..3 {
                let v = (p[c] as f32 - from_mean[c]) * gain + new_mean[c];
                p[c] = v.clamp(0.0, 255.0).round() as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn replace_region_in_context(
    photo: RgbaImage,
    mask: &GrayImage,
    prompt: &str,
    kind: crate::comfy_engine::FillKind,
    loras: &[crate::comfy_engine::LoraSpec],
    debug_run_id: &str,
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
    app_handle: &tauri::AppHandle,
    state: &tauri::State<'_, AppState>,
) -> Result<RgbaImage, String> {
    if !mask.pixels().any(|p| p[0] > 0) {
        return Err("Select an area to replace first.".into());
    }
    // One scene, one sampling pass: disconnected sky gaps must share clouds,
    // and a garment must share folds. The original mask remains the final
    // authority for compositing; the model gets a small working margin only.
    let full_photo =
        orient_rgba_for_engine(&photo, orientation_steps, flip_horizontal, flip_vertical);
    drop(photo);
    let full_mask = orient_gray_for_engine(mask, orientation_steps, flip_horizontal, flip_vertical);
    let (x, y, width, height) = replacement_context_bounds(&full_mask);
    let photo = image::imageops::crop_imm(&full_photo, x, y, width, height).to_image();
    let mask = image::imageops::crop_imm(&full_mask, x, y, width, height).to_image();
    drop(full_mask);
    let hard = GrayImage::from_fn(mask.width(), mask.height(), |x, y| {
        image::Luma([if mask.get_pixel(x, y)[0] > 0 { 255 } else { 0 }])
    });
    let margin = (photo.width().max(photo.height()) / 384).clamp(2, 24);
    let mut working_mask = dilate_mask(&hard, margin);
    let automatic = prompt.starts_with("Plausible, naturally detailed replacement content");
    let sky_requested = prompt.to_ascii_lowercase().contains("sky")
        || prompt.to_ascii_lowercase().contains("cloud");
    let mut effective_prompt = prompt.to_string();
    // The sky model needs a square resize (not letterboxing). On the saved
    // focusing-screen failure, letterboxing yielded zero selected sky pixels.
    // Analyze the scene crop so small sky regions are not lost in the frame.
    if automatic || sky_requested {
        if let Some(sky) = replacement_sky_mask(&photo, app_handle, state) {
            save_debug_gray(app_handle, debug_run_id, "replace-sky-recognition", &sky);
            if selection_is_sky(&hard, &sky) {
                for (x, y, p) in working_mask.enumerate_pixels_mut() {
                    // The recognition gate uses majority membership. After
                    // recognition, open softer sky edges too so bright rims
                    // cannot force the generated interior back to white.
                    if sky.get_pixel(x, y)[0] > 32 {
                        p[0] = 255;
                    }
                }
                if automatic {
                    effective_prompt = replacement_prompt("", true);
                }
                log::info!(
                    "[fill] sky recognized: whole sky available to model; composite remains inside selection"
                );
            } else {
                log::info!(
                    "[fill] sky recognition did not identify a majority of this selection; using general replacement"
                );
            }
        } else {
            log::info!("[fill] sky recognition unavailable; using general replacement");
        }
    }
    save_debug_json(
        app_handle,
        debug_run_id,
        "replace-plan",
        &serde_json::json!({
            "crop": {"x": x, "y": y, "width": width, "height": height},
            "effectivePrompt": effective_prompt,
            "automatic": automatic,
            "fullWidth": full_photo.width(), "fullHeight": full_photo.height(),
            "orientationSteps": orientation_steps,
            "flipHorizontal": flip_horizontal, "flipVertical": flip_vertical,
        }),
    );
    // Immutable post-processing inputs. Saving these does not change the
    // working canvas, model mask, prompt, seed, or sampling recipe.
    save_debug_rgba(app_handle, debug_run_id, "replace-source-crop", &photo);
    save_debug_gray(app_handle, debug_run_id, "replace-selection-crop", &mask);
    let canvas_max_side = engine_canvas_long_edge(kind, photo.width(), photo.height(), 1536);
    let (image_png, mask_png, _, _) =
        crate::expansion::engine_canvas_pngs_sized(&photo, &working_mask, canvas_max_side)?;
    save_debug_bytes(app_handle, debug_run_id, "replace-context", &image_png);
    save_debug_bytes(app_handle, debug_run_id, "replace-model-mask", &mask_png);
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64 ^ (d.as_secs() << 20))
        .unwrap_or(42);
    log::info!(
        "[fill] context replacement: model={kind:?}, seed={seed}, prompt={effective_prompt:?}"
    );
    save_debug_json(
        app_handle,
        debug_run_id,
        "replace-recipe",
        &serde_json::json!({
            "seed": seed, "model": format!("{kind:?}"), "prompt": effective_prompt,
            "loras": loras, "canvasMaxSide": canvas_max_side, "replaceContent": true,
        }),
    );
    let png = crate::comfy_engine::run_generative_fill(
        app_handle,
        state,
        kind,
        image_png,
        mask_png,
        &effective_prompt,
        seed,
        loras,
        true,
        |_| {},
    )
    .await
    .map_err(|e| format!("Context replacement failed: {e}"))?;
    save_debug_bytes(app_handle, debug_run_id, "replace-raw-output", &png);
    let decoded = image::load_from_memory(&png)
        .map_err(|e| e.to_string())?
        .to_rgba8();
    let generated = image::imageops::resize(
        &decoded,
        photo.width(),
        photo.height(),
        image::imageops::FilterType::Lanczos3,
    );
    // Preserve the generated interior: matching a shirt to skin or clouds to
    // nearby trees changes the requested material. Restrict correction to seams.
    let blended =
        crate::heal_blend::blend_generated(&photo, &generated, &mask, margin as f32 * 2.0);
    let mut result = full_photo;
    image::imageops::replace(&mut result, &blended, x as i64, y as i64);
    Ok(deorient_rgba_from_engine(
        &result,
        orientation_steps,
        flip_horizontal,
        flip_vertical,
    ))
}

/// About a megapixel: what Flux Fill is trained around. Its cost grows with
/// the canvas (1536x1024 is 6144 image tokens), so a larger canvas is
/// minutes of waiting for detail that the downscaled crop does not carry.
const FLUX_CANVAS_PIXELS: f32 = 1_048_576.0;

/// The long edge of the model canvas for a `width` x `height` crop: at most
/// `long_edge`, and for Flux at most about a megapixel.
fn engine_canvas_long_edge(
    kind: crate::comfy_engine::FillKind,
    width: u32,
    height: u32,
    long_edge: u32,
) -> u32 {
    if kind != crate::comfy_engine::FillKind::Flux {
        return long_edge;
    }
    let (long, short) = (
        width.max(height).max(1) as f32,
        width.min(height).max(1) as f32,
    );
    let capped = (FLUX_CANVAS_PIXELS * long / short).sqrt().floor() as u32;
    long_edge.min(capped.max(64))
}

fn replacement_context_bounds(mask: &GrayImage) -> (u32, u32, u32, u32) {
    let (w, h) = mask.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (x, y, p) in mask.enumerate_pixels() {
        if p[0] > 0 {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    if x0 == w {
        return (0, 0, w, h);
    }
    // Half the selection's span each side, and at least a twelfth of the
    // frame. A tighter crop around a small spot (tried 2026-11-01) left the
    // spot filling half the canvas, and Flux drew a new object there instead
    // of removing it; the canvas cap keeps this context affordable instead.
    let pad = ((x1 - x0 + 1).max(y1 - y0 + 1) / 2)
        .max(w.max(h) / 12)
        .max(16);
    x0 = x0.saturating_sub(pad);
    y0 = y0.saturating_sub(pad);
    x1 = x1.saturating_add(pad).min(w - 1);
    y1 = y1.saturating_add(pad).min(h - 1);
    (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
}

fn replacement_prompt(user_prompt: &str, explicit_sky: bool) -> String {
    let subject = if !user_prompt.trim().is_empty() {
        user_prompt.trim()
    } else if explicit_sky {
        "Blue sky with distinct white cumulus clouds, detailed sunlit cloud tops, softly shaded cloud undersides and visible blue gaps between clouds"
    } else {
        "Plausible, naturally detailed replacement content inferred from the visible photograph"
    };
    format!(
        "{subject}. Photorealistic photograph. The replacement fits the surrounding scene's perspective, lighting direction, scale, shape and focus. Preserve the surrounding photograph."
    )
}

fn selection_is_sky(selection: &GrayImage, sky: &GrayImage) -> bool {
    if selection.dimensions() != sky.dimensions() {
        return false;
    }
    let mut selected = 0u64;
    let mut overlap = 0u64;
    for (m, s) in selection.pixels().zip(sky.pixels()) {
        if m[0] > 127 {
            selected += 1;
            // Min/max-normalized segmentation values are membership scores,
            // not calibrated probabilities. Use the model's mid-level cut.
            overlap += u64::from(s[0] > 127);
        }
    }
    selected > 0 && overlap * 2 > selected
}

#[cfg(test)]
mod context_replacement_tests {
    use super::*;

    #[test]
    fn context_crop_contains_every_selected_region_and_surrounding_scene() {
        let mask = GrayImage::from_fn(800, 600, |x, y| {
            image::Luma([
                if (300..340).contains(&x) && (200..230).contains(&y)
                    || (420..450).contains(&x) && (260..280).contains(&y)
                {
                    255
                } else {
                    0
                },
            ])
        });
        let (x, y, w, h) = replacement_context_bounds(&mask);
        assert!(x < 300 && y < 200);
        assert!(x + w > 450 && y + h > 280);
        assert!(
            w < 800 && h < 600,
            "small selection must not spend model resolution on the whole frame"
        );
        for (mx, my, p) in mask.enumerate_pixels() {
            if p[0] > 0 {
                assert!(mx >= x && mx < x + w && my >= y && my < y + h);
            }
        }
        assert_eq!(
            replacement_context_bounds(&GrayImage::new(800, 600)),
            (0, 0, 800, 600)
        );
    }

    /// A small spot keeps a twelfth of the frame around it, so it stays a
    /// small share of the canvas; a large area keeps half its span each side.
    /// Try Again keeps counting up (ids and seeds) after the oldest
    /// attempts are dropped at the cap.
    #[test]
    fn fill_attempts_are_capped_and_keep_counting() {
        let ids: Vec<Value> = (3..=10)
            .map(|n| serde_json::json!({"id": format!("attempt-{n}")}))
            .collect();
        assert_eq!(last_attempt_number(&ids), 10);
        assert_eq!(last_attempt_number(&[]), 0);
        assert_eq!(
            last_attempt_number(&[serde_json::json!({"id": "manual"})]),
            0
        );
    }

    #[test]
    fn replacement_context_keeps_a_spot_small_in_the_canvas() {
        let spot = GrayImage::from_fn(6000, 4000, |x, y| {
            image::Luma([if (3000..3050).contains(&x) && (2000..2040).contains(&y) {
                255
            } else {
                0
            }])
        });
        let (_, _, w, h) = replacement_context_bounds(&spot);
        assert!(w >= 1000 && h >= 1000, "spot context {w}x{h}");

        let area = GrayImage::from_fn(6000, 4000, |x, y| {
            image::Luma([if (2000..3000).contains(&x) && (1500..2000).contains(&y) {
                255
            } else {
                0
            }])
        });
        let (x, y, w, h) = replacement_context_bounds(&area);
        assert_eq!((x, y, w, h), (1500, 1000, 2000, 1500));
    }

    #[test]
    fn the_flux_canvas_stays_near_a_megapixel() {
        use crate::comfy_engine::FillKind;
        for (w, h) in [(6000u32, 4000u32), (4000, 6000), (3000, 3000), (5000, 1000)] {
            let long = engine_canvas_long_edge(FillKind::Flux, w, h, 1536);
            let short = (long as f32 * w.min(h) as f32 / w.max(h) as f32).round();
            let pixels = long as f32 * short;
            assert!(long <= 1536);
            assert!(
                (0.9e6..=1.1e6).contains(&pixels) || long == 1536,
                "{w}x{h}: {long} long edge, {pixels} px"
            );
        }
        // Other models keep the size they were given.
        assert_eq!(
            engine_canvas_long_edge(FillKind::SdxlFooocus, 6000, 4000, 1536),
            1536
        );
        // A canvas already under a megapixel is not shrunk.
        assert_eq!(
            engine_canvas_long_edge(FillKind::Flux, 6000, 1000, 1216),
            1216
        );
    }

    #[test]
    fn sky_membership_uses_a_majority_not_a_probability_cutoff() {
        let selection = GrayImage::from_pixel(10, 10, image::Luma([255]));
        let sky = GrayImage::from_fn(10, 10, |x, _| image::Luma([if x < 6 { 160 } else { 0 }]));
        assert!(selection_is_sky(&selection, &sky));
        let ambiguous =
            GrayImage::from_fn(10, 10, |x, _| image::Luma([if x < 5 { 255 } else { 0 }]));
        assert!(!selection_is_sky(&selection, &ambiguous));
    }

    #[test]
    fn sky_recognition_requires_overlap_with_the_selection() {
        let sky = GrayImage::from_fn(80, 60, |_, y| image::Luma([if y < 25 { 255 } else { 0 }]));
        let sky_selection = GrayImage::from_fn(80, 60, |x, y| {
            image::Luma([if x % 3 == 0 && y < 20 { 255 } else { 0 }])
        });
        let shirt_selection = GrayImage::from_fn(80, 60, |x, y| {
            image::Luma([if x > 25 && x < 50 && y > 30 { 255 } else { 0 }])
        });
        assert!(selection_is_sky(&sky_selection, &sky));
        assert!(!selection_is_sky(&shirt_selection, &sky));
        assert!(!selection_is_sky(&GrayImage::new(80, 60), &sky));
        assert!(!selection_is_sky(&sky_selection, &GrayImage::new(1, 1)));
    }

    #[test]
    fn contextual_composite_preserves_unselected_pixels_after_every_orientation() {
        let source = RgbaImage::from_fn(80, 60, |x, y| Rgba([x as u8, y as u8, 100, 255]));
        // Disconnected openings, including a protected hole within a region.
        let mask = GrayImage::from_fn(80, 60, |x, y| {
            image::Luma([
                if !(30..=50).contains(&x) && y < 40 && !(x > 10 && x < 20 && y > 10 && y < 20) {
                    255
                } else {
                    0
                },
            ])
        });
        for steps in 0..4 {
            for flip_h in [false, true] {
                for flip_v in [false, true] {
                    let photo = orient_rgba_for_engine(&source, steps, flip_h, flip_v);
                    let oriented_mask = orient_gray_for_engine(&mask, steps, flip_h, flip_v);
                    let generated = RgbaImage::from_pixel(
                        photo.width(),
                        photo.height(),
                        Rgba([80, 150, 230, 255]),
                    );
                    let blended =
                        crate::heal_blend::blend_generated(&photo, &generated, &oriented_mask, 4.0);
                    let result = deorient_rgba_from_engine(&blended, steps, flip_h, flip_v);
                    assert_eq!(result.dimensions(), source.dimensions());
                    for (x, y, p) in result.enumerate_pixels() {
                        if mask.get_pixel(x, y)[0] == 0 {
                            assert_eq!(p, source.get_pixel(x, y));
                        }
                    }
                    assert_ne!(result.get_pixel(5, 25), source.get_pixel(5, 25));
                }
            }
        }
    }
}

fn replacement_sky_mask(
    photo: &RgbaImage,
    app_handle: &tauri::AppHandle,
    state: &tauri::State<'_, AppState>,
) -> Option<GrayImage> {
    let result = (|| -> anyhow::Result<Option<GrayImage>> {
        let registry =
            crate::model_registry::get_or_init_registry(app_handle, &state.model_registry)?;
        let Some(model) =
            registry.select_for_task(TaskType::Mask, None, mask_subtype_filter("sky"))
        else {
            return Ok(None);
        };
        if !model.available {
            return Ok(None);
        }
        let session = registry.get_session(&model.manifest.id, None)?;
        // Match the sky model's reference preprocessing without changing the
        // behavior of existing user-created sky masks in this feature patch.
        let square = DynamicImage::ImageRgba8(photo.clone()).resize_exact(
            320,
            320,
            image::imageops::FilterType::Triangle,
        );
        let sky = run_sky_seg_model(&square, &session)?;
        Ok(Some(image::imageops::resize(
            &sky,
            photo.width(),
            photo.height(),
            image::imageops::FilterType::Triangle,
        )))
    })();
    match result {
        Ok(mask) => mask,
        Err(error) => {
            log::warn!("[fill] optional sky recognition unavailable: {error}");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_engine_inpaint_patch(
    source_image: DynamicImage,
    mask: &GrayImage,
    prompt: &str,
    kind: crate::comfy_engine::FillKind,
    lama_only: bool,
    reconstruct_fill: bool,
    promptless_reconstruct: bool,
    reconstruct_single_path: bool,
    generate_mode: bool,
    _content_scale: f32,
    _match_photo: f32,
    loras: &[crate::comfy_engine::LoraSpec],
    debug_run_id: &str,
    orientation_steps: u8,
    flip_horizontal: bool,
    flip_vertical: bool,
    app_handle: &tauri::AppHandle,
    state: &tauri::State<'_, AppState>,
) -> Result<EngineInpaintResult, String> {
    // Linear-source detection must come from the SOURCE, not the pixel
    // format: compositing patches returns float pixels even for JPEGs,
    // and gamma-encoding an already-display-encoded JPEG double-brightens
    // the canvas the model is conditioned on (measured: canvas mean 0.74
    // vs 0.46 true) — the model then paints matching blown-out wash.
    let is_linear = state
        .original_image
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|l| l.is_raw)
        && matches!(
            &source_image,
            DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
        );
    let (w, h) = source_image.dimensions();

    // The engine wants display-referred pixels; float/RAW sources are
    // linear, so encode (and return the composite in the same space with
    // the gamma flag, exactly like the LaMa path).
    let mut encoded_full = if is_linear {
        ai_processing::gamma_encode_rgba8(&source_image)
    } else {
        source_image.to_rgba8()
    };
    // Not held through the minutes the engine takes: a float frame is
    // hundreds of megabytes, and the engine needs the memory.
    drop(source_image);

    // Replacement uses the entire scene in one pass, before repair's
    // component routing. All disconnected selected regions share a generation.
    if generate_mode {
        let replaced = replace_region_in_context(
            encoded_full,
            mask,
            prompt,
            kind,
            loras,
            debug_run_id,
            orientation_steps,
            flip_horizontal,
            flip_vertical,
            app_handle,
            state,
        )
        .await?;
        return Ok(EngineInpaintResult {
            image: replaced,
            is_linear,
            active_kind: Some("context-replace"),
        });
    }

    let (labels, mut comps) = mask_components(mask, 127);
    if comps.is_empty() {
        return Ok(EngineInpaintResult {
            image: encoded_full,
            is_linear,
            active_kind: None,
        });
    }
    comps.sort_by_key(|c| std::cmp::Reverse(c.area));
    // Diffusion is for SOLID, object-like regions only. A blob that fills
    // little of its own bounding box is lace (scattered speckle bridged by
    // dilation, typical of color keys) — a diffusion model would repaint
    // the whole dilated region with invented content and read as blotches.
    // LaMa's texture synthesis is the right tool for lace at any size,
    // except for clipped Reconstruct masks where the lacy pixels ARE the
    // missing content and must stay on the prompt-conditioned engine path.
    let max_diffusion_blobs = if reconstruct_fill {
        MAX_RECONSTRUCT_DIFFUSION_BLOBS
    } else {
        MAX_DIFFUSION_BLOBS
    };
    let (large, spots): (Vec<MaskComponent>, Vec<MaskComponent>) = if reconstruct_single_path {
        let mut whole = MaskComponent {
            id: 0,
            min_x: w,
            min_y: h,
            max_x: 0,
            max_y: 0,
            area: 0,
        };
        for c in comps {
            whole.min_x = whole.min_x.min(c.min_x);
            whole.min_y = whole.min_y.min(c.min_y);
            whole.max_x = whole.max_x.max(c.max_x);
            whole.max_y = whole.max_y.max(c.max_y);
            whole.area += c.area;
        }
        (vec![whole], Vec::new())
    } else {
        let (mut large, mut spots): (Vec<MaskComponent>, Vec<MaskComponent>) = comps
            .into_iter()
            .partition(|c| component_goes_to_diffusion(c, lama_only, reconstruct_fill));
        if large.len() > max_diffusion_blobs {
            // Demotion is silent mush: LaMa has no text input, so a
            // prompted region routed here CANNOT follow the prompt.
            let demoted = large.split_off(max_diffusion_blobs);
            for c in &demoted {
                log::info!(
                    "[fill] blob-cap demotion: span={} area={} -> LaMa spot (prompt is IGNORED on that path; cap={})",
                    c.span(),
                    c.area,
                    max_diffusion_blobs
                );
            }
            spots.extend(demoted);
        }
        (large, spots)
    };
    let route = if lama_only {
        "fast-lama"
    } else if reconstruct_fill {
        "reconstruct"
    } else {
        "repair"
    };
    log::info!(
        "[fill] route={route}, prompt={}, auto_prompt={}, engine_orientation=steps:{},flip_h:{},flip_v:{}, mask split into {} diffusion region(s) + {} LaMa region(s)/spot(s)",
        if prompt.trim().is_empty() {
            "empty"
        } else {
            "set"
        },
        promptless_reconstruct,
        orientation_steps % 4,
        flip_horizontal,
        flip_vertical,
        large.len(),
        spots.len(),
    );
    if reconstruct_fill && !prompt.trim().is_empty() {
        log::info!("[fill] reconstruct prompt text: {:?}", prompt.trim());
    }
    if reconstruct_fill {
        log::info!(
            "[fill] reconstruct routing: {} prompt-conditioned component(s), {} fast cleanup spot(s), single_path={}",
            large.len(),
            spots.len(),
            reconstruct_single_path
        );
    }

    // LaMa serves both the spot heals and the SDXL prefill hint.
    let lama_session = match resolve_and_prepare(
        app_handle,
        &state.model_registry,
        TaskType::Inpaint,
        "inpaint",
        |m| m.params.get("engine").is_none(),
    )
    .await
    {
        Ok((registry, lama)) => registry.get_session(&lama.manifest.id, None).ok(),
        Err(_) => None,
    };

    // Spots first, so diffusion patches see healed surroundings.
    for comp in &spots {
        let Some(session) = lama_session.as_ref() else {
            break;
        };
        let span = comp.span();
        let pad = 96.max(span);
        let x0 = comp.min_x.saturating_sub(pad);
        let y0 = comp.min_y.saturating_sub(pad);
        let x1 = (comp.max_x + pad).min(w.saturating_sub(1));
        let y1 = (comp.max_y + pad).min(h.saturating_sub(1));
        let (crop_w, crop_h) = (x1 - x0 + 1, y1 - y0 + 1);

        let crop_img = image::imageops::crop_imm(&encoded_full, x0, y0, crop_w, crop_h).to_image();
        let crop_mask = component_crop_mask(mask, &labels, comp.id, x0, y0, crop_w, crop_h);
        let crop_mask = dilate_mask(&crop_mask, (span / 8).clamp(4, 12));

        if let Ok((mut healed, _)) = ai_processing::run_lama_inpainting(
            &DynamicImage::ImageRgba8(crop_img.clone()),
            &crop_mask,
            session,
        ) {
            // Spot heals are always pure removal: full-strength tone match.
            harmonize_patch(&crop_img, &mut healed, &crop_mask, 1.0);
            blend_patch_into(&mut encoded_full, &healed, &crop_mask, x0, y0);
        }
    }

    // Two more full frames, only ever saved as diagnostics: made only when
    // diagnostics are kept.
    let diagnostic_frames = reconstruct_fill && crate::fill_store::diagnostics(app_handle);
    let mut reconstruct_raw_ai_full = diagnostic_frames.then(|| encoded_full.clone());
    let mut reconstruct_fallback_full = diagnostic_frames.then(|| encoded_full.clone());
    let mut reconstruct_rejected_any = false;
    let mut blob_reports: Vec<BlobReport> = Vec::new();

    // Size-tiered model routing: tiny blobs already healed via LaMa above;
    // truly large areas auto-escalate to Flux (the strongest fill tier)
    // when its weights are installed, regardless of the selected model —
    // big reconstructions are where workflow quality dominates, and small
    // ones aren't worth Flux's runtime.
    const FLUX_SPAN: u32 = 320;
    let flux_available =
        crate::comfy_engine::fill_files_present(app_handle, crate::comfy_engine::FillKind::Flux);

    // Progressive tiling. Measured 2026-08-31: a large region returns flat
    // wash in one pass because the model continues its surroundings, while
    // small regions reliably invent content. Splitting an oversized blob
    // into overlapping tiles filled IN SEQUENCE — each tile seeing the
    // previous ones as context — turned that same blob from featureless
    // (in-mask structure 4.3 -> 16.5, no shapes) into visible cloud forms
    // (-> 18.4 with structure). Tiles overlap so the feathered composite
    // crossfades instead of leaving seams.
    //
    // Tiles are filled in raster order, and an attempt to do better by
    // ordering them on surrounding texture was measured WORSE and reverted.
    // Same photo, mask, prompt and settings, matching tiles by area:
    //
    //   area     raster order        texture order
    //   92448    5th -> std  8.63    1st -> std 2.78
    //   196442   6th -> std 10.48    2nd -> std 4.94
    //   212709   4th -> std  9.03    3rd -> std 5.24
    //   202070   3rd -> std 15.01    4th -> std 5.56
    //
    // Every tile got worse, and 202070 collapsed despite moving LATER, so
    // neither "more surrounding texture" nor "later is better" explains it.
    // What fits: flat output propagates. Whatever runs first sets the tone,
    // and a flat result becomes flat context for everything behind it. The
    // raster run survived only because its second tile (98582 — the
    // smallest and sparsest, density 0.25) recovered to 10.22 and seeded
    // real structure. If this is revisited, order by what succeeds most
    // reliably alone — small and sparse first — not by surroundings, and
    // prove it on a full six-tile run before shipping.
    const TILE_SPAN_THRESHOLD: u32 = 900;
    const TILE_TARGET: u32 = 700;
    const MIN_TILE_AREA: u32 = 4000;
    let mut units: Vec<FillUnit> = Vec::new();
    for comp in &large {
        // Tiling exists for one reason: a large region returned flat wash in
        // a single pass. But that was measured when the crop was starved —
        // 73% blown sky on the edit that motivated it — so the model was
        // being asked to continue a white wall, and splitting it up at least
        // gave each pass a filled neighbour to lean on.
        //
        // Now that the crop widens until it finds real scene, that reason
        // may not hold. So tile only when widening CANNOT find enough: if
        // the model can see the photograph, give it the whole region in one
        // pass, because tiling hands each pass its own corner and its
        // cascade is where both the flat output and the hallucinated bird
        // propagated from.
        let usable = ring_informative_fraction(
            &encoded_full,
            |x, y| mask.get_pixel(x, y)[0] > 127,
            (comp.min_x, comp.min_y, comp.max_x, comp.max_y),
            ring_width_for_span(comp.span()),
        );
        if comp.span() <= TILE_SPAN_THRESHOLD || usable >= NEEDS_PROMPT_BELOW {
            if comp.span() > TILE_SPAN_THRESHOLD {
                log::info!(
                    "[fill] span {} filled in ONE pass — {:.0}% usable scene at the boundary, so the model has something to continue",
                    comp.span(),
                    usable * 100.0
                );
            }
            units.push((*comp, None));
            continue;
        }
        log::info!(
            "[fill] span {} tiled — only {:.0}% usable scene at the boundary, so each tile continues into the one before it",
            comp.span(),
            usable * 100.0
        );
        let bbox_w = comp.max_x - comp.min_x + 1;
        let bbox_h = comp.max_y - comp.min_y + 1;
        let cols = bbox_w.div_ceil(TILE_TARGET).max(1);
        let rows = bbox_h.div_ceil(TILE_TARGET).max(1);
        let step_x = bbox_w.div_ceil(cols);
        let step_y = bbox_h.div_ceil(rows);
        let overlap_x = (step_x / 5).max(24);
        let overlap_y = (step_y / 5).max(24);
        let mut tile_count = 0;
        for row in 0..rows {
            for col in 0..cols {
                let raw_x0 = comp.min_x + col * step_x;
                let raw_y0 = comp.min_y + row * step_y;
                let tx0 = raw_x0.saturating_sub(overlap_x).max(comp.min_x);
                let ty0 = raw_y0.saturating_sub(overlap_y).max(comp.min_y);
                let tx1 = (raw_x0 + step_x - 1 + overlap_x).min(comp.max_x);
                let ty1 = (raw_y0 + step_y - 1 + overlap_y).min(comp.max_y);
                let mut area = 0u32;
                let (mut nx0, mut ny0, mut nx1, mut ny1) = (u32::MAX, u32::MAX, 0u32, 0u32);
                for y in ty0..=ty1 {
                    for x in tx0..=tx1 {
                        if labels[(y * w + x) as usize] == comp.id {
                            area += 1;
                            nx0 = nx0.min(x);
                            ny0 = ny0.min(y);
                            nx1 = nx1.max(x);
                            ny1 = ny1.max(y);
                        }
                    }
                }
                if area < MIN_TILE_AREA {
                    continue;
                }
                units.push((
                    MaskComponent {
                        id: comp.id,
                        min_x: nx0,
                        min_y: ny0,
                        max_x: nx1,
                        max_y: ny1,
                        area,
                    },
                    Some((tx0, ty0, tx1, ty1)),
                ));
                tile_count += 1;
            }
        }
        // Raster order. Ordering these by how much texture surrounds each
        // tile was measured worse on the same photo, mask and prompt — see
        // the note on the tiling constants above.
        log::info!(
            "[fill] blob span {} exceeds {} — filling as {} progressive tile(s)",
            comp.span(),
            TILE_SPAN_THRESHOLD,
            tile_count
        );
    }

    for (blob_index, (comp, tile_rect)) in units.iter().enumerate() {
        let blob_prefix = format!("blob-{blob_index:02}");
        let mut blob_used_fallback = false;
        // The engine the user picked is the engine that runs. Two branches
        // here used to force Flux — one whenever a Reconstruct patch was
        // single-path, one for any blob spanning FLUX_SPAN or more — which
        // left the model picker inert on exactly the selections people care
        // about: a run logged "selected engine model sdxl-fill-fooocus" and
        // then "forcing Flux Fill" on every tile. Flux may still be the
        // better choice on large context-continuation fills, so say so in
        // the log rather than overriding the choice silently.
        if comp.span() >= FLUX_SPAN && flux_available && kind != crate::comfy_engine::FillKind::Flux
        {
            log::info!(
                "[fill] {blob_prefix} span {} ≥ {} — honouring the selected engine; Flux Fill often does better on continuation fills this large",
                comp.span(),
                FLUX_SPAN
            );
        }
        let blob_kind = kind;
        let span_x = comp.max_x - comp.min_x + 1;
        let span_y = comp.max_y - comp.min_y + 1;
        // Reconstruct needs broader scene context than normal object
        // removal. The model is not just deleting a thing; it is guessing
        // plausible lost pixels from the surrounding photograph.
        let (context_scale, context_cap) = if reconstruct_fill {
            (1.9, 840)
        } else {
            (1.5, 520)
        };
        let pad_x = 192
            .max((span_x as f32 * context_scale) as u32)
            .min(context_cap);
        let pad_y = 192
            .max((span_y as f32 * context_scale) as u32)
            .min(context_cap);
        let x0 = comp.min_x.saturating_sub(pad_x);
        let y0 = comp.min_y.saturating_sub(pad_y);
        let x1 = (comp.max_x + pad_x).min(w.saturating_sub(1));
        let y1 = (comp.max_y + pad_y).min(h.saturating_sub(1));

        // A removal can only continue what it can see. Where the fixed pad
        // lands mostly on the selection itself or on blown-out pixels, widen
        // the view until there is real scene in it.
        const WANT_INFORMATIVE: f32 = 0.35;
        let before = informative_fraction(
            &encoded_full,
            |x, y| mask.get_pixel(x, y)[0] > 127,
            (x0, y0, x1, y1),
        );
        let (x0, y0, x1, y1) = if before < WANT_INFORMATIVE {
            let grown = grow_context_for_information(
                &encoded_full,
                |x, y| mask.get_pixel(x, y)[0] > 127,
                (x0, y0, x1, y1),
                WANT_INFORMATIVE,
            );
            log::info!(
                "[fill] {blob_prefix} context widened for information: {}x{} -> {}x{} ({:.0}% -> {:.0}% usable scene)",
                x1 - x0 + 1,
                y1 - y0 + 1,
                grown.2 - grown.0 + 1,
                grown.3 - grown.1 + 1,
                before * 100.0,
                informative_fraction(&encoded_full, |x, y| mask.get_pixel(x, y)[0] > 127, grown)
                    * 100.0
            );
            grown
        } else {
            (x0, y0, x1, y1)
        };
        let (crop_w, crop_h) = (x1 - x0 + 1, y1 - y0 + 1);

        let mut crop_img =
            image::imageops::crop_imm(&encoded_full, x0, y0, crop_w, crop_h).to_image();
        let crop_mask = if reconstruct_single_path {
            crop_mask_window(mask, x0, y0, crop_w, crop_h)
        } else {
            component_crop_mask(mask, &labels, comp.id, x0, y0, crop_w, crop_h)
        };
        // A tile owns only its slice of the component; the neighbouring
        // slices are filled by their own passes.
        let crop_mask = match tile_rect {
            Some((tx0, ty0, tx1, ty1)) => {
                let mut restricted = crop_mask;
                for (x, y, pixel) in restricted.enumerate_pixels_mut() {
                    let gx = x0 + x;
                    let gy = y0 + y;
                    if gx < *tx0 || gx > *tx1 || gy < *ty0 || gy > *ty1 {
                        pixel[0] = 0;
                    }
                }
                restricted
            }
            None => crop_mask,
        };
        save_debug_rgba(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-source-crop"),
            &crop_img,
        );

        let crop_mask = if reconstruct_single_path {
            log::info!(
                "[fill] {blob_prefix} single-path Reconstruct uses hard full-strength mask with no grow/round step"
            );
            crop_mask
        } else {
            // Grow the mask: slivers of the object just outside the selection
            // otherwise stay visible AND anchor the model to repaint the object.
            let grow = (crop_w.max(crop_h) / 60).clamp(12, 32);
            let crop_mask = dilate_mask(&crop_mask, grow);
            // Square dilation reintroduces corners — round to organic curves.
            ai_processing::round_mask_geometry(&crop_mask, (grow as f32 / 2.0).max(6.0))
        };
        // The normal path gives the model a paint margin beyond the final
        // composite line. The single-path test deliberately does not: it
        // proves whether the small-dot conditioning style itself scales.
        let engine_mask = if reconstruct_single_path {
            crop_mask.clone()
        } else {
            dilate_mask(&crop_mask, 16)
        };
        save_debug_gray(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-crop-mask"),
            &crop_mask,
        );
        save_debug_gray(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-engine-mask-fullres"),
            &engine_mask,
        );
        // Ring stats must come from pre-fill pixels (the prefill below
        // rewrites the masked interior).
        let original_crop = crop_img.clone();

        if reconstruct_fill {
            let scrubbed = prefill_reconstruct_conditioning(&mut crop_img, &engine_mask);
            log::info!(
                "[fill] reconstruct conditioning prefill: {blob_prefix}, {scrubbed} masked px scrubbed before engine"
            );
        }

        // The sampler keeps a low-frequency imprint of whatever occupies
        // the masked area, so non-Reconstruct SDXL tiers get a LaMa prefill
        // as a plausible starting hint. Reconstruct uses the deterministic
        // context prefill above so clipped pixels cannot anchor the model.
        if !reconstruct_fill
            && blob_kind != crate::comfy_engine::FillKind::Flux
            && let Some(session) = lama_session.as_ref()
            && let Ok((prefill, _)) = ai_processing::run_lama_inpainting(
                &DynamicImage::ImageRgba8(crop_img.clone()),
                &crop_mask,
                session,
            )
        {
            crop_img = prefill;
        }
        save_debug_rgba(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-conditioning-crop"),
            &crop_img,
        );

        let orient_for_engine = reconstruct_fill
            && engine_orientation_active(orientation_steps, flip_horizontal, flip_vertical);
        let mut engine_crop_img = if orient_for_engine {
            orient_rgba_for_engine(&crop_img, orientation_steps, flip_horizontal, flip_vertical)
        } else {
            crop_img.clone()
        };
        let engine_mask_for_model = if orient_for_engine {
            orient_gray_for_engine(
                &engine_mask,
                orientation_steps,
                flip_horizontal,
                flip_vertical,
            )
        } else {
            engine_mask.clone()
        };
        let reconstruct_strategy = if reconstruct_fill {
            Some(ReconstructStrategy::from_prompt_and_stats(
                prompt,
                promptless_reconstruct,
                &engine_crop_img,
                &engine_mask_for_model,
            ))
        } else {
            None
        };
        if reconstruct_fill {
            let strategy = reconstruct_strategy.unwrap();
            if reconstruct_single_path
                || should_seed_reconstruct_engine_canvas(comp.span(), strategy, blob_kind)
            {
                let seeded = seed_reconstruct_engine_canvas(
                    &mut engine_crop_img,
                    &engine_mask_for_model,
                    prompt,
                );
                log::info!(
                    "[fill] reconstruct engine seed: {blob_prefix}, strategy={strategy:?}, {seeded} masked px seeded from prompt/context before engine"
                );
            } else {
                log::info!(
                    "[fill] reconstruct engine seed skipped: {blob_prefix}, strategy={strategy:?}, span={}, kind={blob_kind:?}; Flux gets scrubbed context + mask instead of a flat placeholder",
                    comp.span()
                );
            }
        }
        if reconstruct_fill {
            save_debug_rgba(
                app_handle,
                debug_run_id,
                &format!("{blob_prefix}-engine-seeded-conditioning-crop"),
                &engine_crop_img,
            );
        }
        let fallback_engine_crop = if reconstruct_fill {
            let fallback = render_reconstruct_fallback_crop(
                &engine_crop_img,
                &engine_mask_for_model,
                prompt,
                reconstruct_strategy.unwrap(),
            );
            save_debug_rgba(
                app_handle,
                debug_run_id,
                &format!("{blob_prefix}-reconstruct-fallback-crop"),
                &fallback,
            );
            Some(fallback)
        } else {
            None
        };
        if orient_for_engine {
            save_debug_rgba(
                app_handle,
                debug_run_id,
                &format!("{blob_prefix}-engine-view-conditioning-crop"),
                &engine_crop_img,
            );
            save_debug_gray(
                app_handle,
                debug_run_id,
                &format!("{blob_prefix}-engine-view-mask-fullres"),
                &engine_mask_for_model,
            );
        }

        // Big reconstructions earn a bigger canvas — for Flux, within about
        // a megapixel.
        let canvas_long_edge = engine_canvas_long_edge(
            blob_kind,
            engine_crop_img.width(),
            engine_crop_img.height(),
            if comp.span() >= 900 { 1536 } else { 1216 },
        );
        // Mask coverage of the engine canvas is the prime suspect for
        // "this blob ignored the prompt": an inpainting model with little
        // surrounding context degenerates toward flat low-frequency output.
        let engine_masked_px = engine_mask_for_model
            .pixels()
            .filter(|p| p[0] > 127)
            .count() as u32;
        let engine_crop_px =
            (engine_mask_for_model.width() * engine_mask_for_model.height()).max(1);
        let blob_coverage = engine_masked_px as f32 / engine_crop_px as f32;
        let canvas_scale = (canvas_long_edge as f32
            / engine_crop_img.width().max(engine_crop_img.height()).max(1) as f32)
            .min(1.0);
        let blob_px_on_canvas = (comp.span() as f32 * canvas_scale) as u32;
        log::info!(
            "[fill] {blob_prefix} geometry: span={} area={} density={:.2} crop={}x{} canvas_long_edge={} mask_coverage={:.1}% blob_on_canvas~{}px",
            comp.span(),
            comp.area,
            component_density(comp),
            crop_w,
            crop_h,
            canvas_long_edge,
            blob_coverage * 100.0,
            blob_px_on_canvas
        );
        // Pre-flight: measure whether this region CAN work before spending
        // minutes on it. Ring texture is the predictor that separated the
        // three known outcomes — a sky gap framed by buildings succeeded,
        // blown wash ringed by blown wash did not.
        {
            let ring_outer = dilate_mask(&crop_mask, 40);
            let ring_inner = dilate_mask(&crop_mask, 8);
            let (mut region_sum, mut region_n) = (0.0f64, 0u32);
            let (mut ring_sum, mut ring_sq, mut ring_n) = (0.0f64, 0.0f64, 0u32);
            for (x, y, p) in original_crop.enumerate_pixels() {
                let luma = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                if crop_mask.get_pixel(x, y)[0] > 127 {
                    region_sum += luma;
                    region_n += 1;
                } else if ring_outer.get_pixel(x, y)[0] > 127
                    && ring_inner.get_pixel(x, y)[0] <= 127
                {
                    ring_sum += luma;
                    ring_sq += luma * luma;
                    ring_n += 1;
                }
            }
            if region_n > 0 && ring_n > 32 {
                let region_mean = (region_sum / region_n as f64) as f32;
                let ring_mean = ring_sum / ring_n as f64;
                let ring_std = ((ring_sq / ring_n as f64) - ring_mean * ring_mean)
                    .max(0.0)
                    .sqrt() as f32;
                log::info!(
                    "[fill] {blob_prefix} pre-flight: region_mean={region_mean:.1} ring_std={ring_std:.1} density={:.2}",
                    component_density(comp)
                );
                if let Some(warning) = fill_warning_for(
                    component_density(comp),
                    comp.span(),
                    blob_px_on_canvas,
                    region_mean,
                    ring_std,
                    !prompt.trim().is_empty(),
                ) {
                    log::warn!("[fill] {blob_prefix} pre-flight warning: {warning}");
                    let _ = tauri::Emitter::emit(app_handle, "fill-warning", warning);
                }
            }
        }
        let (img_png, mask_png, _, _) = crate::expansion::engine_canvas_pngs_sized(
            &engine_crop_img,
            &engine_mask_for_model,
            canvas_long_edge,
        )?;
        save_debug_bytes(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-engine-input"),
            &img_png,
        );
        save_debug_bytes(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-engine-mask"),
            &mask_png,
        );
        let fill_png = crate::comfy_engine::run_generative_fill(
            app_handle,
            state,
            blob_kind,
            img_png,
            mask_png,
            prompt,
            // Random seed per run: retries produce genuine variants (a
            // fixed seed made every re-roll identical, so users could
            // never sample for a better result). DARKROOM_FILL_SEED pins
            // it for the fill test set (examples/fill_testset.rs).
            std::env::var("DARKROOM_FILL_SEED")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.subsec_nanos() as u64 ^ (d.as_secs() << 20))
                        .unwrap_or(42)
                }),
            loras,
            false,
            |_| {},
        )
        .await
        .map_err(|e| e.to_string())?;
        save_debug_bytes(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-raw-engine-output"),
            &fill_png,
        );

        let filled = image::load_from_memory(&fill_png)
            .map_err(|e| e.to_string())?
            .to_rgba8();
        let filled_engine_crop = image::imageops::resize(
            &filled,
            engine_crop_img.width(),
            engine_crop_img.height(),
            image::imageops::FilterType::Lanczos3,
        );
        let mut filled_crop = if orient_for_engine {
            deorient_rgba_from_engine(
                &filled_engine_crop,
                orientation_steps,
                flip_horizontal,
                flip_vertical,
            )
        } else {
            filled_engine_crop
        };
        if filled_crop.dimensions() != (crop_w, crop_h) {
            filled_crop = image::imageops::resize(
                &filled_crop,
                crop_w,
                crop_h,
                image::imageops::FilterType::Lanczos3,
            );
        }
        // Structure measured IN-MASK ONLY: whole-crop impressions are
        // dominated by the surrounding photo and hide a blank fill.
        let blob_src_std = reconstruct_region_stats(&original_crop, &crop_mask)
            .map(|s| s.luma_std)
            .unwrap_or(0.0);
        let blob_ai_std = reconstruct_region_stats(&filled_crop, &crop_mask)
            .map(|s| s.luma_std)
            .unwrap_or(0.0);
        log::info!(
            "[fill] {blob_prefix} engine output in-mask: luma_std={blob_ai_std:.2} (source region {blob_src_std:.2}); flat below ~3.0"
        );
        if reconstruct_fill {
            let fallback_engine_crop = fallback_engine_crop
                .as_ref()
                .expect("reconstruct fallback crop should exist");
            let mut fallback_crop = if orient_for_engine {
                deorient_rgba_from_engine(
                    fallback_engine_crop,
                    orientation_steps,
                    flip_horizontal,
                    flip_vertical,
                )
            } else {
                fallback_engine_crop.clone()
            };
            if fallback_crop.dimensions() != (crop_w, crop_h) {
                fallback_crop = image::imageops::resize(
                    &fallback_crop,
                    crop_w,
                    crop_h,
                    image::imageops::FilterType::Lanczos3,
                );
            }
            let tone_strength = reconstruct_tone_strength(reconstruct_fill, promptless_reconstruct);
            if let Some(raw_full) = reconstruct_raw_ai_full.as_mut() {
                let mut raw_ai_crop = filled_crop.clone();
                harmonize_patch(&original_crop, &mut raw_ai_crop, &crop_mask, tone_strength);
                save_debug_rgba(
                    app_handle,
                    debug_run_id,
                    &format!("{blob_prefix}-raw-ai-final-crop"),
                    &raw_ai_crop,
                );
                blend_patch_into(raw_full, &raw_ai_crop, &crop_mask, x0, y0);
            }
            if let Some(fallback_full) = reconstruct_fallback_full.as_mut() {
                let mut fallback_final_crop = fallback_crop.clone();
                harmonize_patch(
                    &original_crop,
                    &mut fallback_final_crop,
                    &crop_mask,
                    tone_strength,
                );
                save_debug_rgba(
                    app_handle,
                    debug_run_id,
                    &format!("{blob_prefix}-fallback-final-crop"),
                    &fallback_final_crop,
                );
                blend_patch_into(fallback_full, &fallback_final_crop, &crop_mask, x0, y0);
            }
            if !reconstruct_single_path {
                let collapsed =
                    reconstruct_output_looks_collapsed(&filled_crop, &crop_mask, prompt);
                let worse_than_fallback = reconstruct_ai_result_lost_to_fallback(
                    &filled_crop,
                    &fallback_crop,
                    &crop_mask,
                    prompt,
                    reconstruct_strategy.unwrap(),
                );
                if collapsed || worse_than_fallback {
                    log::info!(
                        "[fill] reconstruct engine output rejected for {blob_prefix} (collapsed={collapsed}, worse_than_fallback={worse_than_fallback}); using reconstruct fallback"
                    );
                    reconstruct_rejected_any = true;
                    blob_used_fallback = true;
                    save_debug_rgba(
                        app_handle,
                        debug_run_id,
                        &format!("{blob_prefix}-seeded-fallback-crop"),
                        &fallback_crop,
                    );
                    filled_crop = fallback_crop;
                }
            } else {
                log::info!(
                    "[fill] single-path Reconstruct keeps raw engine output for {blob_prefix}; fallback rejection disabled for this test"
                );
            }
        }
        // Prompted Reconstruct should not have its intended content
        // pulled back toward the defective clipped ring. Empty-prompt
        // Reconstruct gets a modest pull because its purpose is invisible
        // scene continuation, not semantic replacement.
        let tone_strength = reconstruct_tone_strength(reconstruct_fill, promptless_reconstruct);
        harmonize_patch(&original_crop, &mut filled_crop, &crop_mask, tone_strength);
        save_debug_rgba(
            app_handle,
            debug_run_id,
            &format!("{blob_prefix}-final-crop"),
            &filled_crop,
        );
        let blob_final_std = reconstruct_region_stats(&filled_crop, &crop_mask)
            .map(|s| s.luma_std)
            .unwrap_or(0.0);
        blob_reports.push(BlobReport {
            index: blob_index,
            span: comp.span(),
            area: comp.area,
            density: component_density(comp),
            coverage: blob_coverage,
            canvas_long_edge,
            blob_px_on_canvas,
            src_std: blob_src_std,
            ai_std: blob_ai_std,
            final_std: blob_final_std,
            used_fallback: blob_used_fallback,
        });
        blend_patch_into(&mut encoded_full, &filled_crop, &crop_mask, x0, y0);
    }

    if !blob_reports.is_empty() {
        log::info!("[fill] ---- per-blob diagnostic table ----");
        log::info!(
            "[fill] idx  span   area  dens  cover%  canvas  blobpx  src_std  ai_std  fin_std  fallback  verdict"
        );
        for r in &blob_reports {
            // Verdict names the suspected mechanism for this region.
            let verdict = if r.used_fallback {
                "AI REJECTED -> fallback"
            } else if r.ai_std < 3.0 {
                if r.coverage > 0.35 {
                    "FLAT (mask covers too much canvas)"
                } else if r.blob_px_on_canvas < 200 {
                    "FLAT (blob rendered too small)"
                } else {
                    "FLAT (model returned no structure)"
                }
            } else if r.final_std < r.ai_std * 0.6 {
                "structure lost after blending"
            } else {
                "ok"
            };
            log::info!(
                "[fill] {:>3}  {:>4}  {:>6}  {:.2}  {:>5.1}  {:>6}  {:>6}  {:>7.2}  {:>6.2}  {:>7.2}  {:>8}  {}",
                r.index,
                r.span,
                r.area,
                r.density,
                r.coverage * 100.0,
                r.canvas_long_edge,
                r.blob_px_on_canvas,
                r.src_std,
                r.ai_std,
                r.final_std,
                r.used_fallback,
                verdict
            );
        }
        let flat = blob_reports
            .iter()
            .filter(|r| r.ai_std < 3.0 || r.used_fallback)
            .count();
        log::info!(
            "[fill] ---- {} of {} diffusion region(s) produced no usable structure ----",
            flat,
            blob_reports.len()
        );
    }

    if reconstruct_fill {
        save_debug_rgba(app_handle, debug_run_id, "run-final-full", &encoded_full);
        if let Some(raw) = reconstruct_raw_ai_full.as_ref() {
            save_debug_rgba(app_handle, debug_run_id, "run-raw-ai-full", raw);
        }
        if let Some(fallback) = reconstruct_fallback_full.as_ref() {
            save_debug_rgba(app_handle, debug_run_id, "run-fallback-full", fallback);
        }
    }

    Ok(EngineInpaintResult {
        image: encoded_full,
        is_linear,
        active_kind: reconstruct_fill.then_some(if reconstruct_rejected_any {
            "fallback"
        } else {
            "ai"
        }),
    })
}

/// Copies pixels from a source offset into the masked area. This is the
/// deterministic half of retouching: no model, no engine, no invention —
/// real pixels from elsewhere in the same photograph. It is the right
/// tool exactly where generative fill cannot work, such as fine repeating
/// structure that dissolves at the model's canvas resolution.
/// Graded masks (Clipped, Color select) store per-pixel CONFIDENCE, not
/// opacity: a washed-out sky rasterises at 10-25%, and one measured
/// Clipped mask peaked at 68/255. Consumed literally, that applies an
/// edit at a quarter strength and hides the region from any 50% test.
/// Anything meaningfully selected is promoted to full membership, the rim
/// stays soft, and near-noise dust is dropped.
/// Maps a point from DISPLAY space (what the user paints on: after the
/// coarse rotation and flips, before the crop) back to ORIGINAL image
/// space, where patches are composited. Brush strokes are recorded in
/// display space, so a flipped or rotated photo needs this or the patch
/// lands mirrored — measured on a flipH+flipV+1.4-degree photo where the
/// clone appeared across the frame from the painted area.
#[allow(clippy::too_many_arguments)]
pub(crate) fn display_to_image_point(
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    orientation_steps: u32,
    flip_horizontal: bool,
    flip_vertical: bool,
    rotation_deg: f64,
) -> (f64, f64) {
    // Dimensions as seen after the coarse rotation.
    let (rot_w, rot_h) = if orientation_steps % 2 == 1 {
        (height, width)
    } else {
        (width, height)
    };

    // 1. undo the fine rotation about the centre
    let angle = -rotation_deg.to_radians();
    let (cx, cy) = (rot_w / 2.0, rot_h / 2.0);
    let (dx, dy) = (x - cx, y - cy);
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    let mut px = dx * cos_a - dy * sin_a + cx;
    let mut py = dx * sin_a + dy * cos_a + cy;

    // 2. undo the flips
    if flip_horizontal {
        px = rot_w - px;
    }
    if flip_vertical {
        py = rot_h - py;
    }

    // 3. undo the coarse rotation
    match orientation_steps % 4 {
        1 => (py, rot_w - px),
        2 => (rot_w - px, rot_h - py),
        3 => (rot_h - py, px),
        _ => (px, py),
    }
}

/// Same mapping for a DIRECTION (the clone offset): no translation, only
/// the rotation and mirroring parts apply.
/// The inverse of `display_to_image_vector`: an image-space offset as the
/// canvas draws it.
pub(crate) fn image_to_display_vector(
    ix: f64,
    iy: f64,
    orientation_steps: u32,
    flip_horizontal: bool,
    flip_vertical: bool,
    rotation_deg: f64,
) -> (f64, f64) {
    let (mut vx, mut vy) = match orientation_steps % 4 {
        1 => (-iy, ix),
        2 => (-ix, -iy),
        3 => (iy, -ix),
        _ => (ix, iy),
    };
    if flip_horizontal {
        vx = -vx;
    }
    if flip_vertical {
        vy = -vy;
    }
    let angle = rotation_deg.to_radians();
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    (vx * cos_a - vy * sin_a, vx * sin_a + vy * cos_a)
}

pub(crate) fn display_to_image_vector(
    dx: f64,
    dy: f64,
    orientation_steps: u32,
    flip_horizontal: bool,
    flip_vertical: bool,
    rotation_deg: f64,
) -> (f64, f64) {
    let angle = -rotation_deg.to_radians();
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    let mut vx = dx * cos_a - dy * sin_a;
    let mut vy = dx * sin_a + dy * cos_a;
    if flip_horizontal {
        vx = -vx;
    }
    if flip_vertical {
        vy = -vy;
    }
    match orientation_steps % 4 {
        1 => (vy, -vx),
        2 => (-vx, -vy),
        3 => (-vy, vx),
        _ => (vx, vy),
    }
}

pub(crate) fn boost_mask_confidence(mask: &mut GrayImage) {
    for p in mask.pixels_mut() {
        let v = p[0] as f32 / 255.0;
        let boosted = ((v - 0.06) / (0.30 - 0.06)).clamp(0.0, 1.0);
        p[0] = (boosted * 255.0).round() as u8;
    }
}

/// Splits brush sub-masks into one unit per stroke, so each stroke can be
/// healed from its own source the way Lightroom models heal spots.
///
/// The second element is the stroke's own source offset in display space
/// when it carries one; `None` means it has never been moved and should
/// inherit the container's offset. Sub-masks that are not brush strokes
/// (a Clipped selection, say) stay whole and always inherit.
pub(crate) fn split_heal_units(
    sub_masks: &[crate::mask_generation::SubMask],
) -> Vec<(crate::mask_generation::SubMask, Option<(f64, f64)>)> {
    let mut units = Vec::new();
    for sm in sub_masks {
        let lines = sm
            .parameters
            .get("lines")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if lines.is_empty() {
            units.push((sm.clone(), None));
            continue;
        }
        for line in lines {
            let raw = line
                .get("cloneOffset")
                .and_then(|o| Some((o.get("x")?.as_f64()?, o.get("y")?.as_f64()?)));
            let mut single = sm.clone();
            if let Some(obj) = single.parameters.as_object_mut() {
                obj.insert("lines".to_string(), serde_json::json!([line]));
            }
            units.push((single, raw));
        }
    }
    units
}

/// Bounding box of every non-zero pixel in a mask.
#[cfg(test)]
fn mask_bounds(mask: &GrayImage) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = mask.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x, y)[0] > 0 {
                any = true;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    any.then_some((x0, y0, x1, y1))
}

/// The best source, with none turned down.
#[cfg(test)]
pub(crate) fn auto_clone_offset(
    image: &RgbaImage,
    mask: &GrayImage,
    bounds: (u32, u32, u32, u32),
) -> (i32, i32) {
    auto_clone_offset_avoiding(image, mask, bounds, &[])
}

/// The source the heal picked before `heal_engine::find_source`; kept for the
/// clone path and comparisons.
pub(crate) fn auto_clone_offset_avoiding(
    image: &impl crate::heal_engine::Picture,
    mask: &GrayImage,
    bounds: (u32, u32, u32, u32),
    avoid: &[(i32, i32)],
) -> (i32, i32) {
    crate::heal_engine::legacy_find_source(image, mask, bounds, avoid)
}

/// A region the fill will process: a mask component — possibly one tile of
/// a larger one — plus the rect it was cut from when it is a tile.
type FillUnit = (MaskComponent, Option<(u32, u32, u32, u32)>);

/// Copies the pixels under one stroke's `mask` from `offset` away, exactly as
/// they are, over the strokes copied before it: `patch` holds their pixels
/// and `covered` how much of the photo each covers there, and both take the
/// new one in, its soft edge fading into whatever is beneath it.
pub(crate) fn clone_offset_copy(
    patch: &mut crate::heal_engine::Deep,
    covered: &mut GrayImage,
    photo: &crate::heal_engine::Deep,
    mask: &GrayImage,
    offset_x: i32,
    offset_y: i32,
) {
    let (w, h) = photo.dimensions();
    let share = |v: u8| v as f32 / 255.0;
    // As the picture stands before this stroke.
    let (before, under) = (patch.clone(), covered.clone());
    for (x, y, m) in mask.enumerate_pixels().filter(|(_, _, m)| m[0] > 0) {
        // Clamp so a source point outside the frame reuses the edge
        // rather than leaving a hole.
        let sx = (x as i32 + offset_x).clamp(0, w as i32 - 1) as u32;
        let sy = (y as i32 + offset_y).clamp(0, h as i32 - 1) as u32;
        let there = share(under.get_pixel(sx, sy)[0]);
        let (own, copied) = (photo.get_pixel(sx, sy), before.get_pixel(sx, sy));
        let (new, beneath) = (share(m[0]), share(under.get_pixel(x, y)[0]));
        let all = new + beneath * (1.0 - new);
        let old = before.get_pixel(x, y);
        let blend = |a: u16, b: u16, of_b: f32| a as f32 + (b as f32 - a as f32) * of_b;
        patch.get_pixel_mut(x, y).0 = std::array::from_fn(|c| {
            let source = blend(own[c], copied[c], there).round() as u16;
            blend(old[c], source, new / all).round() as u16
        });
        covered.get_pixel_mut(x, y)[0] = (all * 255.0).round() as u8;
    }
}

/// Clone/heal stamp: builds a patch by copying from a source offset, as it
/// is (clone) or toned to its surroundings (heal). Deterministic and fast —
/// no engine involved.
#[tauri::command]
pub async fn apply_clone_patch(
    path: String,
    patch_definition: AiPatchDefinition,
    heal: bool,
    current_adjustments: Value,
    app_handle: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    let mut source_adjustments = current_adjustments.clone();
    if let Some(patches) = source_adjustments
        .get_mut("aiPatches")
        .and_then(|v| v.as_array_mut())
    {
        patches.retain(|p| p.get("id").and_then(|id| id.as_str()) != Some(&patch_definition.id));
    }

    let t_total = std::time::Instant::now();
    let t_source = std::time::Instant::now();
    ensure_photo_loaded(&state, &path, "repair")?;
    let (base_image, raw_scales) = picture_for_tools(&state)?;
    // Checked again: a photo opened during that read may have supplied it.
    ensure_photo_loaded(&state, &path, "repair")?;
    let source_image = composite_patches_on_image(&base_image, &source_adjustments, raw_scales)
        .map_err(|e| format!("Failed to prepare source image: {}", e))?;
    let ms_source = t_source.elapsed().as_millis();
    let (img_w, img_h) = source_image.dimensions();

    let mut sub_masks = patch_definition.sub_masks.clone();
    neutralize_display_orientation(&mut sub_masks, (img_w, img_h));

    // Brush strokes are recorded in display space; the patch composites in
    // original space. On a flipped or rotated photo those differ.
    let steps = current_adjustments["orientationSteps"]
        .as_u64()
        .unwrap_or(0) as u32;
    let flip_h = current_adjustments["flipHorizontal"]
        .as_bool()
        .unwrap_or(false);
    let flip_v = current_adjustments["flipVertical"]
        .as_bool()
        .unwrap_or(false);
    let rotation = current_adjustments["rotation"].as_f64().unwrap_or(0.0);
    let needs_mapping =
        map_strokes_to_image_space(&mut sub_masks, img_w, img_h, &current_adjustments);
    if needs_mapping {
        log::info!(
            "[clone] mapped strokes from display space (steps={steps}, flipH={flip_h}, flipV={flip_v}, rot={rotation})"
        );
    }
    // Each brush stroke is its own heal spot pulling from its own source,
    // the way Lightroom models them. Build one mask per stroke so they can
    // be healed independently; a stroke with no source of its own (and any
    // non-brush selection, e.g. a Clipped one) falls back to the
    // container's offset.
    let build_def = |masks: Vec<crate::mask_generation::SubMask>| MaskDefinition {
        id: patch_definition.id.clone(),
        name: patch_definition.name.clone(),
        visible: true,
        invert: patch_definition.invert,
        opacity: 100.0,
        grow: 0.0,
        feather: 0.0,
        adjustments: Value::Null,
        sub_masks: masks,
    };

    // A stroke keeps whatever source the user dragged it to; one that has
    // never been touched gets a source chosen for it below, once its mask
    // exists. Nobody has to dial in an offset by hand.
    let units: Vec<(crate::mask_generation::SubMask, Option<(i32, i32)>)> =
        split_heal_units(&sub_masks)
            .into_iter()
            .map(|(sm, raw)| {
                let off = match raw {
                    Some((ox, oy)) if needs_mapping => {
                        let (mx, my) =
                            display_to_image_vector(ox, oy, steps, flip_h, flip_v, rotation);
                        Some((mx.round() as i32, my.round() as i32))
                    }
                    Some((ox, oy)) => Some((ox.round() as i32, oy.round() as i32)),
                    None => None,
                };
                (sm, off)
            })
            .collect();
    // Display space to image space and back, for the sources the canvas
    // shows: the ones turned down (Refresh source) and the ones chosen.
    let to_image = |x: f64, y: f64| {
        let (x, y) = if needs_mapping {
            display_to_image_vector(x, y, steps, flip_h, flip_v, rotation)
        } else {
            (x, y)
        };
        (x.round() as i32, y.round() as i32)
    };
    let to_display = |(x, y): (i32, i32)| {
        let (x, y) = if needs_mapping {
            image_to_display_vector(x as f64, y as f64, steps, flip_h, flip_v, rotation)
        } else {
            (x as f64, y as f64)
        };
        serde_json::json!({ "x": x.round(), "y": y.round() })
    };
    let rejected = |unit: &crate::mask_generation::SubMask| -> Vec<(i32, i32)> {
        unit.parameters["lines"][0]["rejectedSources"]
            .as_array()
            .map(|all| {
                all.iter()
                    .filter_map(|o| Some(to_image(o.get("x")?.as_f64()?, o.get("y")?.as_f64()?)))
                    .collect()
            })
            .unwrap_or_default()
    };
    // Where each stroke ended up sampling, in stroke order, so the canvas
    // draws the source that was used rather than a guess.
    let mut chosen_sources: Vec<serde_json::Value> = Vec::with_capacity(units.len());

    let full_def = build_def(sub_masks.clone());
    let warped = picture_for_fill(&state, &path, &current_adjustments, &full_def);

    let is_linear = state
        .original_image
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|l| l.is_raw)
        && matches!(
            source_image,
            DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
        );
    let encoded_full = if is_linear {
        ai_processing::gamma_encode_deep(&source_image)
    } else {
        source_image.to_rgb16()
    };
    drop(source_image);

    // Heal and clone differ in exactly one way: a clone reproduces the
    // source verbatim, a heal keeps its texture but takes its tone from the
    // destination. Global harmonisation is not enough for the latter — on a
    // real edit it left a 78/255 step at the mask edge — so healing solves
    // for a seamless blend instead.
    //
    // Spots are healed in turn, each reading from the running result, so a
    // later spot may sample from an earlier repair — the same way repeated
    // stamping behaves by hand.
    let mut working = encoded_full.clone();
    let mut union_mask = image::GrayImage::new(img_w, img_h);
    let mut healed_spots = 0usize;
    let mut auto_sourced = 0usize;
    let (mut ms_masks, mut ms_heal) = (0u128, 0u128);
    // Every stroke's mask first: a heal's source must keep clear of all of
    // them, not only its own.
    let t_mask = std::time::Instant::now();
    let mut spots = Vec::with_capacity(units.len());
    for (unit, unit_offset) in units {
        let avoid = rejected(&unit);
        // Refresh source on a painted spot asks for one copied instead.
        let copied = unit.parameters["lines"][0]["copied"] == true
            || unit_offset.is_some()
            || !avoid.is_empty();
        let unit_def = build_def(vec![unit]);
        let mask =
            generate_mask_bitmap(&unit_def, img_w, img_h, 1.0, (0.0, 0.0), warped.as_deref()).map(
                |bitmap| {
                    let unwarped = apply_unwarp_geometry(
                        Cow::Owned(DynamicImage::ImageLuma8(bitmap)),
                        &current_adjustments,
                    )
                    .into_owned();
                    let mut spot_mask = unwarped.to_luma8();
                    // Same promotion the generative path does: a Clipped selection
                    // hands over confidence values (one measured mask peaked at
                    // 68/255), which consumed literally would clone at quarter
                    // strength. On a brush stroke it keeps the painted area whole
                    // and leaves the outer part of the Feather as the soft edge.
                    boost_mask_confidence(&mut spot_mask);
                    spot_mask
                },
            );
        spots.push((mask, unit_offset, avoid, copied));
    }
    let mut occupied = image::GrayImage::new(img_w, img_h);
    for mask in spots.iter().filter_map(|s| s.0.as_ref()) {
        for (o, m) in occupied.pixels_mut().zip(mask.pixels()) {
            o[0] = o[0].max(m[0]);
        }
    }
    ms_masks += t_mask.elapsed().as_millis();
    // A heal is painted by the erase model where that is on this Mac, and
    // copied from elsewhere in the photo where it is not.
    let eraser = (heal && spots.iter().any(|s| !s.3))
        .then(|| {
            crate::model_registry::get_or_init_registry(&app_handle, &state.model_registry)
                .and_then(|r| r.get_session("lama-fp16", None))
                .map_err(|e| log::info!("[heal] copying, not painting: {e}"))
                .ok()
        })
        .flatten();
    for (mask, unit_offset, avoid, copied) in spots {
        chosen_sources.push(serde_json::Value::Null);
        let Some(spot_mask) = mask else {
            continue;
        };
        let t_source = std::time::Instant::now();
        let Some(spot) = crate::heal_engine::Spot::from_mask(&spot_mask) else {
            continue;
        };
        if let Some(model) = eraser.as_ref().filter(|_| !copied) {
            let t_heal = std::time::Instant::now();
            let painted = crate::heal_rebuild::rebuild(
                &mut working,
                &spot,
                &occupied,
                |x, y| union_mask.get_pixel(x, y)[0] > 0,
                &mut crate::heal_rebuild::eraser(model),
            );
            ms_heal += t_heal.elapsed().as_millis();
            match painted {
                Ok(()) => {
                    for (u, s) in union_mask.pixels_mut().zip(spot_mask.pixels()) {
                        if s[0] > 0 {
                            u[0] = 255;
                        }
                    }
                    *chosen_sources.last_mut().unwrap() =
                        serde_json::json!({ "x": 0, "y": 0, "painted": true });
                    healed_spots += 1;
                    continue;
                }
                Err(e) => log::warn!("[heal] copying, painting failed: {e:#}"),
            }
        }
        let (ox, oy) = match unit_offset {
            Some(off) => off,
            None => {
                auto_sourced += 1;
                if heal {
                    crate::heal_engine::find_source(&encoded_full, &spot, Some(&occupied), &avoid)
                } else {
                    let bounds = (
                        spot.x0 as u32,
                        spot.y0 as u32,
                        (spot.x0 + spot.w as i32 - 1) as u32,
                        (spot.y0 + spot.h as i32 - 1) as u32,
                    );
                    auto_clone_offset_avoiding(&encoded_full, &spot_mask, bounds, &avoid)
                }
            }
        };
        *chosen_sources.last_mut().unwrap() = to_display((ox, oy));
        ms_masks += t_source.elapsed().as_millis();
        let t_heal = std::time::Instant::now();
        if heal {
            // The heal blends its own soft edge into `working`, so the patch
            // it hands back covers the stroke at full strength: compositing
            // through the soft mask again would leave the edge half-healed.
            crate::heal_engine::heal_in_place(&mut working, &spot, (ox, oy), Some(&occupied));
            for (u, s) in union_mask.pixels_mut().zip(spot_mask.pixels()) {
                if s[0] > 0 {
                    u[0] = 255;
                }
            }
        } else {
            clone_offset_copy(
                &mut working,
                &mut union_mask,
                &encoded_full,
                &spot_mask,
                ox,
                oy,
            );
        }
        ms_heal += t_heal.elapsed().as_millis();
        healed_spots += 1;
    }

    let masked_px = union_mask.pixels().filter(|p| p[0] > 0).count();
    if masked_px == 0 {
        // Every spot has been deleted. Returning an error here left the
        // previous composite in place, so a deleted repair stayed on screen
        // after its marker had gone. Hand back an explicit empty result so
        // the caller clears it.
        // Evict the cached bitmap too: the preview sends a null patchData
        // for a cleared patch, and hydrate_adjustments would otherwise
        // rehydrate the deleted repair straight back onto the photo.
        if let Ok(mut cache) = state.patch_cache.lock() {
            cache.remove(&patch_definition.id);
        }
        log::info!("[clone] no spots left — patch and cached bitmap cleared");
        return Ok("null".to_string());
    }
    let t_encode = std::time::Instant::now();
    let mut patch = encode_repair_value(&working, is_linear, &union_mask)?;
    crate::color_engine::patches::tag_raw_scale(&mut patch, raw_scales);
    // Taken off by the caller, which writes them onto the strokes.
    patch["healSources"] = serde_json::Value::Array(chosen_sources);
    let patch_json = patch.to_string();
    log::info!(
        "[clone] {healed_spots} spot(s) ({auto_sourced} auto-sourced), {masked_px} px total \
         (heal={heal}) | source {ms_source}ms, masks {ms_masks}ms, blend {ms_heal}ms, \
         encode {}ms, total {}ms",
        t_encode.elapsed().as_millis(),
        t_total.elapsed().as_millis()
    );
    Ok(patch_json)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn invoke_generative_replace_with_mask_def(
    path: String,
    patch_definition: AiPatchDefinition,
    current_adjustments: Value,
    use_fast_inpaint: bool,
    token: Option<String>,
    // "content-aware": rebuild from texture copied out of the photo (no
    // model). "classic": one of the older generative models, though the new
    // one (ai_replace.rs) is installed. Absent for every other fill.
    fill_engine: Option<String>,
    app_handle: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    ensure_photo_loaded(&state, &path, "fill")?;
    // How long the whole fill took, however it ends.
    struct Took(std::time::Instant);
    impl Drop for Took {
        fn drop(&mut self) {
            log::info!("[fill] finished in {:.1}s", self.0.elapsed().as_secs_f32());
        }
    }
    let _took = Took(std::time::Instant::now());
    let settings = load_settings(app_handle.clone()).unwrap_or_default();
    let semantic_replace =
        patch_definition.generate_mode || !patch_definition.prompt.trim().is_empty();
    let reconstruct_fill = patch_uses_clipped_reconstruct(&patch_definition);
    // Content-aware is removal only: a prompt or Replace asks for new
    // content, which only a generative model can make.
    let content_aware = fill_engine.as_deref() == Some("content-aware") && !semantic_replace;
    let reconstruct_single_path =
        reconstruct_fill && patch_definition.reconstruct_single_path && !content_aware;
    let preserve_negative_refinements = patch_has_negative_refinement(&patch_definition);
    let (orientation_steps, flip_horizontal, flip_vertical) =
        ai_fill_orientation_from_adjustments(&current_adjustments);
    let force_engine_for_reconstruct = !content_aware
        && reconstruct_fill
        && (reconstruct_single_path || !patch_definition.prompt.trim().is_empty());
    let effective_use_fast_inpaint =
        use_fast_inpaint && !force_engine_for_reconstruct && !semantic_replace && !content_aware;
    let new_engine = !content_aware
        && !effective_use_fast_inpaint
        && fill_engine.as_deref() != Some("classic")
        && crate::ai_replace::ready(&app_handle);
    if force_engine_for_reconstruct && use_fast_inpaint {
        log::info!(
            "[fill] Reconstruct requested fast mode; using prompt-conditioned engine instead"
        );
    }
    if reconstruct_single_path {
        log::info!("[fill] single-path Reconstruct test enabled");
    }
    let debug_run_id = if reconstruct_fill || semantic_replace {
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        format!("{}-{millis}", patch_definition.id)
    } else {
        String::new()
    };
    if !debug_run_id.is_empty() {
        let image = state
            .original_image
            .lock()
            .unwrap()
            .as_ref()
            .map(|i| i.path.clone())
            .unwrap_or_default();
        crate::fill_store::register(&app_handle, &safe_debug_id(&debug_run_id), &image);
        // Keep saved results within their age and size limits.
        let app = app_handle.clone();
        std::thread::spawn(move || crate::fill_store::tidy(&app));
    }
    let debug_dir = if !debug_run_id.is_empty() {
        ai_fill_debug_dir(&app_handle, &debug_run_id).map(|dir| {
            log::info!("[fill] debug artifacts: {:?}", dir);
            dir.to_string_lossy().to_string()
        })
    } else {
        None
    };

    let mut source_image_adjustments = current_adjustments.clone();
    if let Some(patches) = source_image_adjustments
        .get_mut("aiPatches")
        .and_then(|v| v.as_array_mut())
    {
        patches.retain(|p| p.get("id").and_then(|id| id.as_str()) != Some(&patch_definition.id));
    }

    let (base_image, mut raw_scales) = picture_for_tools(&state)?;
    // Checked again: a photo opened during that read may have supplied it.
    ensure_photo_loaded(&state, &path, "fill")?;
    let mut source_image =
        composite_patches_on_image(&base_image, &source_image_adjustments, raw_scales)
            .map_err(|e| format!("Failed to prepare source image: {}", e))?;
    // A fill waits minutes on the engine; nothing it no longer needs is
    // kept through that.
    drop(base_image);
    drop(source_image_adjustments);

    let (img_w, img_h) = source_image.dimensions();
    // Value-derived masks (clipped/color/luminance) threshold the WARPED
    // full image — their output is already in full-image space. The
    // orientation parameters they carry (rotation/flips/coarse steps)
    // exist to map that mask into DISPLAY space for the overlay; applying
    // them here left the fill mask mirrored/rotated relative to the
    // original on any flipped or rotated photo — the fill then edited the
    // mirror-image position ("found the highlights, edited the foliage").
    let mut sub_masks = patch_definition.sub_masks;
    neutralize_display_orientation(&mut sub_masks, (img_w, img_h));
    // Brush strokes are the other half of the story: they carry no
    // orientation at all, so generate_mask_bitmap applies none and the
    // display-space points are read as image-space. A stroke painted at
    // display (3307..3944, 2571..2902) on a flipH+flipV photo filled that
    // same box in the original instead of its mirror. The clone path has
    // mapped them since the heal fix; the generative path never did.
    if map_strokes_to_image_space(&mut sub_masks, img_w, img_h, &current_adjustments) {
        log::info!("[fill] mapped brush strokes from display space");
    }
    let mask_def_for_generation = MaskDefinition {
        id: patch_definition.id.clone(),
        name: patch_definition.name.clone(),
        visible: patch_definition.visible,
        invert: patch_definition.invert,
        opacity: 100.0,
        grow: 0.0,
        feather: 0.0,
        adjustments: serde_json::Value::Null,
        sub_masks,
    };

    let warped_image = picture_for_fill(
        &state,
        &path,
        &current_adjustments,
        &mask_def_for_generation,
    );

    let mask_bitmap = generate_mask_bitmap(
        &mask_def_for_generation,
        img_w,
        img_h,
        1.0,
        (0.0, 0.0),
        warped_image.as_deref(),
    )
    .ok_or("Failed to generate mask bitmap for AI replace")?;

    drop(warped_image);
    let mask_dynamic = DynamicImage::ImageLuma8(mask_bitmap);
    let unwarped_dynamic =
        apply_unwarp_geometry(Cow::Borrowed(&mask_dynamic), &current_adjustments).into_owned();
    drop(mask_dynamic);
    let mut mask_bitmap = unwarped_dynamic.to_luma8();
    drop(unwarped_dynamic);

    // Graded masks (Clipped/Color select) store per-pixel CONFIDENCE, not
    // opacity — a washed-out sky rasterizes at 10-25%. Consumed literally,
    // that (a) blends the fill at one-fifth strength (invisible result)
    // and (b) hides the region from the blob router, which thresholds at
    // 50%. A generative fill needs region membership: boost anything
    // meaningfully selected to full strength, keep only the rim soft, and
    // drop near-noise dust (which otherwise becomes thousands of
    // one-speck LaMa jobs).
    let pre_boost = mask_bitmap.pixels().filter(|p| p[0] > 0).count();
    boost_mask_confidence(&mut mask_bitmap);
    let mut nonzero = mask_bitmap.pixels().filter(|p| p[0] > 0).count();
    log::info!(
        "[fill] mask confidence boost: {pre_boost} px selected -> {nonzero} px at working strength"
    );

    if reconstruct_fill && !effective_use_fast_inpaint {
        let (selected, strong) = materialize_reconstruct_mask(&mut mask_bitmap);
        log::info!(
            "[fill] reconstruct mask materialized: {selected} selected px -> {strong} full-strength px"
        );
        if !semantic_replace {
            consolidate_reconstruct_mask(&mut mask_bitmap, preserve_negative_refinements);
        }
    }

    // Consolidation guard: threshold-noise selections fragment into
    // thousands of specks, each of which would become its own LaMa job
    // (measured: 6,304 specks = ~an hour of compute for invisible dust
    // healing). When the mask is badly fragmented, close nearby specks
    // into solid regions and drop isolated dust outright.
    if !(semantic_replace || (reconstruct_fill && preserve_negative_refinements)) {
        let (_, comps) = mask_components(&mask_bitmap, 127);
        if comps.len() > 200 {
            let scale = (mask_bitmap.width().max(mask_bitmap.height()) as f32 / 2000.0).max(1.0);
            crate::mask_generation::apply_solidify_public(&mut mask_bitmap, 60.0, scale);
            // Square-kernel closing leaves rectangles; round them into
            // organic contours before anything downstream consumes them.
            mask_bitmap = ai_processing::round_mask_geometry(&mask_bitmap, 8.0 * scale);
            let (labels2, comps2) = mask_components(&mask_bitmap, 127);
            let mut drop = vec![false; comps2.len() + 1];
            for c in &comps2 {
                if c.area < 250 {
                    drop[c.id as usize] = true;
                }
            }
            let w = mask_bitmap.width() as usize;
            for (i, p) in mask_bitmap.pixels_mut().enumerate() {
                let label = labels2[(i / w) * w + (i % w)];
                if label != 0 && drop[label as usize] {
                    p[0] = 0;
                }
            }
            let (_, comps3) = mask_components(&mask_bitmap, 127);
            log::info!(
                "[fill] consolidation guard: {} fragments -> {} regions (solidify + dust drop)",
                comps.len(),
                comps3.len()
            );
        }
    } else {
        let (_, comps) = mask_components(&mask_bitmap, 127);
        if comps.len() > 200 {
            log::info!(
                "[fill] skipped fragmentation consolidation to preserve reconstruct refinements ({} regions)",
                comps.len()
            );
        }
    }
    nonzero = mask_bitmap.pixels().filter(|p| p[0] > 0).count();
    log::info!(
        "generative_replace: image {}x{}, mask {}x{}, {} masked px, {} sub-masks, fast={}, reconstruct={}",
        img_w,
        img_h,
        mask_bitmap.width(),
        mask_bitmap.height(),
        nonzero,
        mask_def_for_generation.sub_masks.len(),
        effective_use_fast_inpaint,
        reconstruct_fill
    );
    // An empty selection previously slipped through to the model, which
    // returns the image unchanged — looking like a silent failure.
    if nonzero == 0 {
        return Err(
            "The selection is empty — brush over the area to remove, then try again.".to_string(),
        );
    }
    crate::color_engine::patches::scale_to_area(&mut source_image, &mut raw_scales, &mask_bitmap);
    let composite_mask_bitmap = if reconstruct_fill
        && !effective_use_fast_inpaint
        && !semantic_replace
    {
        let blend = reconstruct_composite_mask(&mask_bitmap, preserve_negative_refinements);
        let blend_nonzero = blend.pixels().filter(|p| p[0] > 0).count();
        let blend_strong = blend.pixels().filter(|p| p[0] > 127).count();
        log::info!(
            "[fill] reconstruct composite mask: {blend_nonzero} soft px, {blend_strong} strong px"
        );
        blend
    } else {
        mask_bitmap.clone()
    };
    // A prompt requests semantic replacement even if the legacy mode flag
    // was off. Empty text uses scene inference only in replacement mode;
    // ordinary repair retains its inexpensive texture-continuation policy.
    let user_prompt = patch_definition.prompt.trim().to_string();
    let promptless_reconstruct = user_prompt.is_empty() && reconstruct_fill;
    // Repair diagnostics; replacement uses the image itself and optional
    // installed sky segmentation, rather than these brightness heuristics.
    let auto_hint = if user_prompt.is_empty() {
        infer_reconstruct_auto_hint(&source_image, &mask_bitmap)
    } else {
        ReconstructAutoHint::Generic
    };
    let prompt_for_engine: Cow<'_, str> = Cow::Owned(if semantic_replace {
        replacement_prompt(
            &user_prompt,
            mask_def_for_generation.sub_masks.iter().any(|sm| {
                sm.visible && sm.mask_type == "ai-sky" && sm.mode == SubMaskMode::Additive
            }),
        )
    } else {
        user_prompt.clone()
    });

    // Repair can only continue what it can see. With no prompt to fall back
    // on, check there is real scene around the selection before spending
    // minutes producing a wash — and say so in a form the UI can act on.
    // Content-aware copies from anywhere in its context, not only the ring,
    // and costs seconds: it is not gated.
    if user_prompt.is_empty() && !semantic_replace && !content_aware && !new_engine {
        let usable = {
            let (mw, mh) = mask_bitmap.dimensions();
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
            for y in 0..mh {
                for x in 0..mw {
                    if mask_bitmap.get_pixel(x, y)[0] > 127 {
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        x1 = x1.max(x);
                        y1 = y1.max(y);
                    }
                }
            }
            if x0 == u32::MAX {
                1.0
            } else {
                // The BOUNDARY, not the crop. A wider crop does not bring the
                // photograph any closer to the hole, so widening cannot fix a
                // starved edge and must not be allowed to disguise one.
                let probe = source_image.to_rgba8();
                let span = (x1 - x0 + 1).max(y1 - y0 + 1);
                ring_informative_fraction(
                    &probe,
                    |x, y| mask_bitmap.get_pixel(x, y)[0] > 127,
                    (x0, y0, x1, y1),
                    ring_width_for_span(span),
                )
            }
        };
        log::info!(
            "[fill] promptless repair: {:.0}% usable scene in the ring around the selection",
            usable * 100.0
        );
        if usable < NEEDS_PROMPT_BELOW {
            log::info!("[fill] not enough to rebuild from — asking for a prompt");
            return Ok(serde_json::json!({
                "needsPrompt": true,
                "usableFraction": usable,
            })
            .to_string());
        }
    }

    // Which local inpaint model is selected decides the local paths: the
    // generative engine (SDXL fill) handles both plain removal and
    // prompt-driven replace; LaMa remains the fast texture fill.
    // The Fast toggle is the user's word: honor it even when an engine
    // model is selected (previously the engine silently overrode it and
    // 'fast' runs took six diffusion round-trips).
    let engine_model = if effective_use_fast_inpaint || content_aware || new_engine {
        None
    } else {
        let resolved = resolve_and_prepare(
            &app_handle,
            &state.model_registry,
            TaskType::Inpaint,
            "inpaint",
            |m| m.params.get("engine").and_then(|v| v.as_str()) == Some("comfy"),
        )
        .await;
        match resolved {
            Ok(model) => Some(model),
            Err(error) => {
                log::warn!("[fill] local generative model unavailable: {error}");
                if semantic_replace
                    && !matches!(
                        settings.ai_provider.as_deref(),
                        Some("cloud" | "ai-connector")
                    )
                {
                    return Err(format!(
                        "Replacement needs a generative fill model. Select or install Flux Fill or SDXL Fill in the model library. {error}"
                    ));
                }
                None
            }
        }
    };

    // Of the photo's whole edit, only this patch's earlier attempts are read
    // once the engine is done; the rest (every other fill's pictures among
    // it) need not be held through the wait.
    let previous_attempts = serde_json::json!({"aiPatches": [{
        "id": patch_definition.id,
        "patchData": current_patch_data_value(&current_adjustments, &patch_definition.id)
            .cloned()
            .unwrap_or(Value::Null),
    }]});
    drop(current_adjustments);

    if new_engine {
        let is_linear = state
            .original_image
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|l| l.is_raw)
            && matches!(
                &source_image,
                DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
            );
        let exposure = is_linear.then(|| {
            let scale = raw_scales.map_or(1., |s| s.now);
            crate::ai_replace::Exposure::of(&source_image, scale, &mask_bitmap)
        });
        let photo = match &exposure {
            Some(exposure) => exposure.photo(&source_image),
            None => source_image.to_rgb16(),
        };
        drop(source_image);
        let mut filled = crate::ai_replace::run(
            &app_handle,
            crate::ai_replace::Job {
                photo,
                selection: mask_bitmap,
                wish: user_prompt.clone(),
                seed: 6 + content_aware_seed(&previous_attempts, &patch_definition.id),
                turn: crate::ai_replace::Turn {
                    steps: orientation_steps,
                    flip_h: flip_horizontal,
                    flip_v: flip_vertical,
                },
            },
        )
        .await
        .map_err(|e| e.to_string())?;
        if let Some(exposure) = exposure {
            exposure.stored(&mut filled.photo, ai_processing::LAMA_GAMMA);
        }
        // As deep as the photo: a RAW's shadows would band in eight bits.
        let mut payload = encode_repair_value(&filled.photo, is_linear, &filled.changed)?;
        crate::color_engine::patches::tag_raw_scale(&mut payload, raw_scales);
        payload = attach_reconstruct_response_metadata(
            payload,
            ReconstructResponseInputs {
                current_adjustments: &previous_attempts,
                patch_id: &patch_definition.id,
                prompt: &patch_definition.prompt,
                debug_run_id: "",
                debug_dir: None,
                auto_hint,
                effective_prompt: &user_prompt,
                active_kind: "ai-replace",
            },
        );
        return Ok(payload.to_string());
    }

    let patch_result = if content_aware {
        let is_linear = state
            .original_image
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|l| l.is_raw)
            && matches!(
                &source_image,
                DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
            );
        run_content_aware_patch(
            source_image,
            mask_bitmap.clone(),
            is_linear,
            reconstruct_fill,
            content_aware_seed(&previous_attempts, &patch_definition.id),
            orientation_steps,
        )
        .await?
    } else if let Some((_, model)) = engine_model {
        let kind = crate::comfy_engine::FillKind::from_params(&model.manifest.params);
        log::info!(
            "[fill] selected engine model {} ({})",
            model.manifest.id,
            model.manifest.display_name
        );
        run_engine_inpaint_patch(
            source_image,
            &mask_bitmap,
            prompt_for_engine.as_ref(),
            kind,
            false,
            reconstruct_fill,
            promptless_reconstruct,
            reconstruct_single_path,
            semantic_replace,
            patch_definition.content_scale,
            patch_definition.match_photo,
            &patch_definition.loras,
            &debug_run_id,
            orientation_steps,
            flip_horizontal,
            flip_vertical,
            &app_handle,
            &state,
        )
        .await?
    } else if effective_use_fast_inpaint {
        // Fast mode gets the same per-blob split + harmonization as the
        // engine path — every blob heals via LaMa. The old whole-mask
        // single LaMa pass is exactly what produced smeary results on
        // scattered selections.
        run_engine_inpaint_patch(
            source_image,
            &mask_bitmap,
            prompt_for_engine.as_ref(),
            crate::comfy_engine::FillKind::SdxlBase,
            true,
            false,
            false,
            false,
            false,
            1.0,
            0.8,
            &[],
            "",
            orientation_steps,
            flip_horizontal,
            flip_vertical,
            &app_handle,
            &state,
        )
        .await?
    } else if settings.ai_provider.as_deref() == Some("cloud")
        && let Some(auth_token) = token
    {
        let base_url = "https://getrapidraw.com/api";

        let mut rgba_mask = RgbaImage::new(img_w, img_h);
        for (x, y, luma_pixel) in mask_bitmap.enumerate_pixels() {
            let intensity = luma_pixel[0];
            rgba_mask.put_pixel(x, y, Rgba([intensity, intensity, intensity, 255]));
        }
        let mask_image_dynamic = DynamicImage::ImageRgba8(rgba_mask);

        let (real_path_buf, _) = crate::file_management::parse_virtual_path(&path);

        ai_connector::process_inpainting(
            base_url,
            &real_path_buf.to_string_lossy(),
            &source_image,
            &mask_image_dynamic,
            prompt_for_engine.to_string(),
            Some(&auth_token),
        )
        .await
        .map_err(|e| e.to_string())
        .map(|img| EngineInpaintResult {
            image: img,
            is_linear: false,
            active_kind: None,
        })?
    } else if settings.ai_provider.as_deref() == Some("ai-connector")
        && let Some(address) = settings.ai_connector_address
    {
        let base_url = format!("http://{}", address);

        let mut rgba_mask = RgbaImage::new(img_w, img_h);
        for (x, y, luma_pixel) in mask_bitmap.enumerate_pixels() {
            let intensity = luma_pixel[0];
            rgba_mask.put_pixel(x, y, Rgba([intensity, intensity, intensity, 255]));
        }
        let mask_image_dynamic = DynamicImage::ImageRgba8(rgba_mask);

        let (real_path_buf, _) = crate::file_management::parse_virtual_path(&path);

        ai_connector::process_inpainting(
            &base_url,
            &real_path_buf.to_string_lossy(),
            &source_image,
            &mask_image_dynamic,
            prompt_for_engine.to_string(),
            None,
        )
        .await
        .map_err(|e| e.to_string())
        .map(|img| EngineInpaintResult {
            image: img,
            is_linear: false,
            active_kind: None,
        })?
    } else {
        return Err(
            "No generative backend configured or connection invalid. Please check your AI settings."
                .to_string(),
        );
    };

    let mut payload = encode_patch_result_value(
        &patch_result.image,
        patch_result.is_linear,
        &composite_mask_bitmap,
    )?;
    crate::color_engine::patches::tag_raw_scale(&mut payload, raw_scales);

    if patch_result.active_kind == Some("context-replace") {
        save_debug_json(
            &app_handle,
            &debug_run_id,
            "replace-original-payload",
            &payload,
        );
        save_debug_json(
            &app_handle,
            &debug_run_id,
            "replace-protection",
            &serde_json::json!({
                "allowExpansion": !preserve_negative_refinements,
            }),
        );
        payload["replacementRunId"] = serde_json::json!(debug_run_id);
    }

    // Content-aware keeps its attempts too: Try Again runs the next seed and
    // every result stays selectable.
    if reconstruct_fill || content_aware {
        payload = attach_reconstruct_response_metadata(
            payload,
            ReconstructResponseInputs {
                current_adjustments: &previous_attempts,
                patch_id: &patch_definition.id,
                prompt: &patch_definition.prompt,
                debug_run_id: &debug_run_id,
                debug_dir: debug_dir.clone(),
                auto_hint,
                effective_prompt: prompt_for_engine.as_ref(),
                active_kind: patch_result.active_kind.unwrap_or("ai"),
            },
        );
        save_debug_json(
            &app_handle,
            &debug_run_id,
            "manifest",
            payload
                .get("reconstructManifest")
                .unwrap_or(&serde_json::Value::Null),
        );
    }

    Ok(payload.to_string())
}

/// Reuses an immutable generation. Never starts Comfy, samples a new seed, or
/// overwrites the original rendered result. Disk inputs survive app restarts.
#[tauri::command]
pub async fn reblend_replacement(
    patch_id: String,
    current_adjustments: Value,
    options: crate::replacement_blend::BlendOptions,
    app_handle: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    let options = options.validate()?;
    let pd = current_patch_data_value(&current_adjustments, &patch_id)
        .ok_or("This selection has no generated result to blend.")?;
    let run_id = pd.get("replacementRunId").or_else(||pd.get("reconstructDebugRunId"))
        .and_then(Value::as_str).filter(|s|!s.is_empty() && s.len()<160
            && s.bytes().all(|c|c.is_ascii_alphanumeric() || c==b'-'))
        .ok_or("This older result has no saved generation. Its existing blend has been left unchanged.")?.to_string();
    let dir = crate::fill_store::find_run(&app_handle, &run_id).unwrap_or_default();
    crate::fill_store::touch_run(&app_handle, &run_id);
    if !dir.join("replace-raw-output.png").is_file() {
        return Err("The saved AI output is unavailable. Your current result is unchanged; no generation was rerun.".into());
    }
    let geometry_path = if dir.join("replace-cache-geometry.json").is_file() {
        dir.join("replace-cache-geometry.json")
    } else {
        dir.join("replace-plan.json")
    };
    let plan: Value = serde_json::from_slice(&fs::read(geometry_path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let crop = plan
        .get("crop")
        .ok_or("Saved crop information is missing.")?;
    let number = |key: &str| -> Result<u32, String> {
        crop.get(key)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("Invalid saved crop {key}."))
    };
    let (x, y, w, h) = (
        number("x")?,
        number("y")?,
        number("width")?,
        number("height")?,
    );
    let original_path = dir.join("replace-original-payload.json");
    let original = if original_path.is_file() {
        serde_json::from_slice::<Value>(&fs::read(&original_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
    } else {
        serde_json::json!({"color":pd.get("color"),"mask":pd.get("mask"),"encoding":pd.get("encoding"),"rawScale":pd.get("rawScale"),"rawReach":pd.get("rawReach")})
    };
    let patch = current_adjustments
        .get("aiPatches")
        .and_then(Value::as_array)
        .and_then(|ps| {
            ps.iter()
                .find(|p| p.get("id").and_then(Value::as_str) == Some(&patch_id))
        })
        .ok_or("Selection no longer exists.")?;
    let definition: AiPatchDefinition =
        serde_json::from_value(patch.clone()).map_err(|e| e.to_string())?;
    let mut allow_expansion = !patch_has_negative_refinement(&definition);
    if let Ok(bytes) = fs::read(dir.join("replace-protection.json")) {
        let protection: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        allow_expansion &= protection
            .get("allowExpansion")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    }
    let orientation = if plan.get("fullWidth").is_some() {
        (
            plan["orientationSteps"].as_u64().unwrap_or(0) as u8,
            plan["flipHorizontal"].as_bool().unwrap_or(false),
            plan["flipVertical"].as_bool().unwrap_or(false),
        )
    } else {
        ai_fill_orientation_from_adjustments(&current_adjustments)
    };
    // Legacy successful runs saved the raw output but not the source crop.
    // Reconstruct it once, then compare with the saved model context before
    // accepting it. A changed source/orientation must not silently misalign it.
    let legacy_source = if options.improved && !dir.join("replace-source-crop.png").is_file() {
        let mut source_adjustments = current_adjustments.clone();
        if let Some(ps) = source_adjustments
            .get_mut("aiPatches")
            .and_then(Value::as_array_mut)
        {
            ps.retain(|p| p.get("id").and_then(Value::as_str) != Some(&patch_id));
        }
        let (base, raw_scales) = picture_for_tools(&state)?;
        let source = composite_patches_on_image(&base, &source_adjustments, raw_scales)
            .map_err(|e| e.to_string())?;
        let is_raw = state
            .original_image
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|l| l.is_raw)
            && matches!(
                source,
                DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
            );
        let encoded = if is_raw {
            ai_processing::gamma_encode_rgba8(&source)
        } else {
            source.to_rgba8()
        };
        Some(orient_rgba_for_engine(
            &encoded,
            orientation.0,
            orientation.1,
            orientation.2,
        ))
    } else {
        None
    };
    tauri::async_runtime::spawn_blocking(move || -> Result<String,String> {
        let decode = |key:&str| -> Result<DynamicImage,String> {
            let bytes=general_purpose::STANDARD.decode(original.get(key).and_then(Value::as_str)
                .filter(|s|!s.is_empty()).ok_or("The original patch pixels are not available.")?).map_err(|e|e.to_string())?;
            image::load_from_memory(&bytes).map_err(|e|e.to_string())
        };
        let full_mask=orient_gray_for_engine(&decode("mask")?.to_luma8(),orientation.0,orientation.1,orientation.2);
        let (fw,fh)=full_mask.dimensions();
        if w==0 || h==0 || x.checked_add(w).is_none_or(|v|v>fw) || y.checked_add(h).is_none_or(|v|v>fh)
            || plan.get("fullWidth").is_some_and(|v|v.as_u64()!=Some(fw as u64))
            || plan.get("fullHeight").is_some_and(|v|v.as_u64()!=Some(fh as u64)) {
            return Err("Saved generation geometry does not match this result. Original blend is preserved.".into());
        }
        let read_rgba=|name:&str|image::open(dir.join(name)).map(|i|i.to_rgba8()).map_err(|e|e.to_string());
        if let Some(source)=legacy_source {
            if source.dimensions()!=(fw,fh) {return Err("The open photo no longer matches the saved generation.".into());}
            let source=image::imageops::crop_imm(&source,x,y,w,h).to_image();
            let context=read_rgba("replace-context.png")?;
            let a=image::imageops::resize(&source,256,256,image::imageops::FilterType::Triangle);
            let b=image::imageops::resize(&context,256,256,image::imageops::FilterType::Triangle);
            let difference=a.pixels().zip(b.pixels()).map(|(a,b)|
                (0..3).map(|c|(a[c] as f64-b[c] as f64).abs()).sum::<f64>()).sum::<f64>()/(256.0*256.0*3.0);
            if difference>3.0 {return Err("The source or orientation changed since this older generation. Restore that photo state before blending; your saved clouds remain untouched.".into());}
            let mut geometry=plan.clone();
            geometry["fullWidth"]=serde_json::json!(fw);
            geometry["fullHeight"]=serde_json::json!(fh);
            geometry["orientationSteps"]=serde_json::json!(orientation.0);
            geometry["flipHorizontal"]=serde_json::json!(orientation.1);
            geometry["flipVertical"]=serde_json::json!(orientation.2);
            fs::write(dir.join("replace-cache-geometry.json"),serde_json::to_vec(&geometry).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
            image::imageops::crop_imm(&full_mask,x,y,w,h).to_image()
                .save(dir.join("replace-selection-crop.png")).map_err(|e|e.to_string())?;
            fs::write(dir.join("replace-protection.json"),serde_json::to_vec(&serde_json::json!({"allowExpansion":allow_expansion})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
            source.save(dir.join("replace-source-crop.png")).map_err(|e|e.to_string())?;
        }
        // Preserve the exact baseline before doing any new blend, including for
        // legacy results. Only this run's color/mask/encoding are saved here.
        if !original_path.exists() {
            fs::write(&original_path,serde_json::to_vec(&original).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        }
        let mut payload=original.clone();
        let mut can_expand=false;
        if options.improved {
            let photo=read_rgba("replace-source-crop.png")?;
            let mask=if dir.join("replace-selection-crop.png").is_file() {
                image::open(dir.join("replace-selection-crop.png")).map_err(|e|e.to_string())?.to_luma8()
            } else {image::imageops::crop_imm(&full_mask,x,y,w,h).to_image()};
            if photo.dimensions()!=(w,h) || mask.dimensions()!=(w,h) {return Err("Saved crop dimensions are invalid.".into());}
            let raw=read_rgba("replace-raw-output.png")?;
            let raw=image::imageops::resize(&raw,w,h,image::imageops::FilterType::Lanczos3);
            let sky=image::open(dir.join("replace-sky-recognition.png")).ok().map(|i|i.to_luma8())
                .filter(|s|selection_is_sky(&mask,s));
            can_expand=allow_expansion && sky.is_some();
            let (color,mask)=crate::replacement_blend::blend(&photo,&raw,&mask,sky.as_ref(),allow_expansion,options)?;
            let mut full_color=RgbaImage::new(fw,fh);
            let mut expanded_mask=GrayImage::new(fw,fh);
            image::imageops::replace(&mut full_color,&color,x as i64,y as i64);
            image::imageops::replace(&mut expanded_mask,&mask,x as i64,y as i64);
            let color=deorient_rgba_from_engine(&full_color,orientation.0,orientation.1,orientation.2);
            // Apply the same inverse transform to mask and color.
            let mask_rgba=DynamicImage::ImageLuma8(expanded_mask).to_rgba8();
            let mask=DynamicImage::ImageRgba8(deorient_rgba_from_engine(&mask_rgba,orientation.0,orientation.1,orientation.2)).to_luma8();
            payload=encode_patch_result_value(&color,original["encoding"].as_str()==Some("gamma"),&mask)?;
            // Still the light of the picture it was generated from.
            for key in ["rawScale","rawReach"] {
                if let Some(v)=original.get(key).filter(|v|!v.is_null()) {payload[key]=v.clone();}
            }
        }
        payload["replacementRunId"]=serde_json::json!(run_id);
        payload["replacementBlend"]=serde_json::json!({"options":options,"canExpand":can_expand});
        log::info!("[fill] cached replacement blend: improved={}, transition={}, appearance={} (no model run)",options.improved,options.transition,options.appearance);
        Ok(payload.to_string())
    }).await.map_err(|e|e.to_string())?
}

/// The seed for a content-aware attempt: its attempt number, so the first
/// fill of a selection is always the same and Try Again gives the next one.
fn content_aware_seed(previous_attempts: &Value, patch_id: &str) -> u64 {
    let Some(previous) = current_patch_data_value(previous_attempts, patch_id) else {
        return 1;
    };
    let attempts = previous
        .get("reconstructVariants")
        .and_then(Value::as_array)
        .map(|v| last_attempt_number(v))
        .filter(|n| *n > 0)
        .unwrap_or_else(|| {
            usize::from(
                previous
                    .get("color")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()),
            )
        });
    attempts as u64 + 1
}

/// Content-aware fill (content_aware.rs) through the same contract as the
/// other fills: display-encoded pixels in, the whole frame back with the
/// gamma flag set exactly as the LaMa and engine paths set it.
///
/// The fill runs on the stored (unturned) pixels; `orientation_steps` says
/// which stored axis is the displayed vertical, for its height prior.
async fn run_content_aware_patch(
    source_image: DynamicImage,
    mask: GrayImage,
    is_linear: bool,
    exclude_clipped: bool,
    seed: u64,
    orientation_steps: u8,
) -> Result<EngineInpaintResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let started = std::time::Instant::now();
        let encoded = if is_linear {
            ai_processing::gamma_encode_rgba8(&source_image)
        } else {
            source_image.to_rgba8()
        };
        drop(source_image);
        let filled = crate::content_aware::fill(
            &encoded,
            &mask,
            &crate::content_aware::Options {
                seed,
                exclude_clipped,
                orientation_steps,
            },
        )?;
        log::info!(
            "[fill] content-aware: seed {seed}, clipped sources {}, {:.2}s",
            if exclude_clipped {
                "excluded"
            } else {
                "allowed"
            },
            started.elapsed().as_secs_f32()
        );
        Ok(EngineInpaintResult {
            image: filled,
            is_linear,
            active_kind: Some("content-aware"),
        })
    })
    .await
    .map_err(|e| format!("Content-aware fill failed: {e}"))?
}

/// Encodes a full-size result image + mask into the aiPatches payload the
/// frontend stores in the sidecar (PNG, not JPEG: deep-shadow fills live at
/// pixel values 0-5 where JPEG block noise becomes banding under exposure
/// boosts; the patch is mostly black, so PNG stays small).
fn encode_patch_result_value(
    patch_rgba: &RgbaImage,
    patch_is_gamma: bool,
    mask_bitmap: &GrayImage,
) -> Result<Value, String> {
    let (patch_w, patch_h) = patch_rgba.dimensions();
    let scaled_mask_bitmap = image::imageops::resize(
        mask_bitmap,
        patch_w,
        patch_h,
        image::imageops::FilterType::Lanczos3,
    );
    let mut color_image = RgbImage::new(patch_w, patch_h);
    for ((out, patch_pixel), m) in color_image
        .pixels_mut()
        .zip(patch_rgba.pixels())
        .zip(scaled_mask_bitmap.pixels())
    {
        if m[0] > 0 {
            *out = Rgb([patch_pixel[0], patch_pixel[1], patch_pixel[2]]);
        }
    }
    patch_value(
        color_image.as_raw(),
        image::ExtendedColorType::Rgb8,
        patch_is_gamma,
        &scaled_mask_bitmap,
    )
}

/// A heal's or clone's result as a patch. A RAW's is kept in sixteen bits
/// (fourteen of them: the last two are noise that would not compress), so
/// its shadows are as fine as the photo's; anything else in the eight it
/// came in.
fn encode_repair_value(
    repaired: &crate::heal_engine::Deep,
    is_raw: bool,
    mask: &GrayImage,
) -> Result<Value, String> {
    use rayon::prelude::*;
    let covered = |i: usize| mask.as_raw()[i / 3] > 0;
    if is_raw {
        let codes: Vec<u8> = repaired
            .as_raw()
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i, v)| {
                let v = if covered(i) {
                    v.saturating_add(2) & !3
                } else {
                    0
                };
                v.to_ne_bytes()
            })
            .collect();
        return patch_value(&codes, image::ExtendedColorType::Rgb16, true, mask);
    }
    let codes: Vec<u8> = repaired
        .as_raw()
        .par_iter()
        .enumerate()
        .map(|(i, v)| {
            if covered(i) {
                ((*v as u32 + 128) / 257) as u8
            } else {
                0
            }
        })
        .collect();
    patch_value(&codes, image::ExtendedColorType::Rgb8, false, mask)
}

/// The patch stored in the edit: its colour (`color`, stored as `kind`) and
/// its mask, both the mask's size.
fn patch_value(
    color: &[u8],
    kind: image::ExtendedColorType,
    patch_is_gamma: bool,
    mask_image: &GrayImage,
) -> Result<Value, String> {
    let (patch_w, patch_h) = mask_image.dimensions();
    // Full frame, black outside the mask (which the blend never reads), and
    // compressed properly. The fast PNG settings stored two real fills'
    // colour at 1.5 and 2.97 MB and their masks at 280 and 188 KB; these
    // store the same pixels in 1.06 and 2.74 MB, 122 and 83 KB, for a
    // quarter to half a second once per fill or re-blend.
    let compact_png = |raw: &[u8], color: image::ExtendedColorType| -> Result<Vec<u8>, String> {
        use image::ImageEncoder;
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new_with_quality(
            &mut out,
            image::codecs::png::CompressionType::Default,
            image::codecs::png::FilterType::Adaptive,
        )
        .write_image(raw, patch_w, patch_h, color)
        .map_err(|e| e.to_string())?;
        Ok(out)
    };
    let color_base64 = general_purpose::STANDARD.encode(compact_png(color, kind)?);
    let mask_base64 = general_purpose::STANDARD.encode(compact_png(
        mask_image.as_raw(),
        image::ExtendedColorType::L8,
    )?);

    Ok(serde_json::json!({
        "color": color_base64,
        "mask": mask_base64,
        "encoding": if patch_is_gamma { "gamma" } else { "linear" },
    }))
}

fn current_patch_data_value<'a>(
    current_adjustments: &'a Value,
    patch_id: &str,
) -> Option<&'a Value> {
    current_adjustments
        .get("aiPatches")
        .and_then(Value::as_array)?
        .iter()
        .find(|p| p.get("id").and_then(Value::as_str) == Some(patch_id))?
        .get("patchData")
}

fn reconstruct_variant_from_payload(
    id: String,
    label: String,
    kind: &str,
    payload: &Value,
    prompt: &str,
    debug_run_id: &str,
    debug_dir: Option<&str>,
) -> Value {
    serde_json::json!({
        "id": id,
        "label": label,
        "kind": kind,
        "color": payload.get("color").and_then(Value::as_str).unwrap_or_default(),
        "mask": payload.get("mask").and_then(Value::as_str).unwrap_or_default(),
        "encoding": payload.get("encoding").and_then(Value::as_str).unwrap_or("gamma"),
        "rawScale": payload.get("rawScale"),
        "rawReach": payload.get("rawReach"),
        "prompt": prompt,
        "debugRunId": debug_run_id,
        "debugDir": debug_dir,
        "createdAt": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0),
    })
}

struct ReconstructResponseInputs<'a> {
    current_adjustments: &'a Value,
    patch_id: &'a str,
    prompt: &'a str,
    debug_run_id: &'a str,
    debug_dir: Option<String>,
    auto_hint: ReconstructAutoHint,
    effective_prompt: &'a str,
    active_kind: &'static str,
}

/// Attempts a selection keeps (Try Again); older ones are dropped.
const MAX_FILL_ATTEMPTS: usize = 8;

/// The highest `attempt-N` among a selection's attempts (0 when none), so
/// numbering and seeds keep counting up after old attempts are dropped.
fn last_attempt_number(variants: &[Value]) -> usize {
    variants
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str))
        .filter_map(|id| id.strip_prefix("attempt-"))
        .filter_map(|n| n.parse::<usize>().ok())
        .max()
        .unwrap_or(0)
}

fn attach_reconstruct_response_metadata(
    mut active_payload: Value,
    inputs: ReconstructResponseInputs<'_>,
) -> Value {
    let previous_patch_data = current_patch_data_value(inputs.current_adjustments, inputs.patch_id);
    let mut variants = previous_patch_data
        .and_then(|pd| pd.get("reconstructVariants"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if variants.is_empty()
        && let Some(previous) = previous_patch_data
        && previous
            .get("color")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    {
        variants.push(reconstruct_variant_from_payload(
            "attempt-1".to_string(),
            "Attempt 1".to_string(),
            previous
                .get("reconstructActiveKind")
                .and_then(Value::as_str)
                .unwrap_or("ai"),
            previous,
            previous
                .get("reconstructPrompt")
                .and_then(Value::as_str)
                .unwrap_or(inputs.prompt),
            previous
                .get("reconstructDebugRunId")
                .and_then(Value::as_str)
                .unwrap_or(""),
            previous.get("reconstructDebugDir").and_then(Value::as_str),
        ));
    }

    let attempt_index = last_attempt_number(&variants) + 1;
    let active_id = format!("attempt-{attempt_index}");
    variants.push(reconstruct_variant_from_payload(
        active_id.clone(),
        format!("Attempt {attempt_index}"),
        inputs.active_kind,
        &active_payload,
        inputs.prompt,
        inputs.debug_run_id,
        inputs.debug_dir.as_deref(),
    ));
    // Each attempt is a full-frame picture in the sidecar; keep the newest.
    if variants.len() > MAX_FILL_ATTEMPTS {
        variants.drain(..variants.len() - MAX_FILL_ATTEMPTS);
    }

    let manifest = serde_json::json!({
        "patchId": inputs.patch_id,
        "activeVariantId": active_id,
        "activeKind": inputs.active_kind,
        "debugRunId": inputs.debug_run_id,
        "debugDir": inputs.debug_dir,
        "prompt": inputs.prompt,
        "effectivePrompt": inputs.effective_prompt,
        "autoHint": format!("{:?}", inputs.auto_hint),
        "variantCount": variants.len(),
    });

    active_payload["reconstructVariants"] = Value::Array(variants);
    active_payload["reconstructActiveVariantId"] = Value::String(active_id);
    active_payload["reconstructActiveKind"] = Value::String(inputs.active_kind.to_string());
    active_payload["reconstructPrompt"] = Value::String(inputs.prompt.to_string());
    active_payload["reconstructEffectivePrompt"] =
        Value::String(inputs.effective_prompt.to_string());
    active_payload["reconstructAutoHint"] = Value::String(format!("{:?}", inputs.auto_hint));
    active_payload["reconstructDebugRunId"] = Value::String(inputs.debug_run_id.to_string());
    active_payload["reconstructDebugDir"] =
        inputs.debug_dir.map(Value::String).unwrap_or(Value::Null);
    active_payload["reconstructManifest"] = manifest;

    active_payload
}

/// Spot enhancement: runs the selected enhancement model (deblur / restore /
/// upscale-as-sharpen) on a crop around the brushed region only, and
/// feather-composites the result back — same patch contract as removal.
#[allow(clippy::too_many_arguments)]
async fn run_spot_enhance_patch(
    source_image: &DynamicImage,
    raw_scales: Option<crate::color_engine::patches::RawScales>,
    mask: &GrayImage,
    task_type: crate::model_registry::TaskType,
    task_key: &str,
    strength: f32,
    texture: f32,
    grain: f32,
    patch_id: &str,
    app_handle: &tauri::AppHandle,
    state: &tauri::State<'_, AppState>,
) -> Result<(RgbaImage, bool), String> {
    // Linear-source detection must come from the SOURCE, not the pixel
    // format: compositing patches returns float pixels even for JPEGs,
    // and gamma-encoding an already-display-encoded JPEG double-brightens
    // the canvas the model is conditioned on (measured: canvas mean 0.74
    // vs 0.46 true) — the model then paints matching blown-out wash.
    let is_linear = state
        .original_image
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|l| l.is_raw)
        && matches!(
            source_image,
            DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
        );
    let (w, h) = source_image.dimensions();

    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    for (x, y, p) in mask.enumerate_pixels() {
        if p[0] > 0 {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    // Enhancement needs less surrounding context than generative fill, but
    // fixed-size models (NAFNet's 512 tiles) want a reasonable crop.
    let pad_x = 96.max(((max_x - min_x + 1) as f32 * 0.75) as u32);
    let pad_y = 96.max(((max_y - min_y + 1) as f32 * 0.75) as u32);
    let x0 = min_x.saturating_sub(pad_x);
    let y0 = min_y.saturating_sub(pad_y);
    let x1 = (max_x + pad_x).min(w.saturating_sub(1));
    let y1 = (max_y + pad_y).min(h.saturating_sub(1));
    let (crop_w, crop_h) = (x1 - x0 + 1, y1 - y0 + 1);

    let mut encoded_full = if is_linear {
        ai_processing::gamma_encode_rgba8(source_image)
    } else {
        source_image.to_rgba8()
    };
    let crop_img = image::imageops::crop_imm(&encoded_full, x0, y0, crop_w, crop_h).to_image();
    let crop_mask = image::imageops::crop_imm(mask, x0, y0, crop_w, crop_h).to_image();

    let (registry, model) = crate::model_registry::resolve_and_prepare(
        app_handle,
        &state.model_registry,
        task_type,
        task_key,
        |_| true,
    )
    .await
    .map_err(|e| e.to_string())?;

    let is_engine = model.manifest.params.get("engine").and_then(|v| v.as_str()) == Some("comfy");

    // f32 [0,1] working copy of the crop for the model + blend.
    let crop_f32: image::Rgb32FImage = DynamicImage::ImageRgba8(crop_img.clone()).to_rgb32f();

    let enhanced_f32: image::Rgb32FImage = if is_engine {
        let model_file = std::path::Path::new(&model.manifest.file_path)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "Invalid engine model path".to_string())?
            .to_string();
        // 2x-and-back through the engine sharpens real detail; align dims
        // to what the engine tolerates.
        let target = (crop_w.min(crop_h) * 2).clamp(256, 1024);
        let aligned = crate::enhancement::align_for_engine(&crop_f32, target, target);
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgb32F(aligned)
            .to_rgb8()
            .write_to(&mut buf, ImageFormat::Png)
            .map_err(|e| e.to_string())?;
        let result_png = crate::comfy_engine::run_seedvr2(
            app_handle,
            state,
            &model_file,
            buf.into_inner(),
            target,
            42,
            |_| {},
        )
        .await
        .map_err(|e| e.to_string())?;
        let out = image::load_from_memory(&result_png)
            .map_err(|e| e.to_string())?
            .to_rgb32f();
        image::imageops::resize(&out, crop_w, crop_h, image::imageops::FilterType::Lanczos3)
    } else {
        let session = registry
            .get_session(&model.manifest.id, None)
            .map_err(|e| e.to_string())?;
        let params = crate::enhancement::model_params(&model);
        let raw = tokio::task::spawn_blocking(move || {
            let out = if params.single_pass {
                crate::enhancement::run_single_pass_enhancement(
                    &crop_f32,
                    &session,
                    params.scale,
                    params.pad_multiple,
                )
                .map_err(|e| e.to_string())
            } else {
                crate::enhancement::run_tiled_enhancement(
                    &crop_f32,
                    &session,
                    params.scale,
                    params.tile_size,
                    params.tile_overlap,
                    params.fixed_size,
                    |_, _| {},
                )
                .map_err(|e| e.to_string())
            };
            registry.unload(&model.manifest.id);
            out
        })
        .await
        .map_err(|e| e.to_string())??;
        // Deliver at 1x: an upscaler resized back acts as a pure sharpener.
        image::imageops::resize(&raw, crop_w, crop_h, image::imageops::FilterType::Lanczos3)
    };

    // The full strength/texture/grain blend (same engine as the enhance
    // dialog), then feathered composite of only the brushed pixels.
    let original_f32: image::Rgb32FImage = DynamicImage::ImageRgba8(crop_img).to_rgb32f();
    let pristine = encoded_full.clone();
    let result = composite_spot_blend(
        &mut encoded_full,
        &enhanced_f32,
        &original_f32,
        &crop_mask,
        (x0, y0),
        strength,
        texture,
        grain,
    );

    // Cache the raw region so strength/texture/grain stay editable after
    // rendering — a re-blend, not a model re-run.
    *state.spot_raw.lock().unwrap() = Some(crate::app_state::SpotRaw {
        patch_id: patch_id.to_string(),
        raw: enhanced_f32,
        original: original_f32,
        encoded_full: pristine,
        crop_mask,
        crop_origin: (x0, y0),
        full_mask: mask.clone(),
        is_linear,
        raw_scales,
    });

    Ok((result, is_linear))
}

/// The open photo as the retouch tools work on it: a RAW's furthest colours
/// drawn in to where they can be held.
fn picture_for_tools(
    state: &tauri::State<AppState>,
) -> Result<
    (
        DynamicImage,
        Option<crate::color_engine::patches::RawScales>,
    ),
    String,
> {
    let (mut picture, mut scales) = get_full_image_for_processing(state)?;
    crate::color_engine::patches::draw_in(&mut picture, &mut scales);
    Ok((picture, scales))
}

/// Blends the spot region at the given settings and composites it into a
/// copy of `encoded_full`, feathered to the brushed pixels only.
#[allow(clippy::too_many_arguments)]
fn composite_spot_blend(
    encoded_full: &mut RgbaImage,
    enhanced_f32: &image::Rgb32FImage,
    original_f32: &image::Rgb32FImage,
    crop_mask: &GrayImage,
    origin: (u32, u32),
    strength: f32,
    texture: f32,
    grain: f32,
) -> RgbaImage {
    let (crop_w, crop_h) = enhanced_f32.dimensions();
    let blended = crate::enhancement::blend_result(
        enhanced_f32,
        original_f32,
        crop_w,
        crop_h,
        strength,
        texture,
        grain,
    );
    let feather = ((crop_w.max(crop_h) as f32) / 100.0).clamp(3.0, 12.0);
    let soft_mask = image::imageops::blur(crop_mask, feather);
    for y in 0..crop_h {
        for x in 0..crop_w {
            let m = soft_mask.get_pixel(x, y)[0];
            if m > 0 {
                let alpha = m as f32 / 255.0;
                let b = blended.get_pixel(x, y);
                let o = original_f32.get_pixel(x, y);
                let dst = encoded_full.get_pixel_mut(origin.0 + x, origin.1 + y);
                for c in 0..3 {
                    let v = b[c] * alpha + o[c] * (1.0 - alpha);
                    dst[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
    }
    encoded_full.clone()
}

/// Re-blends the last spot enhance at new settings from the cached raw
/// region — instant, no model run. Returns the same patch payload as
/// `invoke_spot_enhance_with_mask_def`.
#[tauri::command]
pub async fn respot_enhance(
    patch_id: String,
    strength: Option<f32>,
    texture: Option<f32>,
    grain: Option<f32>,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    let spot_handle = state.spot_raw.clone();
    tokio::task::spawn_blocking(move || {
        let guard = spot_handle.lock().unwrap();
        let Some(cache) = guard.as_ref().filter(|c| c.patch_id == patch_id) else {
            return Err(
                "This edit's raw result is no longer cached — run Enhance again.".to_string(),
            );
        };
        log::info!("[spot] re-blend patch {} from cache", patch_id);
        let mut base = cache.encoded_full.clone();
        let result = composite_spot_blend(
            &mut base,
            &cache.raw,
            &cache.original,
            &cache.crop_mask,
            cache.crop_origin,
            strength.unwrap_or(0.7),
            texture.unwrap_or(0.0),
            grain.unwrap_or(0.0),
        );
        let mut patch = encode_patch_result_value(&result, cache.is_linear, &cache.full_mask)?;
        crate::color_engine::patches::tag_raw_scale(&mut patch, cache.raw_scales);
        Ok(patch.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn invoke_spot_enhance_with_mask_def(
    path: String,
    patch_definition: AiPatchDefinition,
    current_adjustments: Value,
    task: String,
    strength: Option<f32>,
    texture: Option<f32>,
    grain: Option<f32>,
    app_handle: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    ensure_photo_loaded(&state, &path, "enhance")?;
    log::info!(
        "[spot] enhance requested: task={} strength={:?} texture={:?} grain={:?} patch={}",
        task,
        strength,
        texture,
        grain,
        patch_definition.id
    );
    let task_type = match crate::model_registry::TaskType::parse(&task) {
        Some(
            t @ (crate::model_registry::TaskType::Upscale
            | crate::model_registry::TaskType::Deblur
            | crate::model_registry::TaskType::Restore),
        ) => t,
        _ => return Err(format!("'{}' is not an enhancement task", task)),
    };

    let mut source_image_adjustments = current_adjustments.clone();
    if let Some(patches) = source_image_adjustments
        .get_mut("aiPatches")
        .and_then(|v| v.as_array_mut())
    {
        patches.retain(|p| p.get("id").and_then(|id| id.as_str()) != Some(&patch_definition.id));
    }

    let (base_image, mut raw_scales) = picture_for_tools(&state)?;
    // Checked again: a photo opened during that read may have supplied it.
    ensure_photo_loaded(&state, &path, "enhance")?;
    let mut source_image =
        composite_patches_on_image(&base_image, &source_image_adjustments, raw_scales)
            .map_err(|e| format!("Failed to prepare source image: {}", e))?;

    let (img_w, img_h) = source_image.dimensions();
    // The same mapping as the fill and clone paths: detector masks are
    // already in original space, brush strokes are in display space. Left
    // unmapped, Enhance on a rotated or flipped photo worked on the mirror
    // image of what was painted.
    let mut sub_masks = patch_definition.sub_masks.clone();
    neutralize_display_orientation(&mut sub_masks, (img_w, img_h));
    if map_strokes_to_image_space(&mut sub_masks, img_w, img_h, &current_adjustments) {
        log::info!("[spot] mapped brush strokes from display space");
    }
    let mask_def_for_generation = MaskDefinition {
        id: patch_definition.id.clone(),
        name: patch_definition.name.clone(),
        visible: patch_definition.visible,
        invert: patch_definition.invert,
        opacity: 100.0,
        grow: 0.0,
        feather: 0.0,
        adjustments: serde_json::Value::Null,
        sub_masks,
    };

    let warped_image = picture_for_fill(
        &state,
        &path,
        &current_adjustments,
        &mask_def_for_generation,
    );

    let mask_bitmap = generate_mask_bitmap(
        &mask_def_for_generation,
        img_w,
        img_h,
        1.0,
        (0.0, 0.0),
        warped_image.as_deref(),
    )
    .ok_or("Failed to generate mask bitmap for spot enhance")?;

    let mask_dynamic = DynamicImage::ImageLuma8(mask_bitmap);
    let unwarped_dynamic =
        apply_unwarp_geometry(Cow::Borrowed(&mask_dynamic), &current_adjustments).into_owned();
    let mask_bitmap = unwarped_dynamic.to_luma8();

    if mask_bitmap.pixels().filter(|p| p[0] > 0).count() == 0 {
        return Err(
            "The selection is empty — brush over the area to enhance, then try again.".to_string(),
        );
    }

    crate::color_engine::patches::scale_to_area(&mut source_image, &mut raw_scales, &mask_bitmap);
    let (patch_rgba, patch_is_gamma) = run_spot_enhance_patch(
        &source_image,
        raw_scales,
        &mask_bitmap,
        task_type,
        &task,
        strength.unwrap_or(0.7),
        texture.unwrap_or(0.0),
        grain.unwrap_or(0.0),
        &patch_definition.id,
        &app_handle,
        &state,
    )
    .await
    .inspect_err(|e| log::error!("[spot] enhance FAILED: {}", e))?;

    let mut patch = encode_patch_result_value(&patch_rgba, patch_is_gamma, &mask_bitmap)?;
    crate::color_engine::patches::tag_raw_scale(&mut patch, raw_scales);
    Ok(patch.to_string())
}

#[cfg(test)]
mod fill_component_tests {
    use super::*;

    /// Scattered selections must decompose into separate blobs — one box
    /// around everything is exactly the failure mode that made color-key
    /// fills repaint the whole photo.
    #[test]
    fn scattered_mask_splits_into_components() {
        let mut mask = GrayImage::new(400, 300);
        // Big blob: 120x80 at (20,20). Speck: 6x6 at (350,250).
        for y in 20..100 {
            for x in 20..140 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        for y in 250..256 {
            for x in 350..356 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let (labels, comps) = mask_components(&mask, 127);
        assert_eq!(comps.len(), 2, "two disjoint blobs expected");
        let big = comps.iter().max_by_key(|c| c.area).unwrap();
        let small = comps.iter().min_by_key(|c| c.area).unwrap();
        assert_eq!(
            (big.min_x, big.min_y, big.max_x, big.max_y),
            (20, 20, 139, 99)
        );
        assert_eq!(big.area, 120 * 80);
        assert!(big.span() > 96, "big blob goes to diffusion");
        assert!(small.span() <= 96, "speck goes to the LaMa spot path");
        // The solid big blob passes the density gate; lace must not.
        let bbox = (big.max_x - big.min_x + 1) * (big.max_y - big.min_y + 1);
        assert!(big.area as f32 / bbox as f32 >= 0.35, "solid blob is dense");
        // Labels separate the blobs.
        assert_ne!(labels[25 * 400 + 25], labels[252 * 400 + 352]);
        assert_eq!(labels[0], 0, "background unlabeled");
    }

    /// A big-but-lacy blob (scattered speckle bridged into one component)
    /// must fail the solidity gate — diffusion repaints lace as blotches;
    /// only solid object-like regions earn a diffusion patch.
    #[test]
    fn lacy_blob_fails_the_density_gate() {
        let mut mask = GrayImage::new(400, 400);
        // Sparse 4px dots on a 16px grid across a 300x300 area, connected
        // by thin 1px bridges so they form ONE component.
        for gy in 0..19 {
            for gx in 0..19 {
                let (bx, by) = (20 + gx * 15, 20 + gy * 15);
                for y in by..by + 4 {
                    for x in bx..bx + 4 {
                        mask.put_pixel(x, y, image::Luma([255]));
                    }
                }
                // bridge to the right neighbor
                if gx < 18 {
                    for x in bx + 4..bx + 15 {
                        mask.put_pixel(x, by + 1, image::Luma([255]));
                    }
                }
                if gy < 18 && gx == 0 {
                    for y in by + 4..by + 15 {
                        mask.put_pixel(bx + 1, y, image::Luma([255]));
                    }
                }
            }
        }
        let (_, comps) = mask_components(&mask, 127);
        assert_eq!(comps.len(), 1, "bridged lace is one component");
        let c = &comps[0];
        assert!(c.span() > 96, "it is large");
        let bbox = (c.max_x - c.min_x + 1) * (c.max_y - c.min_y + 1);
        assert!(
            (c.area as f32 / bbox as f32) < 0.35,
            "lace density {:.2} must fail the solidity gate",
            c.area as f32 / bbox as f32
        );
        assert!(
            !component_goes_to_diffusion(c, false, false),
            "ordinary repair keeps lacy masks on the texture-fill path"
        );
        assert!(
            component_goes_to_diffusion(c, false, true),
            "Reconstruct must keep lacy clipped masks on the prompt-conditioned engine path"
        );
        assert!(
            !component_goes_to_diffusion(c, true, true),
            "explicit fast mode remains LaMa-only"
        );
    }

    #[test]
    fn reconstruct_consolidation_merges_lacy_clipped_masks() {
        let mut mask = GrayImage::new(200, 200);
        for gy in 0..10 {
            for gx in 0..10 {
                let (bx, by) = (50 + gx * 10, 50 + gy * 10);
                for y in by..by + 3 {
                    for x in bx..bx + 3 {
                        mask.put_pixel(x, y, image::Luma([255]));
                    }
                }
            }
        }

        let (_, before) = mask_components(&mask, 127);
        consolidate_reconstruct_mask(&mut mask, false);
        let (_, after) = mask_components(&mask, 127);

        assert!(
            after.len() < before.len(),
            "solidify should merge clipped speckle into fewer regions"
        );
        assert!(
            mask.get_pixel(55, 55)[0] > 127,
            "inter-dot gap should be selected after Reconstruct consolidation"
        );
    }

    #[test]
    fn reconstruct_consolidation_preserves_negative_refinements_when_requested() {
        let mut mask = GrayImage::new(120, 120);
        for gy in 0..8 {
            for gx in 0..8 {
                let (bx, by) = (20 + gx * 10, 20 + gy * 10);
                for y in by..by + 3 {
                    for x in bx..bx + 3 {
                        mask.put_pixel(x, y, image::Luma([255]));
                    }
                }
            }
        }

        let before = mask.clone();
        consolidate_reconstruct_mask(&mut mask, true);
        assert_eq!(
            mask.as_raw(),
            before.as_raw(),
            "backend consolidation should not override eraser/subtractive refinements"
        );
    }

    #[test]
    fn reconstruct_materialization_turns_confidence_into_opacity() {
        let mut mask = GrayImage::new(8, 1);
        mask.put_pixel(0, 0, image::Luma([0]));
        mask.put_pixel(1, 0, image::Luma([1]));
        mask.put_pixel(2, 0, image::Luma([32]));
        mask.put_pixel(3, 0, image::Luma([127]));
        mask.put_pixel(4, 0, image::Luma([128]));

        let (selected, strong) = materialize_reconstruct_mask(&mut mask);

        assert_eq!(selected, 4);
        assert_eq!(strong, 4);
        assert_eq!(mask.get_pixel(0, 0)[0], 0);
        for x in 1..=4 {
            assert_eq!(
                mask.get_pixel(x, 0)[0],
                255,
                "selected confidence pixel {x} should become full opacity"
            );
        }
    }

    #[test]
    fn reconstruct_routing_keeps_components_independent() {
        let large = MaskComponent {
            id: 1,
            min_x: 100,
            min_y: 100,
            max_x: 260,
            max_y: 220,
            area: 12_000,
        };
        let nearby_small = MaskComponent {
            id: 2,
            min_x: 310,
            min_y: 145,
            max_x: 322,
            max_y: 157,
            area: 40,
        };

        assert!(component_goes_to_diffusion(&large, false, true));
        assert!(
            !component_goes_to_diffusion(&nearby_small, false, true),
            "tiny cleanup specks should stay fast instead of being merged into the large prompt path"
        );
    }

    #[test]
    fn large_flux_reconstruct_skips_flat_prompt_seed() {
        assert!(!should_seed_reconstruct_engine_canvas(
            480,
            ReconstructStrategy::HighlightSky,
            crate::comfy_engine::FillKind::Flux
        ));
        assert!(should_seed_reconstruct_engine_canvas(
            64,
            ReconstructStrategy::HighlightSky,
            crate::comfy_engine::FillKind::Flux
        ));
        assert!(should_seed_reconstruct_engine_canvas(
            480,
            ReconstructStrategy::GenericContext,
            crate::comfy_engine::FillKind::Flux
        ));
    }

    #[test]
    fn reconstruct_composite_mask_expands_and_softens_edges() {
        let mut mask = GrayImage::new(80, 80);
        for y in 30..50 {
            for x in 30..50 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let blend = reconstruct_composite_mask(&mask, false);
        let original_selected = mask.pixels().filter(|p| p[0] > 0).count();
        let blend_selected = blend.pixels().filter(|p| p[0] > 0).count();
        let blend_strong = blend.pixels().filter(|p| p[0] > 127).count();

        assert!(
            blend_selected > original_selected,
            "composite mask should use the generated seam outside the clipped core"
        );
        assert!(
            blend_selected > blend_strong,
            "composite mask should include a soft edge, not only full-opacity pixels"
        );
    }

    // `empty_reconstruct_uses_internal_prompt` lived here and asserted that an
    // empty Reconstruct prompt got an invented one ("cloud detail", "seamlessly
    // continue"). That behaviour is retired: the invented prompt asked for
    // "pale sky ... subtle atmospheric haze ... match the existing exposure",
    // every one of which a white wash satisfies, and its negative clauses were
    // inert at cfg 1.0. An empty prompt now means promptless repair.

    #[test]
    fn reconstruct_auto_hint_detects_large_upper_highlight_as_sky() {
        let mut img = RgbaImage::from_pixel(200, 120, Rgba([180, 205, 215, 255]));
        let mut mask = GrayImage::new(200, 120);
        for y in 18..70 {
            for x in 48..152 {
                img.put_pixel(x, y, Rgba([252, 252, 250, 255]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        assert_eq!(
            infer_reconstruct_auto_hint_rgba(&img, &mask),
            ReconstructAutoHint::HighlightSky
        );
    }

    #[test]
    fn promptless_reconstruct_gets_blend_tone_matching() {
        assert!(reconstruct_tone_strength(true, true) > 0.0);
        assert_eq!(reconstruct_tone_strength(true, false), 0.0);
        assert_eq!(reconstruct_tone_strength(false, false), 0.15);
    }

    #[test]
    fn reconstruct_prefill_scrubs_clipped_conditioning_pixels() {
        let mut crop = RgbaImage::from_pixel(48, 48, Rgba([150, 190, 210, 255]));
        let mut mask = GrayImage::new(48, 48);
        for y in 16..32 {
            for x in 16..32 {
                crop.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let changed = prefill_reconstruct_conditioning(&mut crop, &mask);
        let center = crop.get_pixel(24, 24);

        assert_eq!(changed, 16 * 16);
        assert!(
            center[0] < 220 && center[1] < 230 && center[2] < 240,
            "center should be scrubbed from clipped white into surrounding context, got {:?}",
            center
        );
    }

    #[test]
    fn reconstruct_engine_seed_honors_blue_sky_prompt() {
        let mut crop = RgbaImage::from_pixel(64, 64, Rgba([230, 230, 220, 255]));
        let mut mask = GrayImage::new(64, 64);
        for y in 18..46 {
            for x in 18..46 {
                crop.put_pixel(x, y, Rgba([250, 250, 250, 255]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let changed = seed_reconstruct_engine_canvas(&mut crop, &mask, "blue sky");
        let center = crop.get_pixel(32, 32);

        assert_eq!(changed, 28 * 28);
        assert!(
            center[2] > center[0] + 45 && center[1] > center[0] + 25,
            "blue sky prompt should seed the engine canvas blue before Flux sees it, got {:?}",
            center
        );
    }

    #[test]
    fn reconstruct_collapse_guard_rejects_flat_gray_large_fill() {
        let (w, h) = (96u32, 96u32);
        let filled = RgbaImage::from_pixel(w, h, Rgba([186, 187, 184, 255]));
        let mask = GrayImage::from_pixel(w, h, image::Luma([255]));

        assert!(
            reconstruct_output_looks_collapsed(&filled, &mask, ""),
            "large flat gray reconstruct output should be treated as collapsed"
        );
    }

    #[test]
    fn reconstruct_collapse_guard_rejects_blue_sky_prompt_that_returns_gray() {
        let (w, h) = (96u32, 96u32);
        let filled = RgbaImage::from_pixel(w, h, Rgba([170, 176, 181, 255]));
        let mask = GrayImage::from_pixel(w, h, image::Luma([255]));

        assert!(
            reconstruct_output_looks_collapsed(&filled, &mask, "blue sky"),
            "blue sky prompt should not accept a neutral gray fill"
        );
    }

    #[test]
    fn reconstruct_collapse_guard_keeps_colored_textured_fill() {
        let (w, h) = (96u32, 96u32);
        let mut filled = RgbaImage::new(w, h);
        let mask = GrayImage::from_pixel(w, h, image::Luma([255]));
        for y in 0..h {
            for x in 0..w {
                let v = ((x + y) % 21) as u8;
                filled.put_pixel(x, y, Rgba([90 + v, 155 + v, 218 + v, 255]));
            }
        }

        assert!(
            !reconstruct_output_looks_collapsed(&filled, &mask, "blue sky"),
            "colored, varied sky-like output should be accepted"
        );
    }

    #[test]
    fn reconstruct_fallback_renderer_adds_subtle_sky_variation() {
        let (w, h) = (160u32, 120u32);
        let mut seeded = RgbaImage::from_pixel(w, h, Rgba([190, 208, 216, 255]));
        let mut mask = GrayImage::new(w, h);
        for y in 24..96 {
            for x in 32..128 {
                seeded.put_pixel(x, y, Rgba([190, 208, 216, 255]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let rendered = render_reconstruct_fallback_crop(
            &seeded,
            &mask,
            "bright backlit cloud detail and pale sky",
            ReconstructStrategy::HighlightSky,
        );
        let stats = reconstruct_region_stats(&rendered, &mask).unwrap();

        assert!(
            stats.luma_std > 2.5,
            "fallback should add subtle haze/cloud variation, got luma std {:.2}",
            stats.luma_std
        );
        assert!(
            stats.blue_minus_red() > 14.0,
            "fallback should remain sky-like, got b-r {:.2}",
            stats.blue_minus_red()
        );
    }

    #[test]
    fn reconstruct_fallback_carries_surrounding_sky_texture_into_mask() {
        let (w, h) = (192u32, 144u32);
        let mut seeded = RgbaImage::new(w, h);
        let mut mask = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let wave = (((x as f32 / 13.0).sin() + (y as f32 / 17.0).cos()) * 9.0) as i16;
                let cloud_band = if (y > 28 && y < 50) || (x > 142 && y > 82) {
                    24
                } else {
                    0
                };
                let base = 184i16 + (y as i16 / 8) + wave + cloud_band;
                seeded.put_pixel(
                    x,
                    y,
                    Rgba([
                        base.clamp(0, 255) as u8,
                        (base + 18).clamp(0, 255) as u8,
                        (base + 30).clamp(0, 255) as u8,
                        255,
                    ]),
                );
            }
        }
        for y in 36..116 {
            for x in 42..150 {
                seeded.put_pixel(x, y, Rgba([232, 233, 230, 255]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let rendered =
            render_reconstruct_fallback_crop(&seeded, &mask, "", ReconstructStrategy::HighlightSky);
        let stats = reconstruct_region_stats(&rendered, &mask).unwrap();
        let mut upper = 0.0f64;
        let mut lower = 0.0f64;
        let mut upper_count = 0.0f64;
        let mut lower_count = 0.0f64;
        for y in 48..104 {
            for x in 62..130 {
                let p = rendered.get_pixel(x, y);
                let luma = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                if y < 76 {
                    upper += luma;
                    upper_count += 1.0;
                } else {
                    lower += luma;
                    lower_count += 1.0;
                }
            }
        }

        assert!(
            stats.luma_std > 3.6,
            "texture-guided fallback should stay meaningfully above a flat tone, got luma std {:.2}",
            stats.luma_std
        );
        assert!(
            ((upper / upper_count) - (lower / lower_count)).abs() > 2.0,
            "surrounding tonal structure should carry through the interior"
        );
    }

    #[test]
    fn reconstruct_response_metadata_appends_attempt_without_losing_previous() {
        let current = serde_json::json!({
            "aiPatches": [{
                "id": "patch-a",
                "patchData": {
                    "color": "old-color",
                    "mask": "old-mask",
                    "encoding": "gamma"
                }
            }]
        });
        let active = serde_json::json!({
            "color": "new-color",
            "mask": "new-mask",
            "encoding": "gamma"
        });
        let payload = attach_reconstruct_response_metadata(
            active,
            ReconstructResponseInputs {
                current_adjustments: &current,
                patch_id: "patch-a",
                prompt: "",
                debug_run_id: "patch-a-1",
                debug_dir: Some("/tmp/debug".to_string()),
                auto_hint: ReconstructAutoHint::HighlightSky,
                effective_prompt: "auto sky prompt",
                active_kind: "ai",
            },
        );
        let variants = payload
            .get("reconstructVariants")
            .and_then(Value::as_array)
            .unwrap();

        assert_eq!(
            payload
                .get("reconstructActiveVariantId")
                .and_then(Value::as_str),
            Some("attempt-2")
        );
        assert_eq!(variants.len(), 2);
        assert_eq!(
            variants[0].get("color").and_then(Value::as_str),
            Some("old-color")
        );
        assert!(
            variants.iter().all(|v| v
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .starts_with("attempt-")),
            "normal patch history should contain user-facing attempts only"
        );
    }

    #[test]
    fn reconstruct_quality_gate_rejects_no_prompt_sky_washout() {
        let (w, h) = (160u32, 160u32);
        let fallback = RgbaImage::from_pixel(w, h, Rgba([191, 209, 215, 255]));
        let ai = RgbaImage::from_pixel(w, h, Rgba([235, 235, 233, 255]));
        let mask = GrayImage::from_pixel(w, h, image::Luma([255]));

        assert!(
            reconstruct_ai_result_lost_to_fallback(
                &ai,
                &fallback,
                &mask,
                "bright backlit cloud detail and pale sky continuing naturally",
                ReconstructStrategy::HighlightSky
            ),
            "no-prompt sky Reconstruct should reject AI output that washes the seeded sky candidate back to white-gray"
        );
    }

    #[test]
    fn reconstruct_strategy_keeps_shadow_fallback_dark() {
        let (w, h) = (140u32, 120u32);
        let mut seeded = RgbaImage::from_pixel(w, h, Rgba([34, 38, 42, 255]));
        let mut mask = GrayImage::new(w, h);
        for y in 24..96 {
            for x in 28..112 {
                seeded.put_pixel(x, y, Rgba([18, 20, 22, 255]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let strategy = ReconstructStrategy::from_prompt_and_stats("", true, &seeded, &mask);
        let rendered = render_reconstruct_fallback_crop(
            &seeded,
            &mask,
            "",
            ReconstructStrategy::ShadowTexture,
        );
        let stats = reconstruct_region_stats(&rendered, &mask).unwrap();

        assert_eq!(strategy, ReconstructStrategy::ShadowTexture);
        assert!(
            stats.mean_luma < 55.0,
            "shadow reconstruct should stay dark, got luma {:.1}",
            stats.mean_luma
        );
    }

    #[test]
    fn reconstruct_generic_fallback_does_not_force_sky_color() {
        let (w, h) = (140u32, 120u32);
        let seeded = RgbaImage::from_pixel(w, h, Rgba([128, 112, 92, 255]));
        let mut mask = GrayImage::new(w, h);
        for y in 24..96 {
            for x in 28..112 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let rendered = render_reconstruct_fallback_crop(
            &seeded,
            &mask,
            "",
            ReconstructStrategy::GenericContext,
        );
        let stats = reconstruct_region_stats(&rendered, &mask).unwrap();

        assert!(
            stats.blue_minus_red() < 0.0,
            "generic context should keep warm local color instead of forcing blue, got b-r {:.1}",
            stats.blue_minus_red()
        );
    }

    #[test]
    fn engine_orientation_round_trips_reconstruct_crops() {
        let mut crop = RgbaImage::new(3, 2);
        for y in 0..2 {
            for x in 0..3 {
                crop.put_pixel(x, y, Rgba([(x * 50) as u8, (y * 80) as u8, 17, 255]));
            }
        }

        for steps in 0..4 {
            for flip_h in [false, true] {
                for flip_v in [false, true] {
                    let oriented = orient_rgba_for_engine(&crop, steps, flip_h, flip_v);
                    let restored = deorient_rgba_from_engine(&oriented, steps, flip_h, flip_v);
                    assert_eq!(restored.dimensions(), crop.dimensions());
                    assert_eq!(restored, crop);
                }
            }
        }
    }

    #[test]
    fn engine_orientation_keeps_mask_aligned_with_image() {
        let mut mask = GrayImage::new(4, 3);
        mask.put_pixel(0, 0, image::Luma([255]));
        mask.put_pixel(3, 2, image::Luma([128]));

        let oriented = orient_gray_for_engine(&mask, 0, true, true);
        assert_eq!(oriented.get_pixel(3, 2)[0], 255);
        assert_eq!(oriented.get_pixel(0, 0)[0], 128);
    }

    /// The "placed-in blotch" fingerprint is a fill that is brighter/
    /// off-tone and smoother than its surroundings. Harmonization must
    /// pull the patch's tone toward the ring and close the noise gap.
    #[test]
    fn harmonization_matches_ring_tone_and_noise() {
        let (w, h) = (200u32, 200u32);
        // Original: mid-gray with visible noise everywhere.
        let mut original = RgbaImage::new(w, h);
        for (i, p) in original.pixels_mut().enumerate() {
            let n = crate::enhancement::grain_noise(i as u32) * 18.0;
            let v = (120.0 + n).clamp(0.0, 255.0) as u8;
            *p = Rgba([v, v, v, 255]);
        }
        // Mask: centered 60x60 blob.
        let mut mask = GrayImage::new(w, h);
        for y in 70..130 {
            for x in 70..130 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        // Fill: perfectly smooth and 10 levels too bright inside the mask.
        let mut filled = original.clone();
        for y in 70..130 {
            for x in 70..130 {
                filled.put_pixel(x, y, Rgba([130, 130, 130, 255]));
            }
        }

        let noise_before = region_fine_noise(&filled, &mask, true);
        harmonize_patch(&original, &mut filled, &mask, 1.0);

        let ring_zone = dilate_mask(&mask, 16);
        let mut ring = GrayImage::new(w, h);
        for (x, y, p) in ring_zone.enumerate_pixels() {
            if p[0] > 127 && mask.get_pixel(x, y)[0] <= 127 {
                ring.put_pixel(x, y, image::Luma([255]));
            }
        }
        let ring_mean = region_mean(&original, &ring, true).unwrap();
        let fill_mean = region_mean(&filled, &mask, true).unwrap();
        assert!(
            (fill_mean[0] - ring_mean[0]).abs() < 3.0,
            "fill mean {} must land near ring mean {}",
            fill_mean[0],
            ring_mean[0]
        );

        let noise_after = region_fine_noise(&filled, &mask, true);
        let ring_noise = region_fine_noise(&original, &ring, true);
        assert!(
            noise_before < ring_noise * 0.2,
            "test setup: fill starts smooth"
        );
        assert!(
            noise_after > ring_noise * 0.5,
            "fill noise {noise_after:.4} must approach ring noise {ring_noise:.4}"
        );
    }
}

/// Strips display-orientation parameters from value-derived sub-masks so
/// their bitmaps stay in full-image space (see the comment at the call
/// site in `invoke_generative_replace_with_mask_def`).
/// Below this share of usable scene, a promptless repair has nothing to
/// rebuild from and the user is asked what should be there instead.
///
/// A guess, not a measurement. Every run logs the number it saw so this can
/// be tuned against real selections.
pub(crate) const NEEDS_PROMPT_BELOW: f32 = 0.35;

/// How much of a crop is scene the model can actually learn from.
///
/// Pixels inside the selection are being replaced, and clipped ones carry
/// no information — a blown sky is a white wall, not context. Everything
/// else is usable.
pub(crate) fn informative_fraction(
    image: &RgbaImage,
    masked: impl Fn(u32, u32) -> bool,
    bounds: (u32, u32, u32, u32),
) -> f32 {
    let (x0, y0, x1, y1) = bounds;
    let (mut usable, mut total) = (0u64, 0u64);
    // Sampling every 4th pixel: this only steers a crop decision, and the
    // full scan is meaningful time on a 32MP frame.
    let mut y = y0;
    while y <= y1.min(image.height().saturating_sub(1)) {
        let mut x = x0;
        while x <= x1.min(image.width().saturating_sub(1)) {
            total += 1;
            if !masked(x, y) {
                let lum = |xx: u32, yy: u32| {
                    let q = image.get_pixel(xx.min(image.width() - 1), yy.min(image.height() - 1));
                    (q[0] as i32 + q[1] as i32 + q[2] as i32) / 3
                };
                let l = lum(x, y);
                // Brightness alone is not information. A blown sky sits at
                // 245 and sailed through a 12..=246 test, so a region of
                // pure blowout reported 91% usable scene and the widening
                // stopped before it had found anything. What matters is
                // whether the neighbourhood VARIES: flat is flat, at any
                // level.
                let local = (l - lum(x + 8, y)).abs() + (l - lum(x, y + 8)).abs();
                if l < 244 && local >= 4 {
                    usable += 1;
                }
            }
            x += 4;
        }
        y += 4;
    }
    if total == 0 {
        return 0.0;
    }
    usable as f32 / total as f32
}

/// Usable scene in a band hugging the mask — the boundary the model actually
/// continues from.
///
/// Measuring the whole crop answers the wrong question. On a real edit the
/// crop was 87% usable while the 100px ring around the hole was 8%: plenty of
/// hillside and trees, all of it far away, with nothing but blown sky against
/// the hole itself. That 87% let a hopeless run proceed AND switched off the
/// tiling that was the model's only source of structure.
///
/// The band follows the mask's shape rather than its bounding box, so a
/// concave selection is measured where it actually borders the photograph.
pub(crate) fn ring_informative_fraction(
    image: &RgbaImage,
    masked: impl Fn(u32, u32) -> bool,
    region: (u32, u32, u32, u32),
    ring: u32,
) -> f32 {
    let (w, h) = image.dimensions();
    let (min_x, min_y, max_x, max_y) = region;
    let x0 = min_x.saturating_sub(ring);
    let y0 = min_y.saturating_sub(ring);
    let x1 = (max_x + ring).min(w.saturating_sub(1));
    let y1 = (max_y + ring).min(h.saturating_sub(1));
    let ring = ring.max(8) as i64;
    // Eight directions at two radii: enough to tell "is the mask nearby" for
    // a fraction of the cost of a distance transform over 32 megapixels.
    let probes: [(i64, i64); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let (mut usable, mut total) = (0u64, 0u64);
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            if masked(x, y) {
                x += 4;
                continue;
            }
            let near = probes.iter().any(|(dx, dy)| {
                [ring / 2, ring].iter().any(|r| {
                    let px = (x as i64 + dx * r).clamp(0, w as i64 - 1) as u32;
                    let py = (y as i64 + dy * r).clamp(0, h as i64 - 1) as u32;
                    masked(px, py)
                })
            });
            if near {
                total += 1;
                let lum = |xx: u32, yy: u32| {
                    let q = image.get_pixel(xx.min(w - 1), yy.min(h - 1));
                    (q[0] as i32 + q[1] as i32 + q[2] as i32) / 3
                };
                let l = lum(x, y);
                let local = (l - lum(x + 8, y)).abs() + (l - lum(x, y + 8)).abs();
                if l < 244 && local >= 4 {
                    usable += 1;
                }
            }
            x += 4;
        }
        y += 4;
    }
    if total == 0 {
        return 0.0;
    }
    usable as f32 / total as f32
}

/// Width of that band for a region of the given span.
///
/// Deliberately narrow. What a diffusion fill continues from is the pixels
/// immediately against the hole, and a wide band averages that away:
/// measured on a real blown-sky selection the boundary reads 9% usable at
/// 24px, 22% at 48px, 40% at 100px and 53% at 158px. A 10%-of-span band came
/// out at 158px, reported 54%, and waved through a run that produced nothing.
///
/// A distance transform on the same selection showed no masked pixel is more
/// than 263px from real detail (median 107px), so this is not about detail
/// being far away — it is about what sits against the edge.
pub(crate) fn ring_width_for_span(span: u32) -> u32 {
    ((span as f32 * 0.02) as u32).clamp(24, 64)
}

/// Grows a crop until it holds enough real scene for the model to continue
/// from, or until it runs out of photograph.
///
/// A removal only works if the model can see what surrounds the hole. With
/// a fixed pad that assumption silently fails on a large blown selection:
/// on a real edit the crop was 73% blown sky, so "continue the
/// surroundings" meant continuing a white wall. Small objects keep their
/// tight crop — a stop sign against real scenery already passes on the
/// first try, and a wider crop would only cost it resolution.
pub(crate) fn grow_context_for_information(
    image: &RgbaImage,
    masked: impl Fn(u32, u32) -> bool,
    start: (u32, u32, u32, u32),
    want: f32,
) -> (u32, u32, u32, u32) {
    let (w, h) = image.dimensions();
    let mut bounds = start;
    for _ in 0..6 {
        if informative_fraction(image, &masked, bounds) >= want {
            break;
        }
        let (x0, y0, x1, y1) = bounds;
        if x0 == 0 && y0 == 0 && x1 >= w - 1 && y1 >= h - 1 {
            break;
        }
        let width = x1 - x0 + 1;
        let height = y1 - y0 + 1;
        let grow_x = (width / 2).max(64);
        let grow_y = (height / 2).max(64);
        bounds = (
            x0.saturating_sub(grow_x),
            y0.saturating_sub(grow_y),
            (x1 + grow_x).min(w - 1),
            (y1 + grow_y).min(h - 1),
        );
    }
    bounds
}

/// Maps brush strokes from DISPLAY space into ORIGINAL image space.
///
/// Strokes are recorded as the user paints, in the space they see — the
/// photo after its flips and rotation. Patches composite in original space,
/// so on a flipped or rotated photo the two differ and an unmapped stroke
/// edits the mirror-image position.
///
/// Returns true when a mapping was needed, so callers can log it.
pub(crate) fn map_strokes_to_image_space(
    sub_masks: &mut [crate::mask_generation::SubMask],
    img_w: u32,
    img_h: u32,
    adjustments: &Value,
) -> bool {
    let steps = adjustments["orientationSteps"].as_u64().unwrap_or(0) as u32;
    let flip_h = adjustments["flipHorizontal"].as_bool().unwrap_or(false);
    let flip_v = adjustments["flipVertical"].as_bool().unwrap_or(false);
    let rotation = adjustments["rotation"].as_f64().unwrap_or(0.0);
    if steps.is_multiple_of(4) && !flip_h && !flip_v && rotation.abs() <= 1e-6 {
        return false;
    }
    for sm in sub_masks.iter_mut() {
        let Some(lines) = sm
            .parameters
            .get_mut("lines")
            .and_then(|v| v.as_array_mut())
        else {
            continue;
        };
        for line in lines.iter_mut() {
            let Some(points) = line.get_mut("points").and_then(|v| v.as_array_mut()) else {
                continue;
            };
            for point in points.iter_mut() {
                let (Some(px), Some(py)) = (
                    point.get("x").and_then(|v| v.as_f64()),
                    point.get("y").and_then(|v| v.as_f64()),
                ) else {
                    continue;
                };
                let (mx, my) = display_to_image_point(
                    px,
                    py,
                    img_w as f64,
                    img_h as f64,
                    steps,
                    flip_h,
                    flip_v,
                    rotation,
                );
                point["x"] = serde_json::json!(mx);
                point["y"] = serde_json::json!(my);
            }
        }
    }
    true
}

/// The AI tools read the photo the editor has loaded, not the file named by
/// `path`. They differ while another photo is opening, or once the user has
/// moved on after starting a run, and the loaded pixels would then be edited
/// into (or their embeddings cached for) the wrong photo.
fn ensure_photo_loaded(state: &AppState, path: &str, what: &str) -> Result<(), String> {
    let loaded = state
        .original_image
        .lock()
        .unwrap()
        .as_ref()
        .map(|i| i.path.clone());
    check_loaded_path(loaded.as_deref(), path, what)
}

fn check_loaded_path(loaded: Option<&str>, path: &str, what: &str) -> Result<(), String> {
    if loaded == Some(path) {
        Ok(())
    } else {
        Err(format!(
            "The photo changed before the {what} started, so nothing was changed. \
             Try again once the photo has opened."
        ))
    }
}

/// Readies a selection's components for a mask made in the source's own
/// frame (`source` is its size): what the fill and spot paths build.
pub(crate) fn neutralize_display_orientation(
    sub_masks: &mut [crate::mask_generation::SubMask],
    source: (u32, u32),
) {
    for sm in sub_masks {
        // Colour and luminance are computed from the warped image, already
        // in original space, but their clicked points are in the frame they
        // were clicked in. Clearing the orientation alone read those points
        // raw, so on a turned or flipped photo a fill sampled (and the wand
        // flooded from) somewhere else than the selection shown. Their
        // points move into the source with the orientation, as renders map
        // them.
        if matches!(sm.mask_type.as_str(), "color" | "luminance") {
            crate::mask_generation::clicks_to_source(&mut sm.parameters, source);
            continue;
        }
        if matches!(
            sm.mask_type.as_str(),
            // Value-derived: computed from the warped image, already in
            // original space.
            "clipped"
                // Detector-derived: generate_ai_subject_mask unflips the
                // click, embeds the WARPED image, and stores the resulting
                // bitmap — so these are already in original space too. The
                // orientation is recorded alongside for the display path,
                // which does need it, and applying it here flipped a spot
                // fix to the far side of the frame: a click at display
                // (3688, 2841) on a flipH+flipV photo detected correctly at
                // (3320, 1831) and then landed at (3616, 2835).
                | "ai-subject"
                | "ai-foreground"
                | "ai-sky"
                // Made the same way: Detect objects (generate_ai_paint_mask)
                // un-transforms the strokes and embeds the warped image, and
                // Quick Erase is a generate_ai_subject_mask result. Left
                // out, their fills landed mirrored on a flipped photo. (Until
                // its result lands, ai-paint draws its strokes like a brush,
                // and those are mapped by map_strokes_to_image_space.)
                | "ai-paint"
                | "quick-eraser"
        ) && let Some(params) = sm.parameters.as_object_mut()
        {
            params.insert("rotation".into(), serde_json::json!(0.0));
            params.insert("flipHorizontal".into(), serde_json::json!(false));
            params.insert("flipVertical".into(), serde_json::json!(false));
            params.insert("orientationSteps".into(), serde_json::json!(0));
        }
    }
}

#[cfg(test)]
mod context_growth_tests {
    use super::{
        grow_context_for_information, informative_fraction, ring_informative_fraction,
        ring_width_for_span,
    };
    use image::{Rgba, RgbaImage};

    /// Left third is real scene, the rest is blown white — the shape of the
    /// photo this exists for.
    fn scene() -> RgbaImage {
        let mut img = RgbaImage::new(600, 400);
        for y in 0..400 {
            for x in 0..600 {
                let v = if x < 200 {
                    let n = ((x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.547).fract();
                    (60.0 + n.abs() * 120.0) as u8
                } else {
                    252
                };
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        img
    }

    /// The bug this metric shipped with: a blown sky sits at 245 and passed
    /// a brightness-range test, so a region of pure blowout reported 91%
    /// usable scene. Flat is flat regardless of level.
    /// The shape of the real failure, and the case no previous test covered.
    ///
    /// A hole surrounded by blown sky, with genuine detail far away at the
    /// bottom of the frame — exactly DSC08212. Measured across the crop this
    /// reads as plenty of context (the hillside counts); measured at the
    /// boundary it reads as almost none, which is what the model actually
    /// has to continue from.
    #[test]
    fn far_away_detail_does_not_count_as_boundary_context() {
        let (w, h) = (900u32, 700u32);
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                // Bottom third is real scene; everything above is blown flat.
                let v = if y > 470 {
                    let n = ((x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.547).fract();
                    (50.0 + n.abs() * 150.0) as u8
                } else {
                    245
                };
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        // The hole sits up in the blown area, well clear of the scene.
        let hole = (250u32, 90u32, 650u32, 330u32);
        let masked = |x: u32, y: u32| x >= hole.0 && x <= hole.2 && y >= hole.1 && y <= hole.3;

        // A crop-wide measure sweeps in the textured bottom third and is
        // reassured by it.
        let crop_wide = informative_fraction(&img, masked, (0, 0, w - 1, h - 1));
        // The boundary measure only looks where the hole meets the photo.
        let at_boundary = ring_informative_fraction(&img, masked, hole, ring_width_for_span(400));

        assert!(
            crop_wide > 0.25,
            "crop-wide read {crop_wide:.2}; the fixture is meant to look fine that way"
        );
        assert!(
            at_boundary < 0.10,
            "boundary read {at_boundary:.2}, should be near zero — this is the 87% vs 8% bug"
        );
    }

    #[test]
    fn a_boundary_in_real_scene_reads_as_usable() {
        let (w, h) = (600u32, 600u32);
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let n = ((x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.547).fract();
                let v = (50.0 + n.abs() * 150.0) as u8;
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        // A small object entirely inside real scenery — the stop sign case.
        let hole = (280u32, 280u32, 340u32, 340u32);
        let masked = |x: u32, y: u32| x >= hole.0 && x <= hole.2 && y >= hole.1 && y <= hole.3;
        let at_boundary = ring_informative_fraction(&img, masked, hole, ring_width_for_span(60));
        assert!(
            at_boundary > 0.8,
            "boundary read {at_boundary:.2}; a removal in real scenery must not be gated"
        );
    }

    #[test]
    fn ring_width_scales_but_stays_sane() {
        assert_eq!(ring_width_for_span(200), 24, "small objects get the floor");
        assert_eq!(
            ring_width_for_span(1584),
            31,
            "the real sky selection — narrow enough to see that its edge is blown"
        );
        assert_eq!(ring_width_for_span(9000), 64, "capped");
    }

    #[test]
    fn a_flat_bright_region_is_not_context() {
        let img = RgbaImage::from_pixel(400, 300, Rgba([245, 245, 245, 255]));
        let none = |_x: u32, _y: u32| false;
        let f = informative_fraction(&img, none, (50, 50, 350, 250));
        assert!(f < 0.05, "flat blowout scored {f:.2} usable, should be ~0");
    }

    /// And flat DARK is equally uninformative — the same trap at the other end.
    #[test]
    fn a_flat_dark_region_is_not_context() {
        let img = RgbaImage::from_pixel(400, 300, Rgba([30, 30, 30, 255]));
        let none = |_x: u32, _y: u32| false;
        assert!(informative_fraction(&img, none, (50, 50, 350, 250)) < 0.05);
    }

    #[test]
    fn clipped_pixels_do_not_count_as_context() {
        let img = scene();
        let none = |_x: u32, _y: u32| false;
        let blown = informative_fraction(&img, none, (300, 100, 560, 300));
        let real = informative_fraction(&img, none, (10, 100, 190, 300));
        assert!(blown < 0.05, "blown region scored {blown:.2}, should be ~0");
        assert!(real > 0.9, "real scene scored {real:.2}, should be ~1");
    }

    #[test]
    fn masked_pixels_do_not_count_either() {
        let img = scene();
        let all = |_x: u32, _y: u32| true;
        assert_eq!(informative_fraction(&img, all, (10, 100, 190, 300)), 0.0);
    }

    /// A crop sitting in the blown area must widen until it reaches scene.
    #[test]
    fn a_starved_crop_grows_toward_the_scene() {
        let img = scene();
        let none = |_x: u32, _y: u32| false;
        let start = (380, 150, 520, 250);
        let grown = grow_context_for_information(&img, none, start, 0.35);
        assert!(
            grown.0 < start.0 && grown.2 > start.2,
            "crop did not widen: {start:?} -> {grown:?}"
        );
        assert!(
            informative_fraction(&img, none, grown) > informative_fraction(&img, none, start),
            "widening did not find more scene"
        );
    }

    /// A crop already full of scene must be left alone — widening it would
    /// only cost resolution on a small object like a stop sign.
    #[test]
    fn a_healthy_crop_is_left_alone() {
        let img = scene();
        let none = |_x: u32, _y: u32| false;
        let start = (10, 100, 190, 300);
        assert_eq!(grow_context_for_information(&img, none, start, 0.35), start);
    }
}

#[cfg(test)]
mod stroke_mapping_tests {
    use super::map_strokes_to_image_space;
    use crate::mask_generation::{SubMask, SubMaskMode};
    use serde_json::json;

    fn brush_at(x: f64, y: f64) -> SubMask {
        SubMask {
            id: "b".into(),
            mask_type: "brush".into(),
            visible: true,
            invert: false,
            opacity: 100.0,
            mode: SubMaskMode::Additive,
            parameters: json!({ "lines": [{ "points": [{ "x": x, "y": y }] }] }),
        }
    }

    fn point(sm: &SubMask) -> (f64, f64) {
        let p = &sm.parameters["lines"][0]["points"][0];
        (p["x"].as_f64().unwrap(), p["y"].as_f64().unwrap())
    }

    /// The real case: a stroke painted at display (3688, 2841) on a photo
    /// flipped both ways must fill the mirrored spot in the original, not
    /// the same coordinates. Unmapped, the fill edited the far side.
    #[test]
    fn flipped_photo_mirrors_the_stroke() {
        let mut masks = [brush_at(3688.0, 2841.0)];
        let adj = json!({ "flipHorizontal": true, "flipVertical": true, "rotation": 0.0 });
        assert!(map_strokes_to_image_space(&mut masks, 7008, 4672, &adj));
        let (x, y) = point(&masks[0]);
        assert!((x - 3320.0).abs() < 1.0, "x mapped to {x}, expected 3320");
        assert!((y - 1831.0).abs() < 1.0, "y mapped to {y}, expected 1831");
    }

    /// An unflipped, unrotated photo needs no mapping — and must not be
    /// touched, or every ordinary edit would move.
    #[test]
    fn an_upright_photo_is_left_alone() {
        let mut masks = [brush_at(1000.0, 900.0)];
        let adj = json!({ "flipHorizontal": false, "flipVertical": false, "rotation": 0.0 });
        assert!(!map_strokes_to_image_space(&mut masks, 7008, 4672, &adj));
        assert_eq!(point(&masks[0]), (1000.0, 900.0));
    }

    #[test]
    fn rotation_alone_still_maps() {
        let mut masks = [brush_at(3000.0, 2000.0)];
        let adj = json!({ "flipHorizontal": false, "flipVertical": false, "rotation": 1.4 });
        assert!(map_strokes_to_image_space(&mut masks, 7008, 4672, &adj));
        let (x, y) = point(&masks[0]);
        assert!(
            (x - 3000.0).abs() > 1.0 || (y - 2000.0).abs() > 1.0,
            "a rotated photo must move the stroke"
        );
    }
}

#[cfg(test)]
mod neutralize_orientation_tests {
    use super::neutralize_display_orientation;
    use crate::mask_generation::{SubMask, SubMaskMode};
    use serde_json::json;

    fn sub(kind: &str) -> SubMask {
        SubMask {
            id: "s".into(),
            mask_type: kind.into(),
            visible: true,
            invert: false,
            opacity: 100.0,
            mode: SubMaskMode::Additive,
            parameters: json!({
                "flipHorizontal": true,
                "flipVertical": true,
                "rotation": 1.4,
                "orientationSteps": 1,
            }),
        }
    }

    fn is_neutral(sm: &SubMask) -> bool {
        sm.parameters["flipHorizontal"] == json!(false)
            && sm.parameters["flipVertical"] == json!(false)
            && sm.parameters["rotation"] == json!(0.0)
            && sm.parameters["orientationSteps"] == json!(0)
    }

    /// Detector masks are stored in ORIGINAL space: generate_ai_subject_mask
    /// unflips the click and embeds the warped image. Re-applying the
    /// recorded orientation in the fill path mirrors them — a spot fix on a
    /// flipped photo landed on the far side of the frame.
    #[test]
    fn detector_masks_are_neutralized() {
        for kind in [
            "ai-subject",
            "ai-foreground",
            "ai-sky",
            "ai-paint",
            "quick-eraser",
        ] {
            let mut masks = [sub(kind)];
            neutralize_display_orientation(&mut masks, (300, 200));
            assert!(is_neutral(&masks[0]), "{kind} kept its orientation");
        }
    }

    #[test]
    fn value_derived_masks_are_still_neutralized() {
        for kind in ["clipped", "color", "luminance"] {
            let mut masks = [sub(kind)];
            neutralize_display_orientation(&mut masks, (300, 200));
            assert!(is_neutral(&masks[0]), "{kind} kept its orientation");
        }
    }

    /// Brush strokes are recorded in DISPLAY space and are mapped
    /// separately, so their orientation must survive untouched — clearing
    /// it here would break the path that maps them.
    #[test]
    fn brush_masks_keep_their_orientation() {
        let mut masks = [sub("brush")];
        neutralize_display_orientation(&mut masks, (300, 200));
        assert!(
            !is_neutral(&masks[0]),
            "a brush mask must keep its orientation"
        );
    }
}

#[cfg(test)]
mod loaded_photo_tests {
    use super::check_loaded_path;

    /// A run started for one photo must not read another's pixels: the
    /// editor may still be opening the next photo, or none may be open.
    #[test]
    fn runs_only_on_the_photo_they_were_started_for() {
        assert!(check_loaded_path(Some("/a/one.jpg"), "/a/one.jpg", "fill").is_ok());
        let err = check_loaded_path(Some("/a/two.jpg"), "/a/one.jpg", "fill").unwrap_err();
        assert!(err.contains("photo changed before the fill"), "{err}");
        assert!(check_loaded_path(None, "/a/one.jpg", "fill").is_err());
        // A virtual copy is a different photo from its original.
        assert!(check_loaded_path(Some("/a/one.jpg?vc=1"), "/a/one.jpg", "fill").is_err());
    }
}

#[cfg(test)]
mod fill_mask_orientation_tests {
    use crate::mask_generation::{MaskDefinition, SubMask, generate_mask_bitmap};
    use image::DynamicImage;

    /// A clipped mask on a FLIPPED photo must select the bright region
    /// where it actually is in the source image — not its mirror. This is
    /// the "found the highlights, edited the foliage" bug.
    #[test]
    fn clipped_fill_mask_lands_on_highlights_not_their_mirror() {
        let (w, h) = (200u32, 150u32);
        let mut img = image::Rgb32FImage::from_pixel(w, h, image::Rgb([0.25f32, 0.25, 0.25]));
        for y in 20..50 {
            for x in 30..70 {
                img.put_pixel(x, y, image::Rgb([0.99f32, 0.99, 0.99]));
            }
        }
        let reference = DynamicImage::ImageRgb32F(img);

        let sub_mask: SubMask = serde_json::from_value(serde_json::json!({
            "id": "t", "type": "clipped", "visible": true, "mode": "additive",
            "parameters": {
                "whiteThreshold": 90, "blackThreshold": 0,
                "feather": 0, "grow": 0, "clean": 0, "solidify": 0,
                "flipHorizontal": true, "flipVertical": true,
                "rotation": 0.0, "orientationSteps": 0
            }
        }))
        .unwrap();
        let mut sub_masks = vec![sub_mask];
        super::neutralize_display_orientation(&mut sub_masks, (w, h));
        let def = MaskDefinition {
            id: "t".into(),
            name: "t".into(),
            visible: true,
            invert: false,
            opacity: 100.0,
            grow: 0.0,
            feather: 0.0,
            adjustments: serde_json::Value::Null,
            sub_masks,
        };
        let mask = generate_mask_bitmap(&def, w, h, 1.0, (0.0, 0.0), Some(&reference))
            .expect("mask generated");
        let (mut sx, mut sy, mut n) = (0f64, 0f64, 0u64);
        for (x, y, p) in mask.enumerate_pixels() {
            if p[0] > 127 {
                sx += x as f64;
                sy += y as f64;
                n += 1;
            }
        }
        assert!(n > 0, "clipped mask selected nothing");
        let (cx, cy) = (sx / n as f64, sy / n as f64);
        assert!(
            (30.0..70.0).contains(&cx) && (20.0..50.0).contains(&cy),
            "mask centroid ({cx:.0},{cy:.0}) not on the bright region (30-70, 20-50) — \
             landed at the mirror position"
        );
    }

    /// A colour selection clicked on a turned, flipped, straightened and
    /// cropped photo: the mask the fill builds (in the source's frame),
    /// placed back on the photo, is the selection the editor shows — for the
    /// Magic Wand and the colour range. Before, the fill path cleared the
    /// orientation and read the clicked point raw, somewhere else.
    #[test]
    fn colour_fill_mask_matches_the_selection_shown() {
        use crate::mask_generation::{Orientation, generate_photo_mask_bitmap, place_source_mask};
        let (w, h) = (160u32, 100u32);
        let mut img = image::RgbaImage::from_pixel(w, h, image::Rgba([110, 120, 115, 255]));
        let mut clicked = image::GrayImage::new(w, h);
        for y in 15..45 {
            for x in 95..140 {
                img.put_pixel(x, y, image::Rgba([220, 30, 25, 255]));
                clicked.put_pixel(x, y, image::Luma([255]));
            }
        }
        // A decoy of the same colour.
        for y in 60..90 {
            for x in 15..55 {
                img.put_pixel(x, y, image::Rgba([220, 30, 25, 255]));
            }
        }
        let reference = DynamicImage::ImageRgba8(img);
        let geometry = serde_json::json!({"orientationSteps": 1, "flipHorizontal": true,
            "flipVertical": false, "rotation": 4.0});
        let shown = Orientation::of_photo(&geometry);
        // The clicked square's centre on the photo as shown.
        let dot = place_source_mask(&clicked, h, w, 1.0, (0.0, 0.0), shown);
        let (mut sx, mut sy, mut sw) = (0f64, 0f64, 0f64);
        for (x, y, p) in dot.enumerate_pixels() {
            sx += x as f64 * p[0] as f64;
            sy += y as f64 * p[0] as f64;
            sw += p[0] as f64;
        }
        let (cx, cy) = (sx / sw, sy / sw);
        let (dw, dh, crop) = (h - 14, w - 24, (6.0f32, 9.0f32));
        for (kind, contiguous) in [("color", true), ("color", false), ("luminance", false)] {
            let mut params = geometry.clone();
            params["targetX"] = serde_json::json!(cx);
            params["targetY"] = serde_json::json!(cy);
            params["tolerance"] = serde_json::json!(if kind == "luminance" { 5 } else { 20 });
            params["feather"] = serde_json::json!(0);
            if kind == "color" {
                params["samples"] = serde_json::json!([{"x": cx, "y": cy}]);
                params["contiguous"] = serde_json::json!(contiguous);
            }
            let sub_mask: SubMask = serde_json::from_value(serde_json::json!({
                "id": "t", "type": kind, "visible": true, "mode": "additive",
                "parameters": params,
            }))
            .unwrap();
            let def = |sub_masks: Vec<SubMask>| MaskDefinition {
                id: "t".into(),
                name: "t".into(),
                visible: true,
                invert: false,
                opacity: 100.0,
                grow: 0.0,
                feather: 0.0,
                adjustments: serde_json::Value::Null,
                sub_masks,
            };
            let on_photo = generate_photo_mask_bitmap(
                &def(vec![sub_mask.clone()]),
                dw,
                dh,
                1.0,
                crop,
                Some(&reference),
                shown,
                None,
            )
            .expect("render mask");
            let fill_on_photo = |sub_masks: Vec<SubMask>| {
                let source =
                    generate_mask_bitmap(&def(sub_masks), w, h, 1.0, (0.0, 0.0), Some(&reference))
                        .unwrap_or_else(|| image::GrayImage::new(w, h));
                place_source_mask(&source, dw, dh, 1.0, crop, shown)
            };
            let iou = |a: &image::GrayImage, b: &image::GrayImage| {
                let (mut both, mut either) = (0u32, 0u32);
                for (p, q) in a.pixels().zip(b.pixels()) {
                    both += (p[0] > 127 && q[0] > 127) as u32;
                    either += (p[0] > 127 || q[0] > 127) as u32;
                }
                both as f64 / either.max(1) as f64
            };
            let mut fixed = vec![sub_mask.clone()];
            super::neutralize_display_orientation(&mut fixed, (w, h));
            let after = iou(&fill_on_photo(fixed), &on_photo);
            // What the fill path did before: the orientation cleared, the
            // point left where it was clicked.
            let mut old = sub_mask.clone();
            for (k, v) in [
                ("rotation", serde_json::json!(0.0)),
                ("flipHorizontal", serde_json::json!(false)),
                ("flipVertical", serde_json::json!(false)),
                ("orientationSteps", serde_json::json!(0)),
            ] {
                old.parameters[k] = v;
            }
            let before = iou(&fill_on_photo(vec![old]), &on_photo);
            assert!(
                after > 0.95,
                "{kind} contiguous={contiguous}: fill mask overlaps the selection {after:.3}"
            );
            assert!(
                before < 0.5,
                "{kind} contiguous={contiguous}: the old path already matched ({before:.3})"
            );
        }
    }
}

#[cfg(test)]
mod fill_preflight_tests {
    use super::fill_warning_for;

    /// The DSC08310 sky gap: compact, well-sized, textured surroundings.
    /// This one worked, so it must NOT warn.
    #[test]
    fn compact_region_with_textured_surroundings_is_clean() {
        assert!(fill_warning_for(0.55, 2495, 1149, 250.7, 70.8, false).is_none());
    }

    /// The Oculus ribs: lacy over a huge span. Must warn about lost detail.
    #[test]
    fn lacy_wide_selection_warns_about_structure() {
        let w = fill_warning_for(0.20, 6459, 1500, 64.5, 22.1, false).expect("should warn");
        assert!(w.contains("fine detail"), "unexpected warning: {w}");
    }

    /// The rig photo: compact but ringed by more blown wash, no prompt.
    #[test]
    fn featureless_surroundings_warn_when_promptless() {
        let w = fill_warning_for(0.47, 1584, 745, 221.0, 4.3, false).expect("should warn");
        assert!(w.contains("featureless"), "unexpected warning: {w}");
    }

    /// Same region WITH a prompt: the flatness warning no longer applies,
    /// but genuinely textureless surroundings still get the softer note.
    #[test]
    fn prompt_changes_the_featureless_advice() {
        let w = fill_warning_for(0.47, 1584, 745, 221.0, 4.3, true);
        assert!(w.is_some_and(|m| m.contains("almost no texture")));
        assert!(fill_warning_for(0.47, 1584, 745, 221.0, 20.0, true).is_none());
    }

    #[test]
    fn tiny_canvas_region_warns() {
        let w = fill_warning_for(0.8, 300, 90, 128.0, 30.0, true).expect("should warn");
        assert!(w.contains("too small"), "unexpected warning: {w}");
    }
}

#[cfg(test)]
mod clone_stamp_tests {
    use super::clone_offset_copy;
    use crate::heal_engine::Deep;
    use image::{GrayImage, Luma, Rgb};

    fn gradient(w: u32, h: u32) -> Deep {
        let mut img = Deep::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(x, y, Rgb([x as u16 * 900, y as u16 * 900, 128]));
            }
        }
        img
    }

    fn copied(img: &Deep, mask: &GrayImage, x: i32, y: i32) -> Deep {
        let mut out = img.clone();
        clone_offset_copy(
            &mut out,
            &mut GrayImage::new(mask.width(), mask.height()),
            img,
            mask,
            x,
            y,
        );
        out
    }

    /// A stroke over an earlier one fades into it at its soft edge, as it
    /// does into the photo beside it.
    #[test]
    fn a_stroke_over_another_keeps_its_soft_edge() {
        let photo = Deep::from_fn(
            64,
            64,
            |_, y| Rgb([if y < 32 { 60_000 } else { 10_000 }; 3]),
        );
        let (mut patch, mut covered) = (photo.clone(), GrayImage::new(64, 64));
        let whole = GrayImage::from_fn(64, 64, |_, y| Luma([if y < 16 { 255 } else { 0 }]));
        clone_offset_copy(&mut patch, &mut covered, &photo, &whole, 0, 40);
        let soft = GrayImage::from_fn(64, 64, |x, y| {
            Luma([if y < 16 { (x * 4) as u8 } else { 0 }])
        });
        clone_offset_copy(&mut patch, &mut covered, &photo, &soft, 0, 20);
        for x in 1..64 {
            assert_eq!(covered.get_pixel(x, 5)[0], 255);
            let (a, b) = (patch.get_pixel(x - 1, 5)[0], patch.get_pixel(x, 5)[0]);
            assert!(b > a && b - a < 1_000, "{x}: {a} to {b}");
        }
    }

    /// Masked pixels take their colour from the source offset; everything
    /// outside the mask is untouched.
    #[test]
    fn copies_from_the_offset_and_leaves_the_rest_alone() {
        let img = gradient(64, 64);
        let mut mask = GrayImage::new(64, 64);
        for y in 20..30 {
            for x in 20..30 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let out = copied(&img, &mask, 10, 5);
        assert_eq!(out.get_pixel(25, 25).0[..3], img.get_pixel(35, 30).0[..3]);
        assert_eq!(out.get_pixel(5, 5), img.get_pixel(5, 5));
        assert_eq!(out.get_pixel(40, 40), img.get_pixel(40, 40));
    }

    /// A source point outside the frame clamps to the edge instead of
    /// leaving a hole.
    #[test]
    fn clamps_source_at_the_border() {
        let img = gradient(32, 32);
        let mut mask = GrayImage::new(32, 32);
        for y in 0..4 {
            for x in 0..4 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let out = copied(&img, &mask, -20, -20);
        assert_eq!(out.get_pixel(0, 0).0[..3], img.get_pixel(0, 0).0[..3]);
        assert_eq!(out.get_pixel(3, 3).0[..3], img.get_pixel(0, 0).0[..3]);
    }

    /// A RAW's repair keeps the photo's own tones to well under one of the
    /// eight-bit codes it used to be stored in, however bright the light its
    /// scale was set by; a rendered photo's keeps its exact pixels.
    #[test]
    fn a_repair_is_stored_as_fine_as_the_photo() {
        use crate::color_engine::patches;
        let mask = GrayImage::from_pixel(64, 8, Luma([255]));
        let stored = |deep: &Deep, raw| {
            let value = super::encode_repair_value(deep, raw, &mask).unwrap();
            patches::decode_layer(value["color"].as_str().unwrap()).unwrap()
        };
        // Shadows a hundredth to a fifth of the way up a picture scaled by 128.
        let light = |x: u32| 0.01 * (x + 1) as f32 / 12.8;
        let picture = image::Rgb32FImage::from_fn(64, 8, |x, _| Rgb([light(x); 3]));
        let deep = crate::ai_processing::gamma_encode_deep(&picture.into());
        for (x, _, p) in stored(&deep, true).enumerate_pixels() {
            let back = p[0].powf(crate::ai_processing::LAMA_GAMMA);
            assert!(
                (back / light(x) - 1.).abs() < 0.003,
                "{x}: {back} for {}",
                light(x)
            );
        }
        let eight = Deep::from_fn(64, 8, |x, y| Rgb([(x * 3 + y) as u16 * 257; 3]));
        for (x, y, p) in stored(&eight, false).enumerate_pixels() {
            assert_eq!((p[0] * 255.).round() as u32, x * 3 + y);
        }
    }

    #[test]
    fn empty_mask_is_a_no_op() {
        let img = gradient(16, 16);
        let mask = GrayImage::new(16, 16);
        let out = copied(&img, &mask, 4, 4);
        assert_eq!(out.as_raw(), img.as_raw());
    }
}

#[cfg(test)]
mod auto_source_tests {
    use super::{auto_clone_offset, auto_clone_offset_avoiding, mask_bounds};
    use image::{GrayImage, Luma, Rgba, RgbaImage};

    /// Refresh source: a turned-down source is not offered again while
    /// another fits, and every turned-down one is kept clear of.
    #[test]
    fn refresh_offers_a_different_source() {
        let img = periodic_scene(60);
        let m = spot(280, 180, 340, 240);
        let b = mask_bounds(&m).unwrap();
        let first = auto_clone_offset(&img, &m, b);
        let second = auto_clone_offset_avoiding(&img, &m, b, &[first]);
        let third = auto_clone_offset_avoiding(&img, &m, b, &[first, second]);
        let far = |a: (i32, i32), c: (i32, i32)| (a.0 - c.0).pow(2) + (a.1 - c.1).pow(2) >= 40 * 40;
        assert!(far(first, second), "{first:?} then {second:?}");
        assert!(
            far(first, third) && far(second, third),
            "{first:?} {second:?} {third:?}"
        );
    }

    /// Horizontally periodic scene: a source one period away is a perfect
    /// match, so a working picker should land near a multiple of it.
    fn periodic_scene(period: u32) -> RgbaImage {
        let mut img = RgbaImage::new(600, 400);
        for y in 0..400 {
            for x in 0..600 {
                let phase = (x % period) as f32 / period as f32 * std::f32::consts::TAU;
                let v = (128.0 + 60.0 * phase.sin() + 20.0 * (y as f32 / 19.0).sin())
                    .clamp(0.0, 255.0) as u8;
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        img
    }

    fn spot(x0: u32, y0: u32, x1: u32, y1: u32) -> GrayImage {
        let mut m = GrayImage::new(600, 400);
        for y in y0..=y1 {
            for x in x0..=x1 {
                m.put_pixel(x, y, Luma([255]));
            }
        }
        m
    }

    #[test]
    fn picks_a_source_whose_surroundings_match() {
        let period = 60u32;
        let img = periodic_scene(period);
        let m = spot(280, 180, 340, 240);
        let b = mask_bounds(&m).expect("bounds");
        let (dx, dy) = auto_clone_offset(&img, &m, b);

        // Score the chosen offset against a deliberately mismatched one,
        // using the same ring-agreement measure the picker optimises.
        let ring_err = |ox: i32, oy: i32| {
            let (mut e, mut n) = (0.0f32, 0u32);
            for y in 170..=250i32 {
                for x in 270..=350i32 {
                    if (280..=340).contains(&x) && (180..=240).contains(&y) {
                        continue;
                    }
                    let g = |px: i32, py: i32| img.get_pixel(px as u32, py as u32)[0] as f32;
                    e += (g(x, y) - g(x + ox, y + oy)).abs();
                    n += 1;
                }
            }
            e / n as f32
        };
        let chosen = ring_err(dx, dy);
        let half_period_off = ring_err(period as i32 * 2 + period as i32 / 2, 0);
        assert!(
            chosen < half_period_off * 0.5,
            "chosen offset ({dx},{dy}) err {chosen:.2} should beat a mismatched source err {half_period_off:.2}"
        );
    }

    /// The source must not sit on the hole being repaired, or the heal
    /// would copy the damage back over itself.
    #[test]
    fn never_samples_the_area_being_repaired() {
        let img = periodic_scene(60);
        let m = spot(280, 180, 340, 240);
        let b = mask_bounds(&m).expect("bounds");
        let (dx, dy) = auto_clone_offset(&img, &m, b);
        let mut overlap = 0;
        for y in 180..=240i32 {
            for x in 280..=340i32 {
                let (sx, sy) = (x + dx, y + dy);
                if (0..600).contains(&sx)
                    && (0..400).contains(&sy)
                    && m.get_pixel(sx as u32, sy as u32)[0] > 0
                {
                    overlap += 1;
                }
            }
        }
        assert_eq!(overlap, 0, "source at ({dx},{dy}) overlaps the mask");
    }

    #[test]
    fn offset_is_never_degenerate() {
        let img = periodic_scene(60);
        let m = spot(280, 180, 340, 240);
        let b = mask_bounds(&m).expect("bounds");
        let (dx, dy) = auto_clone_offset(&img, &m, b);
        assert!(dx != 0 || dy != 0, "a zero offset would heal from itself");
    }

    #[test]
    fn bounds_are_the_extent_of_the_mask() {
        let m = spot(10, 20, 30, 45);
        assert_eq!(mask_bounds(&m), Some((10, 20, 30, 45)));
        assert_eq!(mask_bounds(&GrayImage::new(40, 40)), None);
    }
}

#[cfg(test)]
mod tone_match_tests {
    use super::{match_tone, tone_stats};
    use image::{Rgba, RgbaImage};

    /// Stand-in for generated sky: dark, contrasty, cloud-like variation.
    fn generated() -> RgbaImage {
        let mut img = RgbaImage::new(120, 120);
        for y in 0..120 {
            for x in 0..120 {
                let n = ((x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.547).fract();
                let v = (110.0 + n.abs() * 80.0 - 40.0).clamp(0.0, 255.0) as u8;
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        img
    }

    const FULL: (u32, u32, u32, u32) = (0, 0, 119, 119);

    #[test]
    fn full_strength_lands_on_the_target_tone() {
        let mut img = generated();
        let before = tone_stats(&img, FULL, |_, _| true).unwrap();
        match_tone(&mut img, FULL, before, ([203.0, 203.0, 203.0], 25.0), 1.0);
        let after = tone_stats(&img, FULL, |_, _| true).unwrap();
        let mean = after.0.iter().sum::<f32>() / 3.0;
        assert!(
            (mean - 203.0).abs() < 6.0,
            "mean landed at {mean:.1}, expected ~203"
        );
        assert!(
            (after.1 - 25.0).abs() < 5.0,
            "std landed at {:.1}, expected ~25",
            after.1
        );
    }

    /// The point of the strength control: partway must be partway, not a
    /// switch between "dark hole" and "washed out".
    #[test]
    fn half_strength_lands_between() {
        let mut img = generated();
        let before = tone_stats(&img, FULL, |_, _| true).unwrap();
        let start = before.0.iter().sum::<f32>() / 3.0;
        match_tone(&mut img, FULL, before, ([203.0, 203.0, 203.0], 25.0), 0.5);
        let mean = tone_stats(&img, FULL, |_, _| true)
            .unwrap()
            .0
            .iter()
            .sum::<f32>()
            / 3.0;
        let midpoint = (start + 203.0) / 2.0;
        assert!(
            (mean - midpoint).abs() < 8.0,
            "half strength gave {mean:.1}, expected near the midpoint {midpoint:.1}"
        );
    }

    #[test]
    fn zero_strength_changes_nothing() {
        let mut img = generated();
        let original = img.clone();
        let before = tone_stats(&img, FULL, |_, _| true).unwrap();
        match_tone(&mut img, FULL, before, ([203.0, 203.0, 203.0], 25.0), 0.0);
        assert_eq!(original, img);
    }

    /// Matching must lift the tone without flattening the cloud detail —
    /// the failure this whole feature exists to avoid.
    #[test]
    fn detail_survives_the_match() {
        let mut img = generated();
        let before = tone_stats(&img, FULL, |_, _| true).unwrap();
        match_tone(&mut img, FULL, before, ([203.0, 203.0, 203.0], 25.0), 1.0);
        let after = tone_stats(&img, FULL, |_, _| true).unwrap();
        assert!(
            after.1 > 15.0,
            "contrast collapsed to std {:.1}; the clouds would be gone",
            after.1
        );
    }

    /// Clipped and near-black pixels carry no tone information, so the
    /// reference must be sampled from what the caller selects.
    #[test]
    fn stats_honour_the_selection() {
        let mut img = RgbaImage::from_pixel(60, 60, Rgba([255, 255, 255, 255]));
        for y in 0..30 {
            for x in 0..60 {
                img.put_pixel(x, y, Rgba([100, 100, 100, 255]));
            }
        }
        let only_dark = tone_stats(&img, (0, 0, 59, 59), |_, y| y < 30).unwrap();
        assert!((only_dark.0[0] - 100.0).abs() < 1.0);
        let everything = tone_stats(&img, (0, 0, 59, 59), |_, _| true).unwrap();
        assert!(
            everything.0[0] > 150.0,
            "unfiltered stats should include the white half"
        );
    }
}

#[cfg(test)]
mod heal_unit_tests {
    use super::split_heal_units;
    use crate::mask_generation::{SubMask, SubMaskMode};
    use serde_json::json;

    fn brush(lines: serde_json::Value) -> SubMask {
        SubMask {
            id: "sm1".to_string(),
            mask_type: "brush".to_string(),
            visible: true,
            invert: false,
            opacity: 100.0,
            mode: SubMaskMode::Additive,
            parameters: json!({ "lines": lines }),
        }
    }

    /// Two strokes must become two independent units, each carrying only
    /// its own stroke — otherwise every spot would heal the whole mask.
    #[test]
    fn each_stroke_becomes_its_own_unit() {
        let sm = brush(json!([
            { "points": [{"x": 10, "y": 10}], "cloneOffset": {"x": 100, "y": -50} },
            { "points": [{"x": 80, "y": 80}] },
        ]));
        let units = split_heal_units(&[sm]);
        assert_eq!(units.len(), 2, "expected one unit per stroke");

        let first_lines = units[0].0.parameters["lines"].as_array().unwrap();
        assert_eq!(first_lines.len(), 1, "a unit must hold exactly one stroke");
        assert_eq!(first_lines[0]["points"][0]["x"], 10);
        assert_eq!(units[0].1, Some((100.0, -50.0)));

        let second_lines = units[1].0.parameters["lines"].as_array().unwrap();
        assert_eq!(second_lines[0]["points"][0]["x"], 80);
        // No source of its own: inherits the container's.
        assert_eq!(units[1].1, None);
    }

    /// A non-brush selection has no strokes and must survive whole.
    #[test]
    fn a_sub_mask_without_strokes_stays_intact() {
        let sm = SubMask {
            id: "clipped".to_string(),
            mask_type: "clipped".to_string(),
            visible: true,
            invert: false,
            opacity: 100.0,
            mode: SubMaskMode::Additive,
            parameters: json!({ "threshold": 0.9 }),
        };
        let units = split_heal_units(&[sm]);
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].1, None);
        assert_eq!(units[0].0.parameters["threshold"], 0.9);
    }

    #[test]
    fn a_partial_offset_is_ignored_rather_than_half_read() {
        let sm = brush(json!([{ "points": [{"x": 1, "y": 1}], "cloneOffset": {"x": 5} }]));
        let units = split_heal_units(&[sm]);
        assert_eq!(units[0].1, None, "an offset missing y must not be used");
    }
}

#[cfg(test)]
mod display_space_tests {
    use super::{display_to_image_point, display_to_image_vector, image_to_display_vector};

    /// The canvas shows a chosen source through the inverse mapping: it
    /// must land back on the offset the stroke would send.
    #[test]
    fn source_offsets_round_trip_through_display_space() {
        for steps in 0..4 {
            for (fh, fv) in [(false, false), (true, false), (false, true), (true, true)] {
                for rot in [0.0, 3.5, -12.0] {
                    let (ix, iy) = display_to_image_vector(37.0, -120.0, steps, fh, fv, rot);
                    let (dx, dy) = image_to_display_vector(ix, iy, steps, fh, fv, rot);
                    assert!(
                        (dx - 37.0).abs() < 1e-9 && (dy + 120.0).abs() < 1e-9,
                        "steps {steps} flips {fh}/{fv} rot {rot}: {dx},{dy}"
                    );
                }
            }
        }
    }

    const W: f64 = 7008.0;
    const H: f64 = 4672.0;

    /// With no transforms the mapping is the identity.
    #[test]
    fn identity_without_transforms() {
        let (x, y) = display_to_image_point(3195.0, 2591.0, W, H, 0, false, false, 0.0);
        assert!((x - 3195.0).abs() < 1e-6 && (y - 2591.0).abs() < 1e-6);
    }

    /// The user's actual photo: flipped both ways, so a painted point maps
    /// to the opposite side — this is what put the clone across the frame.
    #[test]
    fn double_flip_mirrors_through_the_centre() {
        let (x, y) = display_to_image_point(3195.0, 2591.0, W, H, 0, true, true, 0.0);
        assert!((x - (W - 3195.0)).abs() < 1e-6, "x was {x}");
        assert!((y - (H - 2591.0)).abs() < 1e-6, "y was {y}");
    }

    /// A direction mirrors without translating: dragging the source right
    /// on a flipped photo means left in image space.
    #[test]
    fn vector_mirrors_but_does_not_translate() {
        let (dx, dy) = display_to_image_vector(1207.0, 255.0, 0, true, true, 0.0);
        assert!((dx + 1207.0).abs() < 1e-6, "dx was {dx}");
        assert!((dy + 255.0).abs() < 1e-6, "dy was {dy}");
    }

    /// Fine rotation is undone, so a rotated photo still lands true.
    #[test]
    fn fine_rotation_round_trips() {
        let (x, y) = display_to_image_point(3500.0, 2400.0, W, H, 0, false, false, 1.4);
        // Rotating the result forward by the same angle returns the input.
        let angle: f64 = 1.4_f64.to_radians();
        let (cx, cy) = (W / 2.0, H / 2.0);
        let (dx, dy) = (x - cx, y - cy);
        let back_x = dx * angle.cos() - dy * angle.sin() + cx;
        let back_y = dx * angle.sin() + dy * angle.cos() + cy;
        assert!((back_x - 3500.0).abs() < 1e-6, "x round trip {back_x}");
        assert!((back_y - 2400.0).abs() < 1e-6, "y round trip {back_y}");
    }

    /// A quarter turn swaps the axes rather than mirroring.
    #[test]
    fn quarter_turn_swaps_axes() {
        let (x, y) = display_to_image_point(100.0, 200.0, W, H, 1, false, false, 0.0);
        // Display is H-wide by W-tall after the coarse rotation.
        assert!((x - 200.0).abs() < 1e-6, "x was {x}");
        assert!((y - (H - 100.0)).abs() < 1e-6, "y was {y}");
    }
}

#[cfg(test)]
mod stored_patch_tests {
    use super::*;
    use serde_json::json;

    /// A fill result with texture everywhere and a soft-edged mask.
    fn result_and_mask(w: u32, h: u32) -> (RgbaImage, GrayImage) {
        let result = RgbaImage::from_fn(w, h, |x, y| {
            let v = |k: u32| ((x * 37 + y * 11 + k * 71) % 253) as u8;
            image::Rgba([v(0), v(1), v(2), 255])
        });
        let mask = GrayImage::from_fn(w, h, |x, y| {
            let d =
                ((x as f32 - w as f32 * 0.4).powi(2) + (y as f32 - h as f32 * 0.5).powi(2)).sqrt();
            image::Luma([((w as f32 * 0.25 - d) * 40.0).clamp(0.0, 255.0) as u8])
        });
        (result, mask)
    }

    fn decode(value: &Value, key: &str) -> DynamicImage {
        let bytes = general_purpose::STANDARD
            .decode(value[key].as_str().unwrap())
            .unwrap();
        image::load_from_memory(&bytes).unwrap()
    }

    /// The stored colour is black wherever the mask is zero and the result
    /// itself everywhere else; the mask is stored exactly.
    #[test]
    fn a_stored_result_keeps_only_what_the_mask_covers() {
        let (result, mask) = result_and_mask(120, 80);
        let stored = encode_patch_result_value(&result, false, &mask).unwrap();
        let colour = decode(&stored, "color").to_rgb8();
        assert_eq!(decode(&stored, "mask").to_luma8(), mask);
        let mut outside = 0;
        for ((c, r), m) in colour.pixels().zip(result.pixels()).zip(mask.pixels()) {
            if m[0] == 0 {
                assert_eq!(c.0, [0, 0, 0]);
                outside += 1;
            } else {
                assert_eq!(c.0, [r[0], r[1], r[2]]);
            }
        }
        assert!(outside > 0 && outside < 120 * 80);
    }

    /// The pixels left black are ones neither blend reads: the stored patch
    /// renders exactly as the whole result under the same mask would, in
    /// both engines, feathered or not.
    #[test]
    fn the_black_outside_the_mask_never_shows() {
        let (w, h) = (120u32, 80u32);
        let (result, mask) = result_and_mask(w, h);
        let stored = encode_patch_result_value(&result, true, &mask).unwrap();
        let mut whole = stored.clone();
        let mut png = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(result.clone())
            .to_rgb8()
            .write_to(&mut png, ImageFormat::Png)
            .unwrap();
        whole["color"] = json!(general_purpose::STANDARD.encode(png.get_ref()));
        let base = image::Rgba32FImage::from_fn(w, h, |x, y| {
            image::Rgba([x as f32 / w as f32, y as f32 / h as f32, 0.3, 1.0])
        });
        let source = crate::color_engine::config::SourceColor {
            primaries: crate::color_engine::config::Primaries::Srgb,
            transfer: crate::color_engine::config::Transfer::Linear,
            reference: crate::color_engine::config::ReferenceDomain::Display,
        };
        for feather in [0.0, 35.0] {
            let edits = |data: &Value, id: &str| {
                json!({"aiPatches": [{"id": id, "visible": true, "opacity": 90.0,
                    "feather": feather, "patchData": data}]})
            };
            let mut v3_stored = base.clone();
            let mut v3_whole = base.clone();
            crate::color_engine::patches::composite(
                &mut v3_stored,
                &edits(&stored, "stored"),
                &source,
                None,
                None,
                None,
            )
            .unwrap();
            crate::color_engine::patches::composite(
                &mut v3_whole,
                &edits(&whole, "whole"),
                &source,
                None,
                None,
                None,
            )
            .unwrap();
            assert_eq!(v3_stored, v3_whole, "v3, feather {feather}");

            let v2 = |data: &Value| {
                composite_patches_on_image(
                    &DynamicImage::ImageRgba32F(base.clone()),
                    &edits(data, "v2"),
                    None,
                )
                .unwrap()
                .to_rgba32f()
            };
            assert_eq!(v2(&stored), v2(&whole), "v2, feather {feather}");
        }
    }

    /// A content-aware fill with nothing to copy from fails with a message
    /// the panel can show, rather than coming back as a successful attempt
    /// that changed nothing.
    #[test]
    fn content_aware_with_nothing_to_copy_is_an_error() {
        let white = DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            96,
            64,
            image::Rgba([255, 255, 255, 255]),
        ));
        let mut mask = GrayImage::new(96, 64);
        for y in 20..40 {
            for x in 30..60 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let result =
            tauri::async_runtime::block_on(run_content_aware_patch(white, mask, false, true, 1, 0));
        match result {
            Err(e) => assert_eq!(e, crate::content_aware::NOTHING_TO_COPY),
            Ok(_) => panic!("an unfillable selection came back as a fill"),
        }
    }

    /// The editor's quarter turns are what the content-aware fill is told.
    #[test]
    fn fill_orientation_reads_the_editors_turns() {
        let adj = serde_json::json!({"orientationSteps": 3, "flipHorizontal": true});
        assert_eq!(ai_fill_orientation_from_adjustments(&adj), (3, true, false));
        assert_eq!(
            ai_fill_orientation_from_adjustments(&serde_json::json!({})),
            (0, false, false)
        );
    }
}
