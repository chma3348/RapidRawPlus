//! Editing a photo from outside the editor, with its own tools: the AI
//! masks and Sky Replace as their panels run them, and renders exactly as
//! an export makes them (the installed transforms, sRGB). What comes out —
//! mask parameters, sky patches — goes into an ordinary sidecar, which the
//! editor then opens as if the edit had been made in it.
//!
//!   edit_session info PHOTO OUT_DIR            neutral.jpg, size.json, sky.json, subject.json
//!   edit_session render PHOTO EDITS.json OUT.jpg [MAX] [X,Y,W,H]
//!   edit_session batch PHOTO LIST.json OUT_DIR   ([{name, edits, max?, region?, mask?}, ...]: a PNG
//!                                   each, or mask N as renders place it; decoded once)
//!   edit_session auto PHOTO [EDITS.json|hdr]   (what Auto sets; hdr: a merge's Auto settings)
//!   edit_session retouch PHOTO EDITS.json PATCH.json OUT.json ai|remove|heal|clone
//!                                   (AI Remove/Replace, content-aware Remove, or Heal/Clone:
//!                                   the patch's data; for ai, RAPIDRAW_ENGINE_DIR is the engine)
//!   edit_session subject PHOTO X0,Y0,X1,Y1 OUT.json [X,Y,+|-;...] [EDITS.json]
//!                                   (a box, then include/exclude clicks; photo pixels)
//!   edit_session autosubject PHOTO OUT.json   (Subject with one click)
//!   edit_session mask PHOTO EDITS.json INDEX OUT.png   (a mask as renders place it)
//!   edit_session carry PHOTO PLACED.json OUT.json   (masks moved from one Transform to another)
//!   edit_session snap PHOTO EDITS.json OUT.json   (saved Subject mattes refitted to edges)
//!   edit_session pano PHOTO OUT.jpg PHOTO2 [PHOTO3...]   (a panorama stitch, as a 2400 px JPEG)
//!   edit_session denoise PHOTO ai|bm3d INTENSITY   (Denoise, then Save: a version beside it)
//!   edit_session enhance PHOTO upscale|deblur|restore X Y OUT.json   (its preview box at X,Y,
//!                                   0 to 1, as from the library)
//!   edit_session merge hdr|pano PHOTO PHOTO2 [...]   (Merge, then Save, as the dialog does)
//!   edit_session export LIST.json OUT_DIR PHOTO [...]   ([{name, format, settings}, ...]: each a
//!                                   folder in OUT_DIR, from the photos and their sidecars)
//!   edit_session sky PHOTO PLATE OPTIONS.json OUT.json [STROKES.json]   (also OUT.json.mask.png)
//!   edit_session skymask PHOTO OUT.png   (the sky as found; SHOW_LOG=1 says how it went)
//!   edit_session skies PHOTO LIST.json OUT_DIR   ([{name, plate?, options, size: quick|canvas|full,
//!                                   edits?, max?, region?}, ...]: a PNG each, the sky found once)
//!
//! Runs in a private home (models and transforms linked or copied in), so
//! nothing of the app's own data is written.
use anyhow::{Context, Result, ensure};
use darkroom_index::{
    color_engine::application, edit_harness, image_processing::GpuContext, warp_map,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::Manager;

const DATA: &str = "Library/Application Support/io.github.chma3348.DarkroomIndex";

fn private_home(real_home: &Path) -> Result<PathBuf> {
    let home = std::env::temp_dir().join("darkroom-edit-session/home");
    let data = home.join(DATA);
    std::fs::create_dir_all(&data)?;
    let real = real_home.join(DATA);
    for name in ["models", "skies"] {
        let link = data.join(name);
        if std::fs::symlink_metadata(&link).is_err() {
            std::os::unix::fs::symlink(std::fs::canonicalize(real.join(name))?, &link)?;
        }
    }
    for name in [
        "settings.json",
        "output-transform.cube",
        "input-transform.cube",
        "input-transform-p3.cube",
        "output-transform-p3.cube",
    ] {
        // Only what has changed: another run may be reading it.
        let (from, to) = (real.join(name), data.join(name));
        if from.is_file() && std::fs::read(&from)? != std::fs::read(&to).unwrap_or_default() {
            std::fs::copy(from, to)?;
        }
    }
    Ok(home)
}

fn gpu() -> Result<GpuContext> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits.clone(),
        ..Default::default()
    }))?;
    Ok(GpuContext {
        device: Arc::new(device),
        queue: Arc::new(queue),
        limits,
        display: Arc::new(Mutex::new(None)),
    })
}

fn install_transforms(app: &tauri::AppHandle, home: &Path) {
    let state = app.state::<darkroom_index::AppState>();
    let data = home.join(DATA);
    for (slot, name) in [
        (&state.output_transform, "output-transform.cube"),
        (&state.input_transform, "input-transform.cube"),
        (&state.input_transform_p3, "input-transform-p3.cube"),
        (&state.output_transform_p3, "output-transform-p3.cube"),
    ] {
        let path = data.join(name);
        if path.is_file() {
            *slot.lock().unwrap() = Some(path);
        }
    }
}

fn save_jpeg(frame: &image::Rgba32FImage, out: &Path) -> Result<()> {
    let rgb = image::RgbImage::from_fn(frame.width(), frame.height(), |x, y| {
        let p = frame.get_pixel(x, y);
        image::Rgb([0, 1, 2].map(|c| (p[c].clamp(0.0, 1.0) * 255.0).round() as u8))
    });
    let mut file = std::fs::File::create(out)?;
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 90).encode_image(&rgb)?;
    Ok(())
}

fn render(
    app: &tauri::AppHandle,
    context: &GpuContext,
    photo: &str,
    edits: &Value,
    max: Option<u32>,
    region: Option<(f32, f32, f32, f32)>,
    out: &Path,
) -> Result<()> {
    let state = app.state::<darkroom_index::AppState>();
    let frame = match region {
        Some(roi) => application::render_region_for_output(context, &state, photo, edits, max, roi),
        None => application::render_file(context, &state, photo, edits, max),
    }?;
    if out.extension().is_some_and(|e| e == "png") {
        let rgb = image::RgbImage::from_fn(
            frame.encoded_srgb.width(),
            frame.encoded_srgb.height(),
            |x, y| {
                let p = frame.encoded_srgb.get_pixel(x, y);
                image::Rgb([0, 1, 2].map(|c| (p[c].clamp(0.0, 1.0) * 255.0).round() as u8))
            },
        );
        return Ok(rgb.save(out)?);
    }
    save_jpeg(&frame.encoded_srgb, out)
}

/// The app's own log lines, with the time since the start, when asked for
/// with SHOW_LOG=1.
struct Said(std::time::Instant);

impl log::Log for Said {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.target().starts_with("darkroom_index")
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("[{:.2}] {}", self.0.elapsed().as_secs_f32(), r.args());
        }
    }
    fn flush(&self) {}
}

fn main() -> Result<()> {
    darkroom_index::computer::spare_memory();
    if std::env::var_os("SHOW_LOG").is_some() {
        log::set_boxed_logger(Box::new(Said(std::time::Instant::now())))?;
        log::set_max_level(log::LevelFilter::Info);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "see the header for usage");
    let real_home = PathBuf::from(std::env::var("HOME")?);
    let home = private_home(&real_home)?;
    // SAFETY: still single-threaded; nothing has read the environment.
    unsafe { std::env::set_var("HOME", &home) };
    // As the app's setup does, so JPEG XL files open.
    jxl_oxide::integration::register_image_decoding_hook();
    let app = tauri::Builder::default()
        .manage(darkroom_index::AppState::default())
        .build(darkroom_index::tauri_context())?;
    let handle = app.handle().clone();
    install_transforms(&handle, &home);
    // As the app holds it once a photo is on screen: the tools develop a RAW
    // with it.
    *handle
        .state::<darkroom_index::AppState>()
        .gpu_context
        .lock()
        .unwrap() = Some(gpu()?);
    if args[0] == "merge" {
        // Saved beside the frames, as the dialog saves it (settings and
        // models still come from the private home).
        let frames: Vec<String> = args[2..]
            .iter()
            .map(|p| Ok(std::fs::canonicalize(p)?.to_string_lossy().into_owned()))
            .collect::<Result<_>>()?;
        let saved = tauri::async_runtime::block_on(edit_harness::merge_and_save(
            &handle,
            args[1] == "pano",
            frames,
        ))
        .map_err(anyhow::Error::msg)?;
        println!("{saved}");
        return Ok(());
    }
    if args[0] == "export" {
        let list: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
        let photos: Vec<String> = args[3..]
            .iter()
            .map(|p| Ok(std::fs::canonicalize(p)?.to_string_lossy().into_owned()))
            .collect::<Result<_>>()?;
        for one in list {
            let folder = Path::new(&args[2]).join(one["name"].as_str().context("name")?);
            std::fs::create_dir_all(&folder)?;
            let began = std::time::Instant::now();
            tauri::async_runtime::block_on(edit_harness::export(
                &handle,
                photos.clone(),
                folder.to_string_lossy().into_owned(),
                one["settings"].clone(),
                one["format"].as_str().context("format")?.into(),
            ))
            .map_err(anyhow::Error::msg)?;
            println!("{} {:.1} s", one["name"], began.elapsed().as_secs_f32());
        }
        return Ok(());
    }
    let photo = std::fs::canonicalize(&args[1])?
        .to_string_lossy()
        .into_owned();
    let neutral = json!({"processVersion": 3, "toneMapper": "resolve"});
    match args[0].as_str() {
        "info" => {
            let out = PathBuf::from(&args[2]);
            std::fs::create_dir_all(&out)?;
            let (w, h) = edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            std::fs::write(
                out.join("size.json"),
                json!({"width": w, "height": h}).to_string(),
            )?;
            let context = gpu()?;
            render(
                &handle,
                &context,
                &photo,
                &neutral,
                Some(1600),
                None,
                &out.join("neutral.jpg"),
            )?;
            match tauri::async_runtime::block_on(edit_harness::sky_mask(&handle, neutral.clone())) {
                Ok(v) => std::fs::write(out.join("sky.json"), v.to_string())?,
                Err(e) => eprintln!("sky: {e}"),
            }
            match tauri::async_runtime::block_on(edit_harness::foreground_mask(
                &handle,
                &photo,
                neutral.clone(),
            )) {
                Ok(v) => std::fs::write(out.join("subject.json"), v.to_string())?,
                Err(e) => eprintln!("subject: {e}"),
            }
            println!("{w}x{h}");
        }
        "auto" => {
            // What the editor's Auto button sets, over EDITS.json if given;
            // `hdr`: what a merge's Auto settings set.
            let state = handle.state::<darkroom_index::AppState>();
            let auto = match args.get(2).map(String::as_str) {
                Some("hdr") => application::auto_hdr_controls(&gpu()?, &state, &photo)?,
                given => {
                    let edits = match given {
                        Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
                        None => neutral.clone(),
                    };
                    application::auto_controls(&gpu()?, &state, &photo, &edits)?
                }
            };
            println!("{auto}");
        }
        "retouch" => {
            let edits: Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            let patch: Value = serde_json::from_str(&std::fs::read_to_string(&args[3])?)?;
            install_transforms(&handle, &home);
            let data = tauri::async_runtime::block_on(edit_harness::retouch(
                &handle, &photo, edits, patch, &args[5],
            ))
            .map_err(anyhow::Error::msg)?;
            std::fs::write(&args[4], data.to_string())?;
        }
        "render" => {
            let edits: Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            let max = args.get(4).map(|m| m.parse()).transpose()?;
            let region = args
                .get(5)
                .map(|r| -> Result<(f32, f32, f32, f32)> {
                    let v: Vec<f32> = r.split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
                    ensure!(v.len() == 4, "X,Y,W,H");
                    Ok((v[0], v[1], v[2], v[3]))
                })
                .transpose()?;
            let context = gpu()?;
            // The editor renders straight from the file; holding it open only
            // matters to the tools.
            if let Err(e) = edit_harness::open(&handle, &photo) {
                eprintln!("(not held open: {e})");
            }
            render(
                &handle,
                &context,
                &photo,
                &edits,
                max,
                region,
                Path::new(&args[3]),
            )?;
        }
        "carry" => {
            // PLACED.json: {placed, from, to, width, height}, as the interface
            // sends it to `carry_through_warp`.
            let c: Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            let carried = tauri::async_runtime::block_on(warp_map::carry_through_warp(
                serde_json::from_value(c["placed"].clone())?,
                c["from"].clone(),
                c["to"].clone(),
                serde_json::from_value(c["width"].clone())?,
                serde_json::from_value(c["height"].clone())?,
            ))
            .map_err(anyhow::Error::msg)?;
            std::fs::write(&args[3], serde_json::to_string(&carried)?)?;
        }
        "batch" => {
            let list: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            let out = PathBuf::from(&args[3]);
            std::fs::create_dir_all(&out)?;
            let context = gpu()?;
            *handle
                .state::<darkroom_index::AppState>()
                .gpu_context
                .lock()
                .unwrap() = Some(context.clone());
            let (w, h) = edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            println!("size {w} {h}");
            for case in &list {
                let name = case["name"].as_str().context("a case's name")?;
                let mut edits = neutral.clone();
                for (k, v) in case["edits"].as_object().into_iter().flatten() {
                    edits[k] = v.clone();
                }
                let file = out.join(format!("{name}.png"));
                let started = std::time::Instant::now();
                let done = match case["mask"].as_u64() {
                    Some(index) => edit_harness::mask_bitmap(&handle, &edits, index as usize)
                        .map_err(anyhow::Error::msg)
                        .and_then(|m| Ok(m.save(&file)?)),
                    None => {
                        let max = case["max"].as_u64().map(|m| m as u32);
                        let region: Option<Vec<f32>> =
                            serde_json::from_value(case["region"].clone()).ok();
                        let region = region.filter(|r| r.len() == 4);
                        let region = region.map(|r| (r[0], r[1], r[2], r[3]));
                        render(&handle, &context, &photo, &edits, max, region, &file)
                    }
                };
                match done {
                    Ok(()) => println!("ok {name} {}", started.elapsed().as_millis()),
                    Err(e) => println!("FAILED {name} {e:#}"),
                }
            }
        }
        "subject" => {
            let v: Vec<f64> = args[2]
                .split(',')
                .map(|s| s.parse())
                .collect::<Result<_, _>>()?;
            ensure!(v.len() == 4, "X0,Y0,X1,Y1");
            let clicks = args
                .get(4)
                .map(|c| -> Result<Vec<(f64, f64, bool)>> {
                    c.split(';')
                        .filter(|s| !s.is_empty())
                        .map(|s| {
                            let f: Vec<&str> = s.split(',').collect();
                            ensure!(f.len() == 3, "X,Y,+|-");
                            Ok((f[0].parse()?, f[1].parse()?, f[2] == "+"))
                        })
                        .collect()
                })
                .transpose()?
                .unwrap_or_default();
            // Made with these edits already on (a perspective correction).
            let edits = match args.get(5) {
                Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
                None => neutral,
            };
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            let p = tauri::async_runtime::block_on(edit_harness::subject_mask(
                &handle,
                &photo,
                edits,
                (v[0], v[1]),
                (v[2], v[3]),
                &clicks,
            ))
            .map_err(anyhow::Error::msg)?;
            std::fs::write(&args[3], p.to_string())?;
        }
        "mask" => {
            let edits: Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            edit_harness::mask_bitmap(&handle, &edits, args[3].parse()?)
                .map_err(anyhow::Error::msg)?
                .save(&args[4])?;
        }
        "sky" => {
            let options: Value = serde_json::from_str(&std::fs::read_to_string(&args[3])?)?;
            let strokes: Value = match args.get(5) {
                Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
                None => json!([]),
            };
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            let (patch, mask) = tauri::async_runtime::block_on(edit_harness::sky_replace(
                &handle, &photo, &args[2], options, strokes,
            ))
            .map_err(anyhow::Error::msg)
            .context("sky replace")?;
            std::fs::write(&args[4], patch.to_string())?;
            use base64::Engine as _;
            let png = base64::engine::general_purpose::STANDARD
                .decode(mask.split_once(',').map_or(mask.as_str(), |(_, b)| b))?;
            std::fs::write(format!("{}.mask.png", args[4]), png)?;
        }
        "skymask" => {
            use base64::Engine as _;
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            let mask = tauri::async_runtime::block_on(edit_harness::sky_found(&handle, &photo))
                .map_err(anyhow::Error::msg)?;
            let body = mask.split_once(',').map_or(mask.as_str(), |(_, b)| b);
            std::fs::write(
                &args[2],
                base64::engine::general_purpose::STANDARD.decode(body)?,
            )?;
        }
        "skies" => {
            // [{name, plate, options, size: quick|canvas|full, edits?, max?, region?}, ...]
            let list: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            let out = PathBuf::from(&args[3]);
            std::fs::create_dir_all(&out)?;
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            let context = gpu()?;
            for item in list {
                let name = item["name"].as_str().context("name")?;
                let size = item["size"].as_str().unwrap_or("canvas");
                let started = std::time::Instant::now();
                let mut edits = item.get("edits").cloned().unwrap_or(json!({}));
                for (k, v) in neutral.as_object().unwrap() {
                    if edits.get(k).is_none() {
                        edits[k] = v.clone();
                    }
                }
                if let Some(plate) = item["plate"].as_str() {
                    let made = tauri::async_runtime::block_on(edit_harness::sky_try(
                        &handle,
                        &photo,
                        &edits,
                        plate,
                        item["options"].clone(),
                        size == "quick",
                        size == "full",
                    ));
                    let patch = match made {
                        Ok(patch) => patch,
                        Err(e) => {
                            println!("{name}: FAILED {e}");
                            continue;
                        }
                    };
                    let id = format!("{name}-{size}");
                    let sky = json!({"id": id, "visible": true, "opacity": 100,
                        "feather": 0, "patchType": "sky", "subMasks": [], "patchData": patch});
                    match edits["aiPatches"].as_array_mut() {
                        Some(others) => others.push(sky),
                        None => edits["aiPatches"] = json!([sky]),
                    }
                }
                let made = started.elapsed();
                let max = item["max"].as_u64().map(|m| m as u32);
                let region = item["region"].as_array().map(|r| {
                    let at = |i: usize| r[i].as_f64().unwrap_or(0.0) as f32;
                    (at(0), at(1), at(2), at(3))
                });
                let file = out.join(format!("{name}.png"));
                let drawn = std::time::Instant::now();
                render(&handle, &context, &photo, &edits, max, region, &file)?;
                println!(
                    "{name}: sky {:.0} ms, drawn {:.0} ms",
                    made.as_secs_f64() * 1e3,
                    drawn.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        "snap" => {
            let mut edits: Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            let n = edit_harness::snap_saved_subjects(&handle, &mut edits)
                .map_err(anyhow::Error::msg)?;
            std::fs::write(&args[3], edits.to_string())?;
            println!("{n}");
        }
        "autosubject" => {
            edit_harness::open(&handle, &photo).map_err(anyhow::Error::msg)?;
            let found = tauri::async_runtime::block_on(edit_harness::auto_subject(
                &handle, &photo, neutral,
            ))
            .map_err(anyhow::Error::msg)?;
            std::fs::write(&args[2], found["parameters"].to_string())?;
        }
        "denoise" => {
            println!(
                "saved {}",
                tauri::async_runtime::block_on(edit_harness::denoise(
                    &handle,
                    photo.clone(),
                    args[3].parse()?,
                    args[2].clone(),
                ))
                .map_err(anyhow::Error::msg)?
            );
        }
        "enhance" => {
            let v = tauri::async_runtime::block_on(edit_harness::enhance_preview(
                &handle,
                photo.clone(),
                args[2].clone(),
                (args[3].parse()?, args[4].parse()?),
                None,
            ))
            .map_err(anyhow::Error::msg)?;
            std::fs::write(&args[5], v.to_string())?;
        }
        "pano" => {
            let mut paths = vec![photo.clone()];
            for p in &args[3..] {
                paths.push(std::fs::canonicalize(p)?.to_string_lossy().into_owned());
            }
            let pano = edit_harness::panorama(&handle, &paths).map_err(anyhow::Error::msg)?;
            // EDIT_PANO_MAX: a larger preview, for judging seams at 1:1.
            let max = std::env::var("EDIT_PANO_MAX")
                .ok()
                .and_then(|m| m.parse().ok())
                .unwrap_or(2400);
            // Never enlarged (`thumbnail` scales up to fit as well as
            // down), and the stitch's encoded values written as they are:
            // `to_rgb8` and `thumbnail` each convert floats their own way.
            let (pano_w, pano_h) = (pano.width(), pano.height());
            let mut float = pano.into_rgb32f();
            let longest = float.width().max(float.height());
            if longest > max {
                let scale = max as f64 / longest as f64;
                float = image::imageops::resize(
                    &float,
                    (float.width() as f64 * scale).round().max(1.0) as u32,
                    (float.height() as f64 * scale).round().max(1.0) as u32,
                    image::imageops::FilterType::Triangle,
                );
            }
            let (w, h) = float.dimensions();
            let bytes = float
                .as_raw()
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            let rgb = image::RgbImage::from_raw(w, h, bytes).context("panorama size")?;
            let mut file = std::fs::File::create(&args[2])?;
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 88).encode_image(&rgb)?;
            println!("{pano_w}x{pano_h}");
        }
        other => anyhow::bail!("unknown command {other}"),
    }
    Ok(())
}
