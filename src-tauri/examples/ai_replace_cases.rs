//! Runs the app's REAL Remove / Replace command on painted selections, and
//! writes each photograph as the editor would then show it.
//!
//! ```text
//! ORT_DYLIB_PATH=resources/libonnxruntime.dylib cargo run --release --example ai_replace_cases -- \
//!     <jobs.json> <private folder> ["<engine folder>"]
//! ```
//!
//! `jobs.json` is a list of `{"photo", "mask", "out", "prompt"?, "attempts"?,
//! "adjustments"?}`: `mask` a picture the photo's size, white where painted.
//! The app's own data is never touched: its folders are the private ones, and
//! the engine's Python and models are only read.

use std::path::PathBuf;
use std::time::Instant;

use base64::{Engine as _, engine::general_purpose};
use serde_json::{Value, json};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        args.len() >= 2,
        "usage: <jobs.json> <private folder> [engine]"
    );
    let jobs: Vec<Value> = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let private = std::path::absolute(&args[1])?;
    let engine = std::env::var_os("RAPIDRAW_ENGINE_DIR").map_or_else(
        || {
            args.get(2).map(PathBuf::from).unwrap_or_else(|| {
                PathBuf::from(std::env::var("HOME").unwrap())
                    .join("Documents/Darkroom Index/Models/Engine")
            })
        },
        std::path::PathBuf::from,
    );
    std::fs::create_dir_all(private.join("home"))?;
    // SAFETY: still single-threaded; nothing has read the environment.
    unsafe {
        std::env::set_var("HOME", private.join("home"));
        std::env::set_var("RAPIDRAW_ENGINE_DIR", &engine);
    }
    fern::Dispatch::new()
        .level(log::LevelFilter::Info)
        .format(|out, msg, rec| out.finish(format_args!("{} {}", rec.level(), msg)))
        .chain(fern::log_file(private.join("fill.log"))?)
        .apply()?;
    let app = tauri::Builder::default()
        .manage(darkroom_index::AppState::default())
        .build(darkroom_index::tauri_context())?;
    let handle = app.handle().clone();
    for job in &jobs {
        let text = |key: &str| job[key].as_str().unwrap_or_default().to_string();
        let photo = text("photo");
        let picture = darkroom_index::image_loader::load_base_image_from_bytes(
            &std::fs::read(&photo)?,
            &photo,
            false,
            &darkroom_index::AppSettings::default(),
            None,
        )?;
        darkroom_index::fill_harness::open_photo(&handle, &photo, picture.clone());
        let mask = general_purpose::STANDARD.encode(std::fs::read(text("mask"))?);
        let selection = json!([{
            "id": "s", "type": "ai-subject", "visible": true, "invert": false,
            "opacity": 100.0, "mode": "additive",
            "parameters": {"startX": 0.0, "startY": 0.0, "endX": 0.0, "endY": 0.0,
                           "maskDataBase64": format!("data:image/png;base64,{mask}")}
        }]);
        let mut adjustments = job.get("adjustments").cloned().unwrap_or_else(|| json!({}));
        let mut data = Value::Null;
        for attempt in 1..=job["attempts"].as_u64().unwrap_or(1) {
            adjustments["aiPatches"] =
                json!([{"id": "p", "visible": true, "subMasks": selection, "patchData": data}]);
            let started = Instant::now();
            let result = tauri::async_runtime::block_on(darkroom_index::fill_harness::run_fill(
                &handle,
                &photo,
                json!({"id": "p", "name": "test", "visible": true, "invert": false,
                       "prompt": text("prompt"), "generateMode": false, "subMasks": selection}),
                adjustments.clone(),
                false,
                None,
            ));
            let result = match result {
                Ok(r) => r,
                Err(e) => {
                    println!("{} failed: {e}", text("out"));
                    break;
                }
            };
            let seconds = started.elapsed().as_secs_f32();
            data = serde_json::from_str(&result)?;
            let shown = darkroom_index::image_loader::composite_patches_on_image(
                &picture,
                &json!({"aiPatches": [{"id": "p", "visible": true, "patchData": data}]}),
                None,
            )?;
            let out = match attempt {
                1 => text("out"),
                n => text("out").replace(".png", &format!("-{n}.png")),
            };
            shown.to_rgb8().save(&out)?;
            println!("{out} {seconds:.1}s, {} KB stored", result.len() / 1024);
        }
    }
    Ok(())
}
