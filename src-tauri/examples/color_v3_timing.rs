//! Interactive cost of v3 through the application path, on a real photograph.
//!
//!   cargo run --release --example color_v3_timing -- PHOTO
//!   cargo run --release --example color_v3_timing -- session PHOTO NEXT..
//!
//! `session` follows a sitting at the editor, with the app's memory
//! (physical footprint) after each step: open, drag each kind of slider,
//! zoom in, mask, export, open the next photo.
use anyhow::Result;
use darkroom_index::color_engine::application::render_file;
use darkroom_index::image_processing::GpuContext;
use serde_json::json;
use std::sync::{Arc, Mutex};

fn main() -> Result<()> {
    darkroom_index::computer::spare_memory();
    let path = std::env::args().nth(1).expect("a photograph to time");
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits.clone(),
        ..Default::default()
    }))?;
    let context = GpuContext {
        device: Arc::new(device),
        queue: Arc::new(queue),
        limits,
        display: Arc::new(Mutex::new(None)),
    };
    let state = darkroom_index::AppState::default();
    if path == "session" {
        return session(
            &context,
            &state,
            &std::env::args().skip(2).collect::<Vec<_>>(),
        );
    }
    let mask = |target: f64| {
        json!([{
            "id":"m","name":"m","visible":true,"invert":false,"opacity":100,
            "adjustments":{"exposure":0.4},
            "subMasks":[{"id":"c","type":"color","visible":true,"mode":"additive",
                "parameters":{"targetX": target, "targetY": 800, "tolerance": 40}}]
        }])
    };
    let time = |label: &str, edits: serde_json::Value, dim: Option<u32>| -> Result<()> {
        let start = std::time::Instant::now();
        render_file(&context, &state, &path, &edits, dim)?;
        println!(
            "{label:44} {:>7.0} ms",
            start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(())
    };
    let preview = Some(1600);
    time(
        "decode + first preview",
        json!({"processVersion":3,"v3":{},"masks":[]}),
        preview,
    )?;
    time(
        "preview, warm",
        json!({"processVersion":3,"exposure":0.24,"v3":{},"masks":[]}),
        preview,
    )?;
    time(
        "add a colour range mask (cold sampling)",
        json!({"processVersion":3,"v3":{},"masks":mask(1200.0)}),
        preview,
    )?;
    time(
        "move a slider with the mask (warm)",
        json!({"processVersion":3,"exposure":0.32,"v3":{},"masks":mask(1200.0)}),
        preview,
    )?;
    time(
        "re-click the mask (warm sampling)",
        json!({"processVersion":3,"v3":{},"masks":mask(2400.0)}),
        preview,
    )?;
    time(
        "rotate 1 degree (sampling rebuilt)",
        json!({"processVersion":3,"v3":{},"rotation":1.0,"masks":mask(2400.0)}),
        preview,
    )?;
    let linear = json!([{
        "id":"l","name":"l","visible":true,"invert":false,"opacity":100,
        "adjustments":{"exposure":0.4},
        "subMasks":[{"id":"g","type":"linear","visible":true,"mode":"additive",
            "parameters":{"startX":0,"startY":0,"endX":6000,"endY":4000,"range":1000}}]
    }]);
    time(
        "gradient mask instead (no sampling)",
        json!({"processVersion":3,"v3":{},"rotation":1.0,"masks":linear.clone()}),
        preview,
    )?;
    time(
        "gradient mask, slider moved",
        json!({"processVersion":3,"exposure":0.16,"v3":{},"rotation":1.0,"masks":linear}),
        preview,
    )?;
    time(
        "full-resolution export with the mask",
        json!({"processVersion":3,"v3":{},"rotation":1.0,"masks":mask(2400.0)}),
        None,
    )?;
    Ok(())
}

/// What the memory is, by kind, when `SESSION_KINDS` is set.
fn kinds(when: &str) {
    if std::env::var_os("SESSION_KINDS").is_none() {
        return;
    }
    let out = std::process::Command::new("footprint")
        .args(["-p", &std::process::id().to_string()])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    println!("   -- {when}");
    for line in out
        .lines()
        .filter(|l| l.contains(" MB ") || l.contains(" GB "))
    {
        println!("   {line}");
    }
}

/// This process's physical footprint and its peak, in MB, as macOS counts
/// them against the machine (GPU memory included).
fn footprint() -> (f64, f64) {
    let out = std::process::Command::new("footprint")
        .args(["-p", &std::process::id().to_string()])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let read = |key: &str| {
        let line = out.lines().find(|l| l.trim_start().starts_with(key))?;
        let mut words = line.split(':').nth(1)?.split_whitespace();
        let value: f64 = words.next()?.parse().ok()?;
        Some(match words.next()? {
            "GB" => value * 1024.0,
            "KB" => value / 1024.0,
            _ => value,
        })
    };
    (
        read("phys_footprint:").unwrap_or(f64::NAN),
        read("phys_footprint_peak:").unwrap_or(f64::NAN),
    )
}

fn session(
    context: &GpuContext,
    state: &darkroom_index::AppState,
    photos: &[String],
) -> Result<()> {
    use darkroom_index::color_engine::application::{render_for_export, render_region_for_output};
    const PREVIEW: Option<u32> = Some(2560);
    // As the editor opens a RAW.
    let base = |extra: serde_json::Value| {
        let mut e = json!({"processVersion":3,"toneMapper":"resolve","v3RawProfile":"adobe-color",
            "v3LightFrom":"photo","masks":[],"v3":{"detail":{"sharpening":40,"color_noise":25}}});
        for (k, v) in extra.as_object().unwrap() {
            if k == "v3" {
                for (k, v) in v.as_object().unwrap() {
                    if k == "detail" {
                        for (k, v) in v.as_object().unwrap() {
                            e["v3"]["detail"][k] = v.clone();
                        }
                    } else {
                        e["v3"][k] = v.clone();
                    }
                }
            } else {
                e[k] = v.clone();
            }
        }
        e
    };
    // The median of a short drag, and its first step (what must be made).
    let drag = |label: &str,
                path: &str,
                roi: Option<(f32, f32, f32, f32)>,
                at: &dyn Fn(f64) -> serde_json::Value|
     -> Result<()> {
        let mut times = Vec::new();
        for i in 1..=6 {
            let edits = base(at(i as f64));
            let start = std::time::Instant::now();
            match roi {
                Some(roi) => render_region_for_output(context, state, path, &edits, None, roi)?,
                None => render_file(context, state, path, &edits, PREVIEW)?,
            };
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let first = times.remove(0);
        times.sort_by(f64::total_cmp);
        let (now, peak) = footprint();
        println!(
            "{label:34} first {first:>6.0} ms  then {:>5.0} ms   {now:>6.0} MB  peak {peak:>6.0}",
            times[2]
        );
        Ok(())
    };
    let sub = |kind: &str, p: serde_json::Value| {
        json!([{"id":kind,"name":"m","visible":true,"invert":false,"opacity":100,
        "adjustments":{"exposure":0.4},"subMasks":[{"id":kind,"type":kind,"visible":true,"invert":false,"opacity":100,"mode":"additive","parameters":p}]}])
    };
    println!("{:34} {:>50.0} MB", "before opening", footprint().0);
    for (n, path) in photos.iter().enumerate() {
        println!("-- {}", path.rsplit('/').next().unwrap_or(path));
        let start = std::time::Instant::now();
        render_file(context, state, path, &base(json!({})), PREVIEW)?;
        let (now, peak) = footprint();
        println!(
            "{:34}       {:>6.0} ms                   {now:>6.0} MB  peak {peak:>6.0}",
            "open",
            start.elapsed().as_secs_f64() * 1000.0
        );
        if n > 0 {
            continue;
        }
        drag("Exposure", path, None, &|i| json!({"exposure":0.1*i}))?;
        drag("Shadows", path, None, &|i| json!({"shadows":10.0*i}))?;
        drag(
            "Saturation",
            path,
            None,
            &|i| json!({"v3":{"saturation":5.0*i}}),
        )?;
        drag(
            "Clarity",
            path,
            None,
            &|i| json!({"v3":{"detail":{"clarity":5.0*i}}}),
        )?;
        drag(
            "Dehaze",
            path,
            None,
            &|i| json!({"v3":{"detail":{"dehaze":5.0*i}}}),
        )?;
        drag(
            "Noise reduction",
            path,
            None,
            &|i| json!({"v3":{"detail":{"luminance_noise":5.0*i}}}),
        )?;
        drag(
            "Vignette",
            path,
            None,
            &|i| json!({"v3":{"effects":{"vignette_amount":-5.0*i}}}),
        )?;
        drag("Straighten", path, None, &|i| json!({"rotation":0.2*i}))?;
        drag(
            "Perspective",
            path,
            None,
            &|i| json!({"transformVertical":2.0*i}),
        )?;
        drag("Radial mask, exposure in it", path, None, &|i| {
            let mut m = sub(
                "radial",
                json!({"centerX":3000,"centerY":2500,"radiusX":900,"radiusY":700,"rotation":0,"feather":0.5,"steady":true}),
            );
            m[0]["adjustments"]["exposure"] = json!(0.1 * i);
            json!({"masks":m})
        })?;
        drag(
            "Colour mask, tolerance",
            path,
            None,
            &|i| json!({"masks":sub("color", json!({"targetX":3000,"targetY":2500,"tolerance":10.0+2.0*i,"feather":10,"steady":true}))}),
        )?;
        let roi = Some((0.4, 0.4, 0.2, 0.2));
        drag(
            "Zoomed 1:1, Exposure",
            path,
            roi,
            &|i| json!({"exposure":0.1*i}),
        )?;
        drag(
            "Zoomed 1:1, Sharpening",
            path,
            roi,
            &|i| json!({"v3":{"detail":{"sharpening":40.0+5.0*i}}}),
        )?;
        drag(
            "Zoomed 1:1, colour mask",
            path,
            roi,
            &|i| json!({"exposure":0.1*i,"masks":sub("color", json!({"targetX":3000,"targetY":2500,"tolerance":20,"feather":10,"steady":true}))}),
        )?;
        let start = std::time::Instant::now();
        render_for_export(
            context,
            state,
            path,
            &base(json!({"exposure":0.3,"shadows":30})),
            Default::default(),
        )?;
        let (now, peak) = footprint();
        println!(
            "{:34}       {:>6.0} ms                   {now:>6.0} MB  peak {peak:>6.0}",
            "export, full size",
            start.elapsed().as_secs_f64() * 1000.0
        );
        kinds("after the export");
        std::thread::sleep(std::time::Duration::from_secs(2));
        kinds("two seconds later");
        let start = std::time::Instant::now();
        std::thread::spawn(darkroom_index::return_free_memory)
            .join()
            .unwrap();
        println!(
            "   given back in {:.0} ms",
            start.elapsed().as_secs_f64() * 1000.0
        );
        kinds("free memory given back");
        drag(
            "Exposure, after giving back",
            path,
            None,
            &|i| json!({"exposure":0.1*i}),
        )?;
        // As the app does when another photo is opened.
        state.v3.open();
        kinds("caches let go");
    }
    Ok(())
}
